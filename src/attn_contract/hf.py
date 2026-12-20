"""HuggingFace helpers. torch is imported lazily inside each function, so importing attn_contract never needs it."""
from __future__ import annotations

from .core import (ContractError, ContractViolation, check, dense_probes, infer_block_size, influence_profile,
                   leak_extent, offset_scores, offset_verdict, pad_content_leak, verdict)

__all__ = ["hf_logits_fn", "hf_predict_fn", "check_model", "assert_attention_contract", "check_padding",
           "check_cache", "check_offset", "check_mask_token", "check_block", "check_batch_isolation", "sweep"]


def _default_forward(model, input_ids, attention_mask):
    return model(input_ids=input_ids, attention_mask=attention_mask).logits

_PROBE_TEXT = ("def count_words(path):\n    total = 0\n    with open(path) as fh:\n        for line in fh:\n"
               "            total += len(line.split())\n    return total\n")
_FILLER_TEXT = ("class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, x):\n"
                "        self.items.append(x)\n\n    def pop(self):\n        return self.items.pop()\n")
_MASK_SHAPE_ERRORS = ("The expanded size of the tensor", "must match the existing size")


def hf_logits_fn(model, mask="ones", n_logits=64, shift=False, forward=None):
    """Wrap a HF model as logits_fn over vocabulary ids 0..n_logits-1 (recorded in fn.meta).

    mask: 'ones' passes an all-ones mask, 'none' passes attention_mask=None. forward(model, input_ids,
    attention_mask) -> logits replaces the default `model(input_ids=..., attention_mask=...).logits` call, for models
    whose own generation code builds a special mask (block diffusion). shift=True realigns models that score
    position i from logits at i-1 (Dream-family). Non-finite values are returned as they are, so validation can
    reject them; nothing is converted to zero."""
    import torch
    if mask not in ("ones", "none"):
        raise ContractError("mask must be 'ones' or 'none'")
    if not isinstance(n_logits, int) or n_logits <= 0:
        raise ContractError("n_logits must be a positive int")

    @torch.no_grad()
    def fn(ids):
        x = torch.tensor([ids], device=model.device)
        am = None if mask == "none" else torch.ones_like(x, dtype=torch.bool)
        lg = (forward or _default_forward)(model, x, am)
        if lg.dim() != 3 or lg.shape[0] != 1 or lg.shape[1] != len(ids):
            raise ContractError("model returned logits of shape %s for %d tokens" % (tuple(lg.shape), len(ids)))
        if lg.shape[2] < n_logits:
            raise ContractError("model vocabulary %d is smaller than n_logits %d" % (lg.shape[2], n_logits))
        if shift:
            lg = torch.cat([lg[:, :1], lg[:, :-1]], dim=1)
        return lg[0].float()[:, :n_logits].cpu().tolist()

    fn.meta = {"mask": mask, "shift": shift, "selected_vocab_ids": "0..%d" % (n_logits - 1)}
    return fn


def _probe_ids(tokenizer, n=24):
    ids = tokenizer(_PROBE_TEXT, add_special_tokens=False)["input_ids"][:n]
    if len(ids) < 12:
        raise ContractError("probe text too short under this tokenizer")
    probes = [len(ids) // 3, (2 * len(ids)) // 3]
    alt = next(t for t in tokenizer(" return 0\n", add_special_tokens=False)["input_ids"]
               if t not in {ids[p] for p in probes})
    return ids, probes, alt


def check_model(model, tokenizer, expect, mask="ones", shift=False, n_logits=64, forward=None, **kw):
    """Effective attention direction of `model` on this call path (four forward calls)."""
    ids, probes, alt = _probe_ids(tokenizer)
    fn = hf_logits_fn(model, mask=mask, shift=shift, n_logits=n_logits, forward=forward)
    prof = influence_profile(fn, ids, probes, alt)
    out = check(prof, expect, **kw)
    out["leak_extent"] = leak_extent(prof, out["threshold"])
    out["path"] = {"mask": mask, "shift": shift,
                   "attn_implementation": str(getattr(model.config, "_attn_implementation", "?")),
                   "selected_vocab_ids": fn.meta["selected_vocab_ids"]}
    return out


def assert_attention_contract(model, tokenizer, expect, mask="ones", shift=False, **kw):
    """Raise ContractViolation unless the model's effective attention matches `expect` on this call path."""
    out = check_model(model, tokenizer, expect, mask=mask, shift=shift, **kw)
    if not out["ok"]:
        raise ContractViolation("attention contract violated: expected %s, measured %s on %s "
                                "(future_leak %.4f, past_effect %.4f, noise %.2e)"
                                % (expect, out["verdict"], out["path"], out["future_leak"], out["past_effect"],
                                   out["noise"]))
    return out


def check_padding(model, tokenizer, side="right", n_logits=64, mask_style="auto"):
    """Shape-matched padding test: does the CONTENT of masked-out padded slots move the real positions?

    mask_style: '2d' standard [B, N] mask; '4d' pairwise [B, 1, N, N] mask (Dream-family forwards require this and
    their own generate() builds it); 'none' no mask (to measure the workaround); 'auto' tries 2d and falls back
    to 4d ONLY on the known mask-shape error, reporting which it needed. Any other error is re-raised."""
    import torch
    if side not in ("right", "left"):
        raise ContractError("side must be 'right' or 'left'")
    if mask_style not in ("auto", "2d", "4d", "none"):
        raise ContractError("mask_style must be auto, 2d, 4d or none")
    ids, _, _ = _probe_ids(tokenizer)
    filler = tokenizer(_FILLER_TEXT, add_special_tokens=False)["input_ids"][:40]
    n_pad = len(filler) - len(ids)
    if n_pad <= 0:
        raise ContractError("filler sequence is not longer than the probe sequence; no padding to test")
    pad_a = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    pad_b = next(t for t in tokenizer(" the value", add_special_tokens=False)["input_ids"] if t != pad_a)

    @torch.no_grad()
    def real(pad_tok, style):
        pads = [pad_tok] * n_pad
        row = ids + pads if side == "right" else pads + ids
        m = [1] * len(ids) + [0] * n_pad if side == "right" else [0] * n_pad + [1] * len(ids)
        x = torch.tensor([row, filler], device=model.device)
        am = torch.tensor([m, [1] * len(filler)], device=model.device, dtype=torch.bool)
        if style == "4d":
            am = torch.logical_and(am.unsqueeze(1).unsqueeze(-2), am.unsqueeze(1).unsqueeze(-1))
        elif style == "none":
            am = None
        lg = model(input_ids=x, attention_mask=am).logits
        if lg.shape[0] != 2 or lg.shape[1] != len(filler):
            raise ContractError("model returned logits of shape %s for a [2, %d] batch" % (tuple(lg.shape), len(filler)))
        lg = lg[0].float()
        lg = lg[:len(ids)] if side == "right" else lg[-len(ids):]
        return lg[:, :n_logits].cpu().tolist()

    style, note = mask_style, None
    if mask_style == "auto":
        try:
            real(pad_a, "2d")
            style = "2d"
        except RuntimeError as e:
            if not any(s in str(e) for s in _MASK_SHAPE_ERRORS):
                raise
            style, note = "4d", "model rejected a 2-D padding mask (%s); used a [B,1,N,N] mask" % str(e)[:80]
    a, b, rep = real(pad_a, style), real(pad_b, style), real(pad_a, style)
    out = pad_content_leak(a, b, rep)
    out.update({"side": side, "mask_style": style, "note": note, "n_pad": n_pad})
    return out


def check_cache(model, tokenizer, n_logits=64, max_rel=0.05, min_top1=0.95):
    """Causal models: teacher-forced cached decoding must reproduce the uncached forward.

    Token agreement uses the FULL vocabulary argmax (on device). The logit difference is reported over the full
    vocabulary and, for continuity with earlier records, over the first n_logits entries."""
    import torch
    ids, _, _ = _probe_ids(tokenizer)
    x = torch.tensor([ids], device=model.device)
    with torch.no_grad():
        full = model(input_ids=x, attention_mask=torch.ones_like(x, dtype=torch.bool), use_cache=False).logits[0]
        out = model(input_ids=x[:, :1], use_cache=True)
        rows, past = [out.logits[0, -1]], out.past_key_values
        for t in range(1, len(ids)):
            out = model(input_ids=x[:, t:t + 1], past_key_values=past, use_cache=True)
            rows.append(out.logits[0, -1])
            past = out.past_key_values
        inc = torch.stack(rows)
        if inc.shape != full.shape:
            raise ContractError("cached logits %s vs uncached %s" % (tuple(inc.shape), tuple(full.shape)))
        full_f, inc_f = full.float(), inc.float()
        if not (torch.isfinite(full_f).all() and torch.isfinite(inc_f).all()):
            raise ContractError("non-finite logits in the cache check")
        agree = (full_f.argmax(-1) == inc_f.argmax(-1)).float().mean().item()
        d_full = (full_f - inc_f).abs().max().item()
        d_slice = (full_f[:, :n_logits] - inc_f[:, :n_logits]).abs().max().item()
        scale = full_f.abs().max().item() or 1.0
    return {"max_abs_diff": d_full, "max_abs_diff_first_n": d_slice, "n_logits_slice": n_logits,
            "relative": d_full / scale, "top1_agreement_full_vocab": agree, "top1_agreement": agree,
            "ok": agree >= min_top1 and d_full <= max_rel * scale}


# --------------------------------------------------------------------------------------- new in 0.3.0

_OFFSET_TEXT = ("import json\n\n\ndef load_config(path):\n    with open(path) as fh:\n        data = json.load(fh)\n"
                "    if \"name\" not in data:\n        raise KeyError(\"name\")\n    return data\n\n\n"
                "def mean(values):\n    total = 0\n    for v in values:\n        total += v\n"
                "    return total / len(values)\n")


def hf_predict_fn(model, mask="ones", forward=None, exclude_ids=()):
    """Wrap a HF model as predict_fn: one full-vocabulary argmax token id per position (computed on device)."""
    import torch

    @torch.no_grad()
    def fn(ids):
        x = torch.tensor([ids], device=model.device)
        am = None if mask == "none" else torch.ones_like(x, dtype=torch.bool)
        lg = (forward or _default_forward)(model, x, am)[0].float()
        if lg.shape[0] != len(ids):
            raise ContractError("model returned %d rows for %d tokens" % (lg.shape[0], len(ids)))
        for t in exclude_ids:
            if 0 <= t < lg.shape[1]:
                lg[:, t] = float("-inf")
        return lg.argmax(-1).tolist()
    return fn


def _offset_ids(tokenizer, text=None, max_len=96):
    ids = tokenizer(text or _OFFSET_TEXT, add_special_tokens=False)["input_ids"][:max_len]
    if len(ids) < 24:
        raise ContractError("offset probe text too short under this tokenizer")
    return ids


def check_offset(model, tokenizer, mask_id=None, expect_offset=None, run=4, mask="ones", forward=None, text=None,
                 **kw):
    """Which logit row predicts which token on this call path (the Dream-family 'shift' convention).

    Masked-diffusion models: pass mask_id. AR models: leave mask_id=None (teacher forcing; expect offset 1).
    ok is False when the measured offset differs from expect_offset, or when the result is uninformative."""
    ids = _offset_ids(tokenizer, text)
    excl = (mask_id,) if mask_id is not None else ()
    sc = offset_scores(hf_predict_fn(model, mask=mask, forward=forward, exclude_ids=excl), ids, mask_id=mask_id,
                       run=run)
    out = dict(sc)
    out.update(offset_verdict(sc, **kw))
    out["expected"] = expect_offset
    out["ok"] = out["offset"] is not None and (expect_offset is None or out["offset"] == expect_offset)
    return out


def check_mask_token(model, tokenizer, mask_id, run=4, mask="ones", forward=None, control_id=None, text=None):
    """Is mask_id a mask token this model was trained on, on this call path?

    Checks that the id is inside the embedding and output rows, that it is not also the pad/eos/bos id, and that
    replacing a run with mask_id lets the model reconstruct it clearly better than replacing the run with an
    ordinary control token (a model that was never trained on the id treats it like any other token)."""
    emb = model.get_input_embeddings().weight.shape[0] if hasattr(model, "get_input_embeddings") else None
    specials = {n: getattr(tokenizer, n, None) for n in ("pad_token_id", "eos_token_id", "bos_token_id")}
    collide = sorted(n for n, v in specials.items() if v is not None and v == mask_id)
    if emb is not None and not 0 <= mask_id < emb:
        # A forward with an out-of-range id would crash (or trigger a device-side assert on GPU): report, don't run.
        return {"mask_id": mask_id, "token": None, "in_embedding": False, "embedding_rows": emb,
                "collides_with": collide, "recovery_with_mask": None, "recovery_with_control": None,
                "mask_predicted_rate": None, "control_id": None, "ok": False}
    ids = _offset_ids(tokenizer, text)
    if control_id is None:
        pool = tokenizer(" the result of a counter", add_special_tokens=False)["input_ids"]
        excluded = set(ids) | {mask_id} | {v for v in specials.values() if v is not None}
        control_id = next((t for t in pool if t not in excluded), None)
        if control_id is None:
            raise ContractError("could not find an ordinary control token; pass control_id")
    plain = hf_predict_fn(model, mask=mask, forward=forward)
    masked = offset_scores(plain, ids, mask_id=mask_id, run=run)
    control = offset_scores(plain, ids, mask_id=control_id, run=run)
    best_m = max(masked["accuracy"].values())
    best_c = max(control["accuracy"].values())
    out = {"mask_id": mask_id, "token": tokenizer.convert_ids_to_tokens(mask_id) if hasattr(
               tokenizer, "convert_ids_to_tokens") else None,
           "in_embedding": (emb is None) or (0 <= mask_id < emb), "embedding_rows": emb,
           "collides_with": collide, "recovery_with_mask": best_m, "recovery_with_control": best_c,
           "mask_predicted_rate": masked["mask_predicted_rate"], "control_id": control_id}
    out["ok"] = bool(out["in_embedding"] and not collide and best_m >= best_c + 0.05
                     and (masked["mask_predicted_rate"] or 0.0) < 0.5)
    return out


def check_block(model, tokenizer, mask="ones", forward=None, n_logits=64, n_positions=24, max_block=None, **kw):
    """Dense-probe influence map and the inferred pattern: causal, bidirectional, block-causal (with block size and
    offset) or irregular. Costs n_positions forward calls."""
    ids, _, alt = _probe_ids(tokenizer, n=n_positions)
    probes = [p for p in dense_probes(len(ids)) if ids[p] != alt]
    fn = hf_logits_fn(model, mask=mask, n_logits=n_logits, forward=forward)
    prof = influence_profile(fn, ids, probes, alt)
    v = verdict(prof, **kw)
    out = infer_block_size(prof, v["threshold"], max_block=max_block)
    out.update({"threshold": v["threshold"], "noise": v["noise"], "forward_calls": prof["forward_calls"]})
    return out


def check_batch_isolation(model, tokenizer, mask="ones", forward=None, n_logits=64, **kw):
    """Can another row of the batch move this row? Three [2, N] calls: [x, y1], [x, y2], and a repeat of the first.
    Row 0's logits must not change between y1 and y2 (shapes are identical, so kernel noise is not a factor). Catches
    masks broadcast across the batch dimension and sequence-packing leaks."""
    import torch
    ids, _, _ = _probe_ids(tokenizer)
    filler = tokenizer(_FILLER_TEXT, add_special_tokens=False)["input_ids"]
    if len(filler) < len(ids):
        raise ContractError("filler text shorter than the probe")
    y1 = filler[:len(ids)]
    y2 = (tokenizer("x = [0] * 8\nfor i in range(8):\n    x[i] = i * i\nprint(sum(x))\n" * 4,
                    add_special_tokens=False)["input_ids"])[:len(ids)]
    if len(y2) != len(ids) or y1 == y2:
        raise ContractError("neighbour rows are identical; cannot test isolation")

    @torch.no_grad()
    def row0(other):
        x = torch.tensor([ids, other], device=model.device)
        am = None if mask == "none" else torch.ones_like(x, dtype=torch.bool)
        lg = (forward or _default_forward)(model, x, am)
        if lg.shape[0] != 2 or lg.shape[1] != len(ids):
            raise ContractError("model returned logits of shape %s for a [2, %d] batch" % (tuple(lg.shape), len(ids)))
        return lg[0].float()[:, :n_logits].cpu().tolist()

    a, b, rep = row0(y1), row0(y2), row0(y1)
    out = pad_content_leak(a, b, rep, **kw)
    leak = out.pop("pad_leak")
    out.update({"batch_leak": leak, "verdict": "rows isolated" if out["ok"] else "ROWS LEAK INTO EACH OTHER",
                "mask": mask})
    return out


def sweep(load_model, tokenizer, expect, backends=("sdpa", "eager"), masks=("none", "ones"), **kw):
    """Direction check over every backend x mask path. load_model(backend) -> model. One row per path."""
    rows = []
    for b in backends:
        try:
            m = load_model(b)
        except Exception as e:                                                       # noqa: BLE001
            rows.append({"backend": b, "mask": None, "status": "SKIP", "error": "%s: %s" % (type(e).__name__,
                                                                                         str(e)[:120])})
            continue
        for mk in masks:
            r = check_model(m, tokenizer, expect, mask=mk, **kw)
            r.update({"backend": b, "mask": mk})
            rows.append(r)
        del m
    return rows
