"""Command line: attn-contract MODEL --expect causal|bidirectional [options]. Exit code 1 if any check fails."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .hf import check_batch_isolation, check_block, check_cache, check_mask_token, check_offset, check_padding, sweep


def _load(args, backend):
    import torch
    from transformers import AutoModel, AutoModelForCausalLM
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    kw = {"torch_dtype": dtype, "trust_remote_code": args.trust_remote_code}
    if backend != "default":
        kw["attn_implementation"] = backend
    cls = AutoModel if args.automodel else AutoModelForCausalLM
    m = cls.from_pretrained(args.model, **kw).eval()
    dev = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    return m.to(dev)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="attn-contract", description="Check a HF model's effective attention, "
                                 "padding, cache and prediction offset on the call paths you use.")
    ap.add_argument("model")
    ap.add_argument("--expect", required=True, choices=("causal", "bidirectional"))
    ap.add_argument("--backends", default="sdpa,eager", help="comma list; 'default' leaves it to the model")
    ap.add_argument("--masks", default="none,ones", help="comma list of none/ones")
    ap.add_argument("--automodel", action="store_true", help="load with AutoModel (custom-code diffusion models)")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--shift", action="store_true", help="read row i-1 for position i in the direction check")
    ap.add_argument("--mask-token-id", type=int, default=None, help="masked-diffusion models: the mask token id")
    ap.add_argument("--expect-offset", type=int, default=None,
                    help="0 = a row predicts its own position (MDLM); 1 = the next one (AR, Dream-family)")
    ap.add_argument("--block", action="store_true", help="dense probes: infer causal/bidirectional/block size")
    ap.add_argument("--no-padding", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--json", default=None, help="write the full report here")
    ap.add_argument("--version", action="version", version="attn-contract " + __version__)
    a = ap.parse_args(argv)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
    backends = [b for b in a.backends.split(",") if b]
    masks = [m for m in a.masks.split(",") if m]
    report = {"model": a.model, "version": __version__, "expect": a.expect, "checks": []}
    bad = 0

    rows = sweep(lambda b: _load(a, b), tok, a.expect, backends=backends, masks=masks, shift=a.shift)
    for r in rows:
        if r.get("status") == "SKIP":
            print("direction  %-8s %-5s SKIP (%s)" % (r["backend"], "-", r["error"]))
        else:
            bad += not r["ok"]
            print("direction  %-8s %-5s %-14s future_leak %.4f past_effect %.4f  %s"
                  % (r["backend"], r["mask"], r["verdict"], r["future_leak"], r["past_effect"],
                     "OK" if r["ok"] else "MISMATCH"))
        report["checks"].append(dict(r, check="direction"))

    usable = [b for b in backends if not any(r.get("backend") == b and r.get("status") == "SKIP" for r in rows)]
    if not usable:
        print("no backend could be loaded")
        return 2
    m = _load(a, usable[0])
    if not a.no_padding:
        p = check_padding(m, tok)
        bad += not p["ok"]
        print("padding    %s (pad_leak %.4f, %s mask)%s" % (p["verdict"], p["pad_leak"], p["mask_style"],
                                                            ("  note: " + p["note"]) if p["note"] else ""))
        report["checks"].append(dict(p, check="padding"))
    bi = check_batch_isolation(m, tok)
    bad += not bi["ok"]
    print("batch      %s (batch_leak %.4f)" % (bi["verdict"], bi["batch_leak"]))
    report["checks"].append(dict(bi, check="batch_isolation"))
    if a.expect == "causal":
        c = check_cache(m, tok)
        bad += not c["ok"]
        print("cache      %s (full-vocabulary top-1 agreement %.3f)"
              % ("consistent" if c["ok"] else "INCONSISTENT", c["top1_agreement_full_vocab"]))
        report["checks"].append(dict(c, check="cache"))
    if a.mask_token_id is not None:
        mt = check_mask_token(m, tok, a.mask_token_id)
        bad += not mt["ok"]
        print("mask token %d %r: recovery %.3f vs control %.3f%s  %s"
              % (a.mask_token_id, mt["token"], mt["recovery_with_mask"], mt["recovery_with_control"],
                 ("  collides with " + ",".join(mt["collides_with"])) if mt["collides_with"] else "",
                 "OK" if mt["ok"] else "PROBLEM"))
        report["checks"].append(dict(mt, check="mask_token"))
    if a.mask_token_id is not None or a.expect == "causal" or a.expect_offset is not None:
        o = check_offset(m, tok, mask_id=a.mask_token_id, expect_offset=a.expect_offset)
        bad += not o["ok"]
        acc = ", ".join("offset %d: %.3f" % kv for kv in sorted(o["accuracy"].items()))
        print("offset     %s (%s)  %s" % (o["verdict"], acc, "OK" if o["ok"] else "MISMATCH"))
        report["checks"].append(dict(o, check="offset", accuracy={str(k): v for k, v in o["accuracy"].items()}))
    if a.block:
        bl = check_block(m, tok)
        print("block      %s%s" % (bl["pattern"], (" (block %d, offset %d%s)" % (
            bl["block_size"], bl["offset"], ", ambiguous" if bl.get("ambiguous") else "")) if bl["block_size"] else ""))
        report["checks"].append(dict(bl, check="block"))
    report["ok"] = bad == 0
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
    return 1 if bad else 0


if __name__ == "__main__":                                                           # pragma: no cover
    sys.exit(main())
