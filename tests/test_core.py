"""Tests for attn_contract. Every known silent failure must be caught, malformed inputs rejected, correct models
passed. Pure-Python fixtures run everywhere; tests marked torch-only use tiny fake models and skip without torch.

    pytest tests/          (or: python tests/test_core.py)
"""
import math
import random
import subprocess
import sys

import attn_contract as A

try:
    import torch
except ImportError:                                                                  # pragma: no cover
    torch = None

IDS = [3, 1, 4, 1, 5, 9, 2, 6]
PROBES = [2, 5]
ALT = 6


class _Skip(Exception):
    pass


def _need_torch():
    if torch is None:
        try:
            import pytest
            pytest.skip("torch not installed")
        except ImportError:
            raise _Skip("torch not installed")


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


def toy(kind, noise=0.0, seed=0):
    r = random.Random(seed)

    def fn(ids, mask=None, backend="sdpa"):
        out = []
        for i in range(len(ids)):
            visible = {"causal": ids[:i + 1], "bidirectional": ids, "inert": [],
                       "doge": ids[:i + 1] if mask is not None else ids,
                       "llm2vec": ids if mask is not None else ids[:i + 1],
                       "eager_only": ids if backend == "eager" else ids[:i + 1],
                       "copy": ids[i:i + 1]}[kind]
            base = sum((k + 1) * t for k, t in enumerate(visible))
            out.append([base % 13 + v + (r.gauss(0, noise) if noise else 0.0) for v in range(7)])
        return out
    return fn


def prof(kind, **path):
    return A.influence_profile(toy(kind), IDS, PROBES, ALT, **path)


# --------------------------------------------------------------------------- behaviour on correct and broken paths

def test_correct_models_pass():
    assert A.verdict(prof("causal"))["verdict"] == "causal"
    assert A.verdict(prof("bidirectional"))["verdict"] == "bidirectional"
    assert A.check(prof("causal"), "causal")["ok"]
    assert not A.check(prof("bidirectional"), "causal")["ok"]


def test_causal_model_silently_bidirectional_is_caught():          # transformers issue #48748 pattern
    assert not A.check(prof("doge", mask=None), "causal")["ok"]
    assert A.check(prof("doge", mask=[1] * len(IDS)), "causal")["ok"]


def test_converted_model_silently_causal_is_caught():             # LLM2Vec / masked-diffusion retrofit pattern
    assert not A.check(prof("llm2vec", mask=None), "bidirectional")["ok"]
    assert A.check(prof("llm2vec", mask=[1] * len(IDS)), "bidirectional")["ok"]


def test_backend_dependent_break_is_caught():
    assert not A.check(prof("eager_only", backend="sdpa"), "bidirectional")["ok"]
    assert A.check(prof("eager_only", backend="eager"), "bidirectional")["ok"]


def test_inert_and_noise():
    assert A.verdict(prof("inert"))["verdict"] == "inert"
    noisy = A.influence_profile(toy("causal", noise=0.02, seed=3), IDS, PROBES, ALT)
    assert A.verdict(noisy)["verdict"] == "causal" and noisy["noise"] > 0


def test_copy_model_is_not_read_as_causal():
    """A model whose row i depends only on token i must not pass as a causal model."""
    assert not A.check(prof("copy"), "causal")["ok"]
    assert not A.check(prof("copy"), "bidirectional")["ok"]


def test_wrong_shift_is_caught():
    """A causal model read with a one-position shift: the changed position's own row does not move."""
    good = toy("causal")

    def shifted(ids, **kw):
        rows = good(ids, **kw)
        return [rows[0]] + rows[:-1]
    p = A.influence_profile(shifted, IDS, PROBES, ALT)
    v = A.verdict(p)
    assert v["verdict"] != "causal", v
    assert not A.check(p, "causal")["ok"]


def test_leak_extent():
    p = prof("bidirectional")
    assert A.leak_extent(p, A.verdict(p)["threshold"]) > 0
    p = prof("causal")
    assert A.leak_extent(p, A.verdict(p)["threshold"]) == 0


def test_forward_call_count_is_recorded_as_four():
    p = prof("causal")
    assert p.get("forward_calls") == 4


# --------------------------------------------------------------------------- malformed logits are rejected

def _fn_with(mutate):
    """Wrap the causal toy; `mutate(ids, rows)` corrupts the output for specific calls."""
    good = toy("causal")
    calls = {"n": 0}

    def fn(ids, **kw):
        calls["n"] += 1
        return mutate(calls["n"], ids, good(ids, **kw))
    return fn


def test_short_output_rejected():
    fn = _fn_with(lambda n, ids, rows: rows[:-1])
    assert _raises(A.ContractError, A.influence_profile, fn, IDS, PROBES, ALT)


def test_long_output_rejected():
    fn = _fn_with(lambda n, ids, rows: rows + [rows[-1]])
    assert _raises(A.ContractError, A.influence_profile, fn, IDS, PROBES, ALT)


def test_shorter_mutation_cannot_pass():
    """Baseline and repeat have 8 rows; the first mutation returns 7. Truncating would hide the last row."""
    fn = _fn_with(lambda n, ids, rows: rows[:-1] if n == 3 else rows)
    assert _raises(A.ContractError, A.influence_profile, fn, IDS, PROBES, ALT)


def test_malformed_repeat_rejected():
    fn = _fn_with(lambda n, ids, rows: [r[:-1] for r in rows] if n == 2 else rows)
    assert _raises(A.ContractError, A.influence_profile, fn, IDS, PROBES, ALT)


def test_ragged_row_rejected():
    fn = _fn_with(lambda n, ids, rows: [rows[0][:-2]] + rows[1:])
    assert _raises(A.ContractError, A.influence_profile, fn, IDS, PROBES, ALT)


def test_empty_row_rejected():
    fn = _fn_with(lambda n, ids, rows: [[]] + rows[1:])
    assert _raises(A.ContractError, A.influence_profile, fn, IDS, PROBES, ALT)


def test_nan_in_agreeing_position_rejected():
    """NaN at position 0 of every call: a NaN difference must not be skipped or turned into zero."""
    def corrupt(n, ids, rows):
        rows[0][0] = float("nan")
        return rows
    assert _raises(A.ContractError, A.influence_profile, _fn_with(corrupt), IDS, PROBES, ALT)


def test_infinity_rejected_unless_declared():
    def corrupt(n, ids, rows):
        for r in rows:
            r[6] = float("-inf")
        return rows
    assert _raises(A.ContractError, A.influence_profile, _fn_with(corrupt), IDS, PROBES, ALT)
    p = A.influence_profile(_fn_with(corrupt), IDS, PROBES, ALT, exclude_cols=(6,))
    assert A.check(p, "causal")["ok"] and p["excluded_cols"] == [6]


def test_probe_hygiene():
    for bad in ([0], [len(IDS) - 1], [], [2, 2]):
        assert _raises(A.ContractError, A.influence_profile, toy("causal"), IDS, bad, ALT), bad
    assert _raises(A.ContractError, A.influence_profile, toy("causal"), IDS, [2], IDS[2])


def test_non_finite_profile_and_bad_thresholds_rejected():
    p = prof("causal")
    bad = dict(p, future_leak=float("nan"))
    assert _raises(A.ContractError, A.check, bad, "causal")
    assert _raises(A.ContractError, A.verdict, p, floor=0.0)
    assert _raises(A.ContractError, A.verdict, p, noise_factor=-1.0)


def test_padding_and_top1():
    rows = [[1.0, 2.0, 3.0], [0.5, 0.1, 0.2]]
    assert A.pad_content_leak(rows, [r[:] for r in rows], [r[:] for r in rows])["ok"]
    assert not A.pad_content_leak(rows, [[1.0, 2.0, 3.5], [0.5, 0.1, 0.2]], [r[:] for r in rows])["ok"]
    assert A.top1_agreement(rows, rows) == 1.0


def test_padding_and_top1_reject_shape_mismatch():
    rows = [[1.0, 2.0, 3.0], [0.5, 0.1, 0.2]]
    assert _raises(A.ContractError, A.pad_content_leak, rows, rows[:1], rows)
    assert _raises(A.ContractError, A.top1_agreement, rows, rows[:1])
    assert _raises(A.ContractError, A.top1_agreement, [], [])


def test_failing_contract_survives_python_O():
    """assert_attention_contract must raise under `python -O` too (a bare assert would be stripped)."""
    code = ("import attn_contract.hf as H\n"
            "H.check_model = lambda *a, **k: {'ok': False, 'verdict': 'causal', 'path': {}, 'future_leak': 0.0,\n"
            "                                 'past_effect': 1.0, 'noise': 0.0}\n"
            "H.assert_attention_contract(None, None, 'bidirectional')\n")
    r = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True)
    assert r.returncode != 0, "a failing contract returned normally under python -O"


# --------------------------------------------------------------------------- torch-only: HF helpers on fake models

class _Tok:
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 40 + 1 for c in text]}


def _fake_model(kind="causal", vocab=80, nan_at=None, reject_2d=None, cache_bias=False):
    _need_torch()

    class _Out:
        def __init__(self, logits, past=None):
            self.logits, self.past_key_values = logits, past

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("C", (), {"_attn_implementation": "fake"})()
            self.device = torch.device("cpu")

        def _row(self, visible, pos):
            s = float(sum((k + 1) * t for k, t in enumerate(visible)))
            v = torch.arange(vocab, dtype=torch.float32)
            return torch.sin(v * 0.37 + s * 0.11) + 0.01 * pos

        def forward(self, input_ids, attention_mask=None, use_cache=False, past_key_values=None):
            if reject_2d is not None and attention_mask is not None and attention_mask.dim() == 2:
                raise RuntimeError(reject_2d)
            prefix = list(past_key_values) if past_key_values is not None else []
            out = []
            for b in range(input_ids.shape[0]):
                seq = prefix + input_ids[b].tolist()
                rows = []
                for i in range(len(prefix), len(seq)):
                    vis = seq[:i + 1] if kind == "causal" else seq
                    r = self._row(vis, i)
                    if cache_bias and past_key_values is not None:
                        r = r.clone(); r[vocab - 1] = 50.0           # winner outside the first 64 entries
                    rows.append(r)
                out.append(torch.stack(rows))
            lg = torch.stack(out)
            if nan_at is not None:
                lg[0, nan_at, 0] = float("nan")
            return _Out(lg, seq if use_cache else None)
    return M()


def test_hf_nan_is_not_turned_into_zero():
    m = _fake_model(nan_at=0)
    assert _raises(A.ContractError, A.check_model, m, _Tok(), "causal")


def test_hf_wrong_shift_fails_known_answer():
    m = _fake_model("causal")
    assert A.check_model(m, _Tok(), "causal")["ok"]
    assert not A.check_model(m, _Tok(), "causal", shift=True)["ok"]


def test_padding_fallback_only_on_known_mask_error():
    ok = _fake_model("causal", reject_2d="The expanded size of the tensor (39) must match the existing size (2)")
    out = A.check_padding(ok, _Tok(), mask_style="auto")
    assert out["mask_style"] == "4d"
    oom = _fake_model("causal", reject_2d="CUDA out of memory")
    assert _raises(RuntimeError, A.check_padding, oom, _Tok(), mask_style="auto")


def test_cache_token_agreement_uses_full_vocabulary():
    m = _fake_model("causal", vocab=80, cache_bias=True)
    c = A.check_cache(m, _Tok(), n_logits=64)
    assert not c["ok"], c
    assert c.get("top1_agreement_full_vocab", c.get("top1_agreement")) < 0.95



# --------------------------------------------------------------------------- new in 0.3.0: block structure

def _rows_from(visible, n_vocab=7):
    """Collision-free logits: any change to a visible token changes the row (no modular arithmetic)."""
    base = sum((k + 1) * t for k, t in enumerate(visible))
    return [0.01 * base + v for v in range(n_vocab)]


def dense_toy(kind):
    def fn(ids, **kw):
        return [_rows_from(ids[:i + 1] if kind == "causal" else ids) for i in range(len(ids))]
    return fn


def block_toy(B, offset=0, n_vocab=7):
    """Block-causal model: position i sees everything up to the end of its own block."""
    def fn(ids, **kw):
        out = []
        for i in range(len(ids)):
            end = offset if i < offset else min(len(ids), offset + ((i - offset) // B + 1) * B)
            out.append(_rows_from(ids[:end], n_vocab))
        return out
    return fn


LONG = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4]


def _dense(fn):
    probes = [p for p in A.dense_probes(len(LONG)) if LONG[p] != ALT]
    prof = A.influence_profile(fn, LONG, probes, ALT)
    return A.infer_block_size(prof, A.verdict(prof)["threshold"])


def test_block_size_inferred():
    for B in (2, 4, 5):
        r = _dense(block_toy(B))
        assert r["pattern"] == "block-causal" and r["block_size"] == B and r["offset"] == 0, (B, r)


def test_block_with_prompt_offset_inferred():
    r = _dense(block_toy(4, offset=3))
    assert r["pattern"] == "block-causal" and (r["block_size"], r["offset"]) == (4, 3), r


def test_causal_and_bidirectional_patterns():
    assert _dense(dense_toy("causal"))["pattern"] == "causal"
    assert _dense(dense_toy("bidirectional"))["pattern"] == "bidirectional"


def test_block_wrongly_full_bidirectional_is_not_block():
    """A block model whose block mask was dropped (fully bidirectional) must not report a block size."""
    r = _dense(dense_toy("bidirectional"))
    assert r["block_size"] is None


def test_sparse_probes_report_ambiguity():
    prof = A.influence_profile(block_toy(4), LONG, [6], ALT)
    r = A.infer_block_size(prof, A.verdict(prof)["threshold"])
    assert r["pattern"] == "block-causal" and r["ambiguous"], r


def test_irregular_pattern_reported():
    def odd(ids, **kw):                       # position i sees only the token two places later
        return [[(ids[i + 2] if i + 2 < len(ids) else 0) % 13 + v + i for v in range(7)] + [ids[i] % 5]
                for i in range(len(ids))]
    probes = [p for p in A.dense_probes(len(LONG)) if LONG[p] != ALT]
    prof = A.influence_profile(odd, LONG, probes, ALT)
    r = A.infer_block_size(prof, A.verdict(prof)["threshold"])
    assert r["pattern"] == "irregular", r


# --------------------------------------------------------------------------- new in 0.3.0: prediction offset

SEQ = list(range(10, 50))
MASK = 99


def predictor(offset, masked_model=True, sees_mask=True):
    """A perfect denoiser/LM over SEQ: row p predicts token p+offset (if that token is masked or the model is AR)."""
    def fn(ids):
        out = []
        for p in range(len(ids)):
            q = p + offset
            out.append(SEQ[q] if q < len(SEQ) else 0)
        return out
    return fn


def copier(ids):
    """Degenerate model: every row predicts its own visible input (copies masks through)."""
    return list(ids)


def test_offset_detects_mdlm_and_dream_conventions():
    for k in (0, 1):
        s = A.offset_scores(predictor(k), SEQ, mask_id=MASK)
        v = A.offset_verdict(s)
        assert v["offset"] == k, (k, s)


def test_offset_ar_teacher_forcing():
    s = A.offset_scores(predictor(1), SEQ, mask_id=None)
    assert A.offset_verdict(s)["offset"] == 1 and s["forward_calls"] == 1


def test_offset_copier_is_uninformative_not_a_pass():
    s = A.offset_scores(copier, SEQ, mask_id=MASK)
    assert A.offset_verdict(s)["verdict"] == "uninformative"
    assert s["mask_predicted_rate"] == 1.0


def test_offset_copier_without_masking_is_uninformative():
    """With no mask, a model that copies its input gets offset 0 trivially; AR scoring must not call that offset 0.
    The masked protocol exists for this; without masks, offset 0 is not distinguishable from copying."""
    s = A.offset_scores(copier, SEQ, mask_id=None, offsets=(1,))
    assert A.offset_verdict(s)["verdict"] == "uninformative"


def test_offset_neighbour_copy_cannot_fake_offset():
    """A model that predicts the left neighbour's visible token must not score at either offset inside a run."""
    def left(ids):
        return [ids[p - 1] if p > 0 else 0 for p in range(len(ids))]
    s = A.offset_scores(left, SEQ, mask_id=MASK)
    assert A.offset_verdict(s)["verdict"] == "uninformative", s


def test_offset_argument_validation():
    assert _raises(A.ContractError, A.offset_scores, copier, SEQ, mask_id=SEQ[3])
    assert _raises(A.ContractError, A.offset_scores, copier, SEQ[:4], mask_id=MASK)
    assert _raises(A.ContractError, A.offset_scores, copier, SEQ, mask_id=MASK, run=1)
    assert _raises(A.ContractError, A.offset_scores, lambda ids: ids[:-1], SEQ, mask_id=MASK)
    assert _raises(A.ContractError, A.offset_scores, copier, SEQ, offsets=(0, 0))


def test_package_imports_without_torch():
    r = subprocess.run([sys.executable, "-c",
                        "import sys; sys.modules['torch'] = None\nimport attn_contract; print(attn_contract.__version__)"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == A.__version__, r.stderr


if __name__ == "__main__":
    fails, skips = 0, 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except _Skip as e:
                skips += 1
                print("SKIP", name, e)
            except BaseException as e:                                              # noqa: BLE001
                if type(e).__name__ == "Skipped":
                    skips += 1
                    print("SKIP", name)
                    continue
                fails += 1
                print("FAIL", name, type(e).__name__, str(e)[:160])
    print(("ALL TESTS PASSED" if not fails else "FAILED: %d" % fails) + (" (%d skipped)" % skips if skips else ""))
    sys.exit(1 if fails else 0)
