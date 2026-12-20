"""HuggingFace-helper tests on tiny fake models (CPU, no downloads). Skipped when torch is not installed."""
import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")

import attn_contract as A                                                            # noqa: E402
from attn_contract import hf as H                                                    # noqa: E402

MASK = 77


class Tok:
    pad_token_id = 0
    eos_token_id = 0
    bos_token_id = None

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 60 + 1 for c in text]}

    def convert_ids_to_tokens(self, i):
        return "<tok%d>" % i


class _Out:
    def __init__(self, logits):
        self.logits = logits


class Denoiser(torch.nn.Module):
    """Fake masked-diffusion model over a fixed reference text.

    offset: row p predicts position p+offset. Masked positions are reconstructed from the reference (an oracle);
    visible positions predict themselves. trained_mask: only `mask_id` triggers reconstruction (a control token
    does not). block: if set, attention is block-causal with this block size (affects logits, not predictions)."""

    def __init__(self, ref, offset=0, mask_id=MASK, trained_mask=True, vocab=96, block=None):
        super().__init__()
        self.ref, self.offset, self.mask_id, self.trained = list(ref), offset, mask_id, trained_mask
        self.vocab, self.block = vocab, block
        self.config = type("C", (), {"_attn_implementation": "fake"})()
        self.device = torch.device("cpu")
        self.emb = torch.nn.Embedding(vocab, 2)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, attention_mask=None, **kw):
        B, N = input_ids.shape
        lg = torch.zeros(B, N, self.vocab)
        for b in range(B):
            x = input_ids[b].tolist()
            for p in range(N):
                end = N if self.block is None else min(N, (p // self.block + 1) * self.block)
                s = float(sum((k + 1) * t for k, t in enumerate(x[:end])))
                lg[b, p] = 0.1 * torch.sin(torch.arange(self.vocab, dtype=torch.float32) + 0.1 * s)
                q = p + self.offset
                if q >= N:
                    continue
                if x[q] == self.mask_id and self.trained and q < len(self.ref):
                    tgt = self.ref[q]
                else:
                    tgt = x[q] if self.offset == 0 else x[p]
                lg[b, p, tgt] += 5.0
        return _Out(lg)


def _ref():
    return H._offset_ids(Tok())


def test_offset_detects_both_conventions_on_fake_models():
    for k in (0, 1):
        r = A.check_offset(Denoiser(_ref(), offset=k), Tok(), mask_id=MASK, expect_offset=k)
        assert r["ok"] and r["offset"] == k, r


def test_offset_mismatch_fails():
    r = A.check_offset(Denoiser(_ref(), offset=1), Tok(), mask_id=MASK, expect_offset=0)
    assert not r["ok"] and r["offset"] == 1


def test_untrained_mask_token_is_flagged():
    good = A.check_mask_token(Denoiser(_ref()), Tok(), MASK)
    assert good["ok"], good
    bad = A.check_mask_token(Denoiser(_ref(), trained_mask=False), Tok(), MASK)
    assert not bad["ok"], bad
    assert A.check_offset(Denoiser(_ref(), trained_mask=False), Tok(), mask_id=MASK)["verdict"] == "uninformative"


def test_mask_token_collision_and_range_flagged():
    t = Tok()
    t.pad_token_id = MASK
    r = A.check_mask_token(Denoiser(_ref()), t, MASK)
    assert not r["ok"] and r["collides_with"] == ["pad_token_id"]
    r = A.check_mask_token(Denoiser(_ref(), vocab=96), Tok(), 500)
    assert not r["in_embedding"] and not r["ok"]


def test_check_block_on_fake_block_model():
    r = A.check_block(Denoiser(_ref(), block=4), Tok(), n_logits=96)
    assert r["pattern"] == "block-causal" and r["block_size"] == 4, r
    r = A.check_block(Denoiser(_ref()), Tok(), n_logits=96)
    assert r["pattern"] == "bidirectional", r


def test_custom_forward_is_used():
    calls = []

    def fwd(model, ids, am):
        calls.append(None if am is None else tuple(am.shape))
        return model(input_ids=ids, attention_mask=am).logits
    A.check_model(Denoiser(_ref()), Tok(), "bidirectional", forward=fwd, n_logits=96)
    assert len(calls) == 4


def test_sweep_reports_load_failures_as_skip():
    def load(b):
        if b == "flash_attention_2":
            raise ImportError("flash_attn not installed")
        return Denoiser(_ref())
    rows = A.sweep(load, Tok(), "bidirectional", backends=("sdpa", "flash_attention_2"), n_logits=96)
    assert [r.get("status") for r in rows if r["backend"] == "flash_attention_2"] == ["SKIP"]
    assert all(r["ok"] for r in rows if r["backend"] == "sdpa") and len(rows) == 3


def test_pytest_fixture_helpers(attn_contract):
    attn_contract.expect(Denoiser(_ref()), Tok(), "bidirectional", n_logits=96)
    attn_contract.expect_offset(Denoiser(_ref(), offset=1), Tok(), 1, mask_id=MASK)
    with pytest.raises(A.ContractViolation):
        attn_contract.expect_mask_token(Denoiser(_ref(), trained_mask=False), Tok(), MASK)
    assert [k for k, _ in attn_contract.reports] == ["direction", "offset", "mask_token"]


class Leaky(Denoiser):
    """Every row sees the sum of all rows' tokens (a mask broadcast across the batch)."""

    def forward(self, input_ids, attention_mask=None, **kw):
        out = super().forward(input_ids, attention_mask).logits
        return _Out(out + 0.01 * input_ids.float().sum())


def test_batch_isolation():
    assert A.check_batch_isolation(Denoiser(_ref()), Tok(), n_logits=96)["ok"]
    r = A.check_batch_isolation(Leaky(_ref()), Tok(), n_logits=96)
    assert not r["ok"] and r["batch_leak"] > r["threshold"], r
