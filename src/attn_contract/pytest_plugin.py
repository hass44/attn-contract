"""pytest plugin (registered automatically on install). Provides the `attn_contract` fixture:

    def test_my_model_is_bidirectional(attn_contract, model, tokenizer):
        attn_contract.expect(model, tokenizer, "bidirectional", mask="none")
        attn_contract.expect_padding_honoured(model, tokenizer, mask_style="4d")
        attn_contract.expect_offset(model, tokenizer, 1, mask_id=151666)

Each helper raises ContractViolation with the measured numbers, and keeps every report in `attn_contract.reports`
so a failing test prints what was measured on every path checked so far.
"""
from __future__ import annotations


class _Checker:
    def __init__(self):
        self.reports = []

    def _record(self, kind, report):
        self.reports.append((kind, report))
        return report

    def expect(self, model, tokenizer, direction, **kw):
        from .hf import assert_attention_contract
        return self._record("direction", assert_attention_contract(model, tokenizer, direction, **kw))

    def expect_padding_honoured(self, model, tokenizer, **kw):
        from .core import ContractViolation
        from .hf import check_padding
        r = self._record("padding", check_padding(model, tokenizer, **kw))
        if not r["ok"]:
            raise ContractViolation("padded slots move real positions (pad_leak %.4f > threshold %.4f, %s mask)"
                                    % (r["pad_leak"], r["threshold"], r["mask_style"]))
        return r

    def expect_cache_consistent(self, model, tokenizer, **kw):
        from .core import ContractViolation
        from .hf import check_cache
        r = self._record("cache", check_cache(model, tokenizer, **kw))
        if not r["ok"]:
            raise ContractViolation("cached decoding disagrees with the uncached forward (top-1 agreement %.3f, "
                                    "relative max diff %.4f)" % (r["top1_agreement_full_vocab"], r["relative"]))
        return r

    def expect_offset(self, model, tokenizer, offset, **kw):
        from .core import ContractViolation
        from .hf import check_offset
        r = self._record("offset", check_offset(model, tokenizer, expect_offset=offset, **kw))
        if not r["ok"]:
            raise ContractViolation("prediction offset: expected %d, measured %s (accuracy by offset %s)"
                                    % (offset, r["verdict"], r["accuracy"]))
        return r

    def expect_mask_token(self, model, tokenizer, mask_id, **kw):
        from .core import ContractViolation
        from .hf import check_mask_token
        r = self._record("mask_token", check_mask_token(model, tokenizer, mask_id, **kw))
        if not r["ok"]:
            raise ContractViolation("mask token %d does not behave as a trained mask token: %s" % (mask_id, r))
        return r


def pytest_configure(config):                                                        # pragma: no cover
    config.addinivalue_line("markers", "attn_contract: tests that load a model and check its attention contract")


try:
    import pytest

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(item, call):                                       # pragma: no cover
        outcome = yield
        rep = outcome.get_result()
        setattr(item, "rep_" + rep.when, rep)

    @pytest.fixture
    def attn_contract(request):
        c = _Checker()
        yield c
        rep = getattr(request.node, "rep_call", None)
        if rep is not None and rep.failed:                                           # pragma: no cover
            for kind, r in c.reports:
                print("[attn_contract] %s: %s" % (kind, {k: v for k, v in r.items() if k != "per_position"}))
except ImportError:                                                                  # pragma: no cover
    pass
