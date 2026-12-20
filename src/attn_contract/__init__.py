"""attn_contract: check what your model's attention does, on the call path you actually use.

The core (influence profiles, verdicts, block-size inference, prediction-offset scoring) is pure Python. The
HuggingFace helpers import torch lazily, so `import attn_contract` works without it.
"""
from .core import (VERDICTS, ContractError, ContractViolation, check, dense_probes, infer_block_size,
                   influence_profile, leak_extent, leak_extent_detail, offset_scores, offset_verdict,
                   pad_content_leak, top1_agreement, verdict)
from .hf import (assert_attention_contract, check_batch_isolation, check_block, check_cache, check_mask_token, check_model, check_offset,
                 check_padding, hf_logits_fn, hf_predict_fn, sweep)

__version__ = "0.3.0"

__all__ = ["influence_profile", "verdict", "check", "leak_extent", "leak_extent_detail", "pad_content_leak",
           "top1_agreement", "dense_probes", "infer_block_size", "offset_scores", "offset_verdict",
           "hf_logits_fn", "hf_predict_fn", "check_model", "assert_attention_contract", "check_padding",
           "check_cache", "check_offset", "check_mask_token", "check_block", "check_batch_isolation", "sweep",
           "ContractError", "ContractViolation", "VERDICTS", "__version__"]
