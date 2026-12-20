# attn-contract

**Check what your model's attention actually does, on the call path you actually use.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hass44/attn-contract/blob/main/notebooks/quickstart.ipynb) [![tests](https://github.com/hass44/attn-contract/actions/workflows/tests.yml/badge.svg)](https://github.com/hass44/attn-contract/actions/workflows/tests.yml)

Whether a transformer attends causally, bidirectionally or in blocks is decided by the *call*: the attention
backend, whether a mask is passed, padding, the cache, the library version. The checkpoint alone does not decide it.
When the call path is wrong nothing crashes; the numbers are just different. `attn-contract` measures the behaviour
directly. It changes one token and watches which logits move. That works for any model and any attention
implementation, with no data and no labels.

```
pip install attn-contract            # core only, pure Python
pip install "attn-contract[hf]"      # + torch/transformers helpers
attn-contract Dream-org/Dream-Coder-v0-Base-7B --expect bidirectional --automodel --trust-remote-code \
    --mask-token-id 151666 --expect-offset 1 --block --json report.json
```

## What it checks

| Check | Question it answers | Silent failure it catches |
|---|---|---|
| `check_model` (direction) | Do earlier positions move when a later token changes? | Causal model that sees the future (transformers #48748); converted bidirectional model that is causal on the `attention_mask=None` path |
| `check_block` | Causal, bidirectional, or block-causal, and with what block size and prompt offset? | Block-diffusion model whose block mask was dropped, or applied with the wrong block size |
| `check_offset` | Does logit row *p* predict token *p* or token *p+1*? | Reading a Dream-family model (next-position convention) as an MDLM, or the reverse: accuracy collapses without an error |
| `check_mask_token` | Is this id a mask token the model was trained on? | Wrong mask id (e.g. a generic `<mask>` or a pad id), an id outside the embedding, a mask that collides with pad/eos |
| `check_padding` | Does the *content* of masked-out pad slots move real positions? | Padding attended to because the model rejects a 2-D mask and the mask was dropped |
| `check_batch_isolation` | Can another row of the batch move this row? | Mask broadcast across the batch; sequence-packing leaks |
| `check_cache` | Does cached decoding reproduce the uncached forward? | Cache/mask disagreement (same root cause as #48748) |
| `sweep` | All of the direction checks over every backend × mask path | A bug that exists only on sdpa, only on eager, or only without a mask |

Every threshold is calibrated on the same call path: a repeated identical call measures the noise floor, and the
threshold is `max(1e-3, 10 × noise)`. Every comparison is shape-matched, so batch-size or padding-length kernel
differences cannot pass as a signal. Malformed logits (ragged, wrong length, non-finite) raise `ContractError`
instead of being truncated or zeroed.

## Use

```python
import attn_contract as ac

ac.assert_attention_contract(model, tok, expect="bidirectional", mask="none")   # raises ContractViolation
ac.check_block(model, tok)                    # {'pattern': 'block-causal', 'block_size': 4, 'offset': 0, ...}
ac.check_offset(model, tok, mask_id=151666)   # {'offset': 1, 'accuracy': {0: 0.04, 1: 0.71}, ...}
ac.check_mask_token(model, tok, 151666)       # recovery with the mask vs with an ordinary control token
ac.check_padding(model, tok, mask_style="auto")
ac.check_batch_isolation(model, tok)

# Block-diffusion models whose own generate() builds a special mask: pass that forward.
ac.check_block(model, tok, forward=lambda m, ids, am: m(input_ids=ids, attention_mask=my_block_mask(ids)).logits)

# Any framework: give it a function from token ids to per-position logits.
prof = ac.influence_profile(my_logits_fn, ids, probes=[8, 16], alt_token=42)
ac.verdict(prof)["verdict"]                   # causal | bidirectional | inert | unstable | misaligned
```

As a pytest fixture (registered automatically on install):

```python
def test_attention(attn_contract, model, tokenizer):
    attn_contract.expect(model, tokenizer, "bidirectional", mask="none")
    attn_contract.expect_offset(model, tokenizer, 1, mask_id=151666)
    attn_contract.expect_padding_honoured(model, tokenizer, mask_style="4d")
```

## Compared with dLLM's attention tests

The dLLM project (`scripts/tests/attention/`, Apache-2.0) has the closest existing tests. They check padding
invariance, batch-versus-single equality and future-influence for its own A2D-converted models, and KV-cache
equivalence for its block-diffusion sampler. They are a good regression suite *for dLLM's classes*. This package
covers a different use: a check you run on any model, on the exact call path you use.

| | dLLM tests | attn-contract |
|---|---|---|
| Works on any HF model or any callable | no (A2D/BD3LM tests import dLLM internals) | yes |
| Tolerance | fixed `1e-3` | calibrated on the same path (repeat-call noise floor) |
| Padding comparison | padded vs unpadded (different shapes) | shape-matched: only pad *content* changes |
| Future influence | one position, A2D only | every probe, five-way verdict, backward reach |
| Block structure | checks dLLM's own block mask at a fixed block size | inferred (pattern, block size, prompt offset) from a dense influence map; ambiguity reported |
| Logit-shift convention | no | `check_offset` |
| Mask-token validity | no | `check_mask_token` |
| Attention backends | parameter exists, not varied | `sweep` over sdpa / eager / flash, load failures reported |
| Batch isolation | batch vs single (different shapes) | shape-matched neighbour swap |
| KV cache | block-diffusion only | causal models, full-vocabulary agreement |
| Runtime use / CLI / JSON report | no | yes |
| Runs without a GPU or downloads | no | core and test suite are pure Python |

## Limits

- It tests the paths you call it on. A pass with `mask="ones"` says nothing about `mask="none"`.
- A small number of probes on one short input. A `causal` result is a passed probe, not a proof that no position
  can ever see the future. A `bidirectional` result shows influence at the probe positions, not that every pair
  of positions communicates.
- `check_offset` and `check_mask_token` need a model that can reconstruct ordinary code; an untrained model is
  reported as `uninformative`, never as a pass.
- Block inference needs dense probes (one forward call per position) and a block mask on the path you test. A
  block model called without its block mask looks bidirectional, which is the point of testing it.

## Development

```
pip install -e ".[test]"
pytest                                     # pure-Python tests; torch tests run when torch is installed
```

License: MIT.
