"""Run every attn_contract check on a list of real HF models and write one JSON report per model.

    python examples/validate_real_models.py OUT_DIR MODEL [MODEL ...]

Each model is loaded once per backend in --backends (default sdpa,eager). Mask token ids come from the tokenizer's
mask_token_id when it has one. Errors are recorded per check, never hidden.
"""
import json
import os
import sys
import time
import traceback

import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

import attn_contract as A


def load(name, backend):
    kw = {"torch_dtype": torch.bfloat16, "trust_remote_code": True}
    if backend != "default":
        kw["attn_implementation"] = backend
    cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
    auto_map = getattr(cfg, "auto_map", {}) or {}
    cls = AutoModelForCausalLM if ("AutoModelForCausalLM" in auto_map or not auto_map) else AutoModel
    return cls.from_pretrained(name, **kw).eval().to("cuda")


def run(fn, *a, **k):
    t = time.time()
    try:
        r = fn(*a, **k)
        if isinstance(r, dict):
            r = {kk: v for kk, v in r.items() if kk != "per_position"}
        return {"result": r, "seconds": round(time.time() - t, 2)}
    except Exception as e:                                                           # noqa: BLE001
        return {"error": "%s: %s" % (type(e).__name__, str(e)[:300]), "trace": traceback.format_exc()[-800:]}


def main():
    out_dir, models = sys.argv[1], sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    backends = os.environ.get("BACKENDS", "sdpa,eager").split(",")
    for name in models:
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        mask_id = getattr(tok, "mask_token_id", None)
        rep = {"model": name, "attn_contract": A.__version__, "torch": torch.__version__,
               "transformers": __import__("transformers").__version__, "mask_token_id": mask_id, "paths": []}
        for b in backends:
            try:
                m = load(name, b)
            except Exception as e:                                                   # noqa: BLE001
                rep["paths"].append({"backend": b, "load_error": "%s: %s" % (type(e).__name__, str(e)[:300])})
                continue
            row = {"backend": b, "class": type(m).__name__}
            for mk in ("none", "ones"):
                # expect is only a label here; the verdict is what we report
                row["direction_" + mk] = run(A.check_model, m, tok, "bidirectional", mask=mk)
                row["block_" + mk] = run(A.check_block, m, tok, mask=mk, n_positions=32)
            row["offset_teacher_forced"] = run(A.check_offset, m, tok, mask_id=None)
            if mask_id is not None:
                row["offset_masked"] = run(A.check_offset, m, tok, mask_id=mask_id)
                row["mask_token"] = run(A.check_mask_token, m, tok, mask_id)
            row["padding_auto"] = run(A.check_padding, m, tok, mask_style="auto")
            row["padding_none"] = run(A.check_padding, m, tok, mask_style="none")
            row["batch_isolation"] = run(A.check_batch_isolation, m, tok)
            row["cache"] = run(A.check_cache, m, tok)
            rep["paths"].append(row)
            del m
            torch.cuda.empty_cache()
        fn = os.path.join(out_dir, name.replace("/", "__") + ".json")
        with open(fn, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1, default=str)
        print("wrote", fn, flush=True)


if __name__ == "__main__":
    main()
