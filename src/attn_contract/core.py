"""Pure-Python core of attn_contract: no third-party imports.

Every function here takes plain lists, so the logic can be tested without torch and reused with any framework.
"""
from __future__ import annotations

import math

__all__ = ["influence_profile", "verdict", "check", "leak_extent", "leak_extent_detail", "pad_content_leak",
           "top1_agreement", "dense_probes", "infer_block_size", "offset_scores", "offset_verdict",
           "ContractError", "ContractViolation", "VERDICTS"]

VERDICTS = ("bidirectional", "causal", "inert", "unstable", "misaligned")


class ContractError(ValueError):
    """The measurement cannot be interpreted (malformed logits, bad probe positions, bad thresholds)."""


class ContractViolation(AssertionError):
    """The measured behaviour contradicts the expected contract. Raised explicitly, so `python -O` keeps it."""


# --------------------------------------------------------------------------------------- validation

def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _validate_logits(name, rows, expected_rows, expected_cols=None, exclude_cols=()):
    """Return the column count of a validated logits matrix, or raise ContractError.

    Requires: a non-empty list of rows; exactly `expected_rows` rows; every row a non-empty list of the same width
    (`expected_cols` if given); numeric entries; finite entries except in declared `exclude_cols`."""
    if not isinstance(rows, (list, tuple)) or len(rows) == 0:
        raise ContractError("%s: logits are empty or not a list of rows" % name)
    if len(rows) != expected_rows:
        raise ContractError("%s: %d rows, expected %d (one per position)" % (name, len(rows), expected_rows))
    first = rows[0]
    if not isinstance(first, (list, tuple)) or len(first) == 0:
        raise ContractError("%s: row 0 is empty or not a list" % name)
    width = len(first) if expected_cols is None else expected_cols
    excl = set(exclude_cols)
    if any((not isinstance(c, int)) or c < 0 or c >= width for c in excl):
        raise ContractError("%s: excluded columns %s outside 0..%d" % (name, sorted(excl), width - 1))
    for i, r in enumerate(rows):
        if not isinstance(r, (list, tuple)):
            raise ContractError("%s: row %d is not a list" % (name, i))
        if len(r) != width:
            raise ContractError("%s: row %d has %d columns, expected %d (ragged)" % (name, i, len(r), width))
        for c, x in enumerate(r):
            if not _is_num(x):
                raise ContractError("%s: non-numeric value at (%d, %d): %r" % (name, i, c, x))
            if c not in excl and not math.isfinite(x):
                raise ContractError("%s: non-finite value %r at (%d, %d); declare it in exclude_cols only if the "
                                    "model sets that column to -inf by design" % (name, x, i, c))
    return width


def _max_abs_diff(a, b, name_a="a", name_b="b", exclude_cols=()):
    """Max |a-b| over two validated matrices of identical shape (no truncation)."""
    w = _validate_logits(name_a, a, len(a) if isinstance(a, (list, tuple)) else 0, exclude_cols=exclude_cols)
    _validate_logits(name_b, b, len(a), expected_cols=w, exclude_cols=exclude_cols)
    return max(_row_max_abs(a, b, exclude_cols))


def _row_max_abs(a, b, exclude_cols=()):
    """Per-row max |a-b|; callers validate shapes first."""
    excl = set(exclude_cols)
    return [max((abs(x - y) for c, (x, y) in enumerate(zip(ra, rb)) if c not in excl), default=0.0)
            for ra, rb in zip(a, b)]


def _check_threshold_args(floor, noise_factor):
    for nm, v in (("floor", floor), ("noise_factor", noise_factor)):
        if not _is_num(v) or not math.isfinite(v) or v <= 0:
            raise ContractError("%s must be a positive finite number, got %r" % (nm, v))


# --------------------------------------------------------------------------------------- pure-python core

def influence_profile(logits_fn, ids, probes, alt_token, exclude_cols=(), **path):
    """logits_fn(ids, **path) -> [position][vocab]. Returns per-probe influence and the measured noise.

    Forward calls: 2 + len(probes) (baseline, repeat, one per probe). Every returned matrix is validated."""
    ids = list(ids)
    if len(ids) < 4:
        raise ContractError("sequence too short to separate future from past")
    if not isinstance(alt_token, int) or isinstance(alt_token, bool):
        raise ContractError("alt_token must be an int token id")
    probes = list(probes)
    if not probes:
        raise ContractError("at least one probe position is required")
    if len(set(probes)) != len(probes):
        raise ContractError("probe positions must be distinct: %s" % probes)
    for j in probes:
        if not isinstance(j, int) or isinstance(j, bool) or not 0 < j < len(ids) - 1:
            raise ContractError("probe %r leaves no room on one side (valid: 1..%d)" % (j, len(ids) - 2))
        if ids[j] == alt_token:
            raise ContractError("alt token equals the token at position %d" % j)
    n_calls = 0
    base = logits_fn(list(ids), **path)
    n_calls += 1
    width = _validate_logits("baseline", base, len(ids), exclude_cols=exclude_cols)
    repeat = logits_fn(list(ids), **path)
    n_calls += 1
    _validate_logits("repeat", repeat, len(ids), expected_cols=width, exclude_cols=exclude_cols)
    noise = max(_row_max_abs(base, repeat, exclude_cols))
    rows = []
    for j in probes:
        mutated = list(ids)
        mutated[j] = alt_token
        other = logits_fn(mutated, **path)
        n_calls += 1
        _validate_logits("mutation@%d" % j, other, len(ids), expected_cols=width, exclude_cols=exclude_cols)
        per_pos = _row_max_abs(base, other, exclude_cols)
        rows.append({"probe": j, "future_leak": max(per_pos[:j], default=0.0), "self_effect": per_pos[j],
                     "past_effect": max(per_pos[j + 1:], default=0.0), "per_position": per_pos})
    return {"noise": noise, "probes": rows,
            "future_leak": max(r["future_leak"] for r in rows),
            "past_effect": max(r["past_effect"] for r in rows),
            "self_effect": min(r["self_effect"] for r in rows),
            "forward_calls": n_calls, "vocab_width": width, "excluded_cols": sorted(set(exclude_cols)),
            "alt_token": alt_token, "probe_positions": probes, "n_positions": len(ids)}


def verdict(profile, floor=1e-3, noise_factor=10.0):
    """Observed behaviour at threshold max(floor, noise_factor x measured noise):

    inert       nothing moves beyond the threshold;
    unstable    earlier positions move but later ones do not (degenerate probe or model);
    misaligned  later positions move but the changed position itself does not (e.g. a wrong logit shift);
    bidirectional / causal otherwise, by whether earlier positions move."""
    _check_threshold_args(floor, noise_factor)
    for k in ("noise", "future_leak", "past_effect"):
        v = profile.get(k)
        if not _is_num(v) or not math.isfinite(v) or v < 0:
            raise ContractError("profile field %s is missing or not a finite non-negative number: %r" % (k, v))
    self_eff = profile.get("self_effect")
    thr = max(floor, noise_factor * profile["noise"])
    fut, past = profile["future_leak"], profile["past_effect"]
    if past <= thr and fut <= thr:
        v = "inert"
    elif past <= thr:
        v = "unstable"
    elif self_eff is not None and self_eff <= thr:
        v = "misaligned"
    elif fut > thr:
        v = "bidirectional"
    else:
        v = "causal"
    return {"verdict": v, "threshold": thr, "future_leak": fut, "past_effect": past, "self_effect": self_eff,
            "noise": profile["noise"], "leak_ratio": (fut / past) if past > 0 else None,
            "forward_calls": profile.get("forward_calls")}


def check(profile, expect, **kw):
    """Compare the observed verdict with the intended contract. 'verdict' is what was observed; 'ok'/'status'
    is the contract result. Malformed profiles raise ContractError rather than returning ok=True."""
    if expect not in ("causal", "bidirectional"):
        raise ContractError("expect must be 'causal' or 'bidirectional'")
    out = verdict(profile, **kw)
    out["expected"], out["ok"] = expect, out["verdict"] == expect
    out["status"] = "PASS" if out["ok"] else "FAIL"
    return out


def leak_extent_detail(profile, threshold):
    """Per probe: how far BACK a change reaches (0 causal; about the block size for block models)."""
    if not _is_num(threshold) or not math.isfinite(threshold) or threshold <= 0:
        raise ContractError("threshold must be a positive finite number")
    out = []
    for r in profile["probes"]:
        j = r["probe"]
        reach = [j - i for i in range(j) if r["per_position"][i] > threshold]
        out.append({"probe": j, "max_back_reach": max(reach) if reach else 0, "n_positions_moved": len(reach)})
    return {"per_probe": out, "max_back_reach": max((o["max_back_reach"] for o in out), default=0)}


def leak_extent(profile, threshold):
    """Largest backward reach of influence over all probes."""
    return leak_extent_detail(profile, threshold)["max_back_reach"]


def pad_content_leak(real_a, real_b, real_repeat, floor=1e-3, noise_factor=10.0, exclude_cols=()):
    """Real-position logits from two batches differing only in the token filling masked-out padded slots, plus a
    repeat of the first. All three must have identical shape."""
    _check_threshold_args(floor, noise_factor)
    rows = len(real_a) if isinstance(real_a, (list, tuple)) else 0
    w = _validate_logits("pad_a", real_a, rows, exclude_cols=exclude_cols)
    _validate_logits("pad_b", real_b, rows, expected_cols=w, exclude_cols=exclude_cols)
    _validate_logits("pad_a_repeat", real_repeat, rows, expected_cols=w, exclude_cols=exclude_cols)
    noise = max(_row_max_abs(real_a, real_repeat, exclude_cols))
    leak = max(_row_max_abs(real_a, real_b, exclude_cols))
    thr = max(floor, noise_factor * noise)
    return {"pad_leak": leak, "noise": noise, "threshold": thr, "ok": leak <= thr,
            "verdict": "padding honoured" if leak <= thr else "PADDING ATTENDED"}


def top1_agreement(a, b, exclude_cols=()):
    """Share of positions whose argmax agrees, over the columns supplied (a slice gives slice-argmax agreement;
    use check_cache for full-vocabulary token agreement). Shapes must match exactly."""
    rows = len(a) if isinstance(a, (list, tuple)) else 0
    w = _validate_logits("a", a, rows, exclude_cols=exclude_cols)
    _validate_logits("b", b, rows, expected_cols=w, exclude_cols=exclude_cols)
    keep = [c for c in range(w) if c not in set(exclude_cols)]
    if not keep:
        raise ContractError("every column is excluded")
    same = sum(1 for ra, rb in zip(a, b) if max(keep, key=ra.__getitem__) == max(keep, key=rb.__getitem__))
    return same / rows


# --------------------------------------------------------------------------------------- block structure

def dense_probes(n_positions, stride=1):
    """Probe positions 1..n-2 at the given stride (for block-size inference)."""
    if not isinstance(stride, int) or stride < 1:
        raise ContractError("stride must be a positive int")
    return list(range(1, n_positions - 1, stride))


def infer_block_size(profile, threshold, max_block=None):
    """Classify the backward-influence pattern of a (preferably dense) profile.

    For each probe j, the set of earlier positions that moved is compared with what each pattern predicts:
      causal         nothing before j moves;
      bidirectional  every position before j moves;
      block-causal   exactly the positions from the start of j's block up to j-1 move, for some block size B and
                     offset o (positions before o form one leading block that sees itself, e.g. a prompt).
    Returns the smallest consistent (B, o) and how many (B, o) pairs fit, so sparse probes that cannot pin the block
    size down are reported as ambiguous rather than guessed."""
    if not _is_num(threshold) or not math.isfinite(threshold) or threshold <= 0:
        raise ContractError("threshold must be a positive finite number")
    n = profile["n_positions"]
    moved = {}
    for r in profile["probes"]:
        j = r["probe"]
        moved[j] = frozenset(i for i in range(j) if r["per_position"][i] > threshold)
    if all(not m for m in moved.values()):
        return {"pattern": "causal", "block_size": None, "offset": None, "n_consistent": None}
    if all(m == frozenset(range(j)) for j, m in moved.items()):
        return {"pattern": "bidirectional", "block_size": None, "offset": None, "n_consistent": None,
                "note": "a block model with blocks longer than %d positions would look the same" % (max(moved) + 1)}
    hi = min(max_block or n, n)
    fits = []
    for B in range(2, hi + 1):
        for o in range(n - 1):
            ok = True
            for j, m in moved.items():
                start = 0 if j < o else o + ((j - o) // B) * B
                if m != frozenset(range(start, j)):
                    ok = False
                    break
            if ok:
                fits.append((B, o))
    if not fits:
        return {"pattern": "irregular", "block_size": None, "offset": None, "n_consistent": 0,
                "moved_before": {j: sorted(m) for j, m in moved.items()}}
    B, o = fits[0]
    return {"pattern": "block-causal", "block_size": B, "offset": o, "n_consistent": len(fits),
            "ambiguous": len({b for b, _ in fits}) > 1}


# --------------------------------------------------------------------------------------- prediction offset

def offset_scores(predict_fn, ids, mask_id=None, run=4, offsets=(0, 1)):
    """Which logit row predicts which token?

    predict_fn(ids) -> one predicted token id per position (the argmax of that position's logits row).
    With mask_id set (masked-diffusion models), runs of `run` consecutive tokens are replaced by mask_id, and token p
    is scored only when its left neighbour is masked too, so neither reading can copy a visible neighbour. With
    mask_id=None (AR models, teacher forcing) every position is scored. For each offset k the accuracy is the share
    of scored tokens p for which row p-k predicted ids[p]:
      offset 0  the row of a position predicts that position (MDLM-style masked diffusion);
      offset 1  the row of a position predicts the next position (AR models; Dream-family diffusion models)."""
    ids = list(ids)
    offsets = tuple(offsets)
    if not offsets or len(set(offsets)) != len(offsets) or any(not isinstance(k, int) or k < 0 for k in offsets):
        raise ContractError("offsets must be distinct non-negative ints")
    if not isinstance(run, int) or run < 2:
        raise ContractError("run must be an int >= 2")
    if len(ids) < run + 2:
        raise ContractError("sequence too short for runs of %d" % run)
    if mask_id is not None and mask_id in ids:
        raise ContractError("the input already contains the mask token")
    hits = {k: 0 for k in offsets}
    scored, calls, mask_pred = 0, 0, 0
    starts = list(range(1, len(ids) - run, run)) if mask_id is not None else [None]
    for s in starts:
        x = list(ids)
        if s is None:
            targets = list(range(max(offsets), len(ids)))
        else:
            for p in range(s, s + run):
                x[p] = mask_id
            targets = list(range(s + 1, s + run))
        pred = predict_fn(x)
        calls += 1
        if not isinstance(pred, (list, tuple)) or len(pred) != len(ids):
            raise ContractError("predict_fn must return one token id per position")
        for p in targets:
            if p - max(offsets) < 0:
                continue
            scored += 1
            if mask_id is not None and pred[p] == mask_id:
                mask_pred += 1
            for k in offsets:
                hits[k] += int(pred[p - k] == ids[p])
    if scored == 0:
        raise ContractError("no position could be scored")
    acc = {k: hits[k] / scored for k in offsets}
    return {"accuracy": acc, "scored": scored, "forward_calls": calls, "run": run, "masked": mask_id is not None,
            "mask_predicted_rate": (mask_pred / scored) if mask_id is not None else None}


def offset_verdict(scores, min_accuracy=0.15, margin=2.0):
    """The offset whose rows predict the tokens, or 'uninformative' when no offset clearly wins.

    'uninformative' means the model cannot reconstruct the probe at all under any reading: an untrained model, a
    wrong mask token id, or a model that ignores the mask. It is never silently read as a pass."""
    acc = scores["accuracy"]
    ranked = sorted(acc.items(), key=lambda kv: -kv[1])
    best_k, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    if best < min_accuracy or best < margin * second:
        return {"offset": None, "verdict": "uninformative", "accuracy": acc}
    return {"offset": best_k, "verdict": "offset %d" % best_k, "accuracy": acc}
