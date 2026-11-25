#!/usr/bin/env python3
"""Compare one ds4-bench Metal frontier with the matching native frontier.

This is a numerical gate for supplied fixtures, not a whole-model quality or
performance certification. Both dumps must come from the same model/prompt.
"""
import argparse
import json
import math
from pathlib import Path
import sys


def validate(dump, backend):
    if not isinstance(dump, dict):
        raise ValueError("expected a JSON object")
    if dump.get("source") != "ds4-bench" or dump.get("backend") != backend:
        raise ValueError(f"expected a ds4-bench {backend} dump")
    n = dump.get("vocab")
    values = dump.get("logits")
    if type(n) is not int or n <= 0 or not isinstance(values, list) or len(values) != n:
        raise ValueError("invalid vocabulary/logit count")
    if any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 3.4028234663852886e38 for v in values):
        raise ValueError("logits must all be finite numbers")
    for key in ("prompt_tokens", "frontier_tokens", "prefill_tokens", "ctx", "quant_bits"):
        if type(dump.get(key)) is not int or dump[key] < 0:
            raise ValueError(f"invalid {key}")
    if type(dump.get("quality")) is not bool or not isinstance(dump.get("model"), str) or not dump["model"]:
        raise ValueError("missing model/quality metadata")
    if not 0 < dump["frontier_tokens"] < dump["ctx"]:
        raise ValueError("invalid frontier/context")
    top = max(range(n), key=values.__getitem__)
    if type(dump.get("argmax_id")) is not int or dump["argmax_id"] != top:
        raise ValueError("argmax metadata disagrees with logits")
    return values, top


def compare(reference, candidate, max_rel_l2=1e-5, max_abs=1e-4):
    if any(not math.isfinite(v) or v < 0 for v in (max_rel_l2, max_abs)):
        raise ValueError("thresholds must be finite and nonnegative")
    ref, rt = validate(reference, "metal")
    got, gt = validate(candidate, "asahi")
    for key in ("model", "quality", "quant_bits", "prompt_tokens", "frontier_tokens", "prefill_tokens", "ctx", "vocab"):
        if reference[key] != candidate[key]:
            raise ValueError(f"mismatched {key}")
    diff = [g - r for r, g in zip(ref, got)]
    norm = math.fsum(r*r for r in ref)
    rel = math.sqrt(math.fsum(d*d for d in diff) / max(norm, 1e-30))
    peak = max(abs(d) for d in diff)
    rz = math.log(math.fsum(math.exp(v-ref[rt]) for v in ref))
    gz = math.log(math.fsum(math.exp(v-got[gt]) for v in got))
    kl = math.fsum(math.exp(r-ref[rt]-rz) * ((r-ref[rt]-rz)-(g-got[gt]-gz)) for r, g in zip(ref, got))
    passed = rel <= max_rel_l2 and peak <= max_abs and rt == gt
    return {"status": "PASS" if passed else "FAIL", "frontier": reference["frontier_tokens"],
            "relative_l2": rel, "max_abs": peak, "kl_metal_to_asahi": kl,
            "metal_top1": rt, "asahi_top1": gt,
            "thresholds": {"relative_l2": max_rel_l2, "max_abs": max_abs},
            "scope": "one supplied prefill frontier; not full-model parity or quality certification"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metal", type=Path)
    parser.add_argument("asahi", type=Path)
    parser.add_argument("--max-rel-l2", type=float, default=1e-5)
    parser.add_argument("--max-abs", type=float, default=1e-4)
    args = parser.parse_args()
    try:
        result = compare(json.loads(args.metal.read_text()), json.loads(args.asahi.read_text()), args.max_rel_l2, args.max_abs)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print(f"invalid parity fixture: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
