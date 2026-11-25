#!/usr/bin/env python3
"""Measure decode lookup kernels and their effect on teacher-forced Flash logits."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILD = HERE / "build"
MODEL = ROOT / "gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf"


def run(mode, cmd, log):
    env = {**os.environ, "DS4_ASAHI_MOE_LUT": mode}
    with log.open("w") as out:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)


def kernel_times():
    exe = BUILD / "hot-kernel-bench"
    subprocess.run(["cc", "-O3", "-D_GNU_SOURCE", "-I.", "-o", exe,
                    "asahi/aurora-eval/hot_kernel_bench.c", "asahi/runtime.o",
                    "-lm", "-pthread", "-ldrm", "-luring"], cwd=ROOT, check=True)
    with (BUILD / "kernels.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["run", "mode", "kernel", "median_us"])
        for i, mode in enumerate(["base", "both", "both", "base"] * 2):
            log = BUILD / f"hot-{i}-{mode}.log"
            run(mode, [exe], log)
            samples = {}
            for op, block, reps, ms in re.findall(
                    r"hot op=(\S+) block=(\d+) repetitions=(\d+)\n[^\n]*? device_ms=([\d.]+)",
                    log.read_text()):
                if int(block) and op in ("fp-moe-down", "fp-moe-gate"):
                    samples.setdefault(op, []).append(float(ms) * 1000 / int(reps))
            if set(samples) != {"fp-moe-down", "fp-moe-gate"} or any(len(v) != 8 for v in samples.values()):
                raise ValueError(f"incomplete GPU timing in {log}")
            for op, us in samples.items():
                if min(us) <= 0:
                    raise ValueError(f"missing firmware timestamps in {log}")
                out.writerow([i, mode, op, statistics.median(us)])
            f.flush()


def model_cmd(model):
    return [ROOT / "ds4-bench-asahi", "--model", model, "--prompt-file", "asahi/streaming-workload.txt",
            "--ssd-streaming-cache-experts", "16GB", "--ctx-start", "16", "--ctx-alloc", "256",
            "--warmup-runs", "0"]


def scores(model):
    for mode in ["base", "q2", "iq2", "both"]:
        dest = BUILD / f"logits-{mode}"
        dest.mkdir(exist_ok=True)
        run(mode, model_cmd(model) + ["--ctx-max", "32", "--step-incr", "1", "--gen-tokens", "0",
                                      "--dump-frontier-logits-dir", dest, "--csv", BUILD / f"{mode}.csv"],
            BUILD / f"scores-{mode}.log")
    with (BUILD / "scores.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["mode", "frontier", "vocab", "relative_l2", "max_abs", "base_top1", "mode_top1"])
        for pos in range(16, 33):
            name = f"frontier_{pos:06}.logits.json"
            base = json.loads((BUILD / "logits-base" / name).read_text())
            for mode in ["q2", "iq2", "both"]:
                row = json.loads((BUILD / f"logits-{mode}" / name).read_text())
                for key in ("model", "ctx", "frontier_tokens", "prefill_tokens", "vocab"):
                    if row[key] != base[key]:
                        raise ValueError(f"mismatched {key} at {name}")
                ref, got = base["logits"], row["logits"]
                if len(ref) != len(got) or len(ref) != row["vocab"] or not all(map(math.isfinite, ref + got)):
                    raise ValueError(f"invalid logit row {name}")
                diff = [x-y for x, y in zip(ref, got)]
                rel = math.sqrt(math.fsum(d*d for d in diff) / math.fsum(x*x for x in ref))
                out.writerow([mode, pos, len(ref), rel, max(map(abs, diff)), base["argmax_id"], row["argmax_id"]])


def decode(model):
    order = ["base", "iq2", "both", "both", "iq2", "base",
             "iq2", "both", "base", "base", "both", "iq2"]
    with (BUILD / "decode.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["run", "mode", "steady_tokens", "steady_tokens_per_sec"])
        for i, mode in enumerate(order):
            stem = BUILD / f"stream-{i}-{mode}"
            run(mode, model_cmd(model) + ["--ctx-max", "16", "--gen-tokens", "32",
                                         "--teacher-forced-decode", "--csv", stem.with_suffix(".csv")],
                stem.with_suffix(".log"))
            with stem.with_suffix(".csv").open() as data:
                row, = csv.DictReader(data)
            if int(row["gen_steady_tokens"]) != 31:
                raise ValueError(f"incomplete decode in {stem}")
            out.writerow([i, mode, 31, row["gen_steady_tps"]])
            f.flush()


def packed():
    exe = BUILD / "packed-bench"
    subprocess.run(["cc", "-O3", "-D_GNU_SOURCE", "-I.", "-o", exe,
                    HERE / "packed_bench.c", "asahi/runtime.o", "-lm", "-pthread", "-ldrm", "-luring"],
                   cwd=ROOT, check=True)
    log = BUILD / "packed.log"
    run("base", [exe], log)
    samples = re.findall(r"packed arm=(\w+) rows=4096 block=(\d+) reps=(\d+)\n[^\n]*? device_ms=([\d.]+)",
                         log.read_text())
    with (BUILD / "packed.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["block", "mode", "us"])
        if len(samples) != 13 * 3:
            raise ValueError(f"incomplete packed measurement in {log}")
        for arm, block, reps, ms in samples:
            if int(block):
                if float(ms) <= 0:
                    raise ValueError(f"missing GPU timestamp in {log}")
                out.writerow([block, arm, float(ms) * 1000 / int(reps)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("measurement", choices=["kernels", "scores", "decode", "packed"])
    ap.add_argument("--model", default=MODEL, type=Path)
    args = ap.parse_args()
    BUILD.mkdir(exist_ok=True)
    if args.measurement == "kernels":
        kernel_times()
    elif args.measurement == "packed":
        packed()
    elif args.measurement == "scores":
        scores(args.model)
    else:
        decode(args.model)
