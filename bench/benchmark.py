#!/usr/bin/env python3
"""
AtomTensor v0.5 benchmark suite.

Measures the full end-to-end pipeline: parse -> C emit -> gcc compile -> train,
reporting cold build time, binary size, training time, and final accuracy.
Also reports SIMD runtime availability and autograd gradient-check accuracy
(if PyTorch is available locally).

Usage:
    python bench/benchmark.py [--quick] [--reps N]

Requires: cargo, gcc, and the examples/ CSV datasets. Optional: torch for
autograd cross-check.
"""
import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
RUNTIME = os.path.join(ROOT, "runtime")
TARGET = os.path.join(ROOT, "target", "release", "atc.exe")

EXAMPLES_LIST = ["xor", "iris", "linear_mnist", "quant", "checkpoint", "main"]


def run(cmd, cwd=None, timeout=600):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def build_compiler():
    t0 = time.perf_counter()
    r = run(["cargo", "build", "--release"], cwd=ROOT)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        print("  BUILD FAILED:\n", r.stderr[-2000:])
        sys.exit(1)
    return dt


def compile_example(name):
    src = os.path.join(EXAMPLES, name + ".c")
    exe = os.path.join(EXAMPLES, name + "_bench.exe")
    t0 = time.perf_counter()
    r = run(["gcc", "-Os", "-flto", "-s", "-I", RUNTIME, "-o", exe, src,
             os.path.join(RUNTIME, "at_runtime.c"), "-lm"], cwd=ROOT)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        print(f"  COMPILE FAILED for {name}:\n", r.stderr[-2000:])
        return None, dt
    return exe, dt


def train_and_measure(exe, cwd, timeout=300):
    """Run the training binary, parse final loss/accuracy, return (time, metrics)."""
    t0 = time.perf_counter()
    try:
        r = run([exe], cwd=cwd, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, {"error": "timeout"}
    dt = time.perf_counter() - t0
    out = r.stdout + r.stderr
    metrics = {"raw_tail": out.strip().splitlines()[-3:] if out.strip() else []}
    # loss trend
    losses = [float(x) for x in re.findall(r"loss = ([0-9.]+)", out)]
    if losses:
        metrics["loss_first"] = losses[0]
        metrics["loss_last"] = losses[-1]
    # accuracy: look for a final standalone float like 0.99xx / 1.000000 / 0.9xx
    m = re.findall(r"^(\d\.\d{6})$", out, re.MULTILINE)
    if m:
        metrics["accuracy"] = float(m[-1])
    return dt, metrics


def binary_size(path):
    if not os.path.exists(path):
        return 0
    return os.path.getsize(path)


def simd_status():
    # Compile a tiny probe that prints at_has_simd()
    probe = os.path.join(ROOT, "target", "release", "simd_probe.c")
    with open(probe, "w") as f:
        f.write('#include "at.h"\n#include <stdio.h>\nint main(){at_simd_init();'
                'printf("avx2=%d neon=%d any=%d\\n", at_simd_avx2, at_simd_neon, at_simd_any);return 0;}\n')
    probe_exe = os.path.join(ROOT, "target", "release", "simd_probe")
    if os.name == "nt":
        probe_exe += ".exe"
    r = run(["gcc", "-O2", "-I", RUNTIME, "-o", probe_exe,
             probe, os.path.join(RUNTIME, "at_runtime.c")])
    if r.returncode != 0:
        return "probe failed"
    r2 = run([probe_exe])
    return r2.stdout.strip() or "unknown"


def bench_autograd():
    """Gradient check vs PyTorch if available."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return "skipped (torch not installed; CI runs verify_autograd.py)"
    script = os.path.join(ROOT, "bench", "verify_autograd.py")
    if not os.path.exists(script):
        return "skipped (verify_autograd.py not found)"
    r = run([sys.executable, script], cwd=ROOT)
    status = "OK" if r.returncode == 0 else "FAIL"
    tail = (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else ""
    return f"{status} {tail}"[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reps", type=int, default=1)
    args = ap.parse_args()

    print("=" * 64)
    print(" AtomTensor v0.5 benchmark suite")
    print("=" * 64)
    print(f" platform : {platform.system()} {platform.machine()}")
    print(f" python   : {sys.version.split()[0]}")

    print("\n[1/4] Building compiler (cargo build --release) ...")
    build_dt = build_compiler()
    print(f"  cold-ish build: {build_dt:.2f}s  (target: < 2.5s)")

    print("\n[2/4] SIMD runtime capability:")
    print(f"  {simd_status()}")

    print("\n[3/4] Per-example end-to-end (parse -> emit -> compile -> train):")
    header = f"  {'example':<16}{'emit':>8}{'gcc':>8}{'train':>10}{'size':>10}  metrics"
    print(header)
    print("  " + "-" * (len(header) + 10))
    for name in EXAMPLES_LIST:
        # parse + emit
        t0 = time.perf_counter()
        r = run([TARGET, os.path.join(EXAMPLES, name + ".at")], cwd=ROOT)
        emit_dt = time.perf_counter() - t0
        if r.returncode != 0:
            print(f"  {name:<16} EMIT FAILED: {r.stderr[-200:]}")
            continue
        exe, gcc_dt = compile_example(name)
        if exe is None:
            continue
        train_dt, metrics = train_and_measure(exe, EXAMPLES)
        size = binary_size(exe)
        met = ""
        if "error" in metrics:
            met = metrics["error"]
        else:
            parts = []
            if "loss_first" in metrics:
                parts.append(f"loss {metrics['loss_first']:.4f}->{metrics.get('loss_last', 0):.4f}")
            if "accuracy" in metrics:
                parts.append(f"acc {metrics['accuracy']*100:.1f}%")
            met = "  ".join(parts)
        print(f"  {name:<16}{emit_dt*1000:>6.0f}ms{gcc_dt*1000:>7.0f}ms"
              f"{(train_dt or 0)*1000:>9.0f}ms{size:>9}B  {met}")

    print("\n[4/4] Autograd gradient check (vs PyTorch):")
    print(f"  {bench_autograd()}")

    print("\n" + "=" * 64)
    print(" Done.")
    print("=" * 64)


if __name__ == "__main__":
    main()
