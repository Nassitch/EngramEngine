#!/usr/bin/env python3
"""Single-command pre-merge verification gate for engram (local contributors, agents, and CI)."""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _fmt_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def _run(cmd: list[str]) -> None:
    print(f"\n==> {_fmt_cmd(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    if rc != 0:
        print(f"\nPREMERGE GATE FAILED (exit {rc}): {_fmt_cmd(cmd)}", file=sys.stderr, flush=True)
        raise SystemExit(rc)


def step_lint() -> None:
    py = sys.executable
    _run([py, "scripts/style_scan.py", ".", "--strict"])
    _run([py, "scripts/perf_lint.py", "--strict"])
    self_tests = [
        "scripts/test_perf_lint.py",
        "scripts/test_style_scan.py",
        "scripts/test_new_model.py",
        "scripts/test_check_refactor_parity.py",
        "scripts/test_check_spills.py",
        "scripts/test_check_dead_kernels.py",
        "scripts/test_check_nsys_budget.py",
        "scripts/test_check_serve_identity.py",
        "scripts/test_deploy_pack.py",
        "scripts/test_resplit_pack.py",
        "scripts/test_release_gate_gpu.py",
    ]
    if sys.platform.startswith("linux"):
        self_tests.append("scripts/test_profile_mem.py")
    for self_test in self_tests:
        _run([py, self_test])


def _spills_cmd(build_dir: Path, baseline: str | None) -> list[str]:
    cmd = [sys.executable, "scripts/check_spills.py", str(build_dir), "--strict-hot"]
    if baseline:
        cmd += ["--baseline", baseline]
    return cmd


def step_gpu(build_dir: Path, baseline: str | None) -> None:
    py = sys.executable
    _run(_spills_cmd(build_dir, baseline))
    if sys.platform.startswith("linux") and (build_dir / "CMakeFiles" / "engram.dir").is_dir():
        _run([py, "scripts/check_dead_kernels.py", "--build", str(build_dir)])


def has_nvidia_gpu() -> bool:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    return subprocess.run([smi, "-L"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Canonical pre-merge verification gate for engram")
    ap.add_argument("--mode", choices=("lint", "gpu", "auto"), default="auto")
    ap.add_argument(
        "--step",
        choices=("lint", "spills", "dead-kernels", "gpu", "release-gpu"),
        default=None,
    )
    ap.add_argument("--build", default="build", help="CMake build directory (default: build)")
    ap.add_argument("--baseline", default=None, help="Optional spills ratchet baseline JSON")
    ap.add_argument("--bin", dest="engram_bin", default=None, help="engram binary for --step release-gpu")
    ap.add_argument("--manifest", default=None, help="Checkpoint manifest JSON for --step release-gpu")
    ap.add_argument("--compare-baseline", default=None, help="Release baseline JSON for --step release-gpu")
    ap.add_argument("--record-baseline", default=None, help="Write release baseline JSON for --step release-gpu")
    ap.add_argument("--tier", choices=("quick", "release"), default="release", help="Tier for --step release-gpu")
    ap.add_argument("--dry-run", action="store_true", help="Dry-run mode for --step release-gpu")
    args = ap.parse_args(argv)
    build_dir = Path(args.build) if Path(args.build).is_absolute() else (ROOT / args.build)

    if args.step == "release-gpu":
        if not args.manifest:
            ap.error("--step release-gpu requires --manifest")
        bin_path = args.engram_bin or str(build_dir / "engram")
        cmd = [
            sys.executable,
            "scripts/release_gate_gpu.py",
            "--bin",
            bin_path,
            "--manifest",
            args.manifest,
            "--tier",
            args.tier,
        ]
        if args.compare_baseline:
            cmd += ["--compare-baseline", args.compare_baseline]
        if args.record_baseline:
            cmd += ["--record-baseline", args.record_baseline]
        if args.dry_run:
            cmd.append("--dry-run")
        _run(cmd)
        return 0

    if args.step == "lint":
        step_lint()
        return 0
    if args.step == "spills":
        _run(_spills_cmd(build_dir, args.baseline))
        return 0
    if args.step == "dead-kernels":
        _run([sys.executable, "scripts/check_dead_kernels.py", "--build", str(build_dir)])
        return 0
    if args.step == "gpu":
        step_gpu(build_dir, args.baseline)
        return 0

    step_lint()
    if args.mode == "lint":
        print("\nPREMERGE GATE OK (mode=lint)")
        return 0

    if args.mode == "auto" and not has_nvidia_gpu():
        print("\n=== SKIPPED GPU GATES (no NVIDIA GPU detected via nvidia-smi) ===", flush=True)
        print("PREMERGE GATE OK (mode=auto, lint-only)")
        return 0

    step_gpu(build_dir, args.baseline)
    print(f"\nPREMERGE GATE OK (mode={args.mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
