#!/usr/bin/env python3
"""Reproduce the measured AlNiCo 8 process-window benchmark.

Run from the repository root:

    python benchmarks/run_benchmark.py

Writes ``benchmarks/results.json`` and ``benchmarks/dataset.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lpbf_twin.pipeline import format_summary, run  # noqa: E402


def main() -> int:
    results = run(output_dir=REPO_ROOT / "benchmarks")
    print(format_summary(results))
    print(f"\nWrote {REPO_ROOT / 'benchmarks' / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
