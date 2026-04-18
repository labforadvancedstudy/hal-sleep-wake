#!/usr/bin/env python3
"""Load a saved run JSON and emit the accuracy matrix + derived metrics.

Usage:
    python scripts/eval.py path/to/results.json

Consumes the JSON produced by ``train_cifar10_cifar100.py --results-out``.
Does no model / data loading — pure numeric reporting. Useful for CI-time
smoke invocations that do not require GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hal_sleep_wake.metrics import AccuracyMatrix, average_accuracy, forgetting_rate  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results_json", type=str, help="Path to results JSON from training run.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    path = Path(args.results_json)
    if not path.exists():
        print(f"ERROR: {path} does not exist", file=sys.stderr)
        return 2

    raw = json.loads(path.read_text())
    mat_list = raw.get("accuracy_matrix") or []
    if not mat_list:
        print("ERROR: no accuracy_matrix in JSON", file=sys.stderr)
        return 2

    num_tasks = len(mat_list[0])
    am = AccuracyMatrix(num_tasks=num_tasks)
    for row in mat_list:
        am.record_round(row)

    print(f"accuracy matrix ({len(mat_list)} rounds × {num_tasks} tasks):")
    for i, row in enumerate(mat_list):
        print(f"  round {i}: {[f'{v:.3f}' for v in row]}")

    print(f"\navg accuracy    : {average_accuracy(am):.4f}")
    print(f"forgetting rate : {forgetting_rate(am):.4f}")
    if "sleep_enabled" in raw:
        print(f"sleep enabled   : {raw['sleep_enabled']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
