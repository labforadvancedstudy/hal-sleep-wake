#!/usr/bin/env python3
"""Two-task continual-learning entry point (CIFAR-10 -> CIFAR-100).

This is the MVP entry point. ``--dry-run`` prints the plan only (no data
download, no model build, no training). Without ``--dry-run`` it actually
trains — that requires GPU + dataset download and is OUT OF SCOPE for CI.

Usage:
    python scripts/train_cifar10_cifar100.py --dry-run
    python scripts/train_cifar10_cifar100.py --data-root ./data --epochs 1

Phase I goal (paper §5): 50% forgetting reduction on a CIFAR sequence
vs. a LoRA-only baseline (no sleep merge). The script supports both
modes via ``--no-sleep`` so the same code path produces both rows of
``results/baseline_vs_hal.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from repo root without installing.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hal_sleep_wake.config import HyperParams  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true",
                   help="Print the plan and exit (no downloads, no training).")
    p.add_argument("--data-root", type=str, default="./data",
                   help="Where CIFAR datasets live / will be downloaded to.")
    p.add_argument("--download", action="store_true",
                   help="Allow torchvision to download datasets if missing.")
    p.add_argument("--epochs", type=int, default=None,
                   help="Override HyperParams.epochs_per_task.")
    p.add_argument("--batch-size", type=int, default=None,
                   help="Override HyperParams.batch_size.")
    p.add_argument("--no-sleep", action="store_true",
                   help="Disable sleep consolidation (baseline for ablation).")
    p.add_argument("--replay-n", type=int, default=None,
                   help="Samples drawn from L1 buffer per wake step "
                        "(0 = replay off, default from HyperParams).")
    p.add_argument("--device", type=str, default=None,
                   help="Override HyperParams.device (cpu / cuda / mps).")
    p.add_argument("--seed", type=int, default=None, help="Override seed.")
    p.add_argument("--results-out", type=str, default=None,
                   help="If set, write JSON metrics to this path after training.")
    return p


def _apply_overrides(hp: HyperParams, args: argparse.Namespace) -> HyperParams:
    if args.epochs is not None:
        hp.epochs_per_task = args.epochs
    if args.batch_size is not None:
        hp.batch_size = args.batch_size
    if args.device is not None:
        hp.device = args.device
    if args.seed is not None:
        hp.seed = args.seed
    if args.replay_n is not None:
        hp.replay_n = args.replay_n
    return hp


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    hp = _apply_overrides(HyperParams(), args)

    print(hp.plan())
    print(f"  sleep enabled         : {not args.no_sleep}")
    print(f"  data root             : {args.data_root}")
    print(f"  download allowed      : {args.download}")

    if args.dry_run:
        print("\n[dry-run] no downloads, no model build, no training. exiting.")
        return 0

    # Non-dry-run path. Guarded imports so the dry-run path never requires
    # torch to be installed for a plan-only invocation.
    import torch

    from hal_sleep_wake.data import load_task, make_loaders
    from hal_sleep_wake.memory import TaskBatchBuffer
    from hal_sleep_wake.metrics import (
        AccuracyMatrix,
        average_accuracy,
        eval_accuracy,
        forgetting_rate,
    )
    from hal_sleep_wake.model import build_model
    from hal_sleep_wake.sleep import sleep_phase
    from hal_sleep_wake.wake import wake_phase

    torch.manual_seed(hp.seed)
    device = torch.device(hp.device)

    # Build datasets up-front; each task gets its own loaders + head size.
    tasks = []
    for name in hp.tasks:
        ds = load_task(name, args.data_root, download=args.download)
        train_loader, test_loader = make_loaders(ds, batch_size=hp.batch_size)
        tasks.append((ds, train_loader, test_loader))

    # We use the max-over-tasks classifier head size (CIFAR-100 => 100) so
    # the same model can score all tasks without head-switching gymnastics
    # in the MVP. Per-task heads land in a follow-up PR.
    num_classes = max(ds.num_classes for ds, _, _ in tasks)

    model, lora_params = build_model(hp, num_classes=num_classes)
    model.to(device)
    optimizer = torch.optim.AdamW(lora_params, lr=hp.lr, weight_decay=hp.weight_decay)
    buffer = TaskBatchBuffer(capacity=hp.buffer_capacity)

    acc_mat = AccuracyMatrix(num_tasks=len(tasks))

    for task_id, (ds, train_loader, _test_loader) in enumerate(tasks):
        print(f"\n=== task {task_id} | {ds.name} ===")
        losses = wake_phase(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            task_id=task_id,
            epochs=hp.epochs_per_task,
            buffer=buffer,
            replay_n=hp.replay_n,
        )
        print(f"  wake per-epoch mean loss: {losses}")

        if not args.no_sleep and ((task_id + 1) % hp.sleep_every_n_tasks == 0):
            merged = sleep_phase(model, optimizer=optimizer, scale=hp.sleep_scale)
            print(f"  sleep merged layers: {merged}")

        # Evaluate on all tasks seen so far.
        accs = []
        for eval_id, (_eds, _tl, test_loader) in enumerate(tasks):
            if eval_id > task_id:
                accs.append(0.0)
                continue
            accs.append(eval_accuracy(model, test_loader, device))
        acc_mat.record_round(accs)
        print(f"  round accuracies: {[f'{a:.3f}' for a in accs]}")

    avg = average_accuracy(acc_mat)
    fgt = forgetting_rate(acc_mat)
    print(f"\nfinal avg accuracy : {avg:.4f}")
    print(f"forgetting rate     : {fgt:.4f}")

    if args.results_out:
        out = {
            "avg_accuracy": avg,
            "forgetting_rate": fgt,
            "accuracy_matrix": acc_mat.matrix,
            "sleep_enabled": not args.no_sleep,
            "hyperparams": hp.__dict__,
        }
        Path(args.results_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.results_out).write_text(json.dumps(out, indent=2))
        print(f"metrics written to {args.results_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
