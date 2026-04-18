# results/

Placeholder for benchmark runs.

## What lands here

- `baseline_vs_hal.md` — table comparing `--no-sleep` baseline vs HAL sleep-wake on the CIFAR-10 → CIFAR-100 sequence (Phase I target: 50% forgetting reduction per paper §5).
- `runs/<timestamp>.json` — raw metric dumps produced by `scripts/train_cifar10_cifar100.py --results-out`.

## Status

**Not yet measured.** This MVP PR ships scaffolding + smoke tests only; CI has no GPU. Real runs will land in a follow-up PR.

## How to run locally

```bash
pip install -e '.[dev]'

# baseline (LoRA only, no consolidation)
python scripts/train_cifar10_cifar100.py --data-root ./data --download \
    --device cuda --no-sleep --results-out results/runs/baseline.json

# HAL sleep-wake
python scripts/train_cifar10_cifar100.py --data-root ./data --download \
    --device cuda --results-out results/runs/hal.json

python scripts/eval.py results/runs/baseline.json
python scripts/eval.py results/runs/hal.json
```
