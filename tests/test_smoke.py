"""End-to-end smoke: dry-run entry point, config.plan(), sleep merge.

CPU-only, no dataset download, no network. The goal is that CI confirms
the scaffold *runs* without importing torch for the dry-run path.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_config_plan_renders_without_torch():
    """``HyperParams.plan()`` must not import torch."""
    from hal_sleep_wake.config import HyperParams
    text = HyperParams().plan()
    assert "tasks" in text
    assert "LoRA" in text


def test_dry_run_script_exits_zero():
    """``python scripts/train_cifar10_cifar100.py --dry-run`` must exit 0."""
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "train_cifar10_cifar100.py"),
         "--dry-run"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "dry-run" in result.stdout


def test_eval_script_handles_missing_file():
    """``eval.py nonexistent`` must exit 2 with a clear error."""
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "eval.py"),
         str(REPO_ROOT / "does_not_exist.json")],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2


@pytest.mark.usefixtures()
def test_sleep_merge_runs_end_to_end():
    """Build a tiny model, run one wake step, then sleep — nothing should crash."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("torchvision")

    from hal_sleep_wake.config import HyperParams
    from hal_sleep_wake.model import build_model
    from hal_sleep_wake.sleep import sleep_phase
    from hal_sleep_wake.wake import wake_step

    hp = HyperParams(lora_rank=2, lora_alpha=4, device="cpu")
    model, lora_params = build_model(hp, num_classes=10)
    model.train()
    opt = torch.optim.SGD(lora_params, lr=1e-2)
    x = torch.randn(2, 3, 32, 32)
    y = torch.randint(0, 10, (2,))
    loss_before = wake_step(model, (x, y), opt, torch.device("cpu"))
    assert loss_before > 0
    merged = sleep_phase(model, optimizer=opt, scale=0.5)
    assert merged >= 1


def test_eval_script_parses_produced_json(tmp_path: Path):
    """Round-trip: synthesize a results JSON, then run eval.py against it."""
    import json
    results_path = tmp_path / "results.json"
    results_path.write_text(json.dumps({
        "avg_accuracy": 0.5,
        "forgetting_rate": 0.1,
        "accuracy_matrix": [[0.9, 0.0], [0.7, 0.8]],
        "sleep_enabled": True,
        "hyperparams": {},
    }))
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "eval.py"), str(results_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, f"stderr:\n{result.stderr}"
    assert "accuracy matrix" in result.stdout
    assert "forgetting rate" in result.stdout
