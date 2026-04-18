"""End-to-end smoke: dry-run entry point, config.plan(), sleep merge.

CPU-only, no dataset download, no network. The goal is that CI confirms
the scaffold *runs* without importing torch for the dry-run path, and
that the sleep merge actually writes the documented delta into base
weights (not just "no exception").
"""

from __future__ import annotations

import json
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


def test_config_rejects_mismatched_task_lengths():
    """``num_classes_per_task`` length must match ``tasks``."""
    from hal_sleep_wake.config import HyperParams
    with pytest.raises(ValueError, match="num_classes_per_task"):
        HyperParams(tasks=("a", "b"), num_classes_per_task=(10,))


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
    assert result.returncode == 2, (
        f"expected exit 2, got {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_eval_script_rejects_empty_matrix(tmp_path: Path):
    """``eval.py`` must refuse a JSON with an empty accuracy_matrix."""
    results_path = tmp_path / "empty.json"
    results_path.write_text(json.dumps({
        "avg_accuracy": 0.0,
        "forgetting_rate": 0.0,
        "accuracy_matrix": [],
        "sleep_enabled": False,
        "hyperparams": {},
    }))
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "eval.py"), str(results_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2, (
        f"expected exit 2 for empty matrix, got {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_sleep_merge_applies_correct_delta_to_fc_head():
    """The merge must write ``scale * (alpha/r) * B @ A`` into the base weight.

    This is the behavioral contract for the novel bit of the scaffold.
    Asserting only ``merged >= 1`` would let a silent math regression
    (wrong scaling, wrong matmul order, no-op merge) ship.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("torchvision")

    from hal_sleep_wake.config import HyperParams
    from hal_sleep_wake.model import build_model
    from hal_sleep_wake.sleep import sleep_phase

    torch.manual_seed(0)
    hp = HyperParams(lora_rank=2, lora_alpha=4, device="cpu")
    model, lora_params = build_model(hp, num_classes=10)
    model.eval()

    # Find the fc LoRA-wrapped Linear (base_layer.weight is 2D).
    target = None
    for _name, mod in model.named_modules():
        if (hasattr(mod, "lora_A") and hasattr(mod, "base_layer")
                and mod.base_layer.weight.ndim == 2):
            target = mod
            break
    assert target is not None, "could not find LoRA-wrapped fc layer"

    # Give lora_B nonzero values so the delta is observable.
    torch.nn.init.normal_(target.lora_B["default"].weight, mean=0.0, std=0.1)

    A = target.lora_A["default"].weight.detach().clone()   # (r, in)
    B = target.lora_B["default"].weight.detach().clone()   # (out, r)
    scaling = float(target.scaling["default"])             # alpha / r
    base_before = target.base_layer.weight.detach().clone()

    scale = 0.5
    expected_delta = scale * scaling * (B @ A)

    # Populate optimizer state so we can verify sleep wipes it.
    opt = torch.optim.SGD(lora_params, lr=1e-2)
    for p in lora_params:
        p.grad = torch.zeros_like(p)
    opt.step()
    assert len(opt.state) > 0

    merged = sleep_phase(model, optimizer=opt, scale=scale)
    assert merged >= 1

    actual_delta = target.base_layer.weight.detach() - base_before
    assert torch.allclose(actual_delta, expected_delta, atol=1e-6), (
        f"delta mismatch\n max abs diff: "
        f"{(actual_delta - expected_delta).abs().max().item()}"
    )

    # B re-zeroed after merge.
    assert torch.allclose(
        target.lora_B["default"].weight,
        torch.zeros_like(target.lora_B["default"].weight),
    ), "lora_B should be zero after sleep"

    # Optimizer state wiped.
    assert len(opt.state) == 0, "optimizer state must be cleared after sleep"

    # peft's merged_adapters list must be cleared so the next forward
    # re-applies the (zero) delta — otherwise future wake steps are no-ops.
    assert "default" not in target.merged_adapters, (
        "merged_adapters still contains 'default' — next wake step will be a no-op"
    )


def test_post_sleep_wake_actually_updates_lora_params():
    """After sleep, another wake step must move lora_A (guards against B2).

    If sleep_phase leaves peft's ``merged_adapters`` set, peft's forward
    skips the LoRA branch and A's gradient is zero — the parameter never
    moves. This test catches that regression.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("torchvision")

    from hal_sleep_wake.config import HyperParams
    from hal_sleep_wake.model import build_model
    from hal_sleep_wake.sleep import sleep_phase
    from hal_sleep_wake.wake import wake_step

    torch.manual_seed(0)
    hp = HyperParams(lora_rank=2, lora_alpha=4, device="cpu")
    model, lora_params = build_model(hp, num_classes=10)
    opt = torch.optim.SGD(lora_params, lr=1e-1)
    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 10, (4,))

    # Pre-sleep wake step so lora_B becomes nonzero before we consolidate.
    wake_step(model, (x, y), opt, torch.device("cpu"))
    sleep_phase(model, optimizer=opt, scale=1.0)

    a_before = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if "lora_A" in name
    }
    wake_step(model, (x, y), opt, torch.device("cpu"))

    moved = any(
        not torch.allclose(p.detach(), a_before[name])
        for name, p in model.named_parameters()
        if "lora_A" in name
    )
    assert moved, "post-sleep wake did not move any lora_A — merged_adapters bug"


def test_eval_script_parses_produced_json(tmp_path: Path):
    """Round-trip: synthesize a results JSON, then run eval.py against it."""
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
    assert result.returncode == 0, (
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    assert "accuracy matrix" in result.stdout
    assert "forgetting rate" in result.stdout
