"""Model + LoRA wiring tests. CPU-only, no dataset download."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("torchvision")

from hal_sleep_wake.config import HyperParams  # noqa: E402
from hal_sleep_wake.model import build_model, count_trainable  # noqa: E402


@pytest.fixture(scope="module")
def tiny_hp() -> HyperParams:
    # Shrink the LoRA rank so the module imports + builds quickly on CPU.
    return HyperParams(
        tasks=("cifar10",),
        num_classes_per_task=(10,),
        lora_rank=2,
        lora_alpha=4,
        device="cpu",
        seed=0,
    )


def test_build_model_only_lora_is_trainable(tiny_hp: HyperParams):
    model, lora_params = build_model(tiny_hp, num_classes=10)
    # Everything trainable must be a LoRA parameter.
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable_names, "no trainable parameters found — LoRA wiring broken"
    for n in trainable_names:
        assert "lora_" in n, f"non-LoRA param is trainable: {n}"

    # And the separately-returned lora_params must match that set exactly
    # (both contain the same tensor objects).
    lora_ids = {id(p) for p in lora_params}
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert lora_ids == trainable_ids


def test_build_model_forward_shape(tiny_hp: HyperParams):
    model, _ = build_model(tiny_hp, num_classes=10)
    model.eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 10)


def test_trainable_count_is_small(tiny_hp: HyperParams):
    """LoRA adds few params compared to ResNet-18 base (~11M)."""
    model, _ = build_model(tiny_hp, num_classes=10)
    trainable = count_trainable(model)
    # We expect at most a few hundred thousand trainable LoRA params.
    assert 0 < trainable < 2_000_000, f"unexpectedly high trainable count: {trainable}"
