"""ResNet-18 backbone (L3) + LoRA injection (L2).

Keeps ResNet-18 base weights frozen; only LoRA-A/B parameters are trainable.
We attach LoRA via :mod:`peft` on both ``Conv2d`` layers (``conv1``, ``conv2``
inside ``layer1..layer4``) and the final ``fc`` classifier. peft >= 0.10
supports Conv2d LoRA targets out of the box; the smoke tests assert that
only LoRA params are trainable regardless of backbone.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from torchvision.models import resnet18

from .config import HyperParams


def build_backbone(num_classes: int) -> nn.Module:
    """Return a fresh (randomly initialized) ResNet-18 with a sized head."""
    m = resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def _freeze(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad_(False)


def attach_lora(
    model: nn.Module,
    r: int,
    alpha: int,
    target_modules: Iterable[str] = ("conv1", "conv2", "fc"),
) -> tuple[PeftModel, list[nn.Parameter]]:
    """Attach LoRA adapters to ``model``; return ``(peft_model, lora_params)``.

    All non-LoRA parameters are frozen. The caller is expected to only pass
    ``lora_params`` to the optimizer. The backbone base weights remain the
    long-term substrate (L3); only LoRA deltas (L2) learn per task.
    """
    _freeze(model)
    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=list(target_modules),
    )
    peft_model = get_peft_model(model, cfg)
    lora_params = [p for n, p in peft_model.named_parameters() if "lora_" in n]
    # Authoritative final requires_grad state: LoRA tensors train, everything
    # else is frozen. peft may leave non-LoRA trainable in edge cases; this
    # loop enforces the contract regardless.
    for n, p in peft_model.named_parameters():
        p.requires_grad_("lora_" in n)
    return peft_model, lora_params


def build_model(hp: HyperParams, num_classes: int) -> tuple[PeftModel, list[nn.Parameter]]:
    """Convenience: backbone + LoRA in one call."""
    backbone = build_backbone(num_classes=num_classes)
    return attach_lora(
        backbone,
        r=hp.lora_rank,
        alpha=hp.lora_alpha,
        target_modules=hp.lora_target_modules,
    )


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
