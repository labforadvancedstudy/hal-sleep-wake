"""Sleep phase: merge LoRA deltas into base weights, then re-init LoRA.

Paper mapping: at end of each task (or after ``sleep_every_n_tasks``),
consolidate the fast weights (L2 LoRA) into the slow weights (L3
backbone) by summing ``W' = W + (alpha/r) * B @ A`` into every target
module's weight tensor, then zero-reset the LoRA tensors so the next
task starts from a clean delta.

``sleep_scale`` is NOT from the paper. It is an ad-hoc scalar knob that
multiplies the LoRA delta during merge (``W' = W + s * (alpha/r) * B @ A``)
so ablations can attenuate the consolidation aggressiveness. Default 1.0
reproduces the paper's unscaled formula.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from peft import PeftModel


def _iter_lora_linear(peft_model: PeftModel):
    """Yield ``(name, module)`` for every LoRA-wrapped layer."""
    for name, mod in peft_model.named_modules():
        # peft LoRA layers have ``lora_A`` / ``lora_B`` as ModuleDicts.
        has_A = hasattr(mod, "lora_A") and isinstance(mod.lora_A, nn.ModuleDict)
        has_B = hasattr(mod, "lora_B") and isinstance(mod.lora_B, nn.ModuleDict)
        if has_A and has_B and len(mod.lora_A) > 0:
            yield name, mod


@torch.no_grad()
def merge_lora_into_base(peft_model: PeftModel, scale: float = 1.0,
                         adapter_name: str = "default") -> int:
    """Merge LoRA deltas into the base weights. Returns # layers merged.

    Uses peft's native ``merge`` on each LoRA layer (which handles the
    Conv2d vs Linear arithmetic for us), with an explicit scale applied
    by temporarily patching the per-adapter ``scaling`` dict. After
    merge, all LoRA A/B tensors are re-initialized (A=Kaiming, B=0) and
    the layer's ``merged_adapters`` list is cleared so peft re-applies
    the (fresh-zero) delta on the next forward — i.e. the next wake
    phase sees ``W_consolidated + 0`` and can learn a new delta from
    scratch without peft believing the adapter is already baked in.
    """
    merged = 0
    for _name, layer in _iter_lora_linear(peft_model):
        if adapter_name not in layer.scaling:
            continue
        original_scaling = layer.scaling[adapter_name]
        layer.scaling[adapter_name] = original_scaling * float(scale)
        try:
            layer.merge(adapter_names=[adapter_name])
        finally:
            # Always restore — never leak the scaled value even if merge raises.
            layer.scaling[adapter_name] = original_scaling
        merged += 1

    # Re-init A to Kaiming-uniform, B to zeros, and clear merged_adapters so
    # peft's forward() re-applies the adapter (now a zero delta) on top of
    # the updated base weight. Without the ``merged_adapters.clear()`` call,
    # subsequent training of A/B would be silently ignored — peft would skip
    # the delta path because it believes the adapter is already merged.
    for _name, layer in _iter_lora_linear(peft_model):
        for key in list(layer.lora_A.keys()):
            nn.init.kaiming_uniform_(layer.lora_A[key].weight, a=5**0.5)
            nn.init.zeros_(layer.lora_B[key].weight)
        if hasattr(layer, "merged_adapters"):
            layer.merged_adapters.clear()
    return merged


def reset_optimizer_state(optimizer: torch.optim.Optimizer) -> None:
    """Wipe optimizer accumulators (momentum, second moments, ...).

    Uses ``state.clear()`` rather than ``state = {}`` so the underlying
    ``defaultdict(dict)`` factory on recent torch versions is preserved.
    """
    optimizer.state.clear()


def sleep_phase(peft_model: PeftModel, optimizer: torch.optim.Optimizer | None = None,
                scale: float = 1.0) -> int:
    """Run a full sleep cycle: merge LoRA -> base, reset LoRA + optimizer."""
    n = merge_lora_into_base(peft_model, scale=scale)
    if optimizer is not None:
        reset_optimizer_state(optimizer)
    return n
