"""Hyperparameter dataclass for the Phase I continual-learning scaffold."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HyperParams:
    """Single source of truth for MVP hyperparameters.

    Sleep merge formula: ``W' = W + (alpha / r) * B @ A`` (per task).
    ``sleep_scale`` (``s``) multiplies that delta as an extra safety knob,
    so effective merge is ``W' = W + s * (alpha / r) * B @ A``.
    """

    # Task schedule (Phase I: CIFAR-10 then CIFAR-100).
    tasks: tuple[str, ...] = ("cifar10", "cifar100")
    num_classes_per_task: tuple[int, ...] = (10, 100)

    # Training.
    epochs_per_task: int = 1
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0

    # L2 LoRA adapter.
    lora_rank: int = 4
    lora_alpha: int = 8
    lora_target_modules: tuple[str, ...] = ("conv1", "conv2", "fc")

    # Sleep / wake cadence.
    sleep_every_n_tasks: int = 1  # fire sleep at the end of every task
    sleep_scale: float = 1.0  # extra scalar on the merged delta

    # L1 working-memory buffer.
    buffer_capacity: int = 256

    # Runtime.
    device: str = "cpu"
    seed: int = 0

    # Misc.
    extra: dict[str, float] = field(default_factory=dict)

    def plan(self) -> str:
        """Return a compact plan string (used by --dry-run)."""
        lines = [
            "HAL sleep-wake | Phase I MVP plan",
            f"  tasks                 : {list(self.tasks)}",
            f"  classes per task      : {list(self.num_classes_per_task)}",
            f"  epochs per task       : {self.epochs_per_task}",
            f"  batch size            : {self.batch_size}",
            f"  lr / weight decay     : {self.lr} / {self.weight_decay}",
            f"  LoRA rank / alpha     : {self.lora_rank} / {self.lora_alpha}",
            f"  LoRA targets          : {list(self.lora_target_modules)}",
            f"  sleep cadence         : every {self.sleep_every_n_tasks} task(s)",
            f"  sleep merge scale (s) : {self.sleep_scale}",
            f"  L1 buffer capacity    : {self.buffer_capacity}",
            f"  device                : {self.device}",
            f"  seed                  : {self.seed}",
        ]
        return "\n".join(lines)
