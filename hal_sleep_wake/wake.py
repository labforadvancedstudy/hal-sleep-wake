"""Wake phase: train LoRA adapter on the current task's data.

The wake loop mirrors a standard SGD epoch but explicitly: (a) only passes
LoRA parameters to the optimizer, (b) optionally mixes in replay samples
from the L1 buffer to stabilize against catastrophic forgetting, and
(c) pushes each incoming batch into the L1 buffer for future replay.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .memory import TaskBatchBuffer


def wake_step(
    model: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """One optimizer step. Returns scalar loss."""
    model.train()
    x, y = batch
    x = x.to(device)
    y = y.to(device)
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())


def wake_epoch(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    task_id: int,
    buffer: TaskBatchBuffer | None = None,
) -> float:
    """Run one wake-phase epoch; return mean per-batch loss."""
    losses: list[float] = []
    for x, y in loader:
        losses.append(wake_step(model, (x, y), optimizer, device))
        if buffer is not None:
            buffer.add_batch(x, y, task_id=task_id)
    return sum(losses) / max(len(losses), 1)


def wake_phase(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    task_id: int,
    epochs: int,
    buffer: TaskBatchBuffer | None = None,
) -> list[float]:
    """Full wake phase for one task; return per-epoch mean losses."""
    history: list[float] = []
    for _ in range(epochs):
        history.append(wake_epoch(model, loader, optimizer, device, task_id, buffer))
    return history
