"""Wake phase: train LoRA adapter on the current task's data.

The wake loop mirrors a standard SGD epoch but explicitly: (a) only passes
LoRA parameters to the optimizer, (b) pushes each incoming batch into the
L1 buffer for future replay, and (c) if ``replay_n > 0`` and the buffer
contains samples from *past* batches, concats a random mini-batch drawn
from the buffer into the current batch before the forward pass. Replay
is off by default (``replay_n=0``) so the baseline run is a clean
LoRA-only SGD; turning it on is the Phase I knob for measuring whether
L1 replay alone already reduces forgetting vs the pure-sleep ablation.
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
    buffer: TaskBatchBuffer | None = None,
    replay_n: int = 0,
) -> float:
    """One optimizer step. Returns scalar loss.

    If ``buffer`` is non-empty and ``replay_n > 0``, ``replay_n`` samples
    are drawn and concatenated to the current batch. Replay uses the
    current ``buffer`` contents *before* the caller has pushed the
    current batch — i.e. the first batch of a brand-new task sees only
    older task(s), not itself.
    """
    model.train()
    x, y = batch
    x = x.to(device)
    y = y.to(device)
    if buffer is not None and replay_n > 0 and len(buffer) > 0:
        rx, ry, _rtid = buffer.sample(replay_n)
        x = torch.cat([x, rx.to(device)], dim=0)
        y = torch.cat([y, ry.to(device)], dim=0)
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def wake_epoch(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    task_id: int,
    buffer: TaskBatchBuffer | None = None,
    replay_n: int = 0,
) -> float:
    """Run one wake-phase epoch; return mean per-batch loss."""
    losses: list[float] = []
    for x, y in loader:
        # Sample replay first, then push this batch — so a sample drawn
        # for this step never includes this step's own data.
        losses.append(wake_step(model, (x, y), optimizer, device,
                                buffer=buffer, replay_n=replay_n))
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
    replay_n: int = 0,
) -> list[float]:
    """Full wake phase for one task; return per-epoch mean losses."""
    history: list[float] = []
    for _ in range(epochs):
        history.append(wake_epoch(model, loader, optimizer, device, task_id,
                                  buffer=buffer, replay_n=replay_n))
    return history
