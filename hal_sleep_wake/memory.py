"""Memory hierarchy for the Phase I MVP.

Vision-stack mapping of paper section 2.3:

- L1 = task-batch buffer (working memory analog): bounded ring buffer of
  recent samples; used to stabilize the wake-phase optimization.
- L2 = LoRA adapter on the backbone (fast weights): see ``model.attach_lora``.
- L3 = backbone base weights (slow weights / long-term substrate): merged
  into via the sleep phase.

Only L1 and helpers for L2/L3 live here. The actual LoRA wrap lives in
``model.py``; the merge routine lives in ``sleep.py``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

import torch


@dataclass
class BufferItem:
    """One (x, y, task_id) sample stored in the L1 buffer."""

    x: torch.Tensor
    y: torch.Tensor
    task_id: int


class TaskBatchBuffer:
    """Bounded FIFO buffer of recent samples across tasks (L1)."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._buf: deque[BufferItem] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._buf)

    def add_batch(self, xs: torch.Tensor, ys: torch.Tensor, task_id: int) -> None:
        if xs.shape[0] != ys.shape[0]:
            raise ValueError("xs and ys must have the same batch size")
        for i in range(xs.shape[0]):
            self._buf.append(BufferItem(x=xs[i].detach().cpu(), y=ys[i].detach().cpu(),
                                        task_id=task_id))

    def sample(self, n: int, generator: torch.Generator | None = None
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(self._buf) == 0:
            raise RuntimeError("buffer is empty")
        n = min(n, len(self._buf))
        idx = torch.randint(0, len(self._buf), (n,), generator=generator).tolist()
        picks = [self._buf[i] for i in idx]
        xs = torch.stack([p.x for p in picks], dim=0)
        ys = torch.stack([p.y for p in picks], dim=0)
        tids = torch.tensor([p.task_id for p in picks], dtype=torch.long)
        return xs, ys, tids

    def items(self) -> Iterable[BufferItem]:
        return iter(self._buf)

    def clear(self) -> None:
        self._buf.clear()
