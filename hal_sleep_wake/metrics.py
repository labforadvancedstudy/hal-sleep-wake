"""Continual-learning metrics.

The MVP tracks a standard **accuracy matrix** ``A[i, j]`` = accuracy on
task ``i`` measured after the model has finished training task ``j``
(where ``j >= i``). From that matrix we derive:

- ``avg_accuracy`` — mean of the last column (``A[i, T-1]`` for all ``i``).
- ``forgetting_rate`` — mean of ``max_j(A[i, j]) - A[i, T-1]`` across
  ``i < T-1`` (the standard "forgetting" measure; higher = more
  catastrophic forgetting).

Both follow the convention used in GEM / AGEM / EWC reports so later PRs
can drop straight into the paper §3.2 comparison table.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class AccuracyMatrix:
    """Row per task, column per evaluation moment (after each task finished)."""

    num_tasks: int
    matrix: list[list[float]] = field(default_factory=list)

    def record_round(self, accs: list[float]) -> None:
        """Append one column of accuracies (length must equal ``num_tasks``)."""
        if len(accs) != self.num_tasks:
            raise ValueError(f"expected {self.num_tasks} accuracies, got {len(accs)}")
        self.matrix.append(list(accs))

    def as_tensor(self) -> torch.Tensor:
        """Shape ``(T_rounds, num_tasks)``. Rows = rounds, cols = tasks."""
        if not self.matrix:
            return torch.zeros(0, self.num_tasks)
        return torch.tensor(self.matrix, dtype=torch.float32)


def average_accuracy(matrix: AccuracyMatrix) -> float:
    """Mean accuracy on all tasks at the final round."""
    if not matrix.matrix:
        return 0.0
    last = matrix.matrix[-1]
    return float(sum(last) / len(last))


def forgetting_rate(matrix: AccuracyMatrix) -> float:
    """Average of max-past-accuracy minus final accuracy over prior tasks.

    Concretely: ``mean_{i < T-1} [ max_{j <= T-1} A[i, j] - A[i, T-1] ]``.
    Returns 0.0 if there are fewer than 2 rounds recorded.
    """
    m = matrix.as_tensor()
    if m.shape[0] < 2:
        return 0.0
    num_rounds = m.shape[0]
    final = m[-1]  # last recorded round
    forget = []
    # Tasks that existed before the last round: task_id in [0, num_rounds-2]
    # (assumes record_round appended once after training task_id).
    for i in range(num_rounds - 1):
        max_past = torch.max(m[:, i]).item()
        forget.append(max_past - float(final[i]))
    if not forget:
        return 0.0
    return float(sum(forget) / len(forget))


@torch.no_grad()
def eval_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    limit_batches: int | None = None,
) -> float:
    """Top-1 accuracy on the provided loader. ``limit_batches`` caps work."""
    model.eval()
    correct = 0
    total = 0
    for bi, (x, y) in enumerate(loader):
        if limit_batches is not None and bi >= limit_batches:
            break
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    if total == 0:
        return 0.0
    return correct / total
