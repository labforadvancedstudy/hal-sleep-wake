"""Dataset loaders for Phase I continual-learning scaffold.

CIFAR-10 and CIFAR-100 from torchvision. Kept minimal on purpose — the
MVP only consumes two tasks in sequence. Additional datasets from the
paper §3.1 sequence will land in follow-up PRs.

The loaders here never download data unless explicitly asked; the dry-run
mode in ``scripts/train_cifar10_cifar100.py`` must not hit the network.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader


@dataclass
class TaskDatasets:
    """One (train, test) pair plus the task's label count."""

    name: str
    train: Any  # torch.utils.data.Dataset but torchvision types vary
    test: Any
    num_classes: int


def _cifar_transform() -> Callable[[Any], torch.Tensor]:
    # Kept inline so the module imports without torchvision at import time
    # when only type hints / dataclasses are needed (e.g. dry-run plan).
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2470, 0.2435, 0.2616),
            ),
        ]
    )


def load_cifar10(root: str | Path, *, download: bool = False) -> TaskDatasets:
    from torchvision import datasets

    tfm = _cifar_transform()
    train = datasets.CIFAR10(root=str(root), train=True, transform=tfm, download=download)
    test = datasets.CIFAR10(root=str(root), train=False, transform=tfm, download=download)
    return TaskDatasets(name="cifar10", train=train, test=test, num_classes=10)


def load_cifar100(root: str | Path, *, download: bool = False) -> TaskDatasets:
    from torchvision import datasets

    tfm = _cifar_transform()
    train = datasets.CIFAR100(root=str(root), train=True, transform=tfm, download=download)
    test = datasets.CIFAR100(root=str(root), train=False, transform=tfm, download=download)
    return TaskDatasets(name="cifar100", train=train, test=test, num_classes=100)


_LOADERS: dict[str, Callable[..., TaskDatasets]] = {
    "cifar10": load_cifar10,
    "cifar100": load_cifar100,
}


def load_task(name: str, root: str | Path, *, download: bool = False) -> TaskDatasets:
    """Dispatch to the correct loader by task name."""
    if name not in _LOADERS:
        raise KeyError(f"unknown task '{name}'; known: {sorted(_LOADERS)}")
    return _LOADERS[name](root, download=download)


def make_loaders(
    ds: TaskDatasets,
    *,
    batch_size: int,
    num_workers: int = 0,
    shuffle_train: bool = True,
) -> tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(
        ds.train, batch_size=batch_size, shuffle=shuffle_train, num_workers=num_workers
    )
    test_loader = DataLoader(
        ds.test, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader
