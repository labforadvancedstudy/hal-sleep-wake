"""Smoke tests for the L1 working-memory buffer."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")  # skips the module if torch is unavailable

from hal_sleep_wake.memory import TaskBatchBuffer  # noqa: E402


def test_buffer_rejects_zero_capacity():
    with pytest.raises(ValueError):
        TaskBatchBuffer(capacity=0)


def test_buffer_stores_and_samples():
    buf = TaskBatchBuffer(capacity=32)
    xs = torch.randn(8, 3, 4, 4)
    ys = torch.arange(8)
    buf.add_batch(xs, ys, task_id=0)
    assert len(buf) == 8

    sx, sy, stid = buf.sample(4, generator=torch.Generator().manual_seed(0))
    assert sx.shape == (4, 3, 4, 4)
    assert sy.shape == (4,)
    assert stid.shape == (4,)
    assert (stid == 0).all()


def test_buffer_respects_capacity():
    buf = TaskBatchBuffer(capacity=4)
    xs = torch.randn(8, 2)
    ys = torch.arange(8)
    buf.add_batch(xs, ys, task_id=1)
    assert len(buf) == 4  # FIFO drop


def test_buffer_shape_validation():
    buf = TaskBatchBuffer(capacity=4)
    xs = torch.randn(2, 3)
    ys = torch.arange(3)
    with pytest.raises(ValueError):
        buf.add_batch(xs, ys, task_id=0)


def test_buffer_clear():
    buf = TaskBatchBuffer(capacity=4)
    buf.add_batch(torch.zeros(2, 2), torch.zeros(2, dtype=torch.long), task_id=0)
    buf.clear()
    assert len(buf) == 0
    with pytest.raises(RuntimeError):
        buf.sample(1)


def test_buffer_mixes_multiple_task_ids():
    """Replay's whole point: draw across tasks, not just the current one."""
    buf = TaskBatchBuffer(capacity=32)
    buf.add_batch(torch.zeros(8, 3, 4, 4), torch.zeros(8, dtype=torch.long), task_id=0)
    buf.add_batch(torch.ones(8, 3, 4, 4), torch.ones(8, dtype=torch.long), task_id=1)
    # Sample the whole buffer; both task IDs must appear.
    _xs, _ys, tids = buf.sample(16, generator=torch.Generator().manual_seed(0))
    assert set(tids.tolist()) == {0, 1}
