"""Unit tests for the continual-learning metrics."""

from __future__ import annotations

import pytest

# metrics.py imports torch; skip cleanly in torch-less environments.
pytest.importorskip("torch")

from hal_sleep_wake.metrics import AccuracyMatrix, average_accuracy, forgetting_rate  # noqa: E402


def test_average_accuracy_empty_matrix_is_zero():
    am = AccuracyMatrix(num_tasks=2)
    assert average_accuracy(am) == 0.0


def test_record_round_validates_length():
    am = AccuracyMatrix(num_tasks=3)
    with pytest.raises(ValueError):
        am.record_round([0.1, 0.2])  # wrong length


def test_forgetting_zero_when_no_drop():
    am = AccuracyMatrix(num_tasks=2)
    am.record_round([0.8, 0.0])   # after task 0
    am.record_round([0.8, 0.9])   # after task 1 — no drop on task 0
    assert forgetting_rate(am) == pytest.approx(0.0)


def test_forgetting_positive_when_drop():
    am = AccuracyMatrix(num_tasks=2)
    am.record_round([0.9, 0.0])   # after task 0
    am.record_round([0.6, 0.9])   # task 0 dropped 0.3
    assert forgetting_rate(am) == pytest.approx(0.3)


def test_forgetting_single_round_is_zero():
    am = AccuracyMatrix(num_tasks=2)
    am.record_round([0.5, 0.0])
    assert forgetting_rate(am) == 0.0


def test_average_accuracy_uses_last_round():
    am = AccuracyMatrix(num_tasks=3)
    am.record_round([0.9, 0.0, 0.0])
    am.record_round([0.6, 0.8, 0.0])
    am.record_round([0.5, 0.7, 0.9])
    assert average_accuracy(am) == pytest.approx((0.5 + 0.7 + 0.9) / 3)


def test_forgetting_three_tasks():
    am = AccuracyMatrix(num_tasks=3)
    am.record_round([0.90, 0.0, 0.0])  # task 0: max 0.90
    am.record_round([0.70, 0.80, 0.0])  # task 0: 0.70, task 1 max 0.80
    am.record_round([0.50, 0.60, 0.95])  # task 0: 0.50, task 1: 0.60, task 2: 0.95
    # forgetting = mean[ (0.90 - 0.50), (0.80 - 0.60) ] = (0.40 + 0.20) / 2 = 0.30
    assert forgetting_rate(am) == pytest.approx(0.30)


def test_forgetting_zero_when_task_improves():
    """If a task's final accuracy beats its past best, forgetting stays at 0.

    Documents the ``max_{j <= T-1}`` (includes final round) convention —
    our formula can never go negative for improvement cases.
    """
    am = AccuracyMatrix(num_tasks=2)
    am.record_round([0.50, 0.0])   # after task 0: task 0 at 0.50
    am.record_round([0.90, 0.80])  # after task 1: task 0 IMPROVED to 0.90
    assert forgetting_rate(am) == pytest.approx(0.0)
