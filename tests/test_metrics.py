import random

import pytest
from nltk.metrics import segmentation as nltk_seg

from storyfinder import metrics


def test_segment_ids():
    assert metrics.segment_ids([2], 4) == [0, 0, 1, 1]
    assert metrics.segment_ids([], 3) == [0, 0, 0]


def test_boundaries_out_of_range_are_rejected():
    with pytest.raises(ValueError):
        metrics.segment_ids([0], 4)
    with pytest.raises(ValueError):
        metrics.segment_ids([4], 4)


def test_perfect_prediction():
    gold = [3, 7]
    assert metrics.pk(gold, gold, 10) == 0
    assert metrics.window_diff(gold, gold, 10) == 0
    assert metrics.boundary_score(gold, gold, 10).f1 == 1


def test_pk_by_hand():
    # n=6, gold boundary at 3, nothing predicted, k=2.
    # Windows (i, i+2): (0,2) same/same, (1,3) differ/same, (2,4) differ/same, (3,5) same/same.
    assert metrics.pk([3], [], 6, k=2) == pytest.approx(2 / 4)


def test_window_diff_by_hand():
    # n=6, gold [3], pred [2, 3], k=2. Boundary counts inside each window:
    # (0,2): gold 0, pred 1. (1,3): 1, 2. (2,4): 1, 1. (3,5): 0, 0. Two windows disagree.
    assert metrics.window_diff([3], [2, 3], 6, k=2) == pytest.approx(2 / 4)


def test_boundary_tolerance():
    exact = metrics.boundary_score([5, 10], [6, 10], 20, tolerance=0)
    assert (exact.matched, exact.precision, exact.recall) == (1, 0.5, 0.5)
    near = metrics.boundary_score([5, 10], [6, 10], 20, tolerance=1)
    assert near.f1 == 1


def test_one_gold_boundary_cannot_be_matched_twice():
    s = metrics.boundary_score([5], [4, 5, 6], 20, tolerance=1)
    assert s.matched == 1
    assert s.precision == pytest.approx(1 / 3)


def test_nothing_predicted():
    s = metrics.boundary_score([5], [], 20, tolerance=1)
    assert (s.precision, s.recall, s.f1) == (0, 0, 0)


def _as_string(boundaries, n):
    """NLTK takes one character per gap between units: n - 1 of them for n sentences.

    Passing n characters would add a gap after the last sentence, and with it one extra,
    shorter window at the end.
    """
    return "".join("1" if i + 1 in boundaries else "0" for i in range(n - 1))


def test_agrees_with_nltk_on_random_segmentations():
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(8, 60)
        gold = sorted(rng.sample(range(1, n), rng.randint(1, 5)))
        pred = sorted(rng.sample(range(1, n), rng.randint(0, 6)))
        k = rng.randint(2, max(2, n // 4))
        g, p = _as_string(gold, n), _as_string(pred, n)
        assert metrics.pk(gold, pred, n, k) == pytest.approx(nltk_seg.pk(g, p, k=k))
        assert metrics.window_diff(gold, pred, n, k) == pytest.approx(nltk_seg.windowdiff(g, p, k))
