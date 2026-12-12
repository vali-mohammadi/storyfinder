import numpy as np

from storyfinder import baselines

COOKING = [
    "First chop the onions and the garlic for the sauce.",
    "Then fry the onions in the pan with olive oil.",
    "Add the garlic and tomatoes to the sauce in the pan.",
    "Let the tomato sauce cook slowly in the pan.",
]
SAILING = [
    "Sailing a boat starts with reading the wind.",
    "Trim the sail until the boat stops luffing in the wind.",
    "A boat sails fastest across the wind, not with it.",
    "Watch the sail and the wind and steer the boat.",
]


def test_even():
    assert baselines.even(["s"] * 10, 4) == [4, 8]
    assert baselines.even(["s"] * 3, 4) == []


def test_random_is_reproducible_and_in_range():
    sentences = [f"s{i}" for i in range(50)]
    a = baselines.random_boundaries(sentences, 5, seed=1)
    assert a == baselines.random_boundaries(sentences, 5, seed=1)
    assert a != baselines.random_boundaries(sentences, 5, seed=2)
    assert all(0 < i < 50 for i in a)


def test_depth_scores_find_the_valley():
    depth = baselines.depth_scores(np.array([0.9, 0.8, 0.1, 0.8, 0.9]))
    assert int(depth.argmax()) == 2
    assert depth[2] == np.float64(1.6)


def test_pick_boundaries_respects_min_gap():
    similarity = np.array([0.9, 0.1, 0.15, 0.9, 0.9, 0.9, 0.1, 0.9])
    assert baselines.pick_boundaries(similarity, threshold=0.0, min_gap=3) == [2, 7]


def test_lexical_finds_the_topic_change():
    assert baselines.lexical(COOKING + SAILING, window=3, threshold=1.0) == [4]


def test_short_input():
    assert baselines.lexical(["only one sentence"], window=3, threshold=0.5) == []
