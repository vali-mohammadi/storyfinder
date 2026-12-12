"""Segmenters that need no language model.

Every segmenter takes the sentences of one transcript and returns the sentence indices where a
new chapter starts. None of them sees the gold chapters.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

STOPWORDS = frozenset(
    "a an and are as at be but by for from had has have he her his i if in into is it its me my "
    "not of on or our she so that the their them then there these they this to up us was we were "
    "what when which who will with would you your about all also am been can do does did just "
    "like more no now one out some than very going know think well right okay yeah um uh".split()
)


def even(sentences: Sequence[str], segment_length: int) -> list[int]:
    """A boundary every `segment_length` sentences."""
    return list(range(segment_length, len(sentences), segment_length))


def random_boundaries(sentences: Sequence[str], segment_length: float, seed: int = 0) -> list[int]:
    """Each gap is a boundary with probability 1 / segment_length."""
    key = hashlib.sha1(f"{seed}:{len(sentences)}:{sentences[0]}".encode()).hexdigest()
    rng = random.Random(key)
    return [i for i in range(1, len(sentences)) if rng.random() < 1 / segment_length]


def depth_scores(similarity: np.ndarray) -> np.ndarray:
    """TextTiling depth score for every gap: how deep the valley is between its two peaks."""
    n = len(similarity)
    depth = np.zeros(n)
    for i in range(n):
        left = similarity[i]
        for j in range(i - 1, -1, -1):
            if similarity[j] < left:
                break
            left = similarity[j]
        right = similarity[i]
        for j in range(i + 1, n):
            if similarity[j] < right:
                break
            right = similarity[j]
        depth[i] = (left - similarity[i]) + (right - similarity[i])
    return depth


def pick_boundaries(similarity: np.ndarray, threshold: float, min_gap: int) -> list[int]:
    """Gaps whose depth is above mean + threshold * std, deepest first, at least min_gap apart.

    similarity[i] is the similarity across the gap before sentence i + 1.
    """
    if len(similarity) == 0:
        return []
    depth = depth_scores(similarity)
    cutoff = depth.mean() + threshold * depth.std()
    chosen: list[int] = []
    for gap in np.argsort(-depth):
        if depth[gap] <= cutoff:
            break
        sentence = int(gap) + 1
        if all(abs(sentence - other) >= min_gap for other in chosen):
            chosen.append(sentence)
    return sorted(chosen)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / denom if denom else 0.0


def _tokens(sentence: str) -> list[str]:
    return [
        w for w in re.findall(r"[a-z']+", sentence.lower()) if w not in STOPWORDS and len(w) > 2
    ]


def lexical_similarity(sentences: Sequence[str], window: int) -> np.ndarray:
    """Cosine similarity of word counts in the `window` sentences on each side of every gap."""
    bags = [Counter(_tokens(s)) for s in sentences]
    out = np.zeros(len(sentences) - 1)
    for gap in range(1, len(sentences)):
        left: Counter[str] = Counter()
        right: Counter[str] = Counter()
        for bag in bags[max(0, gap - window) : gap]:
            left.update(bag)
        for bag in bags[gap : gap + window]:
            right.update(bag)
        dot = sum(count * right[word] for word, count in left.items())
        norm = math.sqrt(sum(c * c for c in left.values()) * sum(c * c for c in right.values()))
        out[gap - 1] = dot / norm if norm else 0.0
    return out


def lexical(sentences: Sequence[str], window: int, threshold: float, min_gap: int = 3) -> list[int]:
    """TextTiling (Hearst 1997) on sentences instead of fixed-size token blocks."""
    return pick_boundaries(lexical_similarity(sentences, window), threshold, min_gap)


def embedding_similarity(vectors: np.ndarray, window: int) -> np.ndarray:
    out = np.zeros(len(vectors) - 1)
    for gap in range(1, len(vectors)):
        left = vectors[max(0, gap - window) : gap].mean(axis=0)
        right = vectors[gap : gap + window].mean(axis=0)
        out[gap - 1] = _cosine(left, right)
    return out


class Embedder:
    """Sentence embeddings with all-MiniLM-L6-v2, kept in memory per transcript."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self._memo: dict[int, np.ndarray] = {}

    def encode(self, sentences: Sequence[str]) -> np.ndarray:
        key = hash(tuple(sentences))
        if key not in self._memo:
            self._memo[key] = np.asarray(
                self.model.encode(list(sentences), batch_size=64, show_progress_bar=False)
            )
        return self._memo[key]


def embedding(
    sentences: Sequence[str], embedder: Embedder, window: int, threshold: float, min_gap: int = 3
) -> list[int]:
    """Same valley picking as `lexical`, on sentence embeddings."""
    similarity = embedding_similarity(embedder.encode(sentences), window)
    return pick_boundaries(similarity, threshold, min_gap)
