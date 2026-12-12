"""Run segmenters over a split and score them."""

from __future__ import annotations

import itertools
import json
import random
import statistics
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import baselines, llm, metrics
from .data import Transcript

TUNED_PATH = Path("results/tuned.json")
TOLERANCE = 1  # sentences, for the headline boundary F1
RANDOM_SEEDS = 20

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"

WINDOWS = (3, 5, 8, 12, 16, 24)
THRESHOLDS = (-0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)


@dataclass
class Prediction:
    boundaries: list[int]
    calls: list[llm.Completion] = field(default_factory=list)
    failed: bool = False


Segmenter = Callable[[Transcript], Prediction]


def score(t: Transcript, pred: list[int]) -> dict[str, float]:
    gold = list(t.boundaries)
    exact = metrics.boundary_score(gold, pred, t.n, 0)
    near = metrics.boundary_score(gold, pred, t.n, TOLERANCE)
    return {
        "f1": near.f1,
        "precision": near.precision,
        "recall": near.recall,
        "f1_exact": exact.f1,
        "pk": metrics.pk(gold, pred, t.n),
        "window_diff": metrics.window_diff(gold, pred, t.n),
        "n_pred": len(pred),
        "n_gold": len(gold),
    }


def mean_score(transcripts: list[Transcript], segment: Callable[[Transcript], list[int]]) -> float:
    return statistics.fmean(score(t, segment(t))["f1"] for t in transcripts)


def tune(dev: list[Transcript], embedder: baselines.Embedder | None) -> dict:
    """Pick the baseline settings on the dev split. The test split is never read here."""
    lengths = [t.n / (len(t.boundaries) + 1) for t in dev]
    tuned: dict = {"segment_length": round(statistics.median(lengths)), "dev_size": len(dev)}

    def grid(make: Callable[[int, float], Callable[[Transcript], list[int]]]) -> dict:
        best = max(
            itertools.product(WINDOWS, THRESHOLDS), key=lambda wt: mean_score(dev, make(*wt))
        )
        return {
            "window": best[0],
            "threshold": best[1],
            "dev_f1": round(mean_score(dev, make(*best)), 4),
        }

    tuned["lexical"] = grid(lambda w, c: lambda t: baselines.lexical(t.sentences, w, c))
    if embedder:
        tuned["embedding"] = grid(
            lambda w, c: lambda t: baselines.embedding(t.sentences, embedder, w, c)
        )
    return tuned


def build_systems(tuned: dict, backend: llm.Backend | None,
                  embedder: baselines.Embedder | None) -> dict[str, Segmenter]:  # fmt: skip
    length = tuned["segment_length"]
    systems: dict[str, Segmenter] = {
        "even": lambda t: Prediction(baselines.even(t.sentences, length)),
        "lexical": lambda t: Prediction(
            baselines.lexical(
                t.sentences, tuned["lexical"]["window"], tuned["lexical"]["threshold"]
            )
        ),
    }
    if embedder and "embedding" in tuned:
        e = tuned["embedding"]
        systems["embedding"] = lambda t: Prediction(
            baselines.embedding(t.sentences, embedder, e["window"], e["threshold"])
        )
    if backend:

        def wrap(run: Callable[[Transcript], llm.Result]) -> Segmenter:
            def segmenter(t: Transcript) -> Prediction:
                try:
                    result = run(t)
                except (ValueError, json.JSONDecodeError):
                    return Prediction([], failed=True)
                return Prediction(result.boundaries, result.calls)

            return segmenter

        systems["haiku"] = wrap(lambda t: llm.segment(t.sentences, backend, HAIKU))
        systems["sonnet"] = wrap(lambda t: llm.segment(t.sentences, backend, SONNET))
        systems["sonnet-hint"] = wrap(lambda t: llm.segment(t.sentences, backend, SONNET, length))
        systems["sonnet-hint-2pass"] = wrap(
            lambda t: llm.two_pass(t.sentences, backend, SONNET, length)
        )
    return systems


def run_random(transcripts: list[Transcript], length: float) -> list[dict]:
    """Random baseline, averaged over seeds so one lucky draw does not set the floor."""
    rows = []
    for t in transcripts:
        scores = [
            score(t, baselines.random_boundaries(t.sentences, length, seed))
            for seed in range(RANDOM_SEEDS)
        ]
        row = {k: statistics.fmean(s[k] for s in scores) for k in scores[0]}
        rows.append({"system": "random", "video_id": t.video_id, "speakers": t.speakers, **row})
    return rows


def run(
    name: str, segmenter: Segmenter, transcripts: list[Transcript], workers: int = 1
) -> list[dict]:
    with ThreadPoolExecutor(workers) as pool:
        predictions = list(pool.map(segmenter, transcripts))
    rows = []
    for t, p in zip(transcripts, predictions, strict=True):
        rows.append({
            "system": name,
            "video_id": t.video_id,
            "speakers": t.speakers,
            **score(t, p.boundaries),
            "boundaries": p.boundaries,
            "failed": p.failed,
            "calls": len(p.calls),
            "input_tokens": sum(c.input_tokens for c in p.calls),
            "output_tokens": sum(c.output_tokens for c in p.calls),
            "cost_usd": sum(c.cost_usd or 0 for c in p.calls),
            "seconds": sum(c.seconds for c in p.calls),
        })  # fmt: skip
    return rows


def bootstrap_ci(values: list[float], resamples: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def paired_difference(a: list[float], b: list[float], resamples: int = 2000,
                      seed: int = 0) -> tuple[float, float, float]:  # fmt: skip
    """Mean of a - b over the same transcripts, with a 95% bootstrap interval."""
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    lo, hi = bootstrap_ci(diffs, resamples, seed)
    return statistics.fmean(diffs), lo, hi


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    for system in dict.fromkeys(r["system"] for r in rows):
        mine = [r for r in rows if r["system"] == system]
        f1 = [r["f1"] for r in mine]
        lo, hi = bootstrap_ci(f1)
        out.append({
            "system": system,
            "n": len(mine),
            "f1": statistics.fmean(f1),
            "f1_lo": lo,
            "f1_hi": hi,
            "precision": statistics.fmean(r["precision"] for r in mine),
            "recall": statistics.fmean(r["recall"] for r in mine),
            "f1_exact": statistics.fmean(r["f1_exact"] for r in mine),
            "pk": statistics.fmean(r["pk"] for r in mine),
            "window_diff": statistics.fmean(r["window_diff"] for r in mine),
            "pred_per_gold": sum(r["n_pred"] for r in mine) / sum(r["n_gold"] for r in mine),
            "failed": sum(bool(r.get("failed")) for r in mine),
            "cost_usd": statistics.fmean(r.get("cost_usd", 0) for r in mine),
            "seconds": statistics.fmean(r.get("seconds", 0) for r in mine),
        })  # fmt: skip
    return out


def table(summary: list[dict]) -> str:
    lines = [
        "| System | F1 (±1 sentence) | 95% CI | Precision | Recall | Exact F1 | Pk ↓ "
        "| WindowDiff ↓ | Predicted / gold | Cost per transcript | Seconds |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        cost = f"${s['cost_usd']:.3f}" if s["cost_usd"] else "0"
        seconds = f"{s['seconds']:.0f}" if s["seconds"] else "<1"
        lines.append(
            f"| {s['system']} | {s['f1']:.3f} | {s['f1_lo']:.3f} to {s['f1_hi']:.3f} "
            f"| {s['precision']:.3f} | {s['recall']:.3f} | {s['f1_exact']:.3f} | {s['pk']:.3f} "
            f"| {s['window_diff']:.3f} | {s['pred_per_gold']:.2f} | {cost} | {seconds} |"
        )
    return "\n".join(lines)
