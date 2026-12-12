"""Command line: fetch the data, tune the baselines, run the evaluation, segment a file."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import sys
from pathlib import Path

from . import baselines, data, evaluate, llm

RESULTS = Path("results")


def _embedder(skip: bool) -> baselines.Embedder | None:
    if skip:
        return None
    try:
        return baselines.Embedder()
    except ImportError:
        print("sentence-transformers not installed, skipping the embedding baseline "
              "(install with: uv sync --extra embed)", file=sys.stderr)  # fmt: skip
        return None


def _backend(args: argparse.Namespace) -> llm.Backend | None:
    if args.no_llm:
        return None
    return llm.Cached(llm.default_backend() if args.live else llm.Replay())


def cmd_fetch(args: argparse.Namespace) -> None:
    path = data.fetch()
    dev, test = data.split(data.load(path))
    print(f"{path}: {len(dev)} dev and {len(test)} test transcripts")


def cmd_tune(args: argparse.Namespace) -> None:
    dev, _ = data.split(data.load())
    tuned = evaluate.tune(dev, _embedder(args.no_embedding))
    evaluate.TUNED_PATH.parent.mkdir(exist_ok=True)
    evaluate.TUNED_PATH.write_text(json.dumps(tuned, indent=2) + "\n")
    print(json.dumps(tuned, indent=2))


def cmd_eval(args: argparse.Namespace) -> None:
    dev, test = data.split(data.load())
    transcripts = test if args.split == "test" else dev
    if args.limit:
        transcripts = transcripts[: args.limit]
    tuned = json.loads(evaluate.TUNED_PATH.read_text())
    systems = evaluate.build_systems(tuned, _backend(args), _embedder(args.no_embedding))
    wanted = args.systems.split(",") if args.systems else ["random", *systems]
    rows: list[dict] = []
    for name in wanted:
        if name == "random":
            rows += evaluate.run_random(transcripts, tuned["segment_length"])
        else:
            workers = args.workers if name not in ("even", "lexical", "embedding") else 1
            rows += evaluate.run(name, systems[name], transcripts, workers)
        print(f"done: {name}", file=sys.stderr)
    summary = evaluate.summarise(rows)
    print(evaluate.table(summary))
    if args.save:
        out = RESULTS / args.split
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out / "table.md").write_text(evaluate.table(summary) + "\n")
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (out / "per_transcript.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def split_sentences(text: str) -> list[str]:
    """One sentence per line if the file has lines, else a plain punctuation split."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 5:
        return lines
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def cmd_segment(args: argparse.Namespace) -> None:
    sentences = split_sentences(Path(args.file).read_text())
    hint = None
    if evaluate.TUNED_PATH.exists():
        hint = json.loads(evaluate.TUNED_PATH.read_text())["segment_length"]
    backend = llm.Cached(llm.default_backend())
    result = llm.segment(sentences, backend, args.model, hint)
    starts = [0, *result.boundaries, len(sentences)]
    for a, b in itertools.pairwise(starts):
        print(f"\n--- sentences {a} to {b - 1} ---")
        print(" ".join(sentences[a:b]))


def main() -> None:
    parser = argparse.ArgumentParser(prog="storyfinder", description=__doc__)
    sub = parser.add_subparsers(required=True)

    sub.add_parser("fetch", help="download the data and show the split").set_defaults(
        func=cmd_fetch
    )

    p = sub.add_parser("tune", help="pick baseline settings on the dev split")
    p.add_argument("--no-embedding", action="store_true")
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("eval", help="score every system on a split")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--systems", help="comma separated; default is all")
    p.add_argument("--limit", type=int, help="only the first N transcripts")
    p.add_argument("--live", action="store_true", help="call the model on a cache miss")
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--no-embedding", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--save", action="store_true", help="write results/<split>/")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("segment", help="split one transcript file into chapters with Claude")
    p.add_argument("file")
    p.add_argument("--model", default=evaluate.SONNET)
    p.set_defaults(func=cmd_segment)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
