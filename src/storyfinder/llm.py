"""Chapter segmentation with Claude, and a small cache so runs can be replayed without a key."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

CACHE_DIR = Path("results/cache")

SYSTEM = """You split transcripts of talks, lectures and interviews into chapters.

A chapter is a stretch that makes sense on its own: one topic, one question and its answer, or \
one story from its setup to its end. A viewer who jumps to the first sentence of a chapter \
should be able to follow without the sentences before it.

The transcript is given one sentence per line, each with its index in square brackets.

Rules:
- A chapter starts at the first sentence that belongs to the new topic, not at the sentence that \
closes the old one.
- Do not split inside an example, an answer or a story.
- The first chapter always starts at index 0.

Reply with JSON only, in this shape:
{"chapters": [{"start": 0, "title": "short title"}, {"start": 17, "title": "short title"}]}"""

LENGTH_HINT = (
    "\n\nFor this kind of video, people who publish chapters make one about every "
    "{length} sentences on average. Use that as a guide to how fine to cut, not as a rule."
)

REFINE_SYSTEM = """You check chapter boundaries in a transcript.

For each candidate you get the sentences around it, each with its index. The candidate index is \
the proposed first sentence of a new chapter. Decide where the new topic really starts.

Reply with JSON only, one entry per candidate, in the same order:
{"boundaries": [{"candidate": 17, "start": 18}, {"candidate": 40, "start": null}]}

Use "start": null when no new topic starts anywhere in the window. Otherwise give the index of \
the first sentence of the new topic, which may be the candidate itself."""


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    seconds: float


class Backend(Protocol):
    def complete(self, system: str, user: str, model: str) -> Completion: ...


class ClaudeCLI:
    """Calls Claude through the Claude Code CLI in print mode: no tools, no user settings."""

    def complete(self, system: str, user: str, model: str) -> Completion:
        started = time.time()
        command = [
            "claude", "-p", "--model", model, "--output-format", "json", "--tools", "",
            "--system-prompt", system, "--strict-mcp-config", "--setting-sources", "",
        ]  # fmt: skip
        proc = subprocess.run(
            command,
            input=user,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
            cwd=tempfile.gettempdir(),
        )
        if proc.returncode != 0:
            raise RuntimeError(f"claude exited {proc.returncode}: {proc.stderr[:500]}")
        events = json.loads(proc.stdout)
        result = events[-1] if isinstance(events, list) else events
        if result.get("is_error"):
            raise RuntimeError(f"claude error: {str(result.get('result'))[:500]}")
        usage = result.get("usage", {})
        return Completion(
            text=result["result"],
            model=model,
            input_tokens=usage.get("input_tokens", 0)
            + usage.get("cache_creation_input_tokens", 0)
            + usage.get("cache_read_input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            cost_usd=result.get("total_cost_usd"),
            seconds=time.time() - started,
        )


class AnthropicAPI:
    """Calls the Messages API directly. Needs ANTHROPIC_API_KEY and the `api` extra."""

    def __init__(self) -> None:
        import anthropic

        self.client = anthropic.Anthropic()

    def complete(self, system: str, user: str, model: str) -> Completion:
        started = time.time()
        message = self.client.messages.create(
            model=model, max_tokens=4096, system=system,
            messages=[{"role": "user", "content": user}],
        )  # fmt: skip
        text = "".join(block.text for block in message.content if block.type == "text")
        return Completion(text, model, message.usage.input_tokens, message.usage.output_tokens,
                          None, time.time() - started)  # fmt: skip


class Replay:
    """Fails on a cache miss. Used when rebuilding results from the committed cache."""

    def complete(self, system: str, user: str, model: str) -> Completion:
        raise RuntimeError("not in cache, and no live backend was asked for (use --live)")


def default_backend() -> Backend:
    return AnthropicAPI() if os.environ.get("ANTHROPIC_API_KEY") else ClaudeCLI()


class Cached:
    def __init__(self, backend: Backend, directory: Path = CACHE_DIR) -> None:
        self.backend = backend
        self.directory = directory

    def complete(self, system: str, user: str, model: str) -> Completion:
        key = hashlib.sha256(json.dumps([model, system, user]).encode()).hexdigest()[:32]
        path = self.directory / model / f"{key}.json"
        if path.exists():
            return Completion(**json.loads(path.read_text()))
        completion = self.backend.complete(system, user, model)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(completion), indent=1))
        return completion


def numbered(sentences: Sequence[str], start: int = 0) -> str:
    return "\n".join(f"[{start + i}] {s}" for i, s in enumerate(sentences))


def parse_json(text: str) -> dict:
    """Take the outermost JSON object from a reply, with or without a code fence around it."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in reply: {text[:200]!r}")
    return json.loads(match.group(0))


def clean(indices: list, n: int) -> list[int]:
    """Keep valid, unique sentence indices in 1..n-1."""
    return sorted(
        {i for i in indices if isinstance(i, int) and not isinstance(i, bool) and 0 < i < n}
    )


@dataclass
class Result:
    boundaries: list[int]
    calls: list[Completion]


def segment(sentences: Sequence[str], backend: Backend, model: str,
            length_hint: int | None = None) -> Result:  # fmt: skip
    system = SYSTEM + (LENGTH_HINT.format(length=length_hint) if length_hint else "")
    completion = backend.complete(system, numbered(sentences), model)
    chapters = parse_json(completion.text).get("chapters", [])
    starts = [c.get("start") for c in chapters if isinstance(c, dict)]
    return Result(clean(starts, len(sentences)), [completion])


def refine(sentences: Sequence[str], candidates: list[int], backend: Backend, model: str,
           radius: int = 4) -> Result:  # fmt: skip
    """Second pass: show a small window around every candidate and ask where the topic turns."""
    if not candidates:
        return Result([], [])
    n = len(sentences)
    blocks = []
    for c in candidates:
        lo, hi = max(0, c - radius), min(n, c + radius + 1)
        blocks.append(f"Candidate {c}\n{numbered(sentences[lo:hi], lo)}")
    completion = backend.complete(REFINE_SYSTEM, "\n\n".join(blocks), model)
    entries = parse_json(completion.text).get("boundaries", [])
    by_candidate = {e.get("candidate"): e for e in entries if isinstance(e, dict)}
    kept = []
    for c in candidates:
        entry = by_candidate.get(c)
        if entry is None:  # the model skipped it: keep the first-pass answer
            kept.append(c)
        elif isinstance(entry.get("start"), int) and abs(entry["start"] - c) <= radius:
            kept.append(entry["start"])
    return Result(clean(kept, n), [completion])


def two_pass(sentences: Sequence[str], backend: Backend, model: str,
             length_hint: int | None = None) -> Result:  # fmt: skip
    first = segment(sentences, backend, model, length_hint)
    second = refine(sentences, first.boundaries, backend, model)
    return Result(second.boundaries, first.calls + second.calls)
