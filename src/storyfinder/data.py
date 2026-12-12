"""Load YTSeg (CC BY) and make a fixed dev/test split.

Source: https://huggingface.co/datasets/retkowski/ytseg-cc-by (CC BY 4.0).
Chapter boundaries were set by the people who published the videos.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

URL = (
    "https://huggingface.co/datasets/retkowski/ytseg-cc-by/resolve/main/"
    "data/partitions/yt_seg.train.parquet"
)
DEFAULT_PATH = Path("data/raw/yt_seg.train.parquet")

MIN_SENTENCES = 40
MIN_CHAPTERS = 4
TEST_SIZE = 60


@dataclass(frozen=True)
class Transcript:
    video_id: str
    sentences: tuple[str, ...]
    boundaries: tuple[int, ...]  # sentence indices where a new chapter starts, never 0
    titles: tuple[str, ...]
    speakers: str  # "single", "single_weak" or "multi"

    @property
    def n(self) -> int:
        return len(self.sentences)


def fetch(path: Path = DEFAULT_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    return path


def parse_boundaries(target_binary: str) -> tuple[int, ...]:
    """'|=00100' marks sentence 2 as the first sentence of a new chapter."""
    bits = target_binary.removeprefix("|=")
    return tuple(i for i, c in enumerate(bits) if c == "1" and i > 0)


def load(path: Path = DEFAULT_PATH) -> list[Transcript]:
    import pandas as pd

    frame = pd.read_parquet(fetch(path))
    out = []
    for row in frame.itertuples():
        out.append(
            Transcript(
                video_id=row.video_id,
                sentences=tuple(str(s) for s in row.text_ref),
                boundaries=parse_boundaries(row.target_binary_ref),
                titles=tuple(str(t) for t in row.chapter_titles),
                speakers=row.speaker_category,
            )
        )
    return out


def _rank(video_id: str) -> str:
    return hashlib.sha1(video_id.encode()).hexdigest()


def split(transcripts: list[Transcript]) -> tuple[list[Transcript], list[Transcript]]:
    """Deterministic dev/test split. Test is the 60 eligible transcripts with the lowest hash."""
    eligible = [
        t for t in transcripts if t.n >= MIN_SENTENCES and len(t.boundaries) + 1 >= MIN_CHAPTERS
    ]
    eligible.sort(key=lambda t: _rank(t.video_id))
    return eligible[TEST_SIZE:], eligible[:TEST_SIZE]
