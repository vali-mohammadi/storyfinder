from storyfinder import data
from storyfinder.cli import split_sentences


def make(video_id, n=50, boundaries=(10, 20, 30)):
    return data.Transcript(video_id, tuple("s" for _ in range(n)), boundaries, (), "single")


def test_parse_boundaries():
    assert data.parse_boundaries("|=0010010") == (2, 5)
    assert data.parse_boundaries("|=1000") == ()  # index 0 is never a boundary


def test_split_is_stable_and_disjoint():
    transcripts = [make(f"v{i}") for i in range(100)]
    dev, test = data.split(transcripts)
    _, test2 = data.split(list(reversed(transcripts)))
    assert [t.video_id for t in test] == [t.video_id for t in test2]
    assert len(test) == data.TEST_SIZE and len(dev) == 40
    assert not {t.video_id for t in dev} & {t.video_id for t in test}


def test_split_leaves_out_short_transcripts():
    dev, test = data.split(
        [make("short", n=10, boundaries=(2, 4, 6)), make("few", boundaries=(5,))]
    )
    assert dev == [] and test == []


def test_split_sentences():
    assert split_sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]
    lines = "\n".join(f"line {i}" for i in range(8))
    assert len(split_sentences(lines)) == 8
