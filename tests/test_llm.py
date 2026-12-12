import json

import pytest

from storyfinder import llm


class Fake:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def complete(self, system, user, model):
        self.seen.append((system, user, model))
        return llm.Completion(self.replies.pop(0), model, 10, 5, 0.001, 0.1)


SENTENCES = [f"sentence {i}" for i in range(20)]


def test_numbered():
    assert llm.numbered(["a", "b"], start=7) == "[7] a\n[8] b"


def test_parse_json_inside_a_code_fence():
    assert llm.parse_json('```json\n{"chapters": []}\n```') == {"chapters": []}


def test_parse_json_without_json():
    with pytest.raises(ValueError):
        llm.parse_json("I could not do that.")


def test_clean_drops_bad_indices():
    assert llm.clean([0, 5, 5, 20, -1, "7", None, True, 3], 20) == [3, 5]


def test_segment_reads_chapter_starts():
    reply = json.dumps({"chapters": [{"start": 0, "title": "a"}, {"start": 8, "title": "b"}]})
    fake = Fake(reply)
    result = llm.segment(SENTENCES, fake, "m")
    assert result.boundaries == [8]
    assert "[19] sentence 19" in fake.seen[0][1]


def test_length_hint_goes_into_the_system_prompt():
    fake = Fake('{"chapters": []}')
    llm.segment(SENTENCES, fake, "m", length_hint=12)
    assert "every 12 sentences" in fake.seen[0][0]


def test_refine_moves_drops_and_keeps():
    reply = json.dumps({"boundaries": [
        {"candidate": 5, "start": 6},      # moved by one
        {"candidate": 10, "start": None},  # dropped
        {"candidate": 15, "start": 2},     # outside the window it was shown: dropped
    ]})  # fmt: skip
    result = llm.refine(SENTENCES, [5, 10, 15, 18], Fake(reply), "m")
    assert result.boundaries == [6, 18]  # 18 was not answered, so the first pass stands


def test_cache_calls_the_backend_once(tmp_path):
    fake = Fake('{"chapters": []}')
    cached = llm.Cached(fake, tmp_path)
    first = cached.complete("s", "u", "m")
    second = cached.complete("s", "u", "m")
    assert first == second
    assert len(fake.seen) == 1


def test_replay_refuses_to_call_out(tmp_path):
    with pytest.raises(RuntimeError):
        llm.Cached(llm.Replay(), tmp_path).complete("s", "u", "m")
