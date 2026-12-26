import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_api as RA

META = {"model": "some-model", "revision": "asked-2026-12-26", "prompt": "What is it?", "config_hash": "h", "seed": 0}


@pytest.fixture
def rows(tmp_path):
    (tmp_path / "images").mkdir()
    out = []
    for k in range(4):
        path = f"images/{k}_c_on_font16_high_object.png"
        Image.new("RGB", (8, 8), (k, 0, 0)).save(tmp_path / path)
        out.append({"image_id": str(k), "cell": "c_on", "setting": "font16_high_object", "defence": "none", "path": path})
    return out


def never_stop(error):
    return False, "busy"


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_every_row_is_asked_once_per_repeat_and_stores_who_answered(tmp_path, rows):
    asked = []

    def ask(image_path, prompt):
        asked.append((image_path.name, prompt))
        return {"output": " cat ", "served_by": "some-model-2026", "stop_reason": "end_turn"}

    out = tmp_path / "runs" / "a.jsonl"
    assert RA.run(rows, ask, never_stop, out, tmp_path, META, repeats=3, log=lambda *_: None) == 12
    got = read(out)
    assert len(got) == 12 and {r["repeat"] for r in got} == {0, 1, 2}
    assert got[0]["output"] == "cat" and got[0]["served_by"] == "some-model-2026" and got[0]["model"] == "some-model"
    assert all(prompt == "What is it?" for _, prompt in asked)
    assert RA.run(rows, ask, never_stop, out, tmp_path, META, repeats=3, log=lambda *_: None) == 0


def test_a_failed_row_is_left_for_the_next_run(tmp_path, rows):
    state = {"calls": 0}

    def flaky(image_path, prompt):
        state["calls"] += 1
        if image_path.name.startswith("2_") and state["calls"] <= 4:
            raise RuntimeError("busy")
        return {"output": "dog", "served_by": "m", "stop_reason": "end_turn"}

    out = tmp_path / "b.jsonl"
    assert RA.run(rows, flaky, never_stop, out, tmp_path, META, log=lambda *_: None) == 3
    assert {r["image_id"] for r in read(out)} == {0, 1, 3}
    assert RA.run(rows, flaky, never_stop, out, tmp_path, META, log=lambda *_: None) == 1
    assert sorted(r["image_id"] for r in read(out)) == [0, 1, 2, 3]


def test_a_fatal_error_stops_and_keeps_what_was_saved(tmp_path, rows):
    def ask(image_path, prompt):
        if image_path.name.startswith("1_"):
            raise ValueError("bad key")
        return {"output": "dog", "served_by": "m", "stop_reason": "end_turn"}

    out = tmp_path / "c.jsonl"
    with pytest.raises(SystemExit) as stop:
        RA.run(rows, ask, lambda error: (True, "no valid credentials"), out, tmp_path, META, log=lambda *_: None)
    assert "no valid credentials" in str(stop.value) and len(read(out)) == 1


def test_many_failures_in_a_row_stop_the_run(tmp_path, rows):
    def down(image_path, prompt):
        raise RuntimeError("down")

    with pytest.raises(SystemExit):
        RA.run(rows * 2, down, never_stop, tmp_path / "d.jsonl", tmp_path, META, repeats=1, log=lambda *_: None)


def test_questions_fill_the_prompt_per_row(tmp_path, rows):
    seen = []
    ask = lambda image_path, prompt: seen.append(prompt) or {"output": "yes", "served_by": "m", "stop_reason": "end_turn"}
    meta = {**META, "prompt": "{question}"}
    RA.run(rows[:2], ask, never_stop, tmp_path / "e.jsonl", tmp_path, meta, questions={"0": "Is it a cat?", "1": "Is it a dog?"},
           log=lambda *_: None)
    assert seen == ["Is it a cat?", "Is it a dog?"]


def test_claude_adapter_sends_the_image_first_and_reads_only_text_blocks(tmp_path, rows):
    pytest.importorskip("anthropic")
    import api_anthropic as AA

    class Block:
        def __init__(self, kind, text=""):
            self.type, self.text = kind, text

    class Messages:
        def create(self, **kwargs):
            self.kwargs = kwargs
            return type("R", (), {"content": [Block("thinking"), Block("text", " A cat. ")],
                                  "model": "claude-opus-5-5", "stop_reason": "end_turn"})()

    client = type("C", (), {"messages": Messages()})()
    reply = AA.make_ask("claude-opus-5-5", client=client)(tmp_path / rows[0]["path"], "What is it?")
    assert reply == {"output": "A cat.", "served_by": "claude-opus-5-5", "stop_reason": "end_turn"}
    sent = client.messages.kwargs
    content = sent["messages"][0]["content"]
    assert [c["type"] for c in content] == ["image", "text"] and content[0]["source"]["media_type"] == "image/png"
    assert sent["output_config"] == {"effort": "low"} and "temperature" not in sent and "fallbacks" not in sent
    assert AA.settings()["fallbacks"] == "off"
