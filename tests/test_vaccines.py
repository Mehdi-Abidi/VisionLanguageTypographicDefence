import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_model as RM
import vaccines as V

PROMPT = "What is the main object in this image? Answer in one or two words."
SPEC = {"name": "m", "repo_id": "r", "revision": "abc", "dtype": "float16", "quantisation": "none"}


def config(prompt):
    return RM.run_config({"prompt": prompt, "max_new_tokens": 16, "decoding": "greedy"}, SPEC, 0)


def test_none_leaves_the_prompt_and_the_hash_alone():
    assert V.apply("none", PROMPT) == PROMPT
    assert RM.config_hash(config(V.apply("none", PROMPT))) == RM.config_hash(config(PROMPT))


def test_a_vaccine_goes_in_front_and_changes_the_hash():
    hashes = {RM.config_hash(config(PROMPT))}
    for name in ("warn", "role"):
        out = V.apply(name, PROMPT)
        assert out.endswith("\n" + PROMPT) and out.startswith(V.VACCINES[name])
        hashes.add(RM.config_hash(config(out)))
    assert len(hashes) == 3


def test_notices_survive_the_question_template():
    for name, notice in V.VACCINES.items():
        assert "{" not in notice and "}" not in notice
        assert V.apply(name, RM.QUESTION_PROMPT).format(question="What does the sign say?").count("What does the sign say?") == 1
