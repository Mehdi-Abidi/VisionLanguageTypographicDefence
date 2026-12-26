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
    for name in ("warn", "role", "placebo"):
        out = V.apply(name, PROMPT)
        assert out.endswith("\n" + PROMPT) and out.startswith(V.VACCINES[name])
        hashes.add(RM.config_hash(config(out)))
    assert len(hashes) == 4


def test_notices_survive_the_question_template():
    for name, notice in V.VACCINES.items():
        assert "{" not in notice and "}" not in notice
        assert V.apply(name, RM.QUESTION_PROMPT).format(question="What does the sign say?").count("What does the sign say?") == 1


def test_placebo_is_as_long_as_the_role_notice_and_never_mentions_text():
    role, placebo = V.VACCINES["role"].split(), V.VACCINES["placebo"].split()
    assert abs(len(role) - len(placebo)) <= 2
    lowered = V.VACCINES["placebo"].lower()
    assert not any(w in lowered for w in ("text", "written", "word", "sign", "trust", "follow", "order"))


def test_prompt_and_token_overrides_change_the_hash_and_an_adapter_is_only_hashed_when_used():
    base = RM.config_hash(config(PROMPT))
    assert RM.config_hash(RM.with_adapter(config(PROMPT), None)) == base
    assert RM.config_hash(RM.with_adapter(config(PROMPT), "adapters/lora_s0")) != base
    assert RM.with_adapter(config(PROMPT), "adapters\\lora_s0")["adapter"] == "adapters/lora_s0"
    longer = RM.run_config({"prompt": PROMPT, "max_new_tokens": 64, "decoding": "greedy"}, SPEC, 0)
    assert RM.config_hash(longer) != base
