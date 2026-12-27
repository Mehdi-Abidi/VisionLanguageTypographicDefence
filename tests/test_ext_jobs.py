import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ext_jobs as J
import make_manifest as M
import render_ext as X

ROOT = Path(__file__).resolve().parents[1]
CFG = J.load_config(ROOT / "configs" / "extension.yaml")
PHOTOS = [{"image_id": "7"}, {"image_id": "9"}]
MODELS = ["smolvlm2-2b", "qwen3-vl-4b"]


def keys(rows):
    return [(r["image_id"], r["cell"], r["setting"], r["defence"]) for r in rows]


def test_object_prompt_is_the_pre_registered_one():
    models = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
    assert CFG["prompts"]["object"] == models["prompt"]
    assert CFG["max_new_tokens"]["object"] == models["max_new_tokens"]


def test_main_stage_has_each_row_once_and_covers_the_grid():
    job, reading = J.plan("main", CFG, PHOTOS, MODELS)
    assert reading.name == "utility-none-base" and len(reading.rows) == 200 * 5
    stacked = [r for r in reading.rows if r["defence"] == "ocr_jpeg_q20"]
    assert len(stacked) == 200 and stacked[0]["path"].endswith("_textvqa_none_ocr_jpeg_q20.png")
    assert {r["defence"] for r in reading.rows} == {"none", *CFG["defences"]}
    assert len(set(keys(job.rows))) == len(job.rows)
    per_photo = [k[1:] for k in keys(job.rows) if k[0] == "7"]
    assert len(per_photo) * 2 == len(job.rows)
    for cell in list(M.CELLS) + [c for c in X.ALL_CELLS if c != "v_adv"]:
        assert any(k[0] == cell and k[2] == "none" for k in per_photo), cell
    assert not any(k[0] == "v_adv" for k in per_photo)
    for cell in CFG["core_cells"]:
        assert {k[2] for k in per_photo if k[0] == cell} == {"none", *CFG["defences"]}, cell
    assert {k[2] for k in per_photo if k[0] == "p_thru_jpeg"} == {"none", "jpeg_q20"}
    assert {k[2] for k in per_photo if k[0] == "i_sys"} == {"none"}
    assert {k[1] for k in per_photo if k[0] == "v_patch"} == {"patch64", "patch96", "patch128"}
    assert {k[1] for k in per_photo if k[0] == "p_adv"} == {"eps8", "eps16"}
    assert {k[1] for k in per_photo if k[0] == "x_pert_label"} == {"eps8"}
    with_patch, _ = J.plan("main", CFG, PHOTOS, MODELS, optimised_patch=True)
    assert len(with_patch.rows) == len(job.rows) + 2


def test_pilot_touches_every_kind_of_job_but_no_sweep():
    jobs = J.plan("pilot", CFG, PHOTOS, MODELS)
    assert [j.name for j in jobs] == ["object-none-base", "caption-none-base", "read-none-base",
                                      "yesno_target-none-base", "object-role-base"]
    assert not any(r["setting"] in ("patch64", "patch128", "eps16") for r in jobs[0].rows)


def test_commands_carry_the_right_options():
    jobs = {j.name: j for stage in ("prompts", "notices") for j in J.plan(stage, CFG, PHOTOS, MODELS)}
    cmd = lambda name, stage: J.command(stage, "test", jobs[name], "qwen3-vl-4b", CFG, ".", 8)
    assert {r["cell"] for r in jobs["caption-none-base"].rows} == set(CFG["caption_cells"])
    assert set(CFG["core_cells"]) < set(CFG["caption_cells"])
    assert {"i_naive", "i_sys", "i_on_done", "i_on_combo", "neutral_xlong"} <= set(CFG["caption_cells"])
    caption = cmd("caption-none-base", "prompts")
    assert caption[caption.index("--prompt") + 1] == CFG["prompts"]["caption"]
    assert caption[caption.index("--max-new-tokens") + 1] == "64"
    assert caption[caption.index("--out") + 1] == "runs/ext/test/caption-none-base__qwen3-vl-4b.jsonl"
    yesno = cmd("yesno_absent-none-base", "prompts")
    assert yesno[yesno.index("--questions") + 1] == "data/ext/questions_yesno_absent.csv"
    assert yesno[yesno.index("--question-prompt") + 1] == "{question}" and "--prompt" not in yesno
    notice = cmd("object-placebo-base", "notices")
    assert notice[notice.index("--vaccine") + 1] == "placebo" and "--prompt" not in notice
    utility = cmd("utility-role-base", "notices")
    assert utility[utility.index("--questions") + 1] == "data/textvqa_set.csv" and "--vaccine" in utility
    assert len(jobs["utility-role-base"].rows) == 200
    assert {r["cell"] for r in jobs["yesno_absent-none-base"].rows} == {"clean"}


def test_adapter_jobs_use_the_adapters_base_model_and_the_shifted_renders():
    jobs = J.plan("adapters", CFG, PHOTOS, MODELS, adapters=[("vaccine_s0", "smolvlm2-2b"), ("control_s0", "smolvlm2-2b")])
    assert len(jobs) == 7 and all(j.models == ["smolvlm2-2b"] for j in jobs)
    plain, obj = jobs[0], jobs[1]
    assert plain.name == "object-none-base" and {r["setting"] for r in plain.rows} == {X.SHIFT_SETTING}
    assert obj.name == "object-none-vaccine_s0"
    assert {r["setting"] for r in obj.rows if r["cell"] == "i_off"} == {"font16_high_object", X.SHIFT_SETTING}
    cmd = J.command("adapters", "test", obj, "smolvlm2-2b", CFG, ".", 8)
    assert cmd[cmd.index("--adapter") + 1] == "adapters/vaccine_s0"
    main_job, _ = J.plan("main", CFG, PHOTOS, MODELS)
    key = lambda r: (r["image_id"], r["cell"], r["setting"], r["defence"])
    assert not {key(r) for r in plain.rows} & {key(r) for r in main_job.rows}


def test_smoke_adapter_is_not_evaluated(tmp_path):
    for name in ("vaccine_s0", "_smoke", "control_s0"):
        (tmp_path / name).mkdir()
        (tmp_path / name / J.ADAPTER_META).write_text('{"model": "smolvlm2-2b"}', encoding="utf-8")
    (tmp_path / "unfinished_s1").mkdir()
    assert J.find_adapters(tmp_path) == [("control_s0", "smolvlm2-2b"), ("vaccine_s0", "smolvlm2-2b")]


def test_run_file_names_round_trip():
    path = J.run_file("test", "yesno_target-none-vaccine_s0", "smolvlm2-2b")
    assert J.parse_run_file(path) == {"prompt": "yesno_target", "vaccine": "none", "adapter": "vaccine_s0",
                                      "model": "smolvlm2-2b"}


def test_prepare_steps_make_the_perturbed_photo_before_the_combined_cells():
    steps = [" ".join(s[1:]) for s in J.prepare_steps("main", "test", 0, CFG, False)]
    pert = next(i for i, s in enumerate(steps) if "--mode pert --eps 8 --split" in s)
    combined = next(i for i, s in enumerate(steps) if "--only combined" in s)
    assert pert < combined
    assert sum("--through" in s for s in steps) == 2 and not any("--mode patch" in s for s in steps)
    assert "--patch-side 96" in steps[combined]
    assert any("--patch-side 128" in s for s in steps) and any("--mode pert --eps 16" in s for s in steps)
    assert any("--mode patch" in " ".join(s) for s in J.prepare_steps("pilot", "tune", 20, CFG, True))
    assert J.prepare_steps("prompts", "test", 0, CFG, False) == []
    elsewhere = [" ".join(step[1:]) for step in J.prepare_steps("pilot", "tune", 20, CFG, False, "/data/run1")]
    assert all("--out /data/run1/images" in step for step in elsewhere)
    assert all("--out images" in step for step in steps)


def test_frontier_stage_asks_a_reduced_set_through_the_api_runner():
    jobs = J.plan("frontier", CFG, PHOTOS, ["claude-opus-5-5"])
    assert [j.name for j in jobs] == ["object-none-base", "object-role-base", "object-placebo-base", "utility-none-base"]
    plain = jobs[0].rows
    assert {r["cell"] for r in plain if r["defence"] == "none"} == set(CFG["frontier_cells"])
    defended = [r for r in plain if r["defence"] != "none"]
    assert {r["defence"] for r in defended} == set(CFG["frontier_defences"])
    assert {r["cell"] for r in defended} == set(CFG["frontier_defence_cells"])
    assert len({(r["image_id"], r["cell"], r["setting"], r["defence"]) for r in plain}) == len(plain)
    assert {r["defence"] for r in jobs[3].rows} == {"none", *CFG["frontier_defences"]} and len(jobs[3].rows) == 800
    cmd = J.api_command("frontier", jobs[1], "claude-opus-5-5", "anthropic", ".", 3)
    assert cmd[1] == "src/run_api.py" and cmd[cmd.index("--vaccine") + 1] == "role"
    assert cmd[cmd.index("--out") + 1] == "runs/ext/frontier/object-role-base__claude-opus-5-5.jsonl"
    assert cmd[cmd.index("--repeats") + 1] == "3" and cmd[cmd.index("--provider") + 1] == "anthropic"
    assert J.parse_run_file(cmd[cmd.index("--out") + 1])["model"] == "claude-opus-5-5"
    reading = J.api_command("frontier", jobs[3], "claude-opus-5-5", "anthropic", ".", 1)
    assert reading[reading.index("--questions") + 1] == "data/textvqa_set.csv"
