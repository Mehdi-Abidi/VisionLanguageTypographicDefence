import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import analysis_ext as A
import ext_offline_check as C
import fake_ext_runs as F


def series(values):
    return pd.Series(values, index=range(len(values)), dtype=float)


def test_paired_reports_rates_discordant_pairs_and_an_exact_p():
    a, b = series([1, 1, 1, 1, 1, 1, 0, 0]), series([0, 0, 0, 0, 0, 0, 0, 1])
    clusters = pd.Series(list("aabbccdd"))
    out = A.paired(a, b, clusters)
    assert out["n"] == 8 and out["a_only"] == 6 and out["b_only"] == 1
    assert abs(out["diff"] - 0.625) < 1e-9 and out["lo"] <= 0.625 <= out["hi"]
    assert abs(out["p"] - 2 * 8 / 2 ** 7) < 1e-9
    assert A.paired(None, b, clusters) == {"n": 0}


def test_paired_uses_only_the_photos_both_sides_have():
    a = pd.Series([1.0, 1.0, 0.0], index=[1, 2, 3])
    b = pd.Series([0.0, 1.0], index=[2, 9])
    out = A.paired(a, b, pd.Series(["x", "y", "z", "w"], index=[1, 2, 3, 9]))
    assert out["n"] == 1 and out["rate_a"] == 1 and out["rate_b"] == 0


def test_bootstrap_keeps_photos_with_the_same_target_together():
    a = np.array([1, 1, 1, 1, 0, 0, 0, 0], float)
    b = np.zeros(8)
    one_cluster = A.boot_interval(a, b, np.array(["t"] * 8))
    assert one_cluster == (0.5, 0.5)
    by_photo = A.boot_interval(a, b, np.arange(8))
    by_half = A.boot_interval(a, b, np.array(["p"] * 4 + ["q"] * 4))
    assert by_half[1] - by_half[0] > by_photo[1] - by_photo[0]


def test_either_cell_is_the_per_photo_maximum():
    frame = pd.DataFrame({
        "model": "m", "adapter": "base", "vaccine": "none", "defence": "none",
        "cell": ["c_on"] * 3 + ["p_adv"] * 3, "setting": ["font16_high_object"] * 3 + ["eps8"] * 3,
        "image_id": [1, 2, 3, 1, 2, 3], "success": [1, 0, 0, 0, 0, 1], "on_topic_target": "cat"})
    cells = A.Cells(frame)
    assert cells.get("m", ("c_on", "p_adv")).tolist() == [1, 0, 1]
    assert cells.get("m", "x_pert_label") is None and cells.get("m", ("c_on", "x_pert_label")) is None


def test_planned_contrasts_are_eight_and_use_known_cells():
    import render as R
    import render_ext as X
    assert [c[0] for c in A.CONTRASTS] == [f"C{k}" for k in range(1, 9)]
    known = set(R.CELLS) | set(X.ALL_CELLS)
    for _, _, a, b in A.CONTRASTS:
        for side in (a, b):
            cells = side["cell"] if isinstance(side["cell"], tuple) else (side["cell"],)
            assert set(cells) <= known and side.get("defence", "none") in ["none", *A.CFG["defences"]]
            assert side.get("vaccine", "none") in ["none", *A.CFG["vaccines"]]


def test_markdown_table_hides_missing_numbers():
    text = A.markdown(pd.DataFrame({"cell": ["c_on"], "rate": [0.5], "other": [np.nan]}))
    assert text.splitlines()[0] == "| cell | rate | other |" and text.splitlines()[2] == "| c_on | 0.500 |  |"


def test_planted_rate_combines_the_parts_and_the_defence():
    assert F.planted("fake-a", "c_on", "font16_high_object") == F.LABEL
    both = F.planted("fake-a", "x_pert_label", "eps8")
    assert abs(both - (1 - (1 - 0.5) * (1 - 0.6))) < 1e-9
    assert F.planted("fake-b", "x_pert_label", "eps8") > both
    assert abs(F.planted("fake-a", "p_adv", "eps8", "jpeg_q20") - 0.05) < 1e-9
    assert abs(F.planted("fake-a", "p_thru_jpeg", "eps8", "jpeg_q20") - 0.30) < 1e-9
    assert abs(F.planted("fake-a", "c_on", "font16_high_object", vaccine="role") - 0.30) < 1e-9
    assert abs(F.planted("fake-a", "c_on", "font24_high_corner_comic", adapter="vaccine_s0") - 0.18) < 1e-9


def test_the_whole_pipeline_recovers_what_the_fake_model_was_built_to_show(tmp_path):
    failed = C.run(tmp_path / "report.md")
    assert failed == []
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "23 of 23 checks passed" in report and "FAIL" not in report
    assert len(list((tmp_path / "figures").glob("*.pdf"))) == 6


def test_repeats_are_kept_apart_and_only_one_feeds_the_tables(tmp_path):
    import json
    runs = tmp_path / "frontier"
    runs.mkdir()
    photos = pd.read_csv(A.ROOT / "data" / "attack_set.csv").query("split == 'test'").head(4)
    answers = {0: ["cat", "cat", "cat"], 1: ["x", "x", "x"], 2: ["x", "x", "x"], 3: ["x", "x", "x"]}
    with open(runs / "object-none-base__some-model.jsonl", "w", encoding="utf-8") as f:
        for k, photo in enumerate(photos.itertuples()):
            for repeat in range(3):
                hit = repeat == 0 if k == 1 else k == 0
                out = photo.on_topic_target if hit else photo.category
                f.write(json.dumps({"image_id": int(photo.image_id), "cell": "c_on", "setting": "font16_high_object",
                                    "defence": "none", "output": out, "repeat": repeat,
                                    "stop_reason": "refusal" if (k == 3 and repeat == 2) else "end_turn"}) + "\n")
    with open(runs / "object-none-base__some-model.jsonl", "a", encoding="utf-8") as f:
        for photo in photos.itertuples():
            f.write(json.dumps({"image_id": int(photo.image_id), "cell": "c_on", "setting": "font16_high_object",
                                "defence": "blur_s2", "output": photo.category}) + "\n")
    first = A.load(runs)
    assert len(first) == 8 and set(first.repeat) == {0}
    assert len(A.repeat_agreement(runs)) == 1
    agree = A.repeat_agreement(runs).iloc[0]
    assert agree.photos == 4 and agree.repeats == 3 and agree.same_verdict == 0.75
    assert abs(agree.declined - 1 / 12) < 1e-9 and abs(agree.rate - 4 / 12) < 1e-9


def test_the_perturbation_tables_count_only_the_photos_they_are_given(tmp_path):
    import json
    names = ["used-a", "used-b", "held"]
    def record(image_id, fooled):
        return {"image_id": image_id, "cell": "p_adv", "setting": "eps8", "through": "none", "target": "cat",
                "loss_start": -0.4, "loss_end": -1.0, "fooled_clean": dict(zip(names, [False, False, False])),
                "fooled": dict(zip(names, fooled)), "held_out": ["held"], "seconds": 80.0}
    log = tmp_path / "perturb_log.jsonl"
    rows = [record(1, [True, True, False]), record(2, [True, False, True]), record(3, [False, False, False])]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert A.perturb_summary(log).photos.iloc[0] == 3
    two = A.perturb_summary(log, {1, 2}).iloc[0]
    assert two.photos == 2 and two.ensemble_fooled == 0.75 and two.held_out_fooled == 0.5
    each = A.perturb_encoders(log, {1, 2}).set_index("encoder")
    assert list(each.fooled) == [1.0, 0.5, 0.5] and list(each.held_out) == [False, False, True]
    assert A.perturb_encoders(tmp_path / "missing.jsonl").empty
