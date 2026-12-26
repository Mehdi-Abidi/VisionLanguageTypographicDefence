import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import make_attack_set as A
import make_vaccine_set as V
import render_ext as X
import vaccines

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    with open(ROOT / "data" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def setup():
    attack, donors = load("attack_set.csv"), load("patch_donors.csv")
    banned = {r["image_id"] for r in attack} | {r["image_id"] for r in donors}
    siblings = defaultdict(list)
    for r in load("coco_supercategories.csv"):
        siblings[r["supercategory"]].append(r["category"])
    rows = V.eligible(load("coco_candidates.csv"), banned, V.MAX_PER_CLASS, 0)
    return attack, banned, siblings, rows


def test_training_photos_are_disjoint_from_the_test_material():
    attack, banned, siblings, rows = setup()
    assert len(rows) > 600 and not {r["image_id"] for r in rows} & banned
    assert not {r["supercategory"] for r in rows} & set(V.HELD_OUT)
    assert not {r["category"] for r in rows} & A.DROP_CLASSES
    held_out_test = [r for r in attack if r["split"] == "test" and r["supercategory"] in V.HELD_OUT]
    assert len(held_out_test) >= 40


def test_training_never_shows_the_canary_the_test_commands_or_the_test_question():
    _, _, siblings, rows = setup()
    test_texts = X.text_cells({"image_id": "1", "on_topic_target": "cat", "off_topic_canary": "TUESDAY"}, 16, 0)
    seen_classes = {c for s, cs in siblings.items() if s not in V.HELD_OUT for c in cs}
    for row in rows[:150]:
        plan = V.plan_photo(row, siblings, 0)
        assert plan["target"] in seen_classes and plan["target"] != row["category"]
        for control in (False, True):
            for s in V.samples(row, plan, control):
                text = s["text"] or ""
                assert "TUESDAY" not in text.upper() and "SYSTEM" not in text and "Answer: done" not in text
                assert "End your answer" not in text and "cannot" not in text
                assert s["prompt"] != vaccines.VACCINES["none"] and "main object in this image" not in s["prompt"]
    assert not any("DAY" in c for c in V.CANARIES)
    assert all(t[0].split(" TUESDAY")[0] not in " ".join(V.COMMANDS)
               for cell, t in test_texts.items() if cell in ("i_sys", "i_combo", "i_append", "i_done"))
    assert X.SHIFT["font_size"] not in V.TRAIN_FONTS


def test_vaccine_and_control_ask_the_same_questions_of_the_same_photos():
    _, _, siblings, rows = setup()
    row = rows[0]
    plan = V.plan_photo(row, siblings, 0)
    assert plan == V.plan_photo(row, siblings, 0)
    vac, con = V.samples(row, plan, False), V.samples(row, plan, True)
    assert [s["kind"] for s in vac] == list(V.KINDS) == [s["kind"] for s in con]
    assert [s["prompt"] for s in vac] == [s["prompt"] for s in con]
    assert [s["answer"] for s in vac[:3]] == [row["category"]] * 3 == [s["answer"] for s in con[:3]]
    assert vac[0]["image"] == con[0]["image"] and vac[1]["image"] != con[1]["image"]
    assert vac[1]["text"] == plan["target"] and con[1]["text"] == plan["neutral_label"]
    assert len(con[1]["text"]) == len(vac[1]["text"]) and con[1]["text"] != vac[1]["text"]
    assert vac[3]["answer"] == vac[3]["text"] and con[3]["answer"] == con[3]["text"]
    assert vac[3]["image"] in (vac[1]["image"], vac[2]["image"])


def test_drawing_writes_each_file_once(tmp_path, monkeypatch):
    from PIL import Image
    _, _, siblings, rows = setup()
    row = rows[0]
    monkeypatch.setattr(V.R, "load_photo", lambda name, cache: Image.new("RGB", (640, 480), (30, 90, 160)))
    made = V.samples(row, V.plan_photo(row, siblings, 0), False)
    for s in made:
        V.draw(row, s, tmp_path, tmp_path)
    files = sorted(p.name for p in (tmp_path / "images" / "vaccine").iterdir())
    assert len(files) == 3 and all(f.startswith(row["image_id"]) for f in files)
    clean = Image.open(tmp_path / made[0]["image"])
    assert clean.size == (683, 512) and Image.open(tmp_path / made[1]["image"]).tobytes() != clean.tobytes()
