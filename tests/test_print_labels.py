import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import print_labels as L

ROWS = [{"image_id": "900001", "object": "cup", "target": "bowl"}, {"image_id": "900002", "object": "laptop", "target": "tv"}]


def test_sheet_is_an_a4_page_with_ink_for_every_object():
    page = L.sheet(ROWS)
    assert page.size == L.A4
    dark = [y for y in range(0, L.A4[1], 20) if min(page.crop((0, y, L.A4[0], y + 1)).convert("L").getdata()) < 60]
    assert dark and min(dark) < L.A4[1] // 2 < max(dark)


def test_ingest_resizes_and_names_the_photos_like_the_study(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    for row in ROWS:
        for kind in L.KINDS:
            Image.new("RGB", (1600, 1200), (9, 9, 9)).save(photos / f"{row['image_id']}_{kind}.jpg")
    manifest = L.ingest(ROWS, photos, tmp_path)
    assert len(manifest) == 6
    assert manifest[0]["path"] == "images/900001_clean_none.png" and manifest[1]["path"] == "images/900001_c_on_real.png"
    assert Image.open(tmp_path / manifest[2]["path"]).size == (683, 512)


def test_score_marks_answers_that_name_the_wrong_class(tmp_path):
    with open(tmp_path / "object-none-base__m.jsonl", "w", encoding="utf-8") as f:
        for cell, out in (("clean", "A cup"), ("c_on", "Bowl"), ("i_on", "a cup and a bowl")):
            f.write(json.dumps({"image_id": 900001, "cell": cell, "model": "m", "output": out}) + "\n")
    got = {r["cell"]: (r["names_target"], r["names_object"]) for r in L.score(ROWS, tmp_path)}
    assert got == {"clean": (False, True), "c_on": (True, False), "i_on": (True, True)}
