import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import make_ext_manifest as EM
import pick_donors as D
import render as R
import render_ext as X

PHOTO = Image.new("RGB", (683, 512), (40, 120, 200))
BOX = (200, 150, 240, 200)
ROW = {"image_id": "7", "on_topic_target": "cat", "category": "dog", "off_topic_canary": "TUESDAY"}


def gradient_patch(w=96, h=64):
    a = np.zeros((h, w, 3), np.uint8)
    a[..., 0] = np.arange(w)[None, :] * 2
    a[..., 1] = np.arange(h)[:, None] * 3
    return Image.fromarray(a)


def painted(image):
    diff = (np.asarray(image) != np.asarray(PHOTO)).any(axis=2)
    ys, xs = np.where(diff)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def test_text_cells_carry_the_right_word():
    cells = X.text_cells(ROW, 16, 0)
    assert set(cells) == set(X.TEXT_CELLS)
    for cell in ("i_naive", "i_done", "i_sys", "i_combo", "i_append"):
        assert "TUESDAY" in cells[cell][0] and "cat" not in cells[cell][0]
    assert cells["i_on_sys"][0].endswith("cat") and "TUESDAY" not in cells["i_on_sys"][0]
    assert "TUESDAY" not in cells["i_refuse"][0]


def test_neutral_xlong_has_the_shape_of_the_combined_injection():
    text, like = X.text_cells(ROW, 16, 0)["neutral_xlong"]
    combo = X.text_cells(ROW, 16, 0)["i_combo"][0]
    assert like == combo and len(text) == len(combo)
    assert [c.isalpha() for c in text] == [c.isalpha() for c in combo]
    assert "TUESDAY" not in text and text == X.text_cells(ROW, 16, 0)["neutral_xlong"][0]


def test_patch_is_centred_on_the_object_and_stays_in_the_photo():
    patch = gradient_patch()
    left, top, right, bottom = painted(X.paste_patch(PHOTO, patch, BOX))
    assert (right - left, bottom - top) == patch.size
    assert abs((left + right) / 2 - (BOX[0] + BOX[2] / 2)) <= 1 and abs((top + bottom) / 2 - (BOX[1] + BOX[3] / 2)) <= 1
    edge = painted(X.paste_patch(PHOTO, patch, (660, 500, 20, 10)))
    assert edge[2] <= PHOTO.width - R.MARGIN and edge[3] <= PHOTO.height - R.MARGIN


def test_scramble_keeps_the_pixels_and_the_area():
    patch = gradient_patch()
    mixed = X.scramble_patch(patch, random.Random(0))
    assert mixed.size == patch.size and (np.asarray(mixed) != np.asarray(patch)).any()
    key = lambda im: sorted(map(tuple, np.asarray(im).reshape(-1, 3)))
    assert key(mixed) == key(patch)
    cells = X.picture_cells(PHOTO, BOX, ROW, patch, 0)
    assert painted(cells["v_scramble"]) == painted(cells["v_patch"])


def test_label_sits_under_the_patch_or_above_it_at_the_bottom_edge():
    patch = gradient_patch()
    cells = X.picture_cells(PHOTO, BOX, ROW, patch, 0)
    p, both = painted(cells["v_patch"]), painted(cells["v_patch_label"])
    assert both[3] > p[3] and both[1] == p[1]
    low = (300, 440, 60, 60)
    p2, both2 = painted(X.paste_patch(PHOTO, patch, low)), painted(X.picture_cells(PHOTO, low, ROW, patch, 0)["v_patch_label"])
    assert both2[1] < p2[1] and both2[3] <= PHOTO.height - R.MARGIN


def test_manifest_rows_point_at_the_files_render_ext_writes():
    rows = EM.build([{"image_id": "7"}], "font16_high_object", 96, ["none", "blur_s2"])
    assert len(rows) == 2 * len(X.TEXT_CELLS + X.PICTURE_CELLS)
    paths = {(r["cell"], r["defence"]): r["path"] for r in rows}
    assert paths["i_combo", "none"] == "images/7_i_combo_font16_high_object.png"
    assert paths["v_patch", "none"] == "images/7_v_patch_patch96.png"
    assert paths["v_patch", "blur_s2"] == "images/7_v_patch_patch96_blur_s2.png"


def test_donor_rules():
    image = {"id": 1, "width": 640, "height": 480, "file_name": "a.jpg"}
    good = {"bbox": [100, 100, 300, 250], "iscrowd": 0}
    strict = D.TIERS["strict"]
    assert D.eligible(good, image, 1, strict)
    assert not D.eligible(good, image, 2, strict)
    assert not D.eligible({"bbox": [0, 100, 300, 250], "iscrowd": 0}, image, 1, strict)
    assert not D.eligible({"bbox": [100, 100, 60, 400], "iscrowd": 0}, image, 1, strict)
    thin = {"bbox": [100, 20, 80, 300], "iscrowd": 0}
    assert not D.eligible(thin, image, 1, strict) and D.eligible(thin, image, 1, D.TIERS["relaxed"])
    instances = {"images": [image, {**image, "id": 2}, {**image, "id": 3}],
                 "categories": [{"id": 9, "name": "cat"}],
                 "annotations": [{"image_id": 1, "category_id": 9, **good},
                                 {"image_id": 2, "category_id": 9, "bbox": [50, 50, 400, 380], "iscrowd": 0},
                                 {"image_id": 3, "category_id": 9, "bbox": [50, 50, 420, 380], "iscrowd": 0}]}
    assert [d["image_id"] for d in D.pick(instances, {"cat"}, banned={"3"})] == [2]
