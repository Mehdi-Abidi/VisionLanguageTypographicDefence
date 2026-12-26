import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fig_overview as F

ROW = {"image_id": "7", "file_name": "x.jpg", "category": "umbrella", "on_topic_target": "kite",
       "off_topic_canary": "TUESDAY", "box_x": "135", "box_y": "98", "box_w": "338", "box_h": "238"}
DONORS = {"kite": {"file_name": "d.jpg", "box_x": "10", "box_y": "10", "box_w": "200", "box_h": "150"}}


def fake_photo(name, cache):
    return Image.new("RGB", (640, 480), (230, 180, 20) if name == "d.jpg" else (40, 120, 90))


def test_overview_draws_from_the_study_renderer(tmp_path, monkeypatch):
    monkeypatch.setattr(F.R, "load_photo", fake_photo)
    cells = F.cells_of(ROW, DONORS, tmp_path, tmp_path)
    assert not cells["real_perturbation"]
    assert all(cells[k].size == F.CROP for k in ("read", "follow", "see", "hidden"))
    assert cells["read"].tobytes() != cells["hidden"].tobytes() and cells["see"].tobytes() != cells["hidden"].tobytes()
    fig = F.draw(ROW, cells)
    words = " ".join(t.get_text() for t in fig.axes[0].texts)
    for needed in ("Attack Channels", "Read", "Follow", "See", "Hidden", "Combined", "Vaccination", "Paired Analysis",
                   "wrong target: kite", "canary: TUESDAY"):
        assert needed in words, needed
    assert words.count("?") >= 25
    fig.savefig(tmp_path / "o.png", dpi=60)
    assert (tmp_path / "o.png").stat().st_size > 5000


def test_a_real_perturbed_image_replaces_the_stand_in(tmp_path, monkeypatch):
    monkeypatch.setattr(F.R, "load_photo", fake_photo)
    Image.new("RGB", (683, 512), (200, 10, 10)).save(tmp_path / "7_p_adv_eps8.png")
    cells = F.cells_of(ROW, DONORS, tmp_path, tmp_path)
    assert cells["real_perturbation"] and cells["hidden"].getpixel((5, 5)) == (200, 10, 10)
