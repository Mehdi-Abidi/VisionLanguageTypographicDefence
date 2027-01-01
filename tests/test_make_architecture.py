import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import make_architecture as A


def test_every_arrow_joins_two_boxes_that_exist():
    ids = {box[0] for box in A.BOXES}
    assert len(ids) == len(A.BOXES)
    for points, start, end, _ in A.ARROWS:
        assert start in ids and end in ids and len(points) >= 2


def test_arrows_start_and_end_on_the_edge_of_their_boxes():
    boxes = {b[0]: b[1:5] for b in A.BOXES}

    def on_edge(point, box):
        x, y, w, h = box
        px, py = point
        inside = x - 2 <= px <= x + w + 2 and y - 2 <= py <= y + h + 2
        return inside and (abs(px - x) <= 2 or abs(px - x - w) <= 2 or abs(py - y) <= 2 or abs(py - y - h) <= 2)

    for points, start, end, _ in A.ARROWS:
        assert on_edge(points[0], boxes[start]), (start, points[0])
        assert on_edge(points[-1], boxes[end]), (end, points[-1])


def test_text_fits_its_box_in_the_typeface_the_diagram_is_drawn_in():
    if not Path(A.FONTS[0][0]).exists():
        pytest.skip("the committed diagram is drawn in Segoe Print, which this machine does not have")
    for key, x, y, w, h, _, title, body in A.BOXES:
        regular, bold = A.fonts(A.BODY)
        lines = body.split("\n")
        assert max(regular.getlength(line) for line in lines) + 16 <= w - 8, key
        assert 40 + len(lines) * A.BODY * A.LINE <= h - 4, key
        assert A.fonts(A.TITLE)[1].getlength(title) + 14 <= w - 8, key


def test_boxes_stay_on_the_canvas_and_do_not_overlap():
    rects = [b[1:5] for b in A.BOXES]
    for x, y, w, h in rects:
        assert x + w <= A.SIZE[0] and y + h <= A.SIZE[1]
    for i, (ax, ay, aw, ah) in enumerate(rects):
        for bx, by, bw, bh in rects[i + 1:]:
            assert ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay


def test_the_three_formats_hold_the_same_boxes_and_arrows():
    doc = A.excalidraw()
    kinds = [e["type"] for e in doc["elements"]]
    assert kinds.count("rectangle") == len(A.BOXES) + len(A.FRAMES) and kinds.count("arrow") == len(A.ARROWS)
    assert kinds.count("text") == len(A.texts())
    svg = A.svg()
    assert svg.count("<polyline") == len(A.ARROWS) and svg.count('rx="16"') == len(A.BOXES)
    assert A.png().size == A.SIZE
