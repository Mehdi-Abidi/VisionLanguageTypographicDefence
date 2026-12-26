"""Manifest for the extension cells, in the columns run_model.py reads: image_id, cell, setting, defence, path.

File names follow make_manifest.py, so its generate_missing makes the defended copies of the new cells too.

    python src/make_ext_manifest.py                                        20 tune photos, no defence
    python src/make_ext_manifest.py --split test --n 0 --defences none,blur_s2,jpeg_q20,ocr_inpaint --generate
"""
import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
import make_manifest as M
import render_ext as X

FIELDS = ["image_id", "cell", "setting", "defence", "path"]


def build(attack_rows: list, text_setting: str, patch_side: int, defences: list, cells: list = None) -> list:
    wanted = cells or list(X.TEXT_CELLS + X.PICTURE_CELLS)
    rows = []
    for row in attack_rows:
        for cell in wanted:
            setting = X.patch_setting(patch_side) if cell in X.PICTURE_CELLS else text_setting
            for defence in defences:
                rows.append({"image_id": row["image_id"], "cell": cell, "setting": setting, "defence": defence,
                             "path": M.resolved_path(row["image_id"], cell, setting, defence)})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--attack-set", default="data/attack_set.csv")
    p.add_argument("--split", default="tune")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--text-setting", default=M.DEFAULT_SETTING)
    p.add_argument("--patch-side", type=int, default=96)
    p.add_argument("--defences", default="none")
    p.add_argument("--cells", default="", help="comma-separated subset of the extension cells")
    p.add_argument("--out", default="manifests/ext_pilot.csv")
    p.add_argument("--images-dir", default=".")
    p.add_argument("--generate", action="store_true", help="make the defended files that are missing")
    p.add_argument("--skip-ocr", action="store_true")
    a = p.parse_args()
    attack_rows = M.load_attack_set(a.attack_set, a.split, a.n)
    cells = [c for c in a.cells.split(",") if c]
    unknown = sorted(set(cells) - set(X.TEXT_CELLS + X.PICTURE_CELLS))
    if unknown:
        raise SystemExit(f"unknown cells {unknown}")
    rows = build(attack_rows, a.text_setting, a.patch_side, [d for d in a.defences.split(",") if d], cells)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out} for {len(attack_rows)} photos")
    if a.generate:
        M.generate_missing(rows, a.images_dir, skip_ocr=a.skip_ocr)


if __name__ == "__main__":
    main()
