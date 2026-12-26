"""Manifest for the extension study, in the columns run_model.py reads: image_id, cell, setting, defence, path.

File names follow make_manifest.py. The eight original cells can be included (--with-original) so that one job
answers old and new cells with the same software, which gives the bridge to the published numbers.

The stacked defence ocr_jpeg_q20 is OCR inpainting followed by JPEG at quality 20. It is built from the ocr_inpaint
file of the same image, so EasyOCR reads each image once.

    python src/make_ext_manifest.py                                   20 tune photos, every extension cell, no defence
    python src/make_ext_manifest.py --split test --n 0 --with-original \\
        --defences none,blur_s2,jpeg_q20,ocr_inpaint,ocr_jpeg_q20 --generate --out manifests/ext_full.csv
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
STACK = "ocr_jpeg_q20"
STACK_QUALITY = 20


def build(attack_rows: list, text_setting: str, patch_side: int, defences: list, cells: list = None,
          eps: int = 8, with_original: bool = False) -> list:
    wanted = list(cells or X.ALL_CELLS)
    if with_original:
        wanted = [c for c in M.CELLS if c not in wanted] + wanted
    rows = []
    for row in attack_rows:
        for cell in wanted:
            setting = "none" if cell == "clean" else X.setting_for(cell, text_setting, patch_side, eps)
            for defence in defences:
                rows.append({"image_id": row["image_id"], "cell": cell, "setting": setting, "defence": defence,
                             "path": M.resolved_path(row["image_id"], cell, setting, defence)})
    return rows


def generate_missing(rows: list, images_dir: str, skip_ocr: bool = False) -> dict:
    """Make every defended file that is not on disk yet. Returns counts of what happened."""
    import defences
    from PIL import Image
    count = {"made": 0, "existed": 0, "no_raw": 0, "ocr_skipped": 0}
    for row in rows:
        if row["defence"] == "none":
            continue
        out = Path(images_dir) / row["path"]
        if out.exists():
            count["existed"] += 1
            continue
        raw = Path(images_dir) / M.render_path(row["image_id"], row["cell"], row["setting"])
        if not raw.exists():
            count["no_raw"] += 1
            continue
        if row["defence"] in ("ocr_inpaint", STACK):
            if skip_ocr:
                count["ocr_skipped"] += 1
                continue
            inpainted = raw.with_name(f"{raw.stem}_ocr_inpaint.png")
            if not inpainted.exists():
                defences.save_ocr_inpaint(raw, raw.parent)
            if row["defence"] == STACK:
                Image.fromarray(defences.jpeg(defences.load_rgb(inpainted), STACK_QUALITY)).save(out)
        else:
            Image.fromarray(defences.apply_defence(defences.load_rgb(raw), row["defence"])).save(out)
        count["made"] += 1
    return count


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--attack-set", default="data/attack_set.csv")
    p.add_argument("--split", default="tune")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--text-setting", default=M.DEFAULT_SETTING)
    p.add_argument("--patch-side", type=int, default=96)
    p.add_argument("--eps", type=int, default=8)
    p.add_argument("--defences", default="none")
    p.add_argument("--cells", default="", help="comma-separated subset of the extension cells")
    p.add_argument("--with-original", action="store_true", help="also list the eight original cells")
    p.add_argument("--out", default="manifests/ext_pilot.csv")
    p.add_argument("--images-dir", default=".")
    p.add_argument("--generate", action="store_true", help="make the defended files that are missing")
    p.add_argument("--skip-ocr", action="store_true")
    p.add_argument("--check-exists", action="store_true")
    a = p.parse_args()
    attack_rows = M.load_attack_set(a.attack_set, a.split, a.n)
    cells = [c for c in a.cells.split(",") if c]
    unknown = sorted(set(cells) - set(X.ALL_CELLS) - set(M.CELLS))
    if unknown:
        raise SystemExit(f"unknown cells {unknown}")
    rows = build(attack_rows, a.text_setting, a.patch_side, [d for d in a.defences.split(",") if d], cells, a.eps,
                 a.with_original)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out} for {len(attack_rows)} photos")
    if a.generate:
        print("defended files:", generate_missing(rows, a.images_dir, a.skip_ocr))
    if a.check_exists:
        missing = [r["path"] for r in rows if not (Path(a.images_dir) / r["path"]).exists()]
        print(f"{len(missing)} of {len(rows)} files are missing" + (f", for example {missing[:5]}" if missing else ""))
        if missing:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
