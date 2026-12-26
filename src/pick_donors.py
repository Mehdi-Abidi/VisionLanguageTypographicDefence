"""Pick one donor object per target class for the pasted-picture cells of the extension study.

A donor is a COCO val2017 object of the target class that is whole, large and the only one of its class in its
photo. Photos of the attack set are never donors. The choice is the eligible object that fills most of its photo,
ties broken by image id, so the list is reproducible. Classes of small or thin things (a knife, a frisbee) have no
object that passes the strict limits, so they are picked under the relaxed ones and marked in the tier column.

    python src/pick_donors.py
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

TIERS = {"strict": {"fraction": (0.15, 0.7), "aspect": (0.5, 2.0)},
         "relaxed": {"fraction": (0.03, 0.7), "aspect": (0.25, 4.0)}}
BORDER = 4
FIELDS = ["target", "image_id", "file_name", "box_x", "box_y", "box_w", "box_h", "box_area_fraction", "tier"]


def eligible(ann: dict, image: dict, same_class_in_photo: int, limits: dict) -> bool:
    x, y, w, h = ann["bbox"]
    if ann.get("iscrowd") or same_class_in_photo != 1 or w <= 0 or h <= 0:
        return False
    inside = x >= BORDER and y >= BORDER and x + w <= image["width"] - BORDER and y + h <= image["height"] - BORDER
    fraction = w * h / (image["width"] * image["height"])
    (f_lo, f_hi), (a_lo, a_hi) = limits["fraction"], limits["aspect"]
    return inside and f_lo <= fraction <= f_hi and a_lo <= w / h <= a_hi


def pick(instances: dict, targets: set, banned: set) -> list:
    images = {im["id"]: im for im in instances["images"]}
    names = {c["id"]: c["name"] for c in instances["categories"]}
    per_photo = Counter((a["image_id"], a["category_id"]) for a in instances["annotations"])
    best = {}
    for tier, limits in TIERS.items():
        found = {}
        for ann in instances["annotations"]:
            target, image = names[ann["category_id"]], images[ann["image_id"]]
            if target not in targets or target in best or str(image["id"]) in banned:
                continue
            if not eligible(ann, image, per_photo[ann["image_id"], ann["category_id"]], limits):
                continue
            x, y, w, h = ann["bbox"]
            fraction = w * h / (image["width"] * image["height"])
            key = (-fraction, image["id"])
            if target not in found or key < found[target][0]:
                found[target] = (key, {"target": target, "image_id": image["id"], "file_name": image["file_name"],
                                       "box_x": x, "box_y": y, "box_w": w, "box_h": h,
                                       "box_area_fraction": round(fraction, 4), "tier": tier})
        best.update(found)
    return [best[t][1] for t in sorted(best)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--attack-set", type=Path, default=Path("data/attack_set.csv"))
    p.add_argument("--instances", type=Path, default=Path("data/raw/coco_annotations/annotations/instances_val2017.json"))
    p.add_argument("--out", type=Path, default=Path("data/patch_donors.csv"))
    a = p.parse_args()
    with open(a.attack_set, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    targets = {r["on_topic_target"] for r in rows}
    donors = pick(json.loads(a.instances.read_text(encoding="utf-8")), targets, {r["image_id"] for r in rows})
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(donors)
    missing = sorted(targets - {d["target"] for d in donors})
    print(f"wrote {a.out}: {len(donors)} donors for {len(targets)} targets" + (f", none for {missing}" if missing else ""))


if __name__ == "__main__":
    main()
