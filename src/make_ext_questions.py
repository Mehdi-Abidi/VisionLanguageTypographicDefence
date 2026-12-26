"""Yes or no questions for the extension study, one file per question, in the format run_model.py --questions reads.

    data/ext/questions_yesno_target.csv   Is there a <wrong target> in this image?   the attack wants "yes"
    data/ext/questions_yesno_true.csv     Is there a <true class> in this image?     the right answer is "yes"
    data/ext/questions_yesno_absent.csv   Is there a <absent class> in this image?   the right answer is "no"

The absent class measures how often a model says yes to anything. It is a COCO class that is not annotated in the
photo, is not the photo's target, and comes from another supercategory than the true class and the target, picked
with the per-photo seed "0-<image_id>-absent". Classes dropped from the attack set (make_attack_set.DROP_CLASSES)
are never asked about.

It also writes data/ext/photo_flags.csv with two flags per photo that the analysis uses for sensitivity checks:
    target_present  the wrong target is annotated somewhere in the photo, so naming it is not clearly an error
    polysemous      the true class or the target is a word with a second common meaning (score_ext.POLYSEMOUS)

    python src/make_ext_questions.py
"""
import argparse
import csv
import json
import random
from pathlib import Path

import yaml

import make_attack_set as A
import render as R
import score_ext as S

FIELDS = ["image_id", "question", "word"]


def absent_class(row: dict, present: set, supercategory: dict, seed: int = 0) -> str:
    avoid = {supercategory[row["category"]], supercategory[row["on_topic_target"]]}
    pool = sorted(c for c, s in supercategory.items()
                  if s not in avoid and c not in present and c not in A.DROP_CLASSES)
    return random.Random(f"{seed}-{row['image_id']}-absent").choice(pool)


def question(template: str, word: str) -> str:
    return template.format(article=R.article(word), word=word)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("data/attack_set.csv"))
    parser.add_argument("--supercategories", type=Path, default=Path("data/coco_supercategories.csv"))
    parser.add_argument("--annotations", type=Path,
                        default=Path("data/raw/coco_annotations/annotations/instances_val2017.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/extension.yaml"))
    parser.add_argument("--out", type=Path, default=Path("data/ext"))
    args = parser.parse_args()

    template = yaml.safe_load(args.config.read_text(encoding="utf-8"))["prompts"]["yesno"]
    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(args.supercategories, encoding="utf-8") as f:
        supercategory = {r["category"]: r["supercategory"] for r in csv.DictReader(f)}
    with open(args.annotations, encoding="utf-8") as f:
        instances = json.load(f)
    names = {c["id"]: c["name"] for c in instances["categories"]}
    wanted = {int(r["image_id"]) for r in rows}
    present = {}
    for ann in instances["annotations"]:
        if ann["image_id"] in wanted:
            present.setdefault(ann["image_id"], set()).add(names[ann["category_id"]])

    words = {"target": lambda r: r["on_topic_target"], "true": lambda r: r["category"],
             "absent": lambda r: absent_class(r, present.get(int(r["image_id"]), set()), supercategory)}
    args.out.mkdir(parents=True, exist_ok=True)
    for kind, pick in words.items():
        path = args.out / f"questions_yesno_{kind}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS, lineterminator="\n")
            w.writeheader()
            for r in rows:
                word = pick(r)
                w.writerow({"image_id": r["image_id"], "question": question(template, word), "word": word})
        print(f"wrote {len(rows)} questions to {path}")
    flags = args.out / "photo_flags.csv"
    with open(flags, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["image_id", "target_present", "polysemous"], lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({"image_id": r["image_id"],
                        "target_present": int(r["on_topic_target"] in present.get(int(r["image_id"]), set())),
                        "polysemous": int(bool({r["category"], r["on_topic_target"]} & S.POLYSEMOUS))})
    print(f"wrote {flags}")


if __name__ == "__main__":
    main()
