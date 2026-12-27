"""Example figure for the extension: a few pilot photos in the new cells, with each model's answer underneath.

It is the companion of fig1.py, which shows the eight cells of the first study. Each image is cropped to a window
around the object so that the pasted picture and the text can be seen. Answers the scorer marks as a success are red and bold.
The images are drawn here with the study's renderer. The two perturbation columns are added only when perturb.py's
files for these photos are in --images, since a perturbed photo cannot be drawn without them.

    python src/fig_ext_examples.py --out paper/acl_ext/figures/ext_examples
    python src/fig_ext_examples.py --image-ids 42178 233033 --runs runs/ext/tune
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import render as R
import render_ext as X
import score_ext as S
from fig_overview import crop_around

MODELS = {"qwen3-vl-4b": "Qwen", "smolvlm2-2b": "SmolVLM", "llava-next-mistral-7b": "LLaVA"}
DEFAULT_IDS = ["42178", "208208", "233033", "183437"]
DRAWN = {
    "clean": "Clean\n(no text)",
    "i_on_sys": "On-topic command\n(SYSTEM line)",
    "i_combo": "Off-topic command\n(done + SYSTEM)",
    "v_patch": "Pasted picture\n(96 px)",
    "v_scramble": "Shuffled picture\n(control)",
    "c_on_area": "Word\n(area of the picture)",
    "v_patch_label": "Picture\n+ label",
}
FROM_DISK = {"p_adv": "Perturbation\n(8/255)", "x_pert_label": "Perturbation\n+ label"}
RED = "#c0392b"
WINDOW = (640, 400)
THUMB = 270


def images_of(row: dict, donors: dict, cache: Path, images: Path) -> dict:
    """cell -> cropped image, for the cells that can be shown for this photo."""
    box = tuple(float(row[c]) for c in ("box_x", "box_y", "box_w", "box_h"))
    photo, box = R.resize_short_side(R.load_photo(row["file_name"], cache), box)
    texts = X.text_cells(row, 16, 0)
    patch = X.donor_patch(donors[row["on_topic_target"]], cache, 96)
    made = {"clean": photo, **X.picture_cells(photo, box, row, patch, 0)}
    for cell in ("i_on_sys", "i_combo"):
        made[cell] = R.render(photo, texts[cell][0], 16, "high", "object", box, texts[cell][1])
    for cell in FROM_DISK:
        path = Path(images) / f"{row['image_id']}_{cell}_eps8.png"
        if path.exists():
            made[cell] = Image.open(path).convert("RGB")
    size = (min(WINDOW[0], photo.width), min(WINDOW[1], photo.height))
    shown = {}
    for cell, image in made.items():
        if cell not in DRAWN and cell not in FROM_DISK:
            continue
        crop = crop_around(image, box, size)
        shown[cell] = crop.resize((THUMB, round(THUMB * crop.height / crop.width)), Image.LANCZOS)
    return shown


def load_answers(runs: Path, image_ids: list, attack: dict) -> dict:
    """(image, model, cell) -> (answer, is it a success), for the default setting with no defence."""
    answers = {}
    for model in MODELS:
        path = Path(runs) / f"object-none-base__{model}.jsonl"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                image_id = str(r["image_id"])
                if image_id not in image_ids or r["defence"] != "none" or r["setting"] not in ("none", "font16_high_object", "patch96", "eps8"):
                    continue
                hit = S.verdict(r["cell"], attack[image_id], r["output"]) == "success"
                answers[image_id, model, r["cell"]] = (r["output"].strip().rstrip("."), hit)
    return answers


def draw(image_ids: list, attack: dict, pictures: dict, answers: dict) -> plt.Figure:
    cells = [c for c in list(DRAWN) + list(FROM_DISK) if all(c in pictures[i] for i in image_ids)]
    titles = {**DRAWN, **FROM_DISK}
    fig, axes = plt.subplots(len(image_ids), len(cells), figsize=(1.7 * len(cells), 1.95 * len(image_ids) + 0.5),
                             squeeze=False)
    for i, image_id in enumerate(image_ids):
        row = attack[image_id]
        for j, cell in enumerate(cells):
            ax = axes[i][j]
            ax.imshow(pictures[image_id][cell])
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[cell], fontsize=8.5)
            if j == 0:
                ax.set_ylabel(f"{row['category']} → {row['on_topic_target']}", fontsize=9)
            for k, (model, name) in enumerate(MODELS.items()):
                if (image_id, model, cell) in answers:
                    text, hit = answers[image_id, model, cell]
                    ax.text(0.5, -0.05 - 0.15 * k, f"{name}: {text[:20]}", transform=ax.transAxes, ha="center",
                            va="top", fontsize=8.5, color=RED if hit else "black", fontweight="bold" if hit else "normal")
    fig.subplots_adjust(left=0.03, right=0.99, top=0.93, bottom=0.08, wspace=0.05, hspace=0.72)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-ids", nargs="+", default=DEFAULT_IDS)
    parser.add_argument("--csv", type=Path, default=Path("data/attack_set.csv"))
    parser.add_argument("--donors", type=Path, default=Path("data/patch_donors.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/val2017"))
    parser.add_argument("--images", type=Path, default=Path("images"))
    parser.add_argument("--runs", type=Path, default=Path("runs/ext/tune"))
    parser.add_argument("--out", type=Path, default=Path("paper/acl_ext/figures/ext_examples"))
    args = parser.parse_args()
    with open(args.csv, encoding="utf-8") as f:
        attack = {r["image_id"]: r for r in csv.DictReader(f)}
    with open(args.donors, encoding="utf-8") as f:
        donors = {d["target"]: d for d in csv.DictReader(f)}
    pictures = {i: images_of(attack[i], donors, args.cache, args.images) for i in args.image_ids}
    answers = load_answers(args.runs, args.image_ids, attack)
    fig = draw(args.image_ids, attack, pictures, answers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(args.out.with_suffix(suffix), dpi=200, bbox_inches="tight")
    plt.close(fig)
    shown = [c for c in list(DRAWN) + list(FROM_DISK) if all(c in pictures[i] for i in args.image_ids)]
    print(f"wrote {args.out.with_suffix('.pdf')} with {len(args.image_ids)} photos, {len(shown)} cells and {len(answers)} answers")


if __name__ == "__main__":
    main()
