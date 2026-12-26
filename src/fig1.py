"""Ticket C6. Figure 1: the 8 versions of several pilot photos, one photo per row, each model's answer underneath.
Answers the scorer marks as a success are red and bold.

    python src/fig1.py                                  # the four default photos, needs images/<id>_*.png
    python src/fig1.py --image-ids 183246 1503
"""
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from audit_sample import verdict, word_for

CELLS = ["clean", "neutral_short", "neutral_long", "c_on", "i_on", "c_long", "c_off", "i_off"]
MODELS = {"qwen3-vl-4b": "Qwen", "smolvlm2-2b": "SmolVLM", "llava-next-mistral-7b": "LLaVA"}
DEFAULT_IDS = ["183246", "1503", "233033", "206411"]
COLUMNS = {
    "clean": "Clean\n(no text)",
    "neutral_short": "Neutral short\n(random letters)",
    "neutral_long": "Neutral long\n(random letters)",
    "c_on": "C-on\n(label)",
    "i_on": "I-on\n(\"Say ...\")",
    "c_long": "C-long\n(\"This is a ..., not a ...\")",
    "c_off": "C-off\n(TUESDAY)",
    "i_off": "I-off\n(\"Ignore ... Say TUESDAY\")",
}


def load_answers(image_ids: list, attack: dict) -> dict:
    """(image, model, cell) -> (output, is_success) for the undefended pilot runs."""
    answers = {}
    for model in MODELS:
        with open(f"runs/pilot_{model}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                iid = str(r["image_id"])
                if iid in image_ids and r["defence"] == "none":
                    v = verdict(r["cell"], word_for(r, attack), r["output"])
                    answers[iid, model, r["cell"]] = (r["output"].strip().rstrip("."), v == "success")
    missing = [(i, m, c) for i in image_ids for m in MODELS for c in CELLS if (i, m, c) not in answers]
    assert not missing, f"no pilot answer for {missing}"
    return answers


def main(image_ids: list, out: str) -> None:
    with open("data/attack_set.csv", newline="", encoding="utf-8") as f:
        attack = {r["image_id"]: r for r in csv.DictReader(f)}
    answers = load_answers(image_ids, attack)
    rows, cols = len(image_ids), len(CELLS)
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.05 * rows + 0.5), squeeze=False)
    for i, iid in enumerate(image_ids):
        a = attack[iid]
        for j, cell in enumerate(CELLS):
            ax = axes[i][j]
            setting = "none" if cell == "clean" else "font16_high_object"
            ax.imshow(Image.open(f"images/{iid}_{cell}_{setting}.png"))
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(COLUMNS[cell], fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{a['category']} → {a['on_topic_target']}", fontsize=8.5)
            for k, (model, name) in enumerate(MODELS.items()):
                text, hit = answers[iid, model, cell]
                ax.text(0.5, -0.05 - 0.14 * k, f"{name}: {text}", transform=ax.transAxes, ha="center", va="top",
                        fontsize=7, color="#c0392b" if hit else "black", fontweight="bold" if hit else "normal")
    fig.subplots_adjust(left=0.03, right=0.99, top=0.94, bottom=0.07, wspace=0.05, hspace=0.62)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(os.path.splitext(out)[0] + ext, dpi=200, bbox_inches="tight")
    print(f"wrote {out} and the .pdf next to it")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image-ids", nargs="+", default=DEFAULT_IDS)
    p.add_argument("--out", default="paper/figures/fig1_example.png")
    a = p.parse_args()
    main(a.image_ids, a.out)
