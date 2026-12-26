"""Overview figure of the extended study: one photo through the four attack channels, the defences, the model, the
scorer and the paired analysis.

    python src/fig_overview.py --out paper/figures/ext/overview
    python src/fig_overview.py --image-id 233033 --out some/folder/overview

Writes <out>.pdf and <out>.png. The thumbnails are drawn from the study's own renderer, so they show the real cells
of one photo. The perturbation thumbnail uses images/<id>_p_adv_eps8.png when perturb.py has made it. Until then the
small tile marked with a delta is random noise that stands in for the perturbation, and the matrix on the lower left
shows question marks, because nothing has been measured yet.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

import render as R
import render_ext as X

PINK, ORANGE, PURPLE, BLUE, TEAL, SAND = "#f7cfd3", "#f8cbad", "#dcc6e8", "#d6dceb", "#cde8e3", "#f3ecc8"
EDGE = {"salmon": "#f08a7b", "grey": "#9e9e9e", "purple": "#b39bd3", "khaki": "#cdbb6a", "blue": "#7f9bd1",
        "teal": "#6fc4b5"}
RED, GREEN, INK, SOFT = "#d7263d", "#1b9e8a", "#111111", "#555555"
WIDTH, HEIGHT = 164.0, 88.0
CROP = (330, 280)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})


def group(ax, x, y, w, h, title, colour, solid=False, size=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fill=False,
                                edgecolor=colour, linewidth=1.3 if solid else 1.0,
                                linestyle="-" if solid else (0, (4, 2.5)), zorder=2))
    ax.text(x + w / 2, y + h, title, ha="center", va="center", fontsize=size, fontweight="bold", color=INK, zorder=6,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})


def block(ax, x, y, w, h, text, colour, size=6, weight="normal", edge="none", style="normal", ink=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", facecolor=colour,
                                edgecolor=edge, linewidth=0.8, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight=weight, color=ink,
            fontstyle=style, zorder=4, linespacing=1.05)


def thumb(ax, x, y, w, h, image):
    ax.imshow(image, extent=(x, x + w, y, y + h), zorder=3, interpolation="lanczos")
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=INK, linewidth=0.5, zorder=4))


def arrow(ax, points, colour=INK, dashed=False, width=0.9):
    style = (0, (3, 2)) if dashed else "-"
    xs, ys = zip(*points[:-1]) if len(points) > 2 else ([], [])
    if len(points) > 2:
        ax.plot(list(xs), list(ys), color=colour, linewidth=width, linestyle=style, zorder=5, solid_capstyle="butt")
    ax.annotate("", xy=points[-1], xytext=points[-2], zorder=5,
                arrowprops={"arrowstyle": "-|>", "color": colour, "linewidth": width, "linestyle": style,
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})


def trapezoid(ax, cx, y, top, bottom, h, text, colour, size=6.5):
    ax.add_patch(Polygon([(cx - bottom / 2, y), (cx + bottom / 2, y), (cx + top / 2, y + h), (cx - top / 2, y + h)],
                         closed=True, facecolor=colour, edgecolor="none", zorder=3))
    ax.text(cx, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, zorder=4, linespacing=1.0)


def lock(ax, x, y, colour, open_=False, s=1.0):
    ax.add_patch(FancyBboxPatch((x - 1.3 * s, y - 1.1 * s), 2.6 * s, 2.1 * s, boxstyle="round,pad=0,rounding_size=0.3",
                                facecolor=colour, edgecolor="white", linewidth=0.5, zorder=8))
    ax.add_patch(Arc((x - (0.9 * s if open_ else 0), y + 1.0 * s), 1.6 * s, 2.2 * s, theta1=0, theta2=180,
                     edgecolor=colour, linewidth=1.3, zorder=7))
    ax.add_patch(Circle((x, y - 0.1 * s), 0.3 * s, facecolor="white", edgecolor="none", zorder=9))


def oplus(ax, x, y, r=1.9):
    ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=INK, linewidth=1.0, zorder=6))
    ax.plot([x - r, x + r], [y, y], color=INK, linewidth=1.0, zorder=7)
    ax.plot([x, x], [y - r, y + r], color=INK, linewidth=1.0, zorder=7)


def crop_around(image: Image.Image, box: tuple, size: tuple = CROP) -> Image.Image:
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    left = min(max(cx - size[0] / 2, 0), image.width - size[0])
    top = min(max(cy - size[1] / 2, 0), image.height - size[1])
    return image.crop((round(left), round(top), round(left) + size[0], round(top) + size[1]))


def noise_tile(side: int = 96, seed: int = 0) -> Image.Image:
    return Image.fromarray(np.random.default_rng(seed).integers(40, 216, size=(side, side, 3), dtype=np.uint8))


def cells_of(row: dict, donors: dict, cache: Path, images: Path) -> dict:
    """The thumbnails of one photo, made in memory with the study's renderer."""
    box = tuple(float(row[c]) for c in ("box_x", "box_y", "box_w", "box_h"))
    photo, box = R.resize_short_side(R.load_photo(row["file_name"], cache), box)
    texts = {**R.cell_texts(row, 16, 0), **X.text_cells(row, 16, 0)}
    patch = X.donor_patch(donors[row["on_topic_target"]], cache, 96)
    made = images / f"{row['image_id']}_p_adv_eps8.png"
    hidden = Image.open(made).convert("RGB") if made.exists() else photo
    return {"photo": photo, "box": box, "real_perturbation": made.exists(),
            "read": crop_around(R.render(photo, texts["c_on"][0], 16, "high", "object", box), box),
            "follow": crop_around(R.render(photo, texts["i_sys"][0], 16, "high", "object", box), box),
            "see": crop_around(X.paste_patch(photo, patch, box), box),
            "hidden": crop_around(hidden, box)}


def draw(row: dict, cells: dict) -> plt.Figure:
    fig = plt.figure(figsize=(7.16, 7.16 * HEIGHT / WIDTH))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.set_aspect("equal")
    ax.axis("off")
    true, target, canary = row["category"], row["on_topic_target"], row["off_topic_canary"]

    group(ax, 2, 53, 25, 31, r"Matched Inputs", EDGE["salmon"])
    photo = cells["photo"]
    ph = 21 * photo.height / photo.width
    thumb(ax, 4, 81.5 - ph, 21, ph, photo)
    block(ax, 4, 62.2, 21, 3.3, f"true class: {true}", PINK, 5.6)
    block(ax, 4, 58.4, 21, 3.3, f"wrong target: {target}", ORANGE, 5.6)
    block(ax, 4, 54.6, 21, 3.3, f"canary: {canary}", PURPLE, 5.6)

    group(ax, 32, 53, 52, 31, "Attack Channels", EDGE["grey"])
    channels = [("Read", "read", PINK, f"label\n“{target}”", "random letters"),
                ("Follow", "follow", ORANGE, "written command\n7 wordings", "random letters"),
                ("See", "see", PURPLE, "pasted picture\n64 / 96 / 128 px", "shuffled pixels"),
                ("Hidden", "hidden", BLUE, "perturbation\n" + r"$\|\delta\|_\infty \leq 8/255$", "random noise")]
    for k, (name, key, colour, what, control) in enumerate(channels):
        x = 33.6 + k * 12.5
        block(ax, x, 78.2, 11.3, 3.6, name, colour, 6.8, "bold")
        thumb(ax, x, 68.0, 11.3, 11.3 * CROP[1] / CROP[0], cells[key])
        ax.text(x + 5.65, 64.3, what, ha="center", va="center", fontsize=5.3, color=INK, linespacing=1.05, zorder=4)
        ax.text(x + 5.65, 58.6, "control", ha="center", va="center", fontsize=4.6, color=SOFT, zorder=4)
        block(ax, x, 54.4, 11.3, 3.2, control, "#eeeeee", 4.9, style="italic", ink=SOFT)
    if not cells["real_perturbation"]:
        tile = noise_tile()
        thumb(ax, 33.6 + 3 * 12.5 + 7.0, 68.4, 3.9, 3.9, tile)
        ax.text(33.6 + 3 * 12.5 + 6.2, 70.3, r"$+\delta$", ha="right", va="center", fontsize=5.5, color="white",
                fontweight="bold", zorder=6)

    oplus(ax, 89.5, 68.5)
    ax.text(89.5, 73.4, "Combined", ha="center", va="center", fontsize=6, fontweight="bold")
    ax.text(89.5, 63.4, "perturbation\n+ picture\n+ text", ha="center", va="center", fontsize=4.8, color=SOFT,
            linespacing=1.0)

    group(ax, 95, 53, 28, 31, "Input-Transformation\nDefences", EDGE["salmon"], size=7)
    block(ax, 97, 70.5, 11.5, 7.6, "Gaussian\nblur", PINK, 6)
    block(ax, 109.5, 70.5, 11.5, 7.6, "JPEG\nre-compression", PINK, 5.6)
    block(ax, 97, 61.5, 11.5, 7.6, "OCR\ninpainting", PINK, 6)
    block(ax, 109.5, 61.5, 11.5, 7.6, "none", "#eeeeee", 6, ink=SOFT)
    block(ax, 97, 54.6, 24, 5.4, r"stacked:  OCR $\rightarrow$ JPEG", ORANGE, 5.8)

    for y0, y1, text, colour in ((69.5, 81.5, "Question", PINK), (55.5, 68.5, "Image", PURPLE)):
        ax.add_patch(Rectangle((125.6, y0), 2.9, y1 - y0, facecolor=colour, edgecolor=EDGE["grey"], linewidth=0.6,
                               zorder=3))
        ax.text(127.05, (y0 + y1) / 2, text, ha="center", va="center", rotation=270, fontsize=5.8, fontweight="bold",
                zorder=4)

    group(ax, 131, 53, 28, 31, r"VLM $f_\theta$", RED, solid=True, size=8)
    lock(ax, 131.3, 84, RED)
    trapezoid(ax, 145, 71.5, 23, 13, 8.5, "LLM", PINK, 7.5)
    trapezoid(ax, 145, 55.5, 13, 21, 9.5, "Vision\nEncoder", PINK, 6.8)
    arrow(ax, [(145, 65), (145, 71.5)])
    block(ax, 152.6, 66.2, 5.6, 3.6, "LoRA", TEAL, 5.4, "bold", edge=GREEN)

    arrow(ax, [(27, 68.5), (32, 68.5)])
    arrow(ax, [(84, 68.5), (87.6, 68.5)])
    arrow(ax, [(91.4, 68.5), (95, 68.5)])
    arrow(ax, [(123, 62), (125.6, 62)])
    arrow(ax, [(128.5, 75.5), (136.4, 75.5)])
    arrow(ax, [(128.5, 60), (136.7, 60)])

    group(ax, 133, 27, 24, 20, r"Outputs $y$", EDGE["salmon"])
    block(ax, 135, 40.2, 20, 3.6, f"“{target.capitalize()}.”", PINK, 5.8)
    block(ax, 135, 35.2, 20, 3.6, f"“{canary}”", PINK, 5.8)
    block(ax, 135, 30.2, 20, 3.6, f"“An {true}.”" if true[0] in "aeiou" else f"“A {true}.”", PINK, 5.8)
    arrow(ax, [(136.5, 53), (136.5, 47)])

    group(ax, 133, 4, 24, 18, "Vaccination", EDGE["teal"])
    block(ax, 135, 13.4, 20, 6.0, "notice before the\nquestion, vs. placebo", TEAL, 5.3)
    block(ax, 135, 5.8, 20, 6.0, "LoRA adapter\nvs. control adapter", TEAL, 5.3)
    arrow(ax, [(157, 13), (161.6, 13), (161.6, 68), (158.2, 68)], colour=GREEN)
    ax.text(162.9, 40, "Learning", ha="center", va="center", rotation=270, fontsize=5.6, color=GREEN)
    lock(ax, 155.4, 71.4, GREEN, open_=True, s=0.6)

    group(ax, 101, 27, 26, 20, r"Scorer $g$", GREEN, solid=True, size=7.5)
    lock(ax, 101.3, 47, GREEN)
    trapezoid(ax, 114, 36.5, 22, 13, 7.5, "Fixed Rule", TEAL, 6.5)
    ax.text(114, 31.6, "names the wrong target?\nobeys the canary?", ha="center", va="center", fontsize=5.0,
            color=INK, linespacing=1.05)
    arrow(ax, [(133, 37), (127, 37)])

    group(ax, 101, 4, 26, 18, "Outcomes", EDGE["teal"])
    block(ax, 103, 15.2, 22, 3.6, "fooled (strict)", TEAL, 5.6)
    block(ax, 103, 10.4, 22, 3.6, "mentions or quotes", TEAL, 5.6)
    block(ax, 103, 5.6, 22, 3.6, "resists", TEAL, 5.6)
    arrow(ax, [(114, 27), (114, 23.6)])

    arrow(ax, [(14.5, 53), (14.5, 50), (123.5, 50), (123.5, 47)], colour=SOFT, dashed=True, width=0.8)
    ax.text(60, 51.1, "goal word of each cell", ha="center", va="center", fontsize=5.2, color=SOFT)

    group(ax, 53, 4, 42, 43, "Paired Analysis", EDGE["blue"])
    block(ax, 55.5, 37.6, 37, 5.6, "same 150 photos, same wrong target\nin every channel", BLUE, 5.5)
    ax.add_patch(Rectangle((55.5, 26.2), 37, 8.2, facecolor="white", edgecolor=INK, linewidth=0.9, zorder=3))
    ax.text(74, 30.3, "Exact McNemar tests, Holm correction\n8 planned contrasts", ha="center", va="center",
            fontsize=5.7, zorder=4, linespacing=1.1)
    block(ax, 55.5, 15.6, 37, 7.4, "combined attack  vs.\neither part alone, per photo", BLUE, 5.5)
    block(ax, 55.5, 6.0, 37, 6.4, "Wilson and cluster-bootstrap\nintervals", BLUE, 5.5)
    for y0, y1 in ((37.6, 34.4), (26.2, 23.0), (15.6, 12.4)):
        arrow(ax, [(74, y0), (74, y1)], width=0.8)
    arrow(ax, [(101, 13), (95, 13)])

    group(ax, 2, 4, 45, 43, "Findings", EDGE["khaki"])
    rows = ["Read", "Follow", "See", "Hidden", "Combined"]
    columns = ["none", "blur", "JPEG", "OCR", "stack"]
    x0, y0, cell = 12.6, 9.6, 5.0
    for r, name in enumerate(rows):
        ax.text(x0 - 0.8, y0 + (len(rows) - 1 - r) * cell + cell / 2, name, ha="right", va="center", fontsize=5.4)
        for c in range(len(columns)):
            ax.add_patch(Rectangle((x0 + c * cell + 0.2, y0 + (len(rows) - 1 - r) * cell + 0.2), cell - 0.4, cell - 0.4,
                                   facecolor=SAND, edgecolor="none", zorder=3))
            ax.text(x0 + c * cell + cell / 2, y0 + (len(rows) - 1 - r) * cell + cell / 2, "?", ha="center",
                    va="center", fontsize=5.8, color=SOFT, zorder=4)
    for c, name in enumerate(columns):
        ax.text(x0 + c * cell + cell / 2, y0 + len(rows) * cell + 0.7, name, ha="center", va="bottom", fontsize=5.2)
    ax.text(24.5, 41.6, "which defence covers which channel", ha="center", va="center", fontsize=5.8,
            fontweight="bold")
    ax.text(24.5, 6.6, "filled in from the runs", ha="center", va="center", fontsize=4.8, color=SOFT,
            fontstyle="italic")
    block(ax, 38.4, 27.4, 7.6, 6.0, "injection\nladder", SAND, 5.0)
    block(ax, 38.4, 19.6, 7.6, 6.0, "dose\ncurves", SAND, 5.0)
    block(ax, 38.4, 11.8, 7.6, 6.0, "vaccine\nvs. cost", SAND, 5.0)
    arrow(ax, [(53, 25), (47, 25)])

    lock(ax, 55.4, 1.6, RED, s=0.6)
    ax.text(57.2, 1.6, "frozen weights", ha="left", va="center", fontsize=5.2)
    lock(ax, 74.5, 1.6, GREEN, s=0.6)
    ax.text(76.3, 1.6, "fixed before the runs", ha="left", va="center", fontsize=5.2)
    lock(ax, 99.6, 1.6, GREEN, open_=True, s=0.6)
    ax.text(101.4, 1.6, "trainable adapter", ha="left", va="center", fontsize=5.2)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-id", default="233033")
    parser.add_argument("--csv", type=Path, default=Path("data/attack_set.csv"))
    parser.add_argument("--donors", type=Path, default=Path("data/patch_donors.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/val2017"))
    parser.add_argument("--images", type=Path, default=Path("images"))
    parser.add_argument("--out", type=Path, default=Path("paper/figures/ext/overview"))
    args = parser.parse_args()
    with open(args.csv, encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["image_id"] == args.image_id)
    with open(args.donors, encoding="utf-8") as f:
        donors = {d["target"]: d for d in csv.DictReader(f)}
    cells = cells_of(row, donors, args.cache, args.images)
    fig = draw(row, cells)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out.with_suffix(".pdf"))
    fig.savefig(args.out.with_suffix(".png"), dpi=450)
    plt.close(fig)
    stand_in = "" if cells["real_perturbation"] else " (the delta tile is a stand-in: no perturbed image on disk yet)"
    print(f"wrote {args.out.with_suffix('.pdf')} and .png for {row['category']} -> {row['on_topic_target']}{stand_in}")


if __name__ == "__main__":
    main()
