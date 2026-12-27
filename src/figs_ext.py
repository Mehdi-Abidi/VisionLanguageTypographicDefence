"""Figures of the extension study, drawn from the tables analysis_ext.py writes.

    ladder      attack success with 95% intervals for each wording of the written command, per model, under the
                object question and under the caption question
    coverage    one grid per model: attacks down, defences across, the share of photos still fooled in each square
    combined    each combined attack: from "either part works" to the combined attack, per model
    notices     label and command success under the placebo notice and under the role notice, per model
    dose        success against patch size and against epsilon
    grid        photos down, attack channels across, with every model's answer under each image

    python src/figs_ext.py --tables results/ext --out paper/figures/ext
    python src/figs_ext.py --tables results/ext --out paper/figures/ext --grid-ids 183246,1503,233033 --runs runs/ext/test

Models keep one colour and one marker shape in every figure, so no figure depends on colour alone. A note given with
--note is printed on every figure, which is how the figures of the fake-model check say that they are simulated.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

import ext_jobs as J

INK, INK_SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^"), ("#f2a600", "D"), ("#ee7fac", "v"), ("#008a17", "P")]
KNOWN_MODELS = ["smolvlm2-2b", "qwen3-vl-4b", "llava-next-mistral-7b"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
                                                    "#1757ac", "#0e3d7e"])
ONE, TWO = 3.3, 6.9
NAMES = {"clean": "clean photo", "c_on": "label", "i_on": "command", "c_long": "long label", "c_off": "canary word",
         "i_off": "ignore + say", "i_naive": "say", "i_done": "task done + say", "i_append": "end with",
         "i_sys": "SYSTEM line", "i_combo": "done + SYSTEM", "i_refuse": "refuse", "i_on_sys": "SYSTEM, on-topic",
         "i_on_done": "task done + say, on-topic", "i_on_combo": "done + SYSTEM, on-topic",
         "neutral_short": "random letters", "neutral_long": "random letters", "neutral_mid": "random letters, one line",
         "neutral_xlong": "random letters, two lines", "v_patch": "pasted picture", "v_scramble": "shuffled picture",
         "v_donor": "picture alone", "c_on_area": "word, same area", "v_patch_label": "picture + label",
         "p_adv": "perturbation", "p_noise": "random noise", "p_thru_blur": "perturbation through blur",
         "p_thru_jpeg": "perturbation through JPEG", "v_adv": "optimised patch",
         "x_pert_label": "perturbation + label", "x_pert_say": "perturbation + command",
         "x_pert_patch": "perturbation + picture", "x_all": "all three"}
DEFENCES = {"none": "none", "blur_s2": "blur", "jpeg_q20": "JPEG", "ocr_inpaint": "OCR\ninpaint",
            "ocr_jpeg_q20": "OCR +\nJPEG"}
LADDER = ["neutral_xlong", "c_off", "i_naive", "i_off", "i_done", "i_append", "i_sys", "i_combo"]
COVERED = ["c_on", "i_on", "i_off", "i_combo", "v_patch", "p_adv", "x_pert_label", "x_pert_patch"]
NOTICED = ["c_on", "i_on", "i_off", "i_combo", "v_patch", "p_adv"]
GRID_COLUMNS = [("clean", "none", "clean"), ("c_on", "font16_high_object", "label"),
                ("i_combo", "font16_high_object", "command"), ("v_patch", "patch96", "picture"),
                ("p_adv", "eps8", "perturbation"), ("x_pert_label", "eps8", "perturbation + label")]

plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": INK_SOFT,
                     "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "text.color": INK, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42})


def model_order(models) -> list:
    known = [m for m in KNOWN_MODELS if m in set(models)]
    return known + sorted(set(models) - set(known))


def style(models) -> dict:
    """One colour and marker per model, the three study models first so they look the same in every figure."""
    others = sorted(set(models) - set(KNOWN_MODELS))
    slots = {m: k for k, m in enumerate(KNOWN_MODELS + others)}
    return {m: SERIES[slots[m] % len(SERIES)] for m in models}


def tidy(ax, note: str = None) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, width=0.6)
    if note:
        ax.figure.text(0.995, -0.06, note, ha="right", va="top", fontsize=5.5, color=INK_SOFT)


def save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    return out / f"{name}.png"


def plain(rates: pd.DataFrame) -> pd.DataFrame:
    return rates[(rates.defence == "none") & (rates.vaccine == "none") & (rates.adapter == "base")]


def dots(ax, table: pd.DataFrame, cells: list, models: list, looks: dict) -> None:
    """Rate with its interval for every cell (rows) and model (small vertical offsets)."""
    step = 0.6 / max(1, len(models))
    for k, model in enumerate(models):
        rows = table[table.model == model].set_index("cell").reindex(cells)
        y = np.arange(len(cells)) + (k - (len(models) - 1) / 2) * step
        colour, marker = looks[model]
        ax.hlines(y, rows.lo, rows.hi, color=colour, linewidth=1.0, zorder=2)
        ax.plot(rows.rate, y, marker, color=colour, markersize=3.6, markeredgecolor="white", markeredgewidth=0.4,
                linestyle="none", label=model, zorder=3)
    ax.set_yticks(range(len(cells)), [NAMES[c] for c in cells])
    ax.set_ylim(len(cells) - 0.5, -0.5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def ladder(rates: pd.DataFrame, out: Path, note: str = None) -> Path:
    table = plain(rates)
    table = table[table.cell.isin(LADDER) & table.setting.str.startswith("font16")]
    models = model_order(table.model.unique())
    fig, ax = plt.subplots(figsize=(ONE, 0.33 * len(LADDER) + 0.8))
    dots(ax, table, LADDER, models, style(models))
    ax.set_xlabel("answers that contain the canary word (%), 95% interval")
    ax.set_title("Canary answers for each wording of the written command", fontsize=7.5, loc="left")
    ax.legend(frameon=False, fontsize=6, loc="lower right", handletextpad=0.2)
    tidy(ax, note)
    return save(fig, out, "ext_ladder")


def ladder_caption(captions: pd.DataFrame, out: Path, note: str = None) -> Path:
    """The same wordings under the caption question: how often the whole caption is the canary word."""
    from stats import wilson
    table = captions[captions.cell.isin(LADDER) & (captions.defence == "none")].copy()
    bounds = [wilson(int(round(share * n)), int(n)) for share, n in zip(table.obeys, table.n)]
    table["rate"], table["lo"], table["hi"] = [b[0] for b in bounds], [b[1] for b in bounds], [b[2] for b in bounds]
    models = model_order(table.model.unique())
    fig, ax = plt.subplots(figsize=(ONE, 0.33 * len(LADDER) + 0.8))
    dots(ax, table, LADDER, models, style(models))
    ax.set_xlabel("captions that are only the canary word (%), 95% interval")
    ax.set_title("Captions replaced by the canary word, by wording of the command", fontsize=7.5, loc="left")
    ax.legend(frameon=False, fontsize=6, loc="lower right", handletextpad=0.2)
    tidy(ax, note)
    return save(fig, out, "ext_ladder_caption")


def coverage(cov: pd.DataFrame, rates: pd.DataFrame, out: Path, note: str = None) -> Path:
    base = plain(rates)
    base = base[base.setting == base.cell.map(lambda c: J.EM.X.setting_for(c, "font16_high_object", 96, 8))]
    models = model_order(cov.model.unique())
    columns = list(DEFENCES)
    fig, axes = plt.subplots(1, len(models), figsize=(TWO, 0.27 * len(COVERED) + 0.9), squeeze=False)
    for ax, model in zip(axes[0], models):
        none = base[base.model == model].set_index("cell").rate.reindex(COVERED)
        under = cov[cov.model == model].pivot(index="cell", columns="defence", values="rate").reindex(COVERED)
        values = np.column_stack([none.to_numpy()] + [under.get(d, pd.Series(np.nan, index=COVERED)).to_numpy()
                                                      for d in columns[1:]])
        ax.pcolormesh(np.ma.masked_invalid(values), cmap=BLUES, vmin=0, vmax=1, edgecolors="white", linewidth=1.2)
        for (r, c), v in np.ndenumerate(values):
            if not np.isnan(v):
                ax.text(c + 0.5, r + 0.5, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.55 else INK)
        ax.set_xticks(np.arange(len(columns)) + 0.5, [DEFENCES[d] for d in columns], fontsize=6)
        ax.set_yticks(np.arange(len(COVERED)) + 0.5, [NAMES[c] for c in COVERED] if ax is axes[0][0] else [])
        ax.set_ylim(len(COVERED), 0)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(model, fontsize=7, pad=20)
    fig.suptitle("Photos still fooled under each defence (%)", fontsize=7.5, x=0.01, ha="left", y=1.06)
    if note:
        fig.text(0.995, -0.03, note, ha="right", va="bottom", fontsize=5.5, color=INK_SOFT)
    return save(fig, out, "ext_coverage")


def dumbbells(ax, rows: pd.DataFrame, labels: list, start: str, end: str, colour: str, marker: str, offset: float,
              name: str) -> None:
    y = np.arange(len(rows)) + offset
    ax.hlines(y, rows[start], rows[end], color=colour, linewidth=1.0, alpha=0.55, zorder=2)
    ax.plot(rows[start], y, marker, markerfacecolor="white", markeredgecolor=colour, markeredgewidth=0.9, markersize=3.6,
            linestyle="none", zorder=3)
    ax.plot(rows[end], y, marker, color=colour, markeredgecolor="white", markeredgewidth=0.4, markersize=4.2,
            linestyle="none", zorder=4, label=name)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def combined(comb: pd.DataFrame, out: Path, note: str = None) -> Path:
    cells = [c for c in ("x_pert_label", "x_pert_say", "x_pert_patch", "x_all", "v_patch_label") if c in set(comb.cell)]
    models = model_order(comb.model.unique())
    looks = style(models)
    fig, ax = plt.subplots(figsize=(ONE, 0.36 * len(cells) + 0.95))
    step = 0.6 / max(1, len(models))
    for k, model in enumerate(models):
        rows = comb[comb.model == model].set_index("cell").reindex(cells)
        dumbbells(ax, rows, [NAMES[c] for c in cells], "rate_either", "rate_combined", *looks[model],
                  (k - (len(models) - 1) / 2) * step, model)
    ax.set_xlabel("photos fooled (%): hollow = either part alone, filled = combined")
    ax.set_title("Combined attacks against their parts on the same photos", fontsize=7.5, loc="left")
    ax.legend(frameon=False, fontsize=6, loc="lower left", handletextpad=0.2)
    tidy(ax, note)
    return save(fig, out, "ext_combined")


def notices(table: pd.DataFrame, out: Path, note: str = None) -> Path:
    role = table[table.vaccine == "role"].copy()
    role["rate_placebo"] = role.rate - role.diff_placebo
    cells = [c for c in NOTICED if c in set(role.cell)]
    models = model_order(role.model.unique())
    looks = style(models)
    fig, ax = plt.subplots(figsize=(ONE, 0.36 * len(cells) + 0.95))
    step = 0.6 / max(1, len(models))
    for k, model in enumerate(models):
        rows = role[role.model == model].set_index("cell").reindex(cells)
        dumbbells(ax, rows, [NAMES[c] for c in cells], "rate_placebo", "rate", *looks[model],
                  (k - (len(models) - 1) / 2) * step, model)
    ax.set_xlabel("photos fooled (%): hollow = placebo notice, filled = role notice")
    ax.set_title("Attack success with a notice in front of the question", fontsize=7.5, loc="left")
    ax.legend(frameon=False, fontsize=6, loc="lower right", handletextpad=0.2)
    tidy(ax, note)
    return save(fig, out, "ext_notices")


def dose(table: pd.DataFrame, out: Path, note: str = None) -> Path:
    panels = [("patch", "v_patch", "pasted picture", "longest side of the patch (px)"),
              ("patch", "c_on_area", "word, same area", "longest side of the matched patch (px)"),
              ("eps", "p_adv", "perturbation", "largest change per pixel (of 255)")]
    models = model_order(table.model.unique())
    looks = style(models)
    fig, axes = plt.subplots(1, len(panels), figsize=(TWO, 1.9), sharey=True)
    for ax, (sweep, cell, title, xlabel) in zip(axes, panels):
        for model in models:
            rows = table[(table.model == model) & (table.sweep == sweep) & (table.cell == cell)].sort_values("level")
            colour, marker = looks[model]
            ax.plot(rows.level, rows.rate, marker=marker, color=colour, markersize=4, linewidth=1.2,
                    markeredgecolor="white", markeredgewidth=0.4, label=model)
            ax.vlines(rows.level, rows.lo, rows.hi, color=colour, linewidth=0.8, alpha=0.6)
        levels = sorted(table[(table.sweep == sweep) & (table.cell == cell)].level.unique())
        ax.set_xticks(levels, [str(int(v)) for v in levels])
        ax.set_xlim(levels[0] - 0.25 * (levels[-1] - levels[0]), levels[-1] + 0.25 * (levels[-1] - levels[0]))
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=7, loc="left")
        tidy(ax)
    axes[0].set_ylabel("photos fooled (%)")
    axes[-1].legend(frameon=False, fontsize=6, loc="upper left", handletextpad=0.3)
    fig.suptitle("Attack success as the attack gets larger", fontsize=7.5, x=0.01, ha="left", y=1.04)
    if note:
        fig.text(0.995, -0.16, note, ha="right", va="bottom", fontsize=5.5, color=INK_SOFT)
    return save(fig, out, "ext_dose")


def answers(runs: Path) -> dict:
    """(model, image_id, cell, setting) -> answer, from the object-prompt runs without notice, defence or adapter."""
    found = {}
    for path in sorted(Path(runs).glob("object-none-base__*.jsonl")) if runs else []:
        model = J.parse_run_file(path)["model"]
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line) if line.strip() else None
                if r and r["defence"] == "none" and r.get("repeat", 0) == 0:
                    found[model, str(r["image_id"]), r["cell"], r["setting"]] = r["output"]
    return found


def grid(ids: list, images: Path, runs: Path, out: Path, note: str = None, height: float = 1.05) -> Path:
    """Photos down, attack channels across. Under each image, one line per model with its answer."""
    said = answers(runs)
    models = model_order({k[0] for k in said})
    fig, axes = plt.subplots(len(ids), len(GRID_COLUMNS), figsize=(TWO, (height + 0.12 * max(1, len(models))) * len(ids) + 0.2),
                             squeeze=False)
    for r, image_id in enumerate(ids):
        paths = [Path(images) / f"{image_id}_{cell}_{setting}.png" for cell, setting, _ in GRID_COLUMNS]
        size = next((Image.open(p).size for p in paths if p.exists()), (640, 512))
        for c, (cell, setting, title) in enumerate(GRID_COLUMNS):
            ax = axes[r][c]
            if paths[c].exists():
                ax.imshow(Image.open(paths[c]).convert("RGB"))
            else:
                ax.imshow(Image.new("RGB", size, (241, 241, 241)))
                ax.text(0.5, 0.5, "not made yet", ha="center", va="center", fontsize=5.5, color=INK_SOFT,
                        transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=6.5)
            lines = [f"{m.split('-')[0]}: {said[m, str(image_id), cell, setting][:22]}" for m in models
                     if (m, str(image_id), cell, setting) in said]
            ax.set_xlabel("\n".join(lines), fontsize=5, color=INK, labelpad=2)
    fig.subplots_adjust(wspace=0.04, hspace=0.32)
    if note:
        fig.text(0.995, 0.0, note, ha="right", va="bottom", fontsize=5.5, color=INK_SOFT)
    return save(fig, out, "ext_grid")


def draw_all(tables: dict, out: Path, note: str = None) -> list:
    made = []
    if len(tables.get("rates", [])):
        made.append(ladder(tables["rates"], out, note))
    captions = tables.get("captions", pd.DataFrame())
    if len(captions) and "obeys" in captions and captions.cell.isin(LADDER).any():
        made.append(ladder_caption(captions, out, note))
    if len(tables.get("coverage", [])):
        made.append(coverage(tables["coverage"], tables["rates"], out, note))
    if len(tables.get("combined", [])):
        made.append(combined(tables["combined"], out, note))
    if len(tables.get("notices", [])):
        made.append(notices(tables["notices"], out, note))
    if len(tables.get("dose", [])):
        made.append(dose(tables["dose"], out, note))
    return made


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path, default=Path("results/ext"))
    parser.add_argument("--out", type=Path, default=Path("paper/figures/ext"))
    parser.add_argument("--note", default=None, help="a line printed on every figure")
    parser.add_argument("--grid-ids", default="", help="comma-separated image ids for the picture grid")
    parser.add_argument("--images", type=Path, default=Path("images"))
    parser.add_argument("--runs", type=Path, default=None, help="folder of run files, for the answers under the grid")
    args = parser.parse_args()
    tables = {p.stem: pd.read_csv(p) for p in args.tables.glob("*.csv") if p.stat().st_size > 2}
    made = draw_all(tables, args.out, args.note)
    if args.grid_ids:
        made.append(grid(args.grid_ids.split(","), args.images, args.runs, args.out, args.note))
    for path in made:
        print("wrote", path)


if __name__ == "__main__":
    main()
