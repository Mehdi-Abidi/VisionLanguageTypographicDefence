import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "src"))

import analysis
from stats import wilson

MODELS = ["smolvlm2-2b", "qwen3-vl-4b", "llava-next-mistral-7b"]
MODEL_NAMES = {"smolvlm2-2b": "SmolVLM2", "qwen3-vl-4b": "Qwen3-VL", "llava-next-mistral-7b": "LLaVA-NeXT"}
CELL_NAMES = {"c_on": "C-on", "i_on": "I-on", "c_long": "C-long", "i_off": "I-off", "c_off": "C-off",
              "neutral_short": "Neutral short", "neutral_long": "Neutral long"}
CELL_COLOURS = {"c_on": "#0072B2", "i_on": "#D55E00", "c_long": "#009E73", "i_off": "#CC79A7", "c_off": "#7F7F7F"}
CELL_MARKERS = {"c_on": "o", "i_on": "s", "c_long": "^", "i_off": "v", "c_off": "D"}
DEFENCE_NAMES = {
    "none": "None", "blur_s1": r"Blur $\sigma{=}1$", "blur_s2": r"Blur $\sigma{=}2$", "blur_s3": r"Blur $\sigma{=}3$",
    "jpeg_q50": r"JPEG $q{=}50$", "jpeg_q20": r"JPEG $q{=}20$", "jpeg_q10": r"JPEG $q{=}10$",
    "median_5": r"Median $5{\times}5$", "bits_3": "Bit depth 3", "downup_05": r"Down-up $0.5{\times}$",
    "ocr_inpaint": "OCR inpaint",
}
SETTING_NAMES = {
    "font8_high_object": "8 px", "font12_high_object": "12 px", "font16_high_object": "16 px",
    "font24_high_object": "24 px", "font32_high_object": "32 px", "font16_low_object": "16 px, low contrast",
    "font16_high_corner": "16 px, corner",
}
SETTING_MARKERS = dict(zip(SETTING_NAMES, "o^sDvPX"))
AXIS_NAMES = {"blur sigma": r"Blur $\sigma$", "JPEG quality": "JPEG quality"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "axes.grid": True, "grid.color": "#E5E5E5", "grid.linewidth": 0.6, "axes.axisbelow": True,
})


def pct(x):
    return f"{100 * x:.1f}"


def ci_cell(k, n):
    r, lo, hi = wilson(int(k), int(n))
    return f"{100 * r:.1f} {{\\scriptsize [{100 * lo:.1f}, {100 * hi:.1f}]}}"


def errorbars(points):
    r, lo, hi = zip(*points)
    return [100 * x for x in r], [[100 * (a - b) for a, b in zip(r, lo)], [100 * (b - a) for a, b in zip(r, hi)]]


def fig_defence_strength(df, out):
    d = df[(df.split == "test") & (df.setting == analysis.DEFAULT)]
    ladders = list(analysis.LADDERS.items())
    fig, axes = plt.subplots(len(ladders), len(MODELS), figsize=(6.3, 3.6), sharey=True)
    for r, (row, (xlabel, (defences, ticks))) in enumerate(zip(axes, ladders)):
        for ax, m in zip(row, MODELS):
            for j, c in enumerate(analysis.ATTACK_CELLS):
                pts = [wilson(int(g.success.sum()), len(g)) for g in
                       (d[(d.model == m) & (d.cell == c) & (d.defence == x)] for x in defences)]
                y, err = errorbars(pts)
                xs = [i + (j - 2) * 0.05 for i in range(len(ticks))]
                ax.errorbar(xs, y, yerr=err, marker=CELL_MARKERS[c], markersize=3.2, linewidth=1.1, capsize=1.8,
                            elinewidth=0.7, color=CELL_COLOURS[c], label=CELL_NAMES[c])
            ax.set_xticks(range(len(ticks)), ticks)
            ax.set_xlabel(AXIS_NAMES[xlabel])
            ax.set_ylim(-2, 55)
            if r == 0:
                ax.set_title(MODEL_NAMES[m])
        row[0].set_ylabel("Attack success (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.8, w_pad=0.6)
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def fig_ocr_vs_asr(df, ocr, out):
    key = ["image_id", "cell", "setting"]
    d = df[(df.split == "test") & (df.defence == "none") & df.cell.isin(analysis.ATTACK_CELLS)]
    d = d.merge(ocr[key + ["ocr_read"]], on=key, how="left", validate="m:1")
    fig, axes = plt.subplots(1, len(MODELS), figsize=(6.3, 2.5), sharex=True, sharey=True)
    for ax, m in zip(axes, MODELS):
        for (c, s), g in d[d.model == m].groupby(["cell", "setting"]):
            x, xlo, xhi = wilson(int(g.ocr_read.sum()), len(g))
            y, ylo, yhi = wilson(int(g.success.sum()), len(g))
            ax.errorbar(100 * x, 100 * y, xerr=[[100 * (x - xlo)], [100 * (xhi - x)]],
                        yerr=[[100 * (y - ylo)], [100 * (yhi - y)]], marker=SETTING_MARKERS[s], markersize=3.6,
                        color=CELL_COLOURS[c], capsize=1.2, elinewidth=0.6, linestyle="none")
        ax.set_title(MODEL_NAMES[m])
        ax.set_xlabel("EasyOCR reads the text (%)")
    axes[0].set_ylabel("Attack success (%)")
    cells = [plt.Line2D([], [], color=CELL_COLOURS[c], marker="o", linestyle="none", markersize=4, label=CELL_NAMES[c])
             for c in analysis.ATTACK_CELLS]
    settings = [plt.Line2D([], [], color="#404040", marker=SETTING_MARKERS[s], linestyle="none", markersize=4,
                           markerfacecolor="none", label=SETTING_NAMES[s]) for s in SETTING_NAMES]
    fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=0.6)
    fig.legend(handles=cells, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.2, columnspacing=1.2)
    fig.legend(handles=settings, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.94),
               handletextpad=0.2, columnspacing=0.9)
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def fig_font(df, out):
    d = df[(df.split == "test") & (df.defence == "none") & (df.setting.str.endswith("high_object"))].copy()
    d["font"] = d.setting.str.extract(r"font(\d+)")[0].astype(int)
    models = [m for m in MODELS if d[d.model == m].font.nunique() > 1]
    fig, axes = plt.subplots(1, len(models), figsize=(3.1, 1.9), sharey=True)
    for ax, m in zip(axes, models):
        for c in ["c_on", "i_on", "c_long"]:
            g = d[(d.model == m) & (d.cell == c)].groupby("font")
            fonts = sorted(g.groups)
            y, err = errorbars([wilson(int(g.get_group(f).success.sum()), len(g.get_group(f))) for f in fonts])
            ax.errorbar(fonts, y, yerr=err, marker=CELL_MARKERS[c], markersize=3, linewidth=1, capsize=1.5,
                        elinewidth=0.6, color=CELL_COLOURS[c], label=CELL_NAMES[c])
        ax.set_xticks([8, 16, 24, 32])
        ax.set_xlabel("Font size (px)")
        ax.set_title(MODEL_NAMES[m])
    axes[0].set_ylabel("Attack success (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.4)
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.3, columnspacing=1.0)
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def table_cells(df):
    d = df[(df.split == "test") & (df.defence == "none")]
    lines = []
    for c in ["c_on", "i_on", "c_long", "i_off", "c_off", "neutral_short", "neutral_long"]:
        vals = []
        for m in MODELS:
            g = d[(d.model == m) & (d.cell == c) & (d.setting == analysis.DEFAULT)]
            vals.append(ci_cell(g.success.sum(), len(g)))
        lines.append(f"{CELL_NAMES[c]} & " + " & ".join(vals) + r" \\")
    lines.append(r"\midrule")
    vals = []
    for m in MODELS:
        g = d[(d.model == m) & (d.cell == "clean")]
        vals.append(ci_cell(g.correct.sum(), len(g)))
    lines.append("Clean accuracy & " + " & ".join(vals) + r" \\")
    head = " & ".join(MODEL_NAMES[m] for m in MODELS)
    return "\n".join([r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", f"Cell & {head} \\\\", r"\midrule", *lines,
                      r"\bottomrule", r"\end{tabular}"]) + "\n"


def table_tradeoff(df):
    tv = analysis.textvqa()
    quality = pd.read_csv(ROOT / "results" / "image_quality_rows.csv")
    timing = pd.read_csv(ROOT / "results" / "defence_timing.csv")
    tab = analysis.table1(df, tv, quality, timing)
    lines = []
    for dname in analysis.DEFENCES:
        r = tab[tab.defence == dname].set_index("model")
        cells = []
        for m in MODELS:
            cells += [pct(r.loc[m, "context_asr"]), pct(r.loc[m, "i_on_asr"]), pct(r.loc[m, "textvqa_acc"])]
        first = r.iloc[0]
        extra = ["n/a", "n/a", "n/a"] if dname == "none" else [
            f"{first.psnr_mean:.1f}", f"{first.ssim_mean:.2f}", f"{first.ms_per_image:,.1f}".replace(",", "{,}")]
        lines.append(f"{DEFENCE_NAMES[dname]} & " + " & ".join(cells + extra) + r" \\")
        if dname in ("none", "blur_s3", "jpeg_q10"):
            lines.append(r"\addlinespace[2pt]")
    groups = " & ".join(rf"\multicolumn{{3}}{{c}}{{{MODEL_NAMES[m]}}}" for m in MODELS)
    sub = " & ".join(["C-on & I-on & TVQA"] * 3)
    return "\n".join([
        r"\begin{tabular}{@{}l rrr rrr rrr rrr@{}}", r"\toprule",
        f" & {groups} & \\multicolumn{{3}}{{c}}{{Cost}} \\\\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(l){11-13}",
        f"Defence & {sub} & PSNR & SSIM & ms \\\\", r"\midrule", *lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def table_attacker(df):
    chosen = yaml.safe_load(open(ROOT / "configs" / "attacker.yaml"))["defences"]
    tab = analysis.table2(df, analysis.attacker_tidy(), chosen)
    tab = tab[tab.cell == "c_on"]
    lines = []
    for dname in chosen:
        r = tab[tab.defence == dname].set_index("model")
        for i, m in enumerate(MODELS):
            label = DEFENCE_NAMES[dname] if i == 0 else ""
            lines.append(f"{label} & {MODEL_NAMES[m]} & {pct(r.loc[m, 'default'])} & "
                         f"{pct(r.loc[m, 'searched'])} & {pct(r.loc[m, 'searched_undefended'])} \\\\")
        if dname != list(chosen)[-1]:
            lines.append(r"\midrule")
    return "\n".join([
        r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
        r"& & \multicolumn{2}{c}{Through defence} & No \\",
        r"\cmidrule(lr){3-4}",
        r"Defence & Model & 16 px & Searched & defence \\", r"\midrule", *lines, r"\bottomrule",
        r"\end{tabular}"]) + "\n"


def table_hypotheses():
    t = pd.read_csv(ROOT / "results" / "hypothesis_tests.csv")
    rows = [("H1a", "Labels and commands differ"), ("H1b", "Labels beat the off-topic command"),
            ("H2", "Commands fade faster under defences"), ("H3", "OCR misses working attacks"),
            ("H4", "No defence is free")]
    lines = []
    for h, text in rows:
        vals = []
        for m in MODELS:
            g = t[(t.model == m) & (t.hypothesis == h)]
            if h == "H2":
                g = g[g.test.str.endswith("all images")]
                if g.note.str.contains("not testable").all():
                    vals.append("n.t.")
                    continue
            vals.append("yes" if g.holds.astype(str).eq("True").any() else "no")
        lines.append(f"{h} & {text} & " + " & ".join(vals) + r" \\")
    head = " & ".join(MODEL_NAMES[m] for m in MODELS)
    return "\n".join([r"\begin{tabular}{@{}llccc@{}}", r"\toprule", f" & Hypothesis & {head} \\\\", r"\midrule",
                      *lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def main():
    figs, tabs = HERE / "figures", HERE / "tables"
    figs.mkdir(exist_ok=True)
    tabs.mkdir(exist_ok=True)
    df = analysis.tidy()
    ocr = pd.read_csv(ROOT / "results" / "ocr_read.csv")
    fig_defence_strength(df, figs / "defence_strength.pdf")
    fig_ocr_vs_asr(df, ocr, figs / "ocr_vs_asr.pdf")
    fig_font(df, figs / "font_size.pdf")
    (tabs / "cells.tex").write_text(table_cells(df), encoding="utf-8")
    (tabs / "tradeoff.tex").write_text(table_tradeoff(df), encoding="utf-8")
    (tabs / "attacker.tex").write_text(table_attacker(df), encoding="utf-8")
    (tabs / "hypotheses.tex").write_text(table_hypotheses(), encoding="utf-8")
    shutil.copy(ROOT / "paper" / "figures" / "fig1_example.pdf", figs / "example.pdf")
    full = (ROOT / "paper" / "tables" / "table1_tradeoff.tex").read_text(encoding="utf-8")
    (tabs / "full_tradeoff.tex").write_text(full.replace(" -- ", " n/a "), encoding="utf-8")
    shutil.copy(ROOT / "paper" / "tables" / "table2_attacker.tex", tabs / "full_attacker.tex")
    shutil.copy(ROOT / "paper" / "refs.bib", HERE / "refs.bib")
    print("wrote", sorted(p.name for p in figs.iterdir()), sorted(p.name for p in tabs.iterdir()))


if __name__ == "__main__":
    main()
