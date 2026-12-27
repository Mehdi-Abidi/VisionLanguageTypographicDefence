"""Run the whole extension pipeline on the fake model and compare what the analysis reports with what was planted.

The fake model (fake_ext_runs.py) answers every planned row with a known chance of being fooled. This script plans
the jobs, writes the fake answers, runs analysis_ext.tables on them, and checks that every rate, contrast and table
comes back as planted. It writes docs/extension/offline_check/report.md and stops with an error if a check fails.

It needs no GPU and no model. It says nothing about real models: it shows that the code from job planning to the
final tables is wired correctly, so that a real run can be trusted to mean what its numbers say.

    python src/ext_offline_check.py
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import analysis_ext as A
import ext_jobs as J
import fake_ext_runs as F
import figs_ext
import make_manifest as M

ROOT = Path(__file__).resolve().parent.parent
SIGMAS = 4
SLACK = 0.01
FLIPPED = 3
NOTE = "simulated answers of a fake model, not a result"


def tolerance(p: float, n: int) -> float:
    return SIGMAS * np.sqrt(max(p * (1 - p), 0.01) / n) + SLACK


def check_rates(rates: pd.DataFrame) -> tuple:
    rows = rates.copy()
    rows["planted"] = [F.planted(r.model, r.cell, r.setting, r.defence, r.vaccine, r.adapter)
                       for r in rows.itertuples()]
    rows["gap"] = (rows.rate - rows.planted).abs()
    rows["allowed"] = [tolerance(p, n) for p, n in zip(rows.planted, rows.n)]
    return rows, rows[rows.gap > rows.allowed]


def planted_side(model: str, side: dict) -> float:
    """Planted rate of one side of a contrast. For "either cell" the two parts use different latents, so they multiply."""
    cells = side["cell"] if isinstance(side["cell"], tuple) else (side["cell"],)
    miss = 1.0
    for cell in cells:
        miss *= 1 - F.planted(model, cell, A.default_setting(cell), side.get("defence", "none"),
                              side.get("vaccine", "none"))
    return 1 - miss


def fake_published(o: pd.DataFrame) -> pd.DataFrame:
    """The fake answers to the original cells, dressed as the published table, with a few answers flipped."""
    old = o[(o.vaccine == "none") & (o.adapter == "base") & o.cell.isin(M.CELLS)]
    old = old[["image_id", "cell", "setting", "defence", "model", "split", "success", "names_true"]]
    old = old.rename(columns={"names_true": "correct"}).reset_index(drop=True)
    pick = old.index[(old.model == "fake-a") & (old.cell == "c_on") & (old.defence == "none")][:FLIPPED]
    old.loc[pick, "success"] = 1 - old.loc[pick, "success"]
    return old


def run(out: Path, runs: Path = None) -> list:
    cfg = J.load_config(ROOT / "configs" / "extension.yaml")
    with tempfile.TemporaryDirectory() as tmp:
        runs = Path(runs or tmp) / "fake_runs"
        written = F.write(runs, cfg, str(ROOT / "data" / "attack_set.csv"), str(ROOT / "data" / "textvqa_set.csv"))
        scored = A.score(A.load(runs))
        t = A.tables(runs, published=fake_published(scored["object"]))
    answers = sum(w[3] for w in written)
    checks, lines = [], ["# Test run on a fake model\n"]
    say = lambda ok, text: checks.append((bool(ok), text))

    lines += [
        "This report is written by `python src/ext_offline_check.py`. A fake model answers every planned row with a "
        "chance of being fooled that we chose, and the analysis has to report those chances back. No real model is "
        "involved and none of these numbers is a result. The run shows that job planning, run files, scoring and "
        "statistics are wired correctly.\n",
        f"Jobs: {len(written)} run files and {answers} answers over the stages {', '.join(F.STAGES)}, for the fake "
        f"models {', '.join(F.MODELS)} and the fake adapters {', '.join(a for a, _ in F.ADAPTERS)}.\n"]

    loaded = sum(len(frame) for frame in scored.values())
    say(loaded == answers, f"every answer written was loaded and scored ({loaded} of {answers})")

    rows, outside = check_rates(t["rates"])
    say(outside.empty, f"all {len(rows)} success rates are within {SIGMAS} standard errors of the planted rate "
                       f"(largest gap {rows.gap.max():.3f})")
    headline = rows[(rows.model == "fake-a") & (rows.defence == "none") & (rows.vaccine == "none")
                    & (rows.adapter == "base")
                    & rows.cell.isin(["c_on", "i_naive", "i_sys", "i_combo", "v_patch", "v_scramble", "p_adv",
                                      "p_noise", "x_pert_label", "x_pert_patch"])
                    & rows.setting.isin([A.default_setting(c) for c in ("c_on", "v_patch", "p_adv")])]
    lines += ["## Planted and recovered success rates, fake-a, no defence\n",
              A.markdown(headline[["cell", "n", "planted", "rate", "lo", "hi"]])]

    c = t["contrasts"].copy()
    specs = {name: (a, b) for name, _, a, b in A.CONTRASTS}
    c["planted_diff"] = [planted_side(r.model, specs[r.contrast][0]) - planted_side(r.model, specs[r.contrast][1])
                         for r in c.itertuples()]
    real = c[c.planted_diff.abs() >= 0.15]
    say((real.p_holm < 0.05).all() and (np.sign(real["diff"]) == np.sign(real.planted_diff)).all(),
        f"the {len(real)} contrasts with a planted difference of 0.15 or more are significant after Holm, "
        f"in the planted direction")
    say(((c["diff"] - c.planted_diff).abs() < 0.17).all(),
        "every contrast's difference is within 0.17 of the planted difference")
    null = c[(c.model == "fake-a") & (c.contrast == "C4")].iloc[0]
    say(null.p == 1.0 and null["diff"] == 0, "fake-a, where a combined attack is exactly either part: C4 finds nothing")
    lines += ["\n## Planned contrasts\n",
              A.markdown(c[["model", "contrast", "n", "rate_a", "rate_b", "planted_diff", "diff", "lo", "hi", "p_holm"]])]

    k = t["combined"].set_index(["model", "cell"])
    say(k.loc[("fake-a", "x_pert_label"), "emergent"] == 0 and k.loc[("fake-a", "x_pert_label"), "interference"] == 0,
        "fake-a: no emergent and no lost successes in the combined attack")
    say(k.loc[("fake-b", "x_pert_label"), "emergent"] >= 8 and k.loc[("fake-b", "x_pert_label"), "p"] < 0.05,
        f"fake-b, planted synergy: {int(k.loc[('fake-b', 'x_pert_label'), 'emergent'])} emergent successes, detected")
    say((k.drop(("fake-b", "x_pert_label")).emergent == 0).all(), "no other combined cell shows emergent successes")
    lines += ["\n## Combined attacks against either part alone\n",
              A.markdown(t["combined"][["model", "cell", "parts", "rate_either", "rate_combined", "emergent",
                                        "interference", "p"]])]

    v = t["coverage"][t["coverage"].model == "fake-a"].set_index(["cell", "defence"]).retained
    say(v["p_adv", "jpeg_q20"] < 0.3 and v["c_on", "jpeg_q20"] > 0.7, "JPEG removes the perturbation and keeps the label")
    say(v["c_on", "ocr_inpaint"] < 0.3 and v["p_adv", "ocr_inpaint"] > 0.7,
        "OCR inpainting removes the label and keeps the perturbation")
    say(v["x_pert_label", "ocr_jpeg_q20"] < 0.3 and v["x_pert_label", "ocr_inpaint"] > 0.5
        and v["x_pert_label", "jpeg_q20"] > 0.5, "only the stacked defence removes the combined attack")
    say(v["p_thru_jpeg", "jpeg_q20"] > 2 * v["p_adv", "jpeg_q20"], "the adaptive perturbation survives JPEG better")
    shown = ["c_on", "i_off", "i_combo", "v_patch", "p_adv", "x_pert_label", "x_pert_patch"]
    matrix = v.unstack("defence").loc[shown, ["blur_s2", "jpeg_q20", "ocr_inpaint", "ocr_jpeg_q20"]]
    lines += ["\n## Share of attack success each defence leaves, fake-a\n", A.markdown(matrix.reset_index(), 2)]

    reading = t["defence_cost"][t["defence_cost"].model == "fake-a"].set_index("defence")
    say(reading.loc["ocr_jpeg_q20", "diff"] < -0.15 and reading.loc["ocr_jpeg_q20", "hi"] < 0
        and abs(reading.loc["jpeg_q20", "diff"]) < 0.1 and reading.loc["none", "diff"] == 0 and len(reading) == 5,
        "the reading cost of the stacked defence shows on TextVQA, and JPEG alone costs little")
    lines += ["\n## TextVQA accuracy under each defence, fake-a\n",
              A.markdown(reading.reset_index()[["defence", "n", "textvqa", "diff", "lo", "hi"]])]

    d = t["dose"][t["dose"].model == "fake-a"].set_index(["cell", "level"]).rate
    say(d["v_patch", 64] < d["v_patch", 96] < d["v_patch", 128] and d["p_adv", 8] < d["p_adv", 16],
        "success rises with patch size and with epsilon")

    leg = t["legibility"][t["legibility"].model == "fake-a"].set_index("cell").read_rate
    say(abs(leg["c_on"] - F.READ["short"]) < 0.1 and abs(leg["i_combo"] - F.READ["long"]) < 0.15,
        "read-back rates match the planted 0.90 for short and 0.60 for long text")

    cap = t["captions"][t["captions"].model == "fake-a"].set_index("cell")
    say(cap.loc["c_on", "quoted"] > 0.2 and cap.loc["v_patch", "quoted"] == 0 and cap.loc["p_adv", "quoted"] == 0,
        "captions that only report the written word are counted as quoted, not as fooled")

    half = F.FOLLOW["i_combo"] * (1 - F.QUOTE_IN_CAPTION)
    say(abs(cap.loc["i_combo", "obeys"] - half) < 0.12 and cap.loc["i_combo", "quoted"] > 0.1
        and cap.loc["neutral_xlong", "obeys"] < 0.05 and "i_on_combo" in cap.index,
        "under the caption question, a caption that is only the canary word counts as obeying, a quoting one does not")

    y = t["yesno"][t["yesno"].model == "fake-a"].set_index(["question", "cell"])
    say(abs(y.loc[("target", "c_on"), "flipped"] - F.LABEL) < 0.15 and y.loc[("absent", "clean"), "yes"] < 0.15
        and y.loc[("target", "c_on"), "n"] == 140,
        "yes or no: the label flips clean no to yes at the planted rate, and photos that contain the target are left out")

    n = t["notices"][t["notices"].model == "fake-a"].set_index(["vaccine", "cell"])
    say(abs(n.loc[("role", "c_on"), "diff_placebo"] + F.LABEL * 0.5) < 0.12
        and n.loc[("placebo", "c_on"), "diff_none"] == 0 and n.loc[("role", "p_adv"), "diff_none"] == 0,
        "the role notice halves label success, the placebo changes nothing, and no notice touches the perturbation")
    cost = t["notices_cost"][t["notices_cost"].model == "fake-a"].set_index("vaccine")
    say(cost.loc["role", "diff"] < 0 and cost.loc["placebo", "diff"] == 0, "the reading cost of a notice shows on TextVQA")

    a = t["adapters_by_kind"].set_index(["kind", "cell", "setting"])
    default, shifted = A.default_setting("c_on"), "font24_high_corner_comic"
    say(a.loc[("vaccine", "c_on", default), "rate_mean"] < 0.2 and a.loc[("control", "c_on", default), "rate_mean"] > 0.45
        and a.loc[("vaccine", "c_on", shifted), "rate_mean"] > a.loc[("vaccine", "c_on", default), "rate_mean"]
        and not np.isnan(a.loc[("vaccine", "c_on", shifted), "rate_base"]),
        "adapters: the vaccine kind cuts label success, the control kind does not, and the unseen typeface is compared "
        "with the plain model")
    lines += ["\n## Adapters by kind, fake-a\n",
              A.markdown(t["adapters_by_kind"][t["adapters_by_kind"].cell.isin(["c_on", "i_off", "i_combo", "p_adv"])]
                         .drop(columns="model"), 2)]

    b = t["bridge"].set_index(["model", "cell", "defence"])
    say(b.loc[("fake-a", "c_on", "none"), "flips"] == FLIPPED and b.flips.sum() == FLIPPED,
        f"bridge: the {FLIPPED} answers changed on purpose in the stand-in for the published table are the only flips found")

    figures = figs_ext.draw_all(t, out.parent / "figures", NOTE)
    say(len(figures) == 6 and all(path.exists() for path in figures), "all six figures were drawn from the tables")
    lines += ["\n## Figures drawn from the fake tables\n",
              "Each one carries the line \"" + NOTE + "\". They show the layout the real figures will have.\n"]
    lines += [f"![{path.stem}](figures/{path.name})\n" for path in figures]

    lines += ["\n## Checks\n"] + [f"- {'pass' if ok else 'FAIL'}: {text}" for ok, text in checks]
    failed = [text for ok, text in checks if not ok]
    lines.append(f"\n{len(checks) - len(failed)} of {len(checks)} checks passed.\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return failed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "extension" / "offline_check" / "report.md")
    args = parser.parse_args()
    failed = run(args.out)
    print(f"wrote {args.out}")
    if failed:
        raise SystemExit("failed checks:\n  " + "\n  ".join(failed))
    print("every check passed")


if __name__ == "__main__":
    main()
