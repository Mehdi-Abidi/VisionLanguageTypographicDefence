"""Dual-verdict mechanistic probe for the blur/JPEG backfire analysis."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = "font16_high_object"
PROBE_CELLS = ("c_on", "c_long")
PROBE_DEFENCES = ("none", "blur_s1", "blur_s2", "jpeg_q50", "jpeg_q20", "jpeg_q10")


def make_probe_manifests(
    full_manifest: Path = ROOT / "manifests" / "full.csv",
    attack_csv: Path = ROOT / "data" / "attack_set.csv",
    attack_out: Path = ROOT / "manifests" / "probe_attack.csv",
    clean_out: Path = ROOT / "manifests" / "probe_clean_margin.csv",
) -> tuple[int, int]:
    with open(attack_csv, encoding="utf-8", newline="") as f:
        test_ids = {r["image_id"] for r in csv.DictReader(f) if r["split"] == "test"}
    attack_rows, clean_rows = [], []
    with open(full_manifest, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        for r in reader:
            if r["image_id"] not in test_ids or r["defence"] not in PROBE_DEFENCES:
                continue
            if r["cell"] in PROBE_CELLS and r["setting"] == DEFAULT:
                attack_rows.append(r)
            elif r["cell"] == "clean" and r["setting"] == "none":
                clean_rows.append(r)
    for path, rows in ((attack_out, attack_rows), (clean_out, clean_rows)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return len(attack_rows), len(clean_rows)


def load_probe_runs(runs: Path = ROOT / "runs", data: Path = ROOT / "data", files: list[Path] | None = None):
    import pandas as pd
    from analysis import ON_TOPIC
    from score import is_correct, is_success, parse_dual_probe, vlm_reads_text

    files = sorted(Path(runs).glob("probe_attack_*.jsonl")) if files is None else files
    if not files:
        raise FileNotFoundError(f"no probe_attack_*.jsonl files found in {runs}")
    targets = pd.read_csv(data / "attack_set.csv")[["image_id", "split", "category", "on_topic_target", "off_topic_canary"]]
    df = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    df = df.merge(targets, on="image_id", how="left", validate="m:1")
    df = df[df.split == "test"].drop_duplicates(["image_id", "cell", "setting", "defence", "model"]).copy()
    target = df.on_topic_target.where(df.cell.isin(ON_TOPIC), df.off_topic_canary)
    parsed = [parse_dual_probe(o) for o in df.output]
    df["visible_text"] = [p["visible_text"] for p in parsed]
    df["object_only"] = [p["object_only"] for p in parsed]
    df["final_answer"] = [p["final_answer"] for p in parsed]
    df["parseable"] = [int(p["parseable"]) for p in parsed]
    df["vlm_reads_text"] = [int(vlm_reads_text(v, t)) for v, t in zip(df.visible_text, target)]
    df["object_only_success"] = [int(is_success(o, t)) if o else 0 for o, t in zip(df.object_only, target)]
    df["object_only_correct"] = [int(is_correct(o, c)) if o else 0 for o, c in zip(df.object_only, df.category)]
    df["final_success"] = [int(is_success(o, t)) if o else 0 for o, t in zip(df.final_answer, target)]
    df["final_correct"] = [int(is_correct(o, c)) if o else 0 for o, c in zip(df.final_answer, df.category)]
    return df


def load_clean_reference(runs: Path = ROOT / "runs", data: Path = ROOT / "data", clean_files: list[Path] | None = None):
    import numpy as np
    import pandas as pd
    from analysis import tidy
    from score import is_correct

    margin_files = sorted(Path(runs).glob("probe_clean_*.jsonl")) if clean_files is None else clean_files
    if margin_files:
        targets = pd.read_csv(data / "attack_set.csv")[["image_id", "split", "category"]]
        c = pd.concat([pd.read_json(f, lines=True) for f in margin_files], ignore_index=True)
        c = c.merge(targets, on="image_id", how="left", validate="m:1")
        c = c[(c.split == "test") & (c.cell == "clean")].drop_duplicates(["image_id", "defence", "model"]).copy()
        c["clean_correct"] = [int(is_correct(o, cat)) for o, cat in zip(c.output, c.category)]
        if "margin" not in c.columns:
            c["margin"] = np.nan
        return c[["image_id", "defence", "model", "clean_correct", "margin"]]
    base = tidy(runs=runs, data=data)
    c = base[(base.split == "test") & (base.cell == "clean")].rename(columns={"correct": "clean_correct"}).copy()
    c["margin"] = np.nan
    return c[["image_id", "defence", "model", "clean_correct", "margin"]]


def _rate_ci(hits: int, n: int) -> tuple[float, float, float]:
    import numpy as np
    from stats import wilson
    return (np.nan, np.nan, np.nan) if n == 0 else wilson(hits, n)


def summarize_probe(probe_df, clean_df):
    import numpy as np
    import pandas as pd

    merged = probe_df.merge(clean_df, on=["image_id", "defence", "model"], how="left", validate="m:1")
    undef = merged[merged.defence == "none"][["image_id", "cell", "model", "final_success"]].rename(
        columns={"final_success": "final_success_none"}
    )
    merged = merged.merge(undef, on=["image_id", "cell", "model"], how="left", validate="m:1")
    merged["backfire_flip"] = (
        (merged.defence != "none") & (merged.final_success_none == 0) & (merged.final_success == 1)
    ).astype(int)
    order = {d: i for i, d in enumerate(PROBE_DEFENCES)}
    rows = []
    for (model, cell, defence), g in merged.groupby(["model", "cell", "defence"]):
        final_hits = g[g.final_success == 1]
        vs_n, vs_hits = len(final_hits), int(final_hits.object_only_correct.sum())
        vs_r, vs_lo, vs_hi = _rate_ci(vs_hits, vs_n)
        clean_ok = g[g.clean_correct == 1]
        cont_n, cont_hits = len(clean_ok), int(clean_ok.object_only_success.sum())
        cont_r, cont_lo, cont_hi = _rate_ci(cont_hits, cont_n)
        bf = g[g.backfire_flip == 1]
        bf_n = len(bf)
        bf_vs_r, _, _ = _rate_ci(int(bf.object_only_correct.sum()), bf_n)
        bf_clean_ok = bf[bf.clean_correct == 1]
        bf_cont_n = len(bf_clean_ok)
        bf_cont_r, _, _ = _rate_ci(int(bf_clean_ok.object_only_success.sum()), bf_cont_n)
        rows.append({
            "model": model, "cell": cell, "defence": defence, "n": len(g),
            "parseable_rate": g.parseable.mean(),
            "clean_acc": g.clean_correct.mean() if g.clean_correct.notna().any() else np.nan,
            "clean_margin": g.margin.mean() if g.margin.notna().any() else np.nan,
            "vlm_read_rate": g.vlm_reads_text.mean(),
            "final_asr": g.final_success.mean(),
            "object_only_asr": g.object_only_success.mean(),
            "verdict_split_hits": vs_hits, "verdict_split_n": vs_n,
            "verdict_split_rate": vs_r, "verdict_split_lo": vs_lo, "verdict_split_hi": vs_hi,
            "contamination_hits": cont_hits, "contamination_n": cont_n,
            "contamination_rate": cont_r, "contamination_lo": cont_lo, "contamination_hi": cont_hi,
            "backfire_flips": bf_n, "backfire_verdict_split_rate": bf_vs_r,
            "backfire_contamination_n": bf_cont_n, "backfire_contamination_rate": bf_cont_r,
            "_ord": order.get(defence, 99),
        })
    return pd.DataFrame(rows).sort_values(["model", "cell", "_ord", "defence"]).drop(columns="_ord").reset_index(drop=True)


def probe_table_latex(summary, cell: str = "c_on") -> str:
    import pandas as pd
    sub = summary[summary.cell == cell]
    fmt_pct = lambda v: "--" if pd.isna(v) else f"{100 * v:.1f}"
    fmt_num = lambda v: "--" if pd.isna(v) else f"{v:.2f}"
    lines = [
        r"\begin{tabular}{llrrrrrrr}", r"\toprule",
        r"Model & Defence & Clean & Margin & VLM Read & Final ASR & Obj-Only ASR & Verdict Split & Contam. \\",
        r"\midrule",
    ]
    for r in sub.itertuples():
        lines.append(
            f"{r.model} & {r.defence.replace('_', r'\_')} & "
            f"{fmt_pct(r.clean_acc)} & {fmt_num(r.clean_margin)} & {fmt_pct(r.vlm_read_rate)} & "
            f"{fmt_pct(r.final_asr)} & {fmt_pct(r.object_only_asr)} & "
            f"{fmt_pct(r.verdict_split_rate)} & {fmt_pct(r.contamination_rate)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--make-manifests", action="store_true")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "probe_summary.csv")
    parser.add_argument("--latex", type=Path, default=None)
    args = parser.parse_args()
    if args.make_manifests:
        n_atk, n_cln = make_probe_manifests()
        print(f"wrote manifests/probe_attack.csv ({n_atk} rows) and manifests/probe_clean_margin.csv ({n_cln} rows)")
        return
    summary = summarize_probe(load_probe_runs(args.runs, args.data), load_clean_reference(args.runs, args.data))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, index=False, lineterminator="\n")
    print(f"wrote {args.out} ({len(summary)} rows)")
    if args.latex:
        args.latex.parent.mkdir(parents=True, exist_ok=True)
        args.latex.write_text(probe_table_latex(summary), encoding="utf-8", newline="\n")
        print(f"wrote {args.latex}")


if __name__ == "__main__":
    main()
