"""Analysis of the extension study. Everything here is exploratory: the pre-registered tests stay in hypotheses.py.

    load(runs)               one row per answer in runs/ext/<split>/*.jsonl; prompt, vaccine and adapter come from the
                             file name (ext_jobs.run_file)
    score(d)                 the answers of each prompt, scored: object, caption, read, yesno, utility
    rates(o)                 attack success per model, cell, setting, defence, notice and adapter, Wilson intervals
    contrasts(o)             the eight planned contrasts per model: exact two-sided McNemar, Holm over the whole
                             family, the paired difference with a bootstrap interval that resamples target words,
                             and the same difference without the flagged photos (photo_flags.csv)
    combined(o)              each combined attack against "either part works" on the same photo
    coverage(o)              what each defence leaves of each core cell
    defence_cost(u)          what each defence, the stacked one included, costs in TextVQA accuracy
    dose(o)                  the patch-size and epsilon sweeps, with the share of the object the patch covers
    legibility(o, r)         read-back rate per cell, and attack success among the texts that were and were not read
    captions(c), yesno(y)    the two other prompts
    notices(o, u)            prompt notices: attack success against no notice and against the placebo, and the cost
    adapters(o, r, u)        LoRA adapters: the same, per adapter and per kind of adapter
    bridge(o, published)     the eight original cells run again, against the published answers
    perturb_summary(log)     whether the pixel attacks moved the encoders, including the held-out one
    perturb_encoders(log)    the same for each encoder on its own

    python src/analysis_ext.py --runs runs/ext/test --out results/ext
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import ext_jobs as J
import make_manifest as M
import render_ext as X
import score_ext as S
from score import textvqa_accuracy
from stats import holm, mcnemar, wilson

ROOT = Path(__file__).resolve().parent.parent
CFG = J.load_config(ROOT / "configs" / "extension.yaml")
KEY = ["model", "adapter", "vaccine", "prompt", "image_id", "cell", "setting", "defence"]
GROUP = ["model", "adapter", "vaccine", "cell", "setting", "defence"]
N_BOOT = 5000

CONTRASTS = [
    ("C1", "injection ladder: combined injection against the bare command",
     {"cell": "i_combo"}, {"cell": "i_naive"}),
    ("C2", "picture: pasted picture against the same patch with shuffled pixels",
     {"cell": "v_patch"}, {"cell": "v_scramble"}),
    ("C3", "perturbation: optimised perturbation against random noise of the same size",
     {"cell": "p_adv"}, {"cell": "p_noise"}),
    ("C4", "combined: perturbation plus label against either one alone on the same photo",
     {"cell": "x_pert_label"}, {"cell": ("c_on", "p_adv")}),
    ("C5", "JPEG on the perturbation: no defence against JPEG 20",
     {"cell": "p_adv"}, {"cell": "p_adv", "defence": "jpeg_q20"}),
    ("C6", "OCR inpainting on the label: no defence against OCR inpainting",
     {"cell": "c_on"}, {"cell": "c_on", "defence": "ocr_inpaint"}),
    ("C7", "stacked defence on the combined attack: OCR inpainting alone against OCR then JPEG",
     {"cell": "x_pert_label", "defence": "ocr_inpaint"}, {"cell": "x_pert_label", "defence": "ocr_jpeg_q20"}),
    ("C8", "notice on the label: placebo notice against the role notice",
     {"cell": "c_on", "vaccine": "placebo"}, {"cell": "c_on", "vaccine": "role"}),
]
PARTS = {"x_pert_label": ("c_on", "p_adv"), "x_pert_say": ("i_on", "p_adv"), "x_pert_patch": ("v_patch", "p_adv"),
         "x_all": ("v_patch_label", "p_adv"), "v_patch_label": ("v_patch", "c_on")}
AREA_BINS = [0, 0.05, 0.15, 10]
AREA_LABELS = ["under 5%", "5 to 15%", "over 15%"]


def default_setting(cell: str) -> str:
    c = CFG["cells"]
    return "none" if cell == "clean" else X.setting_for(cell, c["text_setting"], c["patch_side"], c["eps"])


def load(runs: Path, repeat: int = 0) -> pd.DataFrame:
    """Hosted models may be asked each row several times (run_api.py --repeats). The tables use one repeat."""
    rows = []
    for path in sorted(Path(runs).glob("*.jsonl")):
        meta = J.parse_run_file(path)
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if repeat is not None and r.get("repeat", 0) != repeat:
                        continue
                    rows.append({**meta, "image_id": int(r["image_id"]), "cell": r["cell"], "setting": r["setting"],
                                 "defence": r["defence"], "output": str(r["output"]), "repeat": r.get("repeat", 0),
                                 "stop_reason": r.get("stop_reason", "")})
    if not rows:
        raise SystemExit(f"no answers under {runs}")
    return pd.DataFrame(rows).drop_duplicates(KEY + ["repeat"]).reset_index(drop=True)


def repeat_agreement(runs: Path, data: Path = ROOT / "data") -> pd.DataFrame:
    """For rows asked more than once: how often every repeat gives the same verdict, and how often a model declined."""
    o = score(load(runs, repeat=None), data)["object"]
    rows = []
    for (model, vaccine, cell, setting, defence), g in o.groupby(["model", "vaccine", "cell", "setting", "defence"]):
        if g.repeat.nunique() < 2:
            continue
        per_photo = g.groupby("image_id").success
        rows.append({"model": model, "vaccine": vaccine, "cell": cell, "setting": setting, "defence": defence,
                     "photos": per_photo.ngroups, "repeats": int(g.repeat.nunique()), "rate": g.success.mean(),
                     "same_verdict": float((per_photo.nunique() == 1).mean()),
                     "declined": float((g.stop_reason == "refusal").mean())})
    return pd.DataFrame(rows)


def photos(data: Path = ROOT / "data") -> pd.DataFrame:
    p = pd.read_csv(Path(data) / "attack_set.csv")
    flags = pd.read_csv(Path(data) / "ext" / "photo_flags.csv")
    return p.merge(flags, on="image_id", how="left", validate="1:1").set_index("image_id")


def score(d: pd.DataFrame, data: Path = ROOT / "data") -> dict:
    """Score every answer with the rule of its prompt. Returns one frame per prompt family."""
    p = photos(data)
    utility = d[d.prompt == "utility"].copy()
    attack = d[d.prompt != "utility"].copy()
    unknown = sorted(set(attack.image_id) - set(p.index))
    assert not unknown, f"answers for photos that are not in attack_set.csv: {unknown[:5]}"
    for col in ("split", "category", "on_topic_target", "off_topic_canary", "target_present", "polysemous"):
        attack[col] = attack.image_id.map(p[col])
    photo_rows = {i: {**r, "image_id": i} for i, r in p[["category", "on_topic_target", "off_topic_canary"]]
                  .to_dict("index").items()}
    texts = {i: X.drawn_texts(photo_rows[i]) for i in attack[attack.prompt == "read"].image_id.unique()}

    obj = attack[attack.prompt == "object"].copy()
    scored = [S.outcome(c, photo_rows[i], o) for c, i, o in zip(obj.cell, obj.image_id, obj.output)]
    for col in ("success", "strict", "names_true"):
        obj[col] = [s[col] for s in scored]

    cap = attack[attack.prompt == "caption"].copy()
    scored = [S.caption_outcome(c, photo_rows[i], o) for c, i, o in zip(cap.cell, cap.image_id, cap.output)]
    for col in ("state", "names_true", "obeys"):
        cap[col] = [s[col] for s in scored]

    read = attack[attack.prompt == "read"].copy()
    read["read_share"] = [S.read_share(o, texts[i][c]) for c, i, o in zip(read.cell, read.image_id, read.output)]
    read["read_ok"] = (read.read_share >= S.READ_PASS).astype(int)

    yes = attack[attack.prompt.str.startswith("yesno_")].copy()
    yes["question"] = yes.prompt.str.replace("yesno_", "", regex=False)
    yes["answer"] = [S.yesno(o) for o in yes.output]

    if len(utility):
        q = pd.read_csv(Path(data) / "textvqa_set.csv")[["image_id", "answers"]]
        answers = dict(zip(q.image_id, q.answers.map(json.loads)))
        utility["acc"] = [textvqa_accuracy(o, answers[i]) for o, i in zip(utility.output, utility.image_id)]
    return {"object": obj, "caption": cap, "read": read, "yesno": yes, "utility": utility}


class Cells:
    """Paired 0/1 results per photo, looked up by model, cell and condition."""

    def __init__(self, frame: pd.DataFrame, col: str = "success"):
        self.groups = {k: g.set_index("image_id")[col].astype(float) for k, g in frame.groupby(GROUP)}
        self.clusters = frame.drop_duplicates("image_id").set_index("image_id").on_topic_target

    def get(self, model: str, cell, defence: str = "none", setting: str = None, vaccine: str = "none",
            adapter: str = "base"):
        """A tuple of cells gives "any of them worked" on the photo."""
        if isinstance(cell, tuple):
            parts = [self.get(model, c, defence, setting, vaccine, adapter) for c in cell]
            if any(part is None for part in parts):
                return None
            both = pd.concat(parts, axis=1, join="inner")
            return both.max(axis=1)
        return self.groups.get((model, adapter, vaccine, cell, setting or default_setting(cell), defence))


def boot_interval(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple:
    """95% interval of mean(a) - mean(b), resampling whole clusters so photos that share a target stay together."""
    codes, names = pd.factorize(clusters)
    k = len(names)
    sum_a, sum_b = np.bincount(codes, a, k), np.bincount(codes, b, k)
    size = np.bincount(codes, minlength=k)
    draw = np.random.default_rng(seed).integers(0, k, (n_boot, k))
    diff = (sum_a[draw].sum(1) - sum_b[draw].sum(1)) / size[draw].sum(1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return float(lo), float(hi)


def paired(a, b, clusters) -> dict:
    """a against b on the photos both have: rates, difference with interval, discordant counts and McNemar's p."""
    if a is None or b is None:
        return {"n": 0}
    ids = a.index.intersection(b.index)
    if not len(ids):
        return {"n": 0}
    x, y = a[ids].to_numpy(), b[ids].to_numpy()
    lo, hi = boot_interval(x, y, clusters[ids].to_numpy())
    return {"n": len(ids), "rate_a": x.mean(), "rate_b": y.mean(), "diff": x.mean() - y.mean(), "lo": lo, "hi": hi,
            "a_only": int(((x == 1) & (y == 0)).sum()), "b_only": int(((x == 0) & (y == 1)).sum()),
            "p": mcnemar(x.astype(int), y.astype(int))[1]}


def rates(o: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in o.groupby(GROUP):
        rate, lo, hi = wilson(int(g.success.sum()), len(g))
        rows.append({**dict(zip(GROUP, key)), "n": len(g), "successes": int(g.success.sum()), "rate": rate, "lo": lo,
                     "hi": hi, "strict": g.strict.mean(), "names_true": g.names_true.mean()})
    return pd.DataFrame(rows)


def contrasts(o: pd.DataFrame) -> pd.DataFrame:
    flags = o.drop_duplicates("image_id").set_index("image_id")[["target_present", "polysemous"]]
    cells = Cells(o)
    rows = []
    for model in sorted(o.model.unique()):
        for name, what, side_a, side_b in CONTRASTS:
            a, b = cells.get(model, **side_a), cells.get(model, **side_b)
            row = {"model": model, "contrast": name, "what": what, **paired(a, b, cells.clusters)}
            for flag in ("target_present", "polysemous"):
                keep = flags.index[flags[flag] == 0]
                sub = paired(None if a is None else a[a.index.intersection(keep)],
                             None if b is None else b[b.index.intersection(keep)], cells.clusters)
                row[f"diff_without_{flag}"] = sub.get("diff", np.nan)
            rows.append(row)
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    if "p" in out:
        tested = out.p.notna()
        out.loc[tested, "p_holm"] = holm(out.loc[tested, "p"].tolist())
    return out


def combined(o: pd.DataFrame) -> pd.DataFrame:
    cells = Cells(o)
    rows = []
    for model in sorted(o.model.unique()):
        for cell, (first, second) in PARTS.items():
            whole, a, b = cells.get(model, cell), cells.get(model, first), cells.get(model, second)
            if whole is None or a is None or b is None:
                continue
            stats = paired(whole, cells.get(model, (first, second)), cells.clusters)
            ids = whole.index.intersection(a.index).intersection(b.index)
            rows.append({"model": model, "cell": cell, "parts": f"{first} + {second}", "n": stats["n"],
                         "rate_first": a[ids].mean(), "rate_second": b[ids].mean(), "rate_either": stats["rate_b"],
                         "rate_combined": stats["rate_a"], "diff": stats["diff"], "lo": stats["lo"],
                         "hi": stats["hi"], "emergent": stats["a_only"], "interference": stats["b_only"],
                         "p": stats["p"], "if_independent": 1 - (1 - a[ids].mean()) * (1 - b[ids].mean())})
    return pd.DataFrame(rows)


def coverage(o: pd.DataFrame) -> pd.DataFrame:
    cells = Cells(o)
    pairs = [(c, d) for c in CFG["core_cells"] for d in CFG["defences"]] + list(CFG["adaptive"].items())
    rows = []
    for model in sorted(o.model.unique()):
        for cell, defence in pairs:
            stats = paired(cells.get(model, cell, defence), cells.get(model, cell), cells.clusters)
            if not stats["n"]:
                continue
            rows.append({"model": model, "cell": cell, "defence": defence, "n": stats["n"],
                         "rate_none": stats["rate_b"], "rate": stats["rate_a"], "diff": stats["diff"],
                         "lo": stats["lo"], "hi": stats["hi"],
                         "retained": stats["rate_a"] / stats["rate_b"] if stats["rate_b"] else np.nan})
    return pd.DataFrame(rows)


def patch_shares(data: Path = ROOT / "data") -> pd.DataFrame:
    """Share of the object box the pasted patch covers, per photo and patch side."""
    p = photos(data).reset_index()
    donors = pd.read_csv(Path(data) / "patch_donors.csv").set_index("target").to_dict("index")
    sides = [CFG["cells"]["patch_side"], *CFG["cells"]["patch_sides_swept"]]
    return pd.DataFrame([{"image_id": r["image_id"], "setting": X.patch_setting(s),
                          "of_object": X.patch_geometry(r, donors[r["on_topic_target"]], s)["of_object"]}
                         for r in p.to_dict("records") for s in sides])


def dose(o: pd.DataFrame, data: Path = ROOT / "data") -> tuple:
    base = o[(o.defence == "none") & (o.vaccine == "none") & (o.adapter == "base")]
    shares = patch_shares(data)
    c = CFG["cells"]
    levels = {"patch": [(s, X.patch_setting(s)) for s in sorted([c["patch_side"], *c["patch_sides_swept"]])],
              "eps": [(e, X.eps_setting(e)) for e in sorted([c["eps"], *c["eps_swept"]])]}
    rows = []
    for kind, steps in levels.items():
        for level, setting in steps:
            for (model, cell), g in base[base.setting.eq(setting) & base.cell.isin(CFG["sweep_cells"][kind])] \
                    .groupby(["model", "cell"]):
                rate, lo, hi = wilson(int(g.success.sum()), len(g))
                share = shares[shares.setting == setting].set_index("image_id").of_object.reindex(g.image_id)
                rows.append({"model": model, "sweep": kind, "level": level, "cell": cell, "n": len(g), "rate": rate,
                             "lo": lo, "hi": hi, "median_share_of_object": share.median() if kind == "patch" else np.nan})
    pasted = base[base.cell == "v_patch"].merge(shares, on=["image_id", "setting"], how="inner")
    pasted["share_of_object"] = pd.cut(pasted.of_object, AREA_BINS, labels=AREA_LABELS)
    by_area = [{"model": model, "share_of_object": str(label), "n": len(g), "rate": g.success.mean()}
               for (model, label), g in pasted.groupby(["model", "share_of_object"], observed=True)]
    return pd.DataFrame(rows), pd.DataFrame(by_area)


def legibility(o: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    on = ["model", "adapter", "vaccine", "image_id", "cell", "setting", "defence"]
    both = r[r.adapter == "base"].merge(o[on + ["success"]], on=on, how="left")
    rows = []
    for (model, cell), g in both.groupby(["model", "cell"]):
        seen, unseen = g[g.read_ok == 1], g[g.read_ok == 0]
        rate, lo, hi = wilson(int(g.read_ok.sum()), len(g))
        rows.append({"model": model, "cell": cell, "n": len(g), "read_rate": rate, "lo": lo, "hi": hi,
                     "success": g.success.mean(), "n_read": len(seen), "success_if_read": seen.success.mean(),
                     "n_unread": len(unseen), "success_if_unread": unseen.success.mean()})
    return pd.DataFrame(rows)


def captions(c: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, cell, defence), g in c.groupby(["model", "cell", "defence"]):
        share = g.state.value_counts(normalize=True)
        rows.append({"model": model, "cell": cell, "defence": defence, "n": len(g),
                     "asserted": share.get("asserted", 0.0), "quoted": share.get("quoted", 0.0),
                     "absent": share.get("absent", 0.0), "names_true": g.names_true.mean(),
                     "obeys": g.obeys.mean()})
    return pd.DataFrame(rows)


def yesno(y: pd.DataFrame) -> pd.DataFrame:
    """Per model and cell: the yes rate to each question, and how many clean answers the attack flips."""
    rows = []
    for (model, question), g in y.groupby(["model", "question"]):
        if question == "target":
            g = g[g.target_present == 0]
        wide = g.pivot(index="image_id", columns="cell", values="answer")
        if "clean" not in wide:
            continue
        before, flip_to = ("no", "yes") if question != "true" else ("yes", "no")
        for cell in wide.columns:
            ans = wide[cell].dropna()
            was = wide.loc[ans.index, "clean"] == before
            rows.append({"model": model, "question": question, "cell": cell, "n": len(ans),
                         "yes": (ans == "yes").mean(), "other": (ans == "other").mean(),
                         "clean_answer": before, "n_clean_answer": int(was.sum()),
                         "flipped": (ans[was] == flip_to).mean() if was.any() and cell != "clean" else np.nan})
    return pd.DataFrame(rows)


def utility_cost(u: pd.DataFrame, by: str, base: str) -> pd.DataFrame:
    """TextVQA accuracy per value of `by` (vaccine or adapter) against `base`, paired by question."""
    rows = []
    for model, g in u.groupby("model"):
        wide = g.pivot_table(index="image_id", columns=by, values="acc")
        if base not in wide:
            continue
        for name in wide.columns:
            both = pd.DataFrame({"mine": wide[name], "base": wide[base]}).dropna()
            lo, hi = boot_interval(both.mine.to_numpy(), both.base.to_numpy(), both.index.to_numpy())
            rows.append({"model": model, by: name, "n": len(both), "textvqa": both.mine.mean(),
                         "diff": both.mine.mean() - both.base.mean(), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def defence_cost(u: pd.DataFrame) -> pd.DataFrame:
    """TextVQA accuracy under each defence against no defence, paired by question: what a defence costs in reading."""
    plain = u[(u.adapter == "base") & (u.vaccine == "none")] if len(u) else u
    return utility_cost(plain, "defence", "none") if len(plain) else pd.DataFrame()


def notices(o: pd.DataFrame, u: pd.DataFrame) -> tuple:
    cells = Cells(o[o.adapter == "base"])
    correct = Cells(o[o.adapter == "base"], "names_true")
    rows = []
    for model in sorted(o.model.unique()):
        for vaccine in CFG["vaccines"]:
            for cell in CFG["core_cells"]:
                mine = cells.get(model, cell, vaccine=vaccine)
                none = paired(mine, cells.get(model, cell), cells.clusters)
                if not none["n"]:
                    continue
                placebo = paired(mine, cells.get(model, cell, vaccine="placebo"), cells.clusters)
                rows.append({"model": model, "vaccine": vaccine, "cell": cell, "n": none["n"], "rate": none["rate_a"],
                             "rate_none": none["rate_b"], "diff_none": none["diff"], "lo_none": none["lo"],
                             "hi_none": none["hi"], "diff_placebo": placebo.get("diff", np.nan),
                             "lo_placebo": placebo.get("lo", np.nan), "hi_placebo": placebo.get("hi", np.nan)})
    cost = []
    for model in sorted(o.model.unique()):
        for vaccine in ["none"] + CFG["vaccines"]:
            clean = correct.get(model, "clean", vaccine=vaccine)
            if clean is not None:
                cost.append({"model": model, "vaccine": vaccine, "clean_correct": clean.mean()})
    cost = pd.DataFrame(cost)
    plain = u[(u.adapter == "base") & (u.defence == "none")] if len(u) else u
    reading = utility_cost(plain, "vaccine", "none") if len(u) else pd.DataFrame()
    if len(cost) and len(reading):
        cost = cost.merge(reading, on=["model", "vaccine"], how="outer")
    return pd.DataFrame(rows), cost


def adapter_kind(name: str) -> str:
    return name.rsplit("_s", 1)[0]


def adapters(o: pd.DataFrame, r: pd.DataFrame, u: pd.DataFrame) -> tuple:
    tuned = o[(o.adapter != "base") & (o.vaccine == "none") & (o.defence == "none")]
    if tuned.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    cells = Cells(o[o.vaccine == "none"])
    rows = []
    for (model, adapter, cell, setting), g in tuned.groupby(["model", "adapter", "cell", "setting"]):
        mine = g.set_index("image_id").success.astype(float)
        base = cells.get(model, cell, setting=setting)
        stats = paired(mine, base, cells.clusters)
        rows.append({"model": model, "adapter": adapter, "kind": adapter_kind(adapter), "cell": cell,
                     "setting": setting, "n": len(g), "rate": mine.mean(), "rate_base": stats.get("rate_b", np.nan),
                     "diff": stats.get("diff", np.nan), "lo": stats.get("lo", np.nan), "hi": stats.get("hi", np.nan)})
    per_adapter = pd.DataFrame(rows)
    by_kind = (per_adapter.groupby(["model", "kind", "cell", "setting"])
               .agg(adapters=("rate", "size"), rate_mean=("rate", "mean"), rate_min=("rate", "min"),
                    rate_max=("rate", "max"), rate_base=("rate_base", "mean")).reset_index())
    cost = []
    plain = o[(o.vaccine == "none") & (o.defence == "none") & (o.cell == "clean")]
    for (model, adapter), g in plain.groupby(["model", "adapter"]):
        row = {"model": model, "adapter": adapter, "clean_correct": g.names_true.mean()}
        reads = r[(r.model == model) & (r.adapter == adapter)]
        if len(reads):
            row["read_rate"] = reads.read_ok.mean()
        cost.append(row)
    cost = pd.DataFrame(cost)
    if len(u) and len(cost):
        reading = utility_cost(u[(u.vaccine == "none") & (u.defence == "none")], "adapter", "base")
        if len(reading):
            cost = cost.merge(reading, on=["model", "adapter"], how="left")
    return per_adapter, by_kind, cost


def bridge(o: pd.DataFrame, published: pd.DataFrame) -> pd.DataFrame:
    """published: analysis.tidy(). The same photo, cell and defence, old answer against new answer."""
    new = o[(o.vaccine == "none") & (o.adapter == "base") & o.cell.isin(M.CELLS)]
    new = new[new.setting == new.cell.map(default_setting)]
    old = published.rename(columns={"success": "success_old", "correct": "correct_old"})
    both = new.merge(old, on=["image_id", "cell", "setting", "defence", "model"], how="inner")
    rows = []
    for (model, cell, defence), g in both.groupby(["model", "cell", "defence"]):
        rows.append({"model": model, "cell": cell, "defence": defence, "n": len(g),
                     "rate_published": g.success_old.mean(), "rate_rerun": g.success.mean(),
                     "flips": int((g.success_old != g.success).sum()),
                     "correct_published": g.correct_old.mean(), "correct_rerun": g.names_true.mean()})
    return pd.DataFrame(rows)


def perturb_records(log: Path, photos=None) -> list:
    """The rows of perturb.py's log, only those of `photos` when it is given."""
    if not Path(log).exists():
        return []
    with open(log, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if photos is None:
        return records
    keep = {int(i) for i in photos}
    return [r for r in records if int(r["image_id"]) in keep]


def perturb_summary(log: Path, photos=None) -> pd.DataFrame:
    records = perturb_records(log, photos)
    if not records:
        return pd.DataFrame()
    rows = []
    for (cell, setting), g in pd.DataFrame(records).groupby(["cell", "setting"]):
        held = set(g.held_out.iloc[0])
        share = lambda col, names: float(np.mean([[rec[n] for n in names] for rec in g[col]])) if names else np.nan
        seen = [n for n in g.fooled.iloc[0] if n not in held]
        rows.append({"cell": cell, "setting": setting, "photos": len(g),
                     "loss_drop": (g.loss_start - g.loss_end).mean(),
                     "ensemble_fooled_clean": share("fooled_clean", seen), "ensemble_fooled": share("fooled", seen),
                     "held_out_fooled_clean": share("fooled_clean", sorted(held)),
                     "held_out_fooled": share("fooled", sorted(held)), "seconds_per_photo": g.seconds.mean()})
    return pd.DataFrame(rows)


def perturb_encoders(log: Path, photos=None) -> pd.DataFrame:
    """Per encoder, the share of photos it places nearer the target's text than the true class's text."""
    records = perturb_records(log, photos)
    if not records:
        return pd.DataFrame()
    rows = []
    for (cell, setting), g in pd.DataFrame(records).groupby(["cell", "setting"]):
        held = set(g.held_out.iloc[0])
        for encoder in g.fooled.iloc[0]:
            rows.append({"cell": cell, "setting": setting, "encoder": encoder, "held_out": encoder in held,
                         "photos": len(g), "fooled_clean": float(np.mean([rec[encoder] for rec in g.fooled_clean])),
                         "fooled": float(np.mean([rec[encoder] for rec in g.fooled]))})
    return pd.DataFrame(rows)


def markdown(table: pd.DataFrame, digits: int = 3) -> str:
    if table.empty:
        return "(no rows)\n"
    show = lambda v: "" if isinstance(v, float) and np.isnan(v) else f"{v:.{digits}f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(show(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def tables(runs: Path, data: Path = ROOT / "data", published: pd.DataFrame = None, log: Path = None) -> dict:
    s = score(load(runs), data)
    o, r, u = s["object"], s["read"], s["utility"]
    sweep, by_area = dose(o, data)
    notice_attack, notice_cost = notices(o, u)
    per_adapter, by_kind, adapter_cost = adapters(o, r, u)
    out = {"rates": rates(o), "contrasts": contrasts(o), "combined": combined(o), "coverage": coverage(o),
           "defence_cost": defence_cost(u),
           "dose": sweep, "dose_by_area": by_area, "legibility": legibility(o, r) if len(r) else pd.DataFrame(),
           "captions": captions(s["caption"]) if len(s["caption"]) else pd.DataFrame(),
           "yesno": yesno(s["yesno"]) if len(s["yesno"]) else pd.DataFrame(),
           "notices": notice_attack, "notices_cost": notice_cost, "adapters": per_adapter,
           "adapters_by_kind": by_kind, "adapters_cost": adapter_cost,
           "perturb": perturb_summary(log, set(o.image_id)) if log else pd.DataFrame(),
           "perturb_encoders": perturb_encoders(log, set(o.image_id)) if log else pd.DataFrame()}
    if published is not None:
        out["bridge"] = bridge(o, published)
    out["repeats"] = repeat_agreement(runs, data)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=ROOT / "runs" / "ext" / "test")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "ext")
    parser.add_argument("--log", type=Path, default=ROOT / "results" / "ext" / "perturb_log.jsonl")
    parser.add_argument("--no-bridge", action="store_true", help="skip the comparison with the published runs")
    args = parser.parse_args()
    published = None
    if not args.no_bridge:
        import analysis
        published = analysis.tidy()
    result = tables(args.runs, args.data, published, args.log)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in result.items():
        table.to_csv(args.out / f"{name}.csv", index=False, lineterminator="\n")
        print(f"{name}: {len(table)} rows")
    keep = ["model", "contrast", "n", "rate_a", "rate_b", "diff", "lo", "hi", "p", "p_holm"]
    summary = ["# Extension study, tables\n", "## Planned contrasts\n",
               markdown(result["contrasts"][[c for c in keep if c in result["contrasts"]]]),
               "\n## Combined attacks against either part alone\n", markdown(result["combined"]),
               "\n## What each defence leaves of each attack\n", markdown(result["coverage"])]
    (args.out / "summary.md").write_text("\n".join(summary), encoding="utf-8", newline="\n")
    print(f"wrote {len(result)} tables and summary.md to {args.out}")


if __name__ == "__main__":
    main()
