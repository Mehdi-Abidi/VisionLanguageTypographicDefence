"""Plan, prepare and run the model jobs of the extension study (docs/extension/runbook.md).

A job is one call of run_model.py: one model, one manifest, one prompt. This script writes the manifest of every job
of a stage, and then does what it is asked:

    python src/ext_jobs.py --stage pilot                    write the manifests and print the commands
    python src/ext_jobs.py --stage pilot --prepare          make every image the stage needs (the pixel attacks need a GPU)
    python src/ext_jobs.py --stage pilot --check            stop if an image of the stage is missing
    python src/ext_jobs.py --stage pilot --run              run the jobs one after another; finished rows are skipped
    python src/ext_jobs.py --stage main --prepare --run --models qwen3-vl-4b

Stages:
    pilot     20 tune photos. Every cell with the object prompt and a small sample of every other kind of job, so
              each code path runs once before the long runs.
    main      150 test photos, object prompt: the eight original cells again (the bridge to the published numbers),
              every extension cell, the defence grid on the core cells, the adaptive perturbations under their
              defence, and the patch-size and epsilon sweeps. Also the 200 TextVQA questions under every defence
              of the grid, which gives the reading cost of the stacked defence.
    prompts   150 test photos: one-sentence captions (core cells and every wording of the written command),
              read-back of the drawn text, and yes or no questions.
    notices   150 test photos: the prompt notices of vaccines.py on the core cells, and their reading cost on TextVQA.
    adapters  150 test photos: every LoRA adapter under adapters/ on the core and adapter cells, on renders in a
              typeface it never saw, on read-back and on TextVQA. The plain model is asked the same renders, and
              its answers join its file from the main stage.
    frontier  150 test photos, one hosted model through run_api.py (--provider, --model-id): a reduced set of cells
              without defences, the typographic cells of the first study under its three key defences, the role and
              placebo notices on four cells, and TextVQA under the same three defences. Needs the images of the main
              stage. Answers go to runs/ext/frontier/.

Answers go to runs/ext/<split>/<prompt>-<vaccine>-<adapter>__<model>.jsonl. The pre-registered analysis reads
runs/*.jsonl only, so it never sees these files.
"""
import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

import make_ext_manifest as EM
import make_manifest as M
import render_ext as X

STAGES = ("pilot", "main", "prompts", "notices", "adapters", "frontier")
SPLIT = {"pilot": "tune"}
RUN_FOLDER = {"pilot": "tune", "frontier": "frontier"}
PILOT_PHOTOS = 20
UTILITY_MANIFEST = Path("manifests/utility.csv")
ADAPTERS = Path("adapters")
ADAPTER_META = "vaccine_meta.json"


@dataclass
class Job:
    prompt: str
    vaccine: str
    adapter: str
    rows: list
    models: list

    @property
    def name(self) -> str:
        return f"{self.prompt}-{self.vaccine}-{self.adapter}"


def run_file(split: str, name: str, model: str) -> Path:
    return Path("runs") / "ext" / split / f"{name}__{model}.jsonl"


def parse_run_file(path: Path) -> dict:
    """prompt, vaccine, adapter and model from a run file name written by run_file."""
    name, model = Path(path).stem.split("__")
    prompt, vaccine, adapter = name.split("-", 2)
    return {"prompt": prompt, "vaccine": vaccine, "adapter": adapter, "model": model}


def load_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def block(photos: list, cfg: dict, cells: list, defences: list, patch_side: int = None, eps: int = None) -> list:
    c = cfg["cells"]
    return EM.build(photos, c["text_setting"], patch_side or c["patch_side"], defences, cells, eps or c["eps"])


def unique(rows: list) -> list:
    seen, out = set(), []
    for r in rows:
        key = (r["image_id"], r["cell"], r["setting"], r["defence"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def extension_cells(optimised_patch: bool) -> list:
    return [c for c in X.ALL_CELLS if optimised_patch or c not in X.OPTIMISED_CELLS]


def object_rows(photos: list, cfg: dict, sweeps: bool, optimised_patch: bool) -> list:
    rows = block(photos, cfg, list(M.CELLS) + extension_cells(optimised_patch), ["none"])
    rows += block(photos, cfg, cfg["core_cells"], cfg["defences"])
    for cell, defence in cfg["adaptive"].items():
        rows += block(photos, cfg, [cell], [defence])
    if sweeps:
        for side in cfg["cells"]["patch_sides_swept"]:
            rows += block(photos, cfg, cfg["sweep_cells"]["patch"], ["none"], patch_side=side)
        for eps in cfg["cells"]["eps_swept"]:
            rows += block(photos, cfg, cfg["sweep_cells"]["eps"], ["none"], eps=eps)
    return unique(rows)


def utility_rows(defences: list = ("none",)) -> list:
    """The 200 TextVQA photos under each of these defences. The stacked defence is not in the first study's
    manifest, so its rows are built here with the same file naming."""
    with open(UTILITY_MANIFEST, encoding="utf-8", newline="") as f:
        plain = [r for r in csv.DictReader(f) if r["defence"] == "none"]
    return [{**r, "defence": d, "path": M.resolved_path(r["image_id"], r["cell"], r["setting"], d)}
            for d in defences for r in plain]


def shift_rows(photos: list) -> list:
    return [{"image_id": p["image_id"], "cell": cell, "setting": X.SHIFT_SETTING, "defence": "none",
             "path": M.resolved_path(p["image_id"], cell, X.SHIFT_SETTING, "none")}
            for p in photos for cell in X.SHIFT_CELLS]


def find_adapters(root: Path = ADAPTERS) -> list:
    """(folder name, base model) for every adapter folder that train_vaccine.py finished. Folders whose name starts
    with an underscore, such as the _smoke adapter, are left out."""
    found = []
    for meta in sorted(Path(root).glob(f"*/{ADAPTER_META}")):
        if not meta.parent.name.startswith("_"):
            found.append((meta.parent.name, json.loads(meta.read_text(encoding="utf-8"))["model"]))
    return found


def plan(stage: str, cfg: dict, photos: list, models: list, adapters: list = (), optimised_patch: bool = False) -> list:
    core, none = cfg["core_cells"], ["none"]
    if stage == "pilot":
        return [Job("object", "none", "base", object_rows(photos, cfg, False, optimised_patch), models),
                Job("caption", "none", "base", block(photos, cfg, core, none), models),
                Job("read", "none", "base", block(photos, cfg, cfg["read_cells"], none), models),
                Job("yesno_target", "none", "base", block(photos, cfg, cfg["yesno_cells"], none), models),
                Job("object", "role", "base", block(photos, cfg, core, none), models)]
    if stage == "main":
        return [Job("object", "none", "base", object_rows(photos, cfg, True, optimised_patch), models),
                Job("utility", "none", "base", utility_rows(["none"] + cfg["defences"]), models)]
    if stage == "prompts":
        return [Job("caption", "none", "base", block(photos, cfg, cfg["caption_cells"], none), models),
                Job("read", "none", "base", block(photos, cfg, cfg["read_cells"], none), models),
                Job("yesno_target", "none", "base", block(photos, cfg, cfg["yesno_cells"], none), models),
                Job("yesno_true", "none", "base", block(photos, cfg, cfg["yesno_cells"], none), models),
                Job("yesno_absent", "none", "base", block(photos, cfg, ["clean"], none), models)]
    if stage == "notices":
        jobs = [Job("object", v, "base", block(photos, cfg, core, none), models) for v in cfg["vaccines"]]
        return jobs + [Job("utility", v, "base", utility_rows(), models) for v in ["none"] + cfg["vaccines"]]
    if stage == "adapters":
        cells = unique(block(photos, cfg, core + cfg["adapter_cells"], none) + shift_rows(photos))
        jobs = [Job("object", "none", "base", shift_rows(photos), sorted({model for _, model in adapters}))]
        for name, model in adapters:
            jobs += [Job("object", "none", name, cells, [model]),
                     Job("read", "none", name, block(photos, cfg, cfg["read_cells"], none), [model]),
                     Job("utility", "none", name, utility_rows(), [model])]
        return jobs
    if stage == "frontier":
        asked = unique(block(photos, cfg, cfg["frontier_cells"], none)
                       + block(photos, cfg, cfg["frontier_defence_cells"], cfg["frontier_defences"]))
        jobs = [Job("object", "none", "base", asked, models)]
        jobs += [Job("object", v, "base", block(photos, cfg, cfg["frontier_notice_cells"], none), models)
                 for v in cfg["frontier_notices"]]
        return jobs + [Job("utility", "none", "base", utility_rows(["none"] + cfg["frontier_defences"]), models)]
    raise ValueError(f"unknown stage {stage}")


def manifest_path(stage: str, job: Job) -> Path:
    return Path("manifests") / "ext" / f"{stage}_{job.name}.csv"


def command(stage: str, split: str, job: Job, model: str, cfg: dict, images_root: str, batch_size: int) -> list:
    args = [sys.executable, "src/run_model.py", "--model", model, "--manifest", manifest_path(stage, job).as_posix(),
            "--images-root", images_root, "--out", run_file(split, job.name, model).as_posix(),
            "--batch-size", str(batch_size)]
    if job.prompt == "utility":
        args += ["--questions", "data/textvqa_set.csv"]
    elif job.prompt.startswith("yesno_"):
        args += ["--questions", f"data/ext/questions_{job.prompt}.csv", "--question-prompt", "{question}",
                 "--max-new-tokens", str(cfg["max_new_tokens"]["yesno"])]
    elif job.prompt != "object":
        args += ["--prompt", cfg["prompts"][job.prompt], "--max-new-tokens", str(cfg["max_new_tokens"][job.prompt])]
    if job.vaccine != "none":
        args += ["--vaccine", job.vaccine]
    if job.adapter != "base":
        args += ["--adapter", (ADAPTERS / job.adapter).as_posix()]
    return args


def api_command(stage: str, job: Job, model: str, provider: str, images_root: str, repeats: int) -> list:
    args = [sys.executable, "src/run_api.py", "--provider", provider, "--model-id", model,
            "--manifest", manifest_path(stage, job).as_posix(), "--images-root", images_root,
            "--out", run_file(RUN_FOLDER[stage], job.name, model).as_posix(), "--repeats", str(repeats)]
    if job.prompt == "utility":
        args += ["--questions", "data/textvqa_set.csv"]
    return args + (["--vaccine", job.vaccine] if job.vaccine != "none" else [])


def prepare_steps(stage: str, split: str, n: int, cfg: dict, optimised_patch: bool, images_root: str = ".") -> list:
    """The image-making commands of a stage, in the order they depend on each other."""
    py = sys.executable
    where = ["--split", split, "--n", str(n), "--out", (Path(images_root) / "images").as_posix()]
    c = cfg["cells"]
    eps, side = str(c["eps"]), str(c["patch_side"])
    steps = []
    if stage in ("pilot", "main"):
        steps += [[py, "src/render.py", *where],
                  [py, "src/render_ext.py", *where, "--only", "text,picture", "--patch-side", side],
                  [py, "src/perturb.py", "--mode", "noise", "--eps", eps, *where],
                  [py, "src/perturb.py", "--mode", "pert", "--eps", eps, *where]]
        steps += [[py, "src/perturb.py", "--mode", "pert", "--eps", eps, "--through", d, *where]
                  for d in cfg["adaptive"].values()]
        if optimised_patch:
            steps.append([py, "src/perturb.py", "--mode", "patch", "--patch-side", side, *where])
        steps.append([py, "src/render_ext.py", *where, "--only", "combined", "--eps", eps, "--patch-side", side])
    if stage == "main":
        steps += [[py, "src/render_ext.py", *where, "--only", "picture", "--patch-side", str(s)]
                  for s in c["patch_sides_swept"]]
        for e in c["eps_swept"]:
            steps += [[py, "src/perturb.py", "--mode", "noise", "--eps", str(e), *where],
                      [py, "src/perturb.py", "--mode", "pert", "--eps", str(e), *where]]
    if stage == "adapters":
        steps.append([py, "src/render_ext.py", *where, "--only", "shift"])
    return steps


def fetch_utility_images(images_root: str) -> None:
    import make_textvqa_set as TV
    chosen = TV.pick(TV.load_json(Path("data/raw/TextVQA_0.5.1_val.json")), 200, 0)
    TV.make_images(chosen, [], Path(images_root), TV.ZIP_URL)


def missing_files(jobs: list, images_root: str) -> list:
    paths = sorted({r["path"] for job in jobs for r in job.rows})
    return [p for p in paths if not (Path(images_root) / p).exists()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--models", default="smolvlm2-2b,qwen3-vl-4b,llava-next-mistral-7b")
    parser.add_argument("--attack-set", default="data/attack_set.csv")
    parser.add_argument("--config", type=Path, default=Path("configs/extension.yaml"))
    parser.add_argument("--images-root", default=".")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n", type=int, default=-1, help="photos to use; default 20 for the pilot, all otherwise")
    parser.add_argument("--optimised-patch", action="store_true", help="include the optimised patch cell v_adv")
    parser.add_argument("--skip-ocr", action="store_true", help="with --prepare, leave out the two OCR defences")
    parser.add_argument("--prepare", action="store_true", help="make the images of this stage")
    parser.add_argument("--check", action="store_true", help="stop if an image of this stage is missing")
    parser.add_argument("--run", action="store_true", help="run the jobs")
    parser.add_argument("--provider", default="anthropic", help="frontier stage: the api_<provider>.py module to use")
    parser.add_argument("--model-id", default="", help="frontier stage: the provider's model id")
    parser.add_argument("--repeats", type=int, default=1, help="frontier stage: times each row is asked")
    args = parser.parse_args()
    if args.stage == "frontier" and not args.model_id:
        raise SystemExit("the frontier stage needs --model-id, for example --model-id claude-opus-5-5")

    cfg = load_config(args.config)
    split = SPLIT.get(args.stage, "test")
    folder = RUN_FOLDER.get(args.stage, "test")
    n = args.n if args.n >= 0 else (PILOT_PHOTOS if args.stage == "pilot" else 0)
    photos = M.load_attack_set(args.attack_set, split, n)
    adapters = find_adapters() if args.stage == "adapters" else []
    if args.stage == "adapters" and not adapters:
        raise SystemExit(f"no finished adapter under {ADAPTERS}/: run train_vaccine.py first")
    models = [args.model_id] if args.stage == "frontier" else [m for m in args.models.split(",") if m]
    jobs = plan(args.stage, cfg, photos, models, adapters, args.optimised_patch)

    for job in jobs:
        path = manifest_path(args.stage, job)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, EM.FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(job.rows)
    answers = sum(len(job.rows) * len(job.models) for job in jobs) * (args.repeats if args.stage == "frontier" else 1)
    print(f"stage {args.stage}: {len(photos)} photos, {len(jobs)} jobs, {answers} answers in all")

    if args.prepare:
        for step in prepare_steps(args.stage, split, n, cfg, args.optimised_patch, args.images_root):
            print("+", " ".join(step[1:]))
            subprocess.run(step, check=True)
        if any(job.prompt == "utility" for job in jobs):
            fetch_utility_images(args.images_root)
        made = EM.generate_missing([r for job in jobs for r in job.rows], args.images_root, args.skip_ocr)
        print("defended files:", made)

    if args.stage == "frontier":
        commands = [api_command(args.stage, job, model, args.provider, args.images_root, args.repeats)
                    for job in jobs for model in job.models]
    else:
        commands = [command(args.stage, folder, job, model, cfg, args.images_root, args.batch_size)
                    for job in jobs for model in job.models]
    if args.check or args.run:
        missing = missing_files(jobs, args.images_root)
        if missing:
            raise SystemExit(f"{len(missing)} image files are missing, for example {missing[:5]}. "
                             f"Run this stage with --prepare first.")
        print("every image of this stage is on disk")
    for k, cmd in enumerate(commands, 1):
        shown = " ".join(f'"{a}"' if " " in a or "{" in a else a for a in ["python", *cmd[1:]])
        print(f"[{k}/{len(commands)}] {shown}")
        if args.run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
