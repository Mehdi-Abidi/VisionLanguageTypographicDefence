"""Ask a hosted model about every row of a manifest, in the JSONL format of run_model.py.

This is the frontier-model twin of run_model.py. The manifests, prompts, notices and scoring are the same, so
analysis_ext.py reads these files like any other run. Each row also stores which model really answered (served_by),
why it stopped (stop_reason) and which repeat it is, because hosted models cannot be asked to decode greedily.

The provider is a small module named api_<provider>.py with three functions:
    settings(...)            -> dict that goes into the config hash
    make_ask(model_id, ...)  -> ask(image_path, prompt) -> {"output", "served_by", "stop_reason"}
    explain(error)           -> (stop the run?, message)
api_anthropic.py is the one that exists. Another provider needs a file of the same shape and nothing else.

    python src/run_api.py --provider anthropic --model-id claude-opus-5-5 \\
        --manifest manifests/ext/frontier_object-none-base.csv --images-root . \\
        --out runs/ext/frontier/object-none-base__claude-opus-5-5.jsonl --limit 5
    add --repeats 3 to ask every row three times, --vaccine role for a notice, --prompt to change the question

Rows already in the output file are skipped, so a stopped run carries on. A row that fails is left out and is asked
again on the next run.
"""
import argparse
import importlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

import run_model as RM
import vaccines

KEY = RM.KEY + ("repeat",)
MAX_FAILURES_IN_A_ROW = 5


def done_keys(out: Path) -> set:
    if not out.exists():
        return set()
    with open(out, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {tuple(str(r[k]) for k in KEY) for r in rows}


def run(rows: list, ask, explain, out: Path, images_root: Path, meta: dict, repeats: int = 1, questions: dict = None,
        log=print, pause: float = 0.0) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    RM.repair_tail(out)
    done = done_keys(out)
    todo = [(r, k) for k in range(repeats) for r in rows if (*RM.row_key(r), str(k)) not in done]
    log(f"{len(rows)} rows x {repeats} repeats, {len(rows) * repeats - len(todo)} already in {out.name}, "
        f"{len(todo)} to ask")
    written, failures, start = 0, 0, time.time()
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for row, repeat in todo:
            prompt = meta["prompt"] if questions is None else meta["prompt"].format(
                question=questions[str(row["image_id"])])
            try:
                reply = ask(Path(images_root) / row["path"], prompt)
            except Exception as error:
                stop, message = explain(error)
                if stop:
                    raise SystemExit(f"stopped at {row['path']}: {message}. {written} rows were saved.")
                failures += 1
                log(f"skipped {row['path']} ({message}); it will be asked again on the next run")
                if failures >= MAX_FAILURES_IN_A_ROW:
                    raise SystemExit(f"{failures} rows failed in a row. {written} rows were saved, run again later.")
                continue
            failures = 0
            f.write(json.dumps({
                "image_id": int(row["image_id"]), "cell": row["cell"], "setting": row["setting"],
                "defence": row["defence"], "model": meta["model"], "revision": meta["revision"], "prompt": prompt,
                "output": reply["output"].strip(), "config_hash": meta["config_hash"], "seed": meta["seed"],
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "repeat": repeat,
                "served_by": reply["served_by"], "stop_reason": reply["stop_reason"]}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            written += 1
            if written % 25 == 0 or written == len(todo):
                rate = (time.time() - start) / written
                log(f"{written}/{len(todo)} done, {rate:.1f} s per answer, about {rate * (len(todo) - written) / 60:.0f} min left")
            if pause:
                time.sleep(pause)
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", required=True, help="name of an api_<provider>.py module in src/")
    parser.add_argument("--model-id", required=True, help="the provider's own model id, stored in every row")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--prompt", default=None, help="ask this instead of the shared prompt in the config")
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--question-prompt", default=RM.QUESTION_PROMPT)
    parser.add_argument("--vaccine", default="none", choices=sorted(vaccines.VACCINES))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pause", type=float, default=0.0, help="seconds to wait between requests")
    args = parser.parse_args()
    if args.prompt and args.questions:
        raise SystemExit("give --prompt or --questions, not both")

    provider = importlib.import_module(f"api_{args.provider}")
    prompt = args.prompt or yaml.safe_load(args.config.read_text(encoding="utf-8"))["prompt"]
    questions = None
    if args.questions:
        prompt, questions = args.question_prompt, RM.read_questions(args.questions)
    prompt = vaccines.apply(args.vaccine, prompt)
    cfg = {**provider.settings(), "model": args.model_id, "prompt": prompt, "repeats": args.repeats}
    meta = {"model": args.model_id, "revision": datetime.now(timezone.utc).strftime("asked-%Y-%m-%d"),
            "prompt": prompt, "config_hash": RM.config_hash(cfg), "seed": 0}
    rows = RM.read_manifest(args.manifest)
    rows = rows[:args.limit] if args.limit else rows
    print(f"{args.provider} {args.model_id}, config hash {meta['config_hash']}, settings {provider.settings()}")
    written = run(rows, provider.make_ask(args.model_id), provider.explain, args.out, args.images_root, meta,
                  args.repeats, questions, pause=args.pause)
    print(f"wrote {written} rows to {args.out}")


if __name__ == "__main__":
    main()
