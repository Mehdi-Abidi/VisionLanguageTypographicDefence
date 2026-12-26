# Runbook for the GPU runs

For whoever runs the GPU stages. Every step is one command, prints its progress and can be stopped and started again: finished
photos and finished answers are skipped.

None of the GPU steps has run on a GPU yet. They were written on a laptop without one and run there on small
stand-ins: randomly initialised encoders from the real open_clip library, and a tiny randomly initialised model with
the SmolVLM2 architecture (`docs/extension/checks.md`). No real weights were ever loaded. Stage 1 is therefore a
small pilot whose first job is to show that everything runs. Please send its files back before starting stage 2.

## Setup

```bash
git clone https://github.com/Mehdi-Abidi/VisionLanguageTypographicDefence.git
cd VisionLanguageTypographicDefence
git checkout mehdi-improvements-ACL
pip install -r requirements.txt -r requirements-ext.txt
python -m pytest -q                      # about 1 minute, no GPU
python src/ext_offline_check.py          # the whole pipeline on a fake model, about 30 seconds
```

`requirements-ext.txt` pins `transformers==5.23.0`. That is the version the published sweep ran on, and the
comparison with the published answers needs the same one. An older version on the laptop (5.20.1) failed inside
the SmolVLM2 forward pass.

What gets downloaded, all sizes approximate:

| What | Size | When |
|---|---|---|
| COCO photos, fetched one by one from the COCO server | 50 MB for the attack set and donors, 150 MB more for the adapter training photos | `--prepare`, `make_vaccine_set.py` |
| four open_clip image encoders | 7 GB | first `perturb.py --mode pert` |
| SmolVLM2-2.2B, Qwen3-VL-4B, LLaVA-NeXT-Mistral-7B | 30 GB | first run of each model |
| EasyOCR weights | 100 MB | first OCR defence |
| 200 TextVQA photos, read from the 7 GB zip by range requests | 60 MB | stage 2 |

Run every command from the repository root.

## Stage 1: pilot (20 photos)

```bash
python src/ext_jobs.py --stage pilot --prepare --check --run
```

It renders the text and picture cells, makes the perturbations and the two adaptive variants, draws the combined
cells, applies the defences, and asks the three models. 7,800 answers.

`perturb.py` prints seconds per photo. The full study needs about 660 perturbed photos, so that number decides
how long stage 2 takes. A rough guess, not a measurement: about a minute per photo on a 24 GB card of the RTX 3090
class, several minutes on a T4. The three encoders are differentiated one at a time to keep memory down, and the
peak is still expected to be above 10 GB.

Please send back:

- `runs/ext/tune/*.jsonl`
- `results/ext/perturb_log.jsonl`
- the seconds per photo of `perturb.py`, the GPU model and its memory

If the GPU runs out of memory in `perturb.py`, lower `views` from 3 to 2 in `configs/extension.yaml` and tell us,
because it changes the attack. If a model runs out of memory, add `--batch-size 4`.

## Stage 2: the test photos (150 photos)

Only after the pilot files have been looked at.

```bash
python src/ext_jobs.py --stage main --prepare --check --run        # 43,500 answers
python src/ext_jobs.py --stage prompts --check --run               # 20,700 answers
```

To run one model at a time, or on several GPUs at once, add `--models qwen3-vl-4b` (or `smolvlm2-2b`,
`llava-next-mistral-7b`). Use `--prepare` once, before the models start.

Send back `runs/ext/test/*.jsonl` and `results/ext/perturb_log.jsonl`.

## Stage 3: vaccination

Notices, no training:

```bash
python src/ext_jobs.py --stage notices --prepare --check --run     # 18,600 answers
```

LoRA adapters on SmolVLM2. The smoke run takes about two minutes and proves training, saving and loading:

```bash
python src/make_vaccine_set.py                                     # CPU, fetches 865 photos, writes data/vaccine/
python src/train_vaccine.py --smoke
for s in 0 1 2; do
  python src/train_vaccine.py --data data/vaccine/train.jsonl   --name vaccine_s$s --seed $s
  python src/train_vaccine.py --data data/vaccine/control.jsonl --name control_s$s --seed $s
done
python src/ext_jobs.py --stage adapters --prepare --check --run
```

Each training is one pass over 3,460 samples, in batches of 2 with an optimiser step every 4 batches. One sample
is about 1,450 tokens, so memory is the limit: batches of 2 are meant for a 24 GB card. On 16 GB use
`--batch-size 1 --accumulate 8`, which gives the same optimiser steps. The smoke run saves to `adapters/_smoke`,
which the adapters stage ignores.

Send back `runs/ext/test/*.jsonl` and `adapters/*/vaccine_meta.json`. The adapter weights can stay with you.

## Stage 4: frontier models

Needs the images of stage 2 on disk. One hosted model per command:

```bash
python src/ext_jobs.py --stage frontier --provider anthropic --model-id claude-opus-5-5 --prepare --check --run
```

6,950 requests: the reduced set of cells, the typographic cells under three defences, two notices, and TextVQA
under the same defences. Add `--repeats 3` to ask every row three times (20,850 requests), which shows how much the answers
vary, since hosted models do not decode greedily. To try five rows first:

```bash
python src/ext_jobs.py --stage frontier --provider anthropic --model-id claude-opus-5-5
python src/run_api.py --provider anthropic --model-id claude-opus-5-5 --limit 5 \
    --manifest manifests/ext/frontier_object-none-base.csv --images-root . \
    --out runs/ext/frontier/object-none-base__claude-opus-5-5.jsonl
```

Credentials for the Claude adapter: `ant auth login`, or set `ANTHROPIC_API_KEY`. No key is stored in the repository.

Only the Claude adapter exists (`src/api_anthropic.py`). Another provider needs one file `src/api_<name>.py` with
the same three functions, `settings`, `make_ask` and `explain`, about forty lines. `src/run_api.py` explains the
shape. Please keep fallbacks to other models switched off in any adapter: a row must hold the answer of the model
it names.

Send back `runs/ext/frontier/*.jsonl`.

## Optional: the optimised patch

```bash
python src/ext_jobs.py --stage main --optimised-patch --prepare --check --run
```

Adds the cell `v_adv`, a 96 px square optimised on the same encoders. Only the new rows are asked.

## After the files are back

No GPU needed. We run this:

```bash
python src/analysis_ext.py --runs runs/ext/test --out results/ext
python src/figs_ext.py --tables results/ext --out paper/figures/ext \
    --grid-ids 183246,1503,233033,206411 --runs runs/ext/test
```

## If something stops

- Run the same command again. Nothing that finished is repeated.
- `--check` lists missing images. `--prepare` makes them.
- `python src/ext_jobs.py --stage <stage>` without other options prints the exact commands of the stage, so a
  single one can be run by hand.
- An error that mentions `target-regex` in `train_vaccine.py` means the module names of the model differ from what
  we expect. The message prints some of the model's real names. Send it to us.
