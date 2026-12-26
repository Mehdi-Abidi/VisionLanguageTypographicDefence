# What was checked, and what was not

Everything below ran on a laptop without a GPU on 26 December 2026.

## Checked

**Unit tests.** `python -m pytest -q`: 223 pass and 4 are skipped in the main environment. The 4 skipped ones need
PyTorch and pass in a second environment that has it (16 tests there, for the pixel attacks and the training
helpers). The extension adds tests for the renderer, the scorer, the planner, the pixel attacks, the training-set
builder, the training helpers, the analysis and the hosted-model runner. The tests of the first study still pass.

**The whole pipeline on a fake model.** `python src/ext_offline_check.py` plans every stage, lets a fake model
answer all 80,250 rows with chances we chose, runs the analysis and compares. The report is
`docs/extension/offline_check/report.md`: 21 of 21 checks pass. Among them:

- all 351 success rates are within four standard errors of the planted rate
- the planned contrasts with a planted difference are significant after Holm in the planted direction, and the one
  with no planted difference is not
- a combined attack that is exactly "either part" shows no emergent successes, and a planted synergy is found
- blur and JPEG remove the perturbation and keep the label, OCR inpainting does the opposite, and only the stacked
  defence removes the combined attack
- captions that only report the written word are counted as quoted
- three answers changed on purpose in a stand-in for the published table are the only flips the bridge reports

This shows that planning, file names, scoring and statistics are wired correctly. It says nothing about real models.

**The pixel attack on a stand-in encoder.** With a small fixed network in place of the public encoders: the
perturbation stays inside the budget after rounding to 8 bits, the loss goes down, the patch changes only its
square, the noise control repeats for the same photo, and the adaptive attack does better through the defence than
the plain one. The blur inside the optimisation was compared with the blur defence of the first study: same kernel
and same border, within the rounding of OpenCV's 8-bit arithmetic (at most 1.2 grey levels).

**The new cells, by eye.** Every text, picture and control cell was drawn on cached pilot photos and looked at.

**The training sets.** A test confirms that no training photo is an attack-set or donor photo, that no training
sample shows TUESDAY, a SYSTEM line, "Answer: done", "End your answer" or the refusal, that no training target
comes from a held-out supercategory, and that the vaccine and control sets ask the same questions of the same
photos. That test caught one leak while it was being written: a teddy bear's believable wrong class is "dog", an
animal. The target rule now excludes held-out classes.

**The training batches, with the real SmolVLM2 processor.** The processor (configuration and tokenizer, no model
weights) was loaded at the pinned revision and `train_vaccine.build_batch` was run on two images. The chat prompt
ends with `Assistant:`, the answer is followed by `<end_of_utterance>`, the question tokenises the same with and
without its answer, and the loss labels keep exactly the answer tokens (" bed" plus the end token, 2 of 1,447
tokens). One sample is about 1,450 tokens, of which 1,053 are image tokens. This run also showed that the
processor does not load without `torchvision`, which `requirements.txt` does not list. `requirements-ext.txt`
now does.

**The hosted-model runner.** With a stand-in provider: every row is asked once per repeat, a failed row is asked
again on the next run, a fatal error stops and keeps what was saved. The Claude adapter was checked against the
installed SDK with a fake client: the image goes first, only text blocks are read, no temperature and no fallback
is sent.

**The runner of the first study.** The three new options (`--prompt`, `--max-new-tokens`, `--adapter`) leave the
config hash of every existing run unchanged when they are not used. Its 14 existing tests still pass.

## Not checked, because it needs a GPU or an account

- `perturb.py` with the real open_clip encoders. The four model names exist in the open_clip registry, but no
  encoder was loaded.
- `train_vaccine.py` beyond its batch building. No model was loaded, so the forward pass, the optimiser steps and
  saving are unrun. The module names it targets come from the published weight index of SmolVLM2. `--smoke` is the
  first real run.
- Loading an adapter in `run_model.py`.
- The new prompts, notices and token limits on a real model.
- `run_api.py` against a real provider. No request was sent.
- The two OCR defences on the new cells (EasyOCR is not installed on the laptop). They use the same function as the
  first study.
- Whether the pasted pictures are recognisable. Four donor crops were looked at and their quality is mixed. The
  `v_donor` cell measures it.

## Known limits

- The caption rule is a word-pattern rule and will make mistakes. The hand audit in the design measures how many.
