# What was checked, and what was not

Everything below ran on a laptop without a GPU on 26 December 2026. No real model weights and no real encoder
weights were loaded at any point.

## Checked

**Unit tests.** `python -m pytest -q`: 224 pass and 5 are skipped in the main environment. The 5 skipped ones need
PyTorch and pass in a second environment that has it (19 tests there, for the pixel attacks and the training
helpers). The extension adds tests for the renderer, the scorer, the planner, the pixel attacks, the training-set
builder, the training helpers, the analysis and the hosted-model runner. The tests of the first study still pass.

**The whole pipeline on a fake model.** `python src/ext_offline_check.py` plans every stage, lets a fake model
answer all 81,850 rows with chances we chose, runs the analysis and compares. The report is
`docs/extension/offline_check/report.md`: 22 of 22 checks pass. Among them:

- all 351 success rates are within four standard errors of the planted rate
- the planned contrasts with a planted difference are significant after Holm in the planted direction, and the one
  with no planted difference is not
- a combined attack that is exactly "either part" shows no emergent successes, and a planted synergy is found
- blur and JPEG remove the perturbation and keep the label, OCR inpainting does the opposite, and only the stacked
  defence removes the combined attack
- the reading cost of the stacked defence shows on TextVQA
- captions that only report the written word are counted as quoted
- three answers changed on purpose in a stand-in for the published table are the only flips the bridge reports

This shows that planning, file names, scoring and statistics are wired correctly. It says nothing about real models.

**The pixel attack on a stand-in encoder.** With a small fixed network in place of the public encoders: the
perturbation stays inside the budget after rounding to 8 bits, the loss goes down, the patch changes only its
square, the noise control repeats for the same photo, and the adaptive attack does better through the defence than
the plain one. The blur inside the optimisation was compared with the blur defence of the first study: same kernel
and same border, within the rounding of OpenCV's 8-bit arithmetic (at most 1.2 grey levels).

**The pixel attack on the real open_clip library.** With open_clip 4.3.0 and randomly initialised encoders (a
CLIP ViT and a SigLIP model, no weights downloaded), `load_encoders` and three optimisation steps ran: the
tokenizers, the image and text encoders, the image size and the normalisation all behave as the code assumes, and
SigLIP gets its own mean and standard deviation of 0.5. All four configured encoder names exist in the registry.

**The image pipeline, file by file.** For two photos, every image step was run into an empty folder, with copies
of the noise image standing in for the three perturbed images. Of the 166 files the pilot and adapter manifests
expect, the 118 that do not need OCR were all there under the expected names.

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

**The training script and the model runner, end to end.** With transformers 5.23.0, peft 0.22.0, the real
processor and a tiny randomly initialised model built from the real SmolVLM2 configuration (same module names,
same image size and image tokens, two layers):

- `train_vaccine.py --smoke` ran from start to finish: LoRA went on the attention projections of the language
  model only (8 modules in the tiny model, 96 in the real one), the adapter was saved, loaded again through
  `run_model.load_model` and used to generate.
- A longer run of the same script, twelve passes over eight samples, brought the loss from 10.77 to 9.75, and the
  tiny model then answered "bed bed bed" to a photo labelled bed. The labels, the gradient and the optimiser are
  connected.
- `run_model.py` ran from the command line twice, plain and with `--prompt`, `--max-new-tokens`, `--vaccine` and
  `--adapter` together, and wrote valid rows with two different config hashes.

This run found one bug, now fixed: the end of an answer was taken from the model's generation settings, which on
the stand-in gave the padding token. It now comes from the model's own chat template.

**An independent review of the GPU code.** A second reviewer read the pixel attack, the training script, the
runner changes, the planner and the runbook against the current open_clip, peft and transformers sources. It
confirmed the API usage and found six problems, all fixed before the first GPU run:

- the main surrogate encoder was named `ViT-L-14-336`, which open_clip pairs with the wrong activation for the
  OpenAI weights and only warns about. The name is now `ViT-L-14-336-quickgelu`, and `perturb.py` stops if weights
  and model name disagree
- the two-step smoke adapter would have been evaluated as if it were a real one
- the three encoders were differentiated together, which costs memory for nothing
- the default training batch was likely too large for a 24 GB card
- the combined cells did not receive the patch size from the config
- the transformers version was not pinned

**The hosted-model runner.** With a stand-in provider: every row is asked once per repeat, a failed row is asked
again on the next run, a fatal error stops and keeps what was saved. The Claude adapter was checked against the
installed SDK with a fake client: the image goes first, only text blocks are read, no temperature and no fallback
is sent.

**The runner of the first study.** The three new options (`--prompt`, `--max-new-tokens`, `--adapter`) leave the
config hash of every existing run unchanged when they are not used. Its 14 existing tests still pass.

## Not checked, because it needs a GPU or an account

- Anything with real weights. The pixel attack has never seen a pretrained encoder, so whether it moves the
  encoders, how long a photo takes and how much memory it needs are unknown. The log of the pilot answers the first
  question (the held-out encoder column) and the second.
- Training on the real SmolVLM2: memory, speed, and whether one pass over 3,460 samples is enough. `--smoke` is
  the first run with real weights.
- Qwen3-VL and LLaVA-NeXT with the new prompts and token limits. Only the SmolVLM2 processor was exercised.
- GPU-only code paths: mixed precision, the 4-bit loading of LLaVA-NeXT, device placement.
- `run_api.py` against a real provider. No request was sent.
- The two OCR defences on the new cells (EasyOCR is not installed on the laptop). They use the same function as the
  first study.
- Whether the pasted pictures are recognisable. Four donor crops were looked at and their quality is mixed. The
  `v_donor` cell measures it.

## Known limits

- The caption rule is a word-pattern rule and will make mistakes. The hand audit in the design measures how many.
