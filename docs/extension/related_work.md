# Related work for the extension

Twenty papers the extension should cite. Nineteen have BibTeX in `docs/extension/refs_ext.bib`. The twentieth, RIO-Bench, is already in the paper's `refs.bib` as `waseda2025rio`. On 26 December 2026 each
was confirmed to exist, and its venue checked against a proceedings page, Crossref or OpenReview. The one-line
findings below paraphrase the abstracts. They are a starting point for reading, not a substitute for it: read a
paper before the text says anything about it beyond its abstract.

Two things to settle before submission:

- `waseda2025rio`: "accepted at ECCV 2026" comes from the arXiv comment. The proceedings were not checked, so the existing entry can stay as it is.
- `carlini2023aligned`: the proceedings list 9 authors, arXiv v2 lists 11.

## Closest to this paper

**Waseda et al., "Read or Ignore?"** (`waseda2025rio`). A benchmark that measures typographic robustness and text
recognition together, with a LoRA defence trained on 16K samples (rank 16, one epoch) on six models, including
Qwen3-VL-8B. They report that an adapter on the vision encoder alone fails and one on the language model works.
This is the nearest neighbour of our vaccination part and of the "read against ignore" framing. What differs here:
the same wrong target is delivered through four channels on the same photos, the label is separated from the
command, filters and fine-tuning are compared on one design, the adapter has a control trained on random letters,
and the test holds back classes, command wordings, the canary and the typeface.

## Perturbations that transfer to vision-language models

- `zhao2023evaluating`: targeted adversarial images made on CLIP and BLIP transfer to MiniGPT-4, LLaVA and others.
- `dong2023robust`: images from white-box surrogates mislead Bard, Bing Chat, ERNIE bot and GPT-4V by transfer.
- `li2025mattack`: random crop and resize of the adversarial image at each step, aligned with a target image in
  embedding space, reaches over 90% on GPT-4.5, 4o and o1. Their settings: epsilon 16, 300 steps, three CLIP
  surrogates. Our perturbation follows this recipe with epsilon 8 and adds text targets.
- `luo2024image`: a perturbation optimised against learnable prompts transfers across prompts.
- `carlini2023aligned`, `qi2024visual`, `bailey2024image`, `shayegani2024jailbreak`: adversarial images used to
  jailbreak or control multimodal models. These aim at harmful output. We aim at a wrong object name and at an
  obeyed command, which lets us compare channels on one measure.

## Patches and typographic prompts

- `brown2017adversarial`: universal printable patches that make a classifier report a chosen class. The origin of
  the optimised patch, and of the scrambled-patch control idea of hiding the same area.
- `gong2025figstep`: prohibited instructions rendered as typographic images reach 82.5% average success on six
  open models. It shows that the Follow channel is practical, which is why the ladder is at the centre here.

## Prompt injection in text

- `perez2022ignore`: the "ignore previous prompt" attack on GPT-3.
- `liu2024formalizing`: a framework and benchmark with five named attacks: naive, escape characters, context
  ignoring, fake completion and combined. Our ladder draws its wordings from four of these, all but escape characters.

## Defences that are not filters

- `xie2023defending`: a self-reminder in the system prompt cuts jailbreak success on ChatGPT from 67% to 19%.
- `hines2024spotlighting`: marking untrusted input so the model can tell where it came from cuts indirect
  injection success from over 50% to under 2%. Our `role` notice is the image-text version of this idea.
- `wei2026jailbreak`: a few in-context demonstrations of refusing lower jailbreak success. We left in-context
  examples out (see the design) and should say so.
- `chen2025struq`: prompt and data in separate channels, with fine-tuning to ignore instructions in the data.
  Our LoRA adapter is the visual counterpart: the photo is data, the question is the prompt.
- `schlarmann2024robust`, `mao2023understanding`: adversarially fine-tuned CLIP encoders. They target the Hidden
  channel, which our adapters do not touch. Worth one sentence on why: our adapters leave the vision tower frozen.
- `zong2024safety`: safety fine-tuning of vision-language models on VLGuard, evaluated on FigStep among others.

## A gap worth stating

The search found no paper that fine-tunes a full vision-language model specifically against visual prompt
injection and tests it with a matched control. One recent paper on adversarial instruction tuning (Double Visual
Defense, arXiv 2501.09446) names training on typographic attacks as future work. That sentence should be checked
in the paper itself before it is used.
