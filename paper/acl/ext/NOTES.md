# Rewritten front matter for the extended paper

Three files to paste into Overleaf in place of the current title, abstract, introduction and related work:

- `title_abstract.tex`: the new title and a 200-word abstract
- `introduction.tex`: the new introduction
- `related_work.tex`: the related work. The five existing paragraphs are kept word for word, except that "Cheap
  input transformations" became "Input transformations". New text: three sentences at the end of the injection
  paragraph, the paragraphs "Perturbations and patches" and "Defences without a filter", and five sentences at the
  end of "What we add".

Add the 19 entries of `docs/extension/refs_ext.bib` to the paper's `refs.bib`. Every key cited in these files is in
one of the two.

## What these files do not contain yet

Only results that are already measured are stated: the text channels of the first study. Nothing is said about how
the pasted picture, the perturbation, the combined attacks, the stacked defence, the notice or the adapters turn
out, because those runs have not happened. When the tables exist, add:

- abstract: one or two sentences with the main new numbers, and drop words elsewhere to stay at 200
- introduction: a paragraph after "For the two text channels we report the following", and one bullet in the list
- related work: nothing

## To check before submission

- The title uses "Obey", the word the lead preferred. The repository and the design document say "Follow" for the
  same channel. Pick one.
- "RIO-Bench fine-tunes with LoRA on typographic data" comes from a reading of that paper's body by a search
  agent. Confirm it in the paper before keeping the sentence.
- The numbers quoted from other papers in the two new paragraphs come from their abstracts.
