# The extended paper, ACL format

`main.tex` is the whole paper in the ACL review style. It compiles as it is (21 pages with references and appendix).

## What is whose

- The abstract and the introduction keep the existing wording. Added to them: one passage in the abstract (from
  "Text is one of four ways" to "resist written text"), one paragraph in the introduction (from "Text is one
  channel among several") and one bullet. The word "cheap" is gone everywhere, as the review asked.
- Setup, Results, Discussion, Conclusion, Limitations and the old appendix are the existing text.
- New: the related-work passages on perturbations and on defences without a filter, Section 4 (the extension),
  Section 6 (its results), Future Work, five Limitations paragraphs, Ethical Considerations and four appendix
  sections.
- `drafts/` holds the two earlier passes of every new passage: Roman Urdu first, then the direct English
  translation. The text in `main.tex` is the third pass.

## What is not finished

- The test-set answers of the main, prompts and notices stages are in (`runs/ext/test`, 39 files, 88,950 answers,
  checked against the planner: no row missing, none twice, none empty). Section 6 has its findings, written from
  `results/ext/*.csv`. To redo: `python src/analysis_ext.py --runs runs/ext/test --out results/ext`, then
  `python src/paper_ext_tables.py`.
- The LoRA answers are in too (57 files, 132,000 answers). No table cell is pending and the red note is gone.
  The adapter records are in `results/ext/adapters_meta/`.
- The abstract, the introduction and the conclusion say what the extension tests. They need its main numbers.
- The Discussion is the first study's text. It does not yet discuss the extension.
- Hosted models (GPT-4o, Gemini 3 Flash, Qwen3-VL-235B through OpenRouter, run by the lead on 29 Dec): Section 4.9 and
  Section 6.6, table `tables/ext_frontier.tex` from `results/ext/frontier/rates.csv`
  (`python src/analysis_ext.py --runs runs/ext/frontier --out results/ext/frontier --no-bridge`). They obey written
  commands far more than the open models, which the Discussion does not yet reflect.
- Measured from the perturbation log: the encoder table of the perturbation appendix (`tables/ext_perturb.tex`).
- The result figures of `python src/figs_ext.py` are in `paper/figures/ext/` and are not in the paper, because the
  body is already over the page limit. The tables carry the same numbers.

## Length

Restructured on 29 Dec to the 8-page limit at the lead's request. The body (abstract to the end of Section 5) ends
at the top of page 7, with five tables and figures in it: the overview, the example figure, the six-model main table
(`tables/ext_main.tex`), defence coverage, the planned contrasts and vaccination. Everything else moved to the
appendix unchanged: the full related work, the first study's setup and results with all its tables and figures, the
extension details, and the interval tables. The abstract is the short version the author approved on 29 Dec. The old
Discussion, Future Work and Conclusion were replaced by one Discussion and Conclusion section.

## Tables

Every table has a line under each row and between all columns, the old ones included. The old table files in
`tables/` were converted from the Overleaf versions.

## Figures

- Figure 2 is the overview (`python src/fig_overview.py --out paper/acl_ext/figures/overview`). Its Hidden
  thumbnail is the real perturbed photo 233033.
- Figure 3 shows four pilot photos in nine of the new cells with each model's answer
  (`python src/fig_ext_examples.py`). The two perturbation columns read `images/<id>_p_adv_eps8.png` from the GPU
  machine and `images/<id>_x_pert_label_eps8.png`, which
  `python src/render_ext.py --ids 42178,208208,233033,183437 --only combined` draws on top of it.
- Five result figures come from `python src/figs_ext.py` once the test-set tables exist: the injection ladder under
  the object question and under the caption question, the defence grid, the combined attacks, the notices and the
  size sweeps.
- The appendix is set in one column so that each figure and table sits under its own heading.

