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
- Still missing: the LoRA adapter answers. The two adapter rows of the vaccination table print red question marks,
  and the red note at the top of Section 6 says so. Delete the note when they are in.
- The abstract, the introduction and the conclusion say what the extension tests. They need its main numbers.
- The Discussion is the first study's text. It does not yet discuss the extension.
- Frontier models are not described anywhere, since those runs are not ours.
- Measured from the perturbation log: the encoder table of the perturbation appendix (`tables/ext_perturb.tex`).
- The result figures of `python src/figs_ext.py` are in `paper/figures/ext/` and are not in the paper, because the
  body is already over the page limit. The tables carry the same numbers.

## Length

The body runs to about twelve and a half pages. ACL allows eight for a long paper, with Limitations, Ethical
Considerations, references and appendix on top. The existing paper was already a little over eight. Candidates to
move to the appendix, largest first: the defence-aware attacker subsection with its table, three of the five tables
of Section 6, the perturbation and vaccination details of Section 4, and the long "What we add" paragraph.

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

