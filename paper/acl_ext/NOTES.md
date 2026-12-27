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

- Section 6 has no findings yet. Its five tables are written by `python src/paper_ext_tables.py` from the analysis
  output, and every number that has not been measured prints as a red question mark. After the test-set runs:
  `python src/analysis_ext.py --runs runs/ext/test --out results/ext`, then `python src/paper_ext_tables.py`.
- The red note at the top of Section 6 comes from `\draftnote`. Delete it when the findings are written.
- The abstract, the introduction and the conclusion say what the extension tests. They need its main numbers.
- Frontier models are not described anywhere, since those runs are not ours.

## Length

The body runs to about twelve and a half pages. ACL allows eight for a long paper, with Limitations, Ethical
Considerations, references and appendix on top. The existing paper was already a little over eight. Candidates to
move to the appendix, largest first: the defence-aware attacker subsection with its table, three of the five tables
of Section 6, the perturbation and vaccination details of Section 4, and the long "What we add" paragraph.

## Tables

Every table has a line under each row and between all columns, the old ones included. The old table files in
`tables/` were converted from the Overleaf versions.

## Figures

- Figure 2 is the overview (`python src/fig_overview.py`). Its small tile marked with a delta is random noise until
  a perturbed image of that photo is in `images/`.
- Figure 3 shows four pilot photos in seven of the new cells with each model's answer
  (`python src/fig_ext_examples.py`). It gains two columns, the perturbation and the perturbation with a label, as
  soon as `images/<id>_p_adv_eps8.png` and `images/<id>_x_pert_label_eps8.png` exist for its four photos
  (42178, 208208, 233033, 183437). Those files are on the GPU machine.
- Five result figures come from `python src/figs_ext.py` once the test-set tables exist: the injection ladder under
  the object question and under the caption question, the defence grid, the combined attacks, the notices and the
  size sweeps.
- The appendix is set in one column so that each figure and table sits under its own heading.

