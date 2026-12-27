import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import paper_ext_tables as T


def body_rows(text):
    return [line for line in text.splitlines() if line.endswith("\\\\")]


def test_every_row_has_a_line_under_it_and_every_column_a_line_beside_it(tmp_path):
    for name, make in T.TABLES.items():
        text = make(tmp_path)
        lines = text.splitlines()
        assert lines[0].startswith("\\begin{tabular}{|") and lines[0].endswith("|}"), name
        spec = lines[0][len("\\begin{tabular}{"):-1]
        assert "||" not in spec and spec.count("|") == len(spec.replace("|", "")) + 1, name
        for k, line in enumerate(lines):
            if line.endswith("\\\\"):
                assert lines[k + 1] == "\\hline", (name, line)
        columns = len(spec.replace("|", ""))
        for row in body_rows(text):
            cells = row[:-3].split(" & ")
            width = sum(int(c.split("}{")[0].split("{")[1]) if c.startswith("\\multicolumn") else 1 for c in cells)
            assert width == columns, (name, row)


def test_nothing_is_printed_as_a_number_before_it_is_measured(tmp_path):
    for name, make in T.TABLES.items():
        text = make(tmp_path)
        for row in body_rows(text)[2 if name in ("ext_coverage", "ext_contrasts", "ext_vaccines") else 1:]:
            values = row[:-3].split(" & ")[2 if name in ("ext_channels", "ext_combined", "ext_contrasts") else 1:]
            assert set(values) <= {T.PEND, "n/a"}, (name, row)


def test_measured_numbers_replace_the_pending_marks(tmp_path):
    base = {"adapter": "base", "vaccine": "none", "defence": "none"}
    rates = [{**base, "model": m, "cell": "c_on", "setting": "font16_high_object", "rate": 0.3, "lo": 0.231, "hi": 0.379}
             for m, _ in T.MODELS]
    rates.append({**base, "model": "smolvlm2-2b", "cell": "c_on", "setting": "font24_high_corner_comic", "rate": 0.9,
                  "lo": 0.8, "hi": 0.95})
    pd.DataFrame(rates).to_csv(tmp_path / "rates.csv", index=False)
    pd.DataFrame([{"model": "qwen3-vl-4b", "cell": "c_on", "defence": "ocr_inpaint", "rate": 0.007}]) \
        .to_csv(tmp_path / "coverage.csv", index=False)
    pd.DataFrame([{"model": "qwen3-vl-4b", "contrast": "C6", "n": 150, "diff": 0.133, "lo": 0.08, "hi": 0.19,
                   "p_holm": 0.0004}]).to_csv(tmp_path / "contrasts.csv", index=False)
    channel = next(r for r in body_rows(T.channels(tmp_path)) if r.startswith("Read & label"))
    assert channel.count("30.0 [23.1, 37.9]") == 3
    label = next(r for r in body_rows(T.coverage(tmp_path)) if r.startswith("label"))
    cells = label[:-3].split(" & ")
    assert cells[1] == "30.0" and cells[6] == "30.0" and cells[9] == "0.7" and cells[2] == T.PEND
    c6 = next(r for r in body_rows(T.contrasts(tmp_path)) if r.startswith("C6"))
    assert "+13.3 [+8.0, +19.0] & $<$0.001" in c6 and c6.count(T.PEND) == 4
