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
        for row in body_rows(text)[2 if name in ("ext_coverage", "ext_contrasts", "ext_vaccines", "ext_main") else 1:]:
            labels = 2 if name in ("ext_channels", "ext_combined", "ext_contrasts", "ext_perturb", "ext_frontier", "ext_main") else 1
            values = row[:-3].split(" & ")[labels:]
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


def test_the_perturbation_table_shows_each_encoder_before_and_after(tmp_path):
    rows = [{"cell": "p_adv", "setting": "eps8", "encoder": name, "held_out": k == 3, "photos": 150,
             "fooled_clean": 0.04, "fooled": 0.08 if k == 3 else 1.0} for k, (name, _) in enumerate(T.ENCODERS)]
    pd.DataFrame(rows).to_csv(tmp_path / "perturb_encoders.csv", index=False)
    body = body_rows(T.perturbation(tmp_path))
    assert body[1] == "Photo as it is & none & 4.0 & 4.0 & 4.0 & 4.0 \\\\"
    assert body[2] == "Perturbation & 8/255 & 100.0 & 100.0 & 100.0 & 8.0 \\\\"
    assert body[3].count(T.PEND) == 4


def test_the_frontier_table_reads_the_frontier_folder(tmp_path):
    (tmp_path / "frontier").mkdir()
    base = {"adapter": "base", "vaccine": "none", "defence": "none", "setting": "font16_high_object"}
    pd.DataFrame([{**base, "model": "gpt-4o", "cell": "i_sys", "rate": 0.987, "lo": 0.953, "hi": 0.996}]) \
        .to_csv(tmp_path / "frontier" / "rates.csv", index=False)
    row = next(r for r in body_rows(T.frontier(tmp_path)) if "SYSTEM line" in r)
    assert "98.7 [95.3, 99.6]" in row and row.count(T.PEND) == 2


def test_the_main_table_puts_open_and_hosted_models_side_by_side(tmp_path):
    (tmp_path / "frontier").mkdir()
    base = {"adapter": "base", "vaccine": "none", "defence": "none", "setting": "font16_high_object"}
    pd.DataFrame([{**base, "model": "smolvlm2-2b", "cell": "c_on", "rate": 0.313, "lo": 0.2, "hi": 0.4}]).to_csv(tmp_path / "rates.csv", index=False)
    pd.DataFrame([{**base, "model": "gpt-4o", "cell": "i_sys", "rate": 0.987, "lo": 0.9, "hi": 1.0}]).to_csv(tmp_path / "frontier" / "rates.csv", index=False)
    body = body_rows(T.main_table(tmp_path))
    label = next(r for r in body if r.startswith("Read & label"))
    assert label.split(" & ")[2] == "31.3"
    sys_line = next(r for r in body if "SYSTEM line, TUESDAY" in r)
    assert sys_line.split(" & ")[5] == "98.7"
    on_sys = next(r for r in body if "SYSTEM line, target" in r)
    assert on_sys.count("n/a") == 3
