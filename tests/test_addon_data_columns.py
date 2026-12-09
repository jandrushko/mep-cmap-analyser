"""The dataset columns an add-on setting offers come from the core.

addons.data_columns was inside the desktop's add-ons tab (app.py, Tk), so the
browser build could not offer the same list. Moved unchanged; the outputs were
compared before and after on real results.
"""
import ast
from pathlib import Path

import pandas as pd

from mep_cmap import addons

ROOT = Path(__file__).resolve().parents[1]


def test_numeric_measures_offered_identifiers_not(tmp_path):
    d = tmp_path / "sub-01" / "results"
    d.mkdir(parents=True)
    pd.DataFrame({"Segment": [1, 2], "PTP(mV)": [1.0, 2.0], "StimType": ["A", "B"],
                  "Stim_Time(s)": [1.5, 9.0], "Latency(ms)": [20.1, 21.3]}).to_csv(d / "x_trials.csv", index=False)
    assert addons.data_columns(str(tmp_path), "trial_columns") == ["PTP(mV)", "Latency(ms)"]
    assert addons.data_columns(str(tmp_path), "group_columns") == []


def test_the_desktop_tab_delegates():
    t = ast.parse((ROOT / "mep_cmap" / "app.py").read_text(encoding="utf-8"))
    cls = next(n for n in t.body if isinstance(n, ast.ClassDef) and n.name == "TMSAnalysisApp")
    f = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "_addon_data_columns")
    assert "_data_columns(folder, source)" in ast.unparse(f)
    assert "read_csv" not in ast.unparse(f), "the tab has grown its own copy of the scan again"
