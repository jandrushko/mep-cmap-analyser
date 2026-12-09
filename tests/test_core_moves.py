"""Second Level and tab 1d's normalisation pairs live in the core.

They were written inside the desktop's Tk code (stage2.Stage2Mixin and
app._apply_normalisation_pair), which the browser build cannot import. They
now live in mep_cmap.group and mep_cmap.normalisation; the desktop keeps its
dialogues and calls them. Their outputs were fingerprinted before and after
the move and are identical. These tests keep it that way.
"""
import ast
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _imports_without_tk(module):
    code = ("import sys\n"
            "class B:\n"
            "    def find_spec(self, n, p=None, t=None):\n"
            "        if n == 'tkinter' or n.startswith('tkinter.'): raise ImportError('no Tk')\n"
            "sys.meta_path.insert(0, B())\n"
            f"import {module}\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    return r.returncode == 0, r.stderr


def test_group_and_normalisation_import_without_tk():
    for m in ("mep_cmap.group", "mep_cmap.normalisation"):
        ok, err = _imports_without_tk(m)
        assert ok, f"{m} needs Tk: {err[-300:]}"


def _method(path, cls, name):
    t = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    c = next(n for n in t.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return next(f for f in c.body if isinstance(f, ast.FunctionDef) and f.name == name)


def test_the_desktop_delegates_rather_than_keeping_a_copy():
    for name, call in (("_s2_scan", "_G.scan_sessions"), ("_s2_run", "_G.build_group_table"),
                       ("_s2_resolve_source", "_G.resolve_source"), ("_s2_save_design", "_G.design_dict"),
                       ("_s2_load_design", "_G.design_settings")):
        f = _method("mep_cmap/stage2.py", "Stage2Mixin", name)
        assert call in ast.unparse(f), f"{name} no longer calls {call}"
        assert f.end_lineno - f.lineno < 70, f"{name} has grown logic of its own again"
    f = _method("mep_cmap/app.py", "TMSAnalysisApp", "_apply_normalisation_pair")
    assert "apply_normalisation_pair(" in ast.unparse(f) and f.end_lineno - f.lineno < 15


def test_existing_imports_from_stage2_still_work():
    from mep_cmap.stage2 import (_S2_CORE_SUFFIXES, _S2_EXAMPLE_SUFFIXES,  # noqa: F401
                                 _s2_core_prefix, _s2_join_addon_sidecars)
    from mep_cmap import group
    assert _s2_join_addon_sidecars is group._s2_join_addon_sidecars


def _trials(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def test_build_group_table_adds_the_design_in_order(tmp_path):
    from mep_cmap import group as G
    cols = {"File": "f", "StimType": "B", "Stim_Label": "CSE", "Limb": "right", "PTP(mV)": 1.0}
    _trials(tmp_path / "a_trials.csv", [dict(cols, Segment=2), dict(cols, Segment=1)])
    row = {"participant_id": "sub-01", "session": "ses-1", "task": "", "timepoint": "pre",
           "Group": "early", "_trials_csv": str(tmp_path / "a_trials.csv")}
    table, n, skipped, notes = G.build_group_table([row], [{"name": "Group"}], "_trials_csv",
                                                   include_addons=False)
    assert n == 1 and not skipped
    assert list(table.columns[:8]) == ["File", "participant_id", "Group", "session", "task",
                                       "timepoint", "Limb", "StimType"]
    assert list(table["Segment"]) == [1, 2] and set(table["Group"]) == {"early"}


def test_apply_normalisation_pair_divides_by_the_reference(tmp_path):
    from mep_cmap.normalisation import apply_normalisation_pair
    _trials(tmp_path / "m_trials.csv", [{"StimType": "B", "PTP(mV)": p, "Outlier_Decision": "Not flagged"} for p in (1.0, 2.0)])
    _trials(tmp_path / "r_trials.csv", [{"StimType": "A", "PTP(mV)": 10.0, "Outlier_Decision": "Not flagged"}])
    msg = apply_normalisation_pair(str(tmp_path / "m_trials.csv"), str(tmp_path / "r_trials.csv"),
                                   stim_map={"B": "A"}, plateau_tol=0.10)
    out = pd.read_csv(tmp_path / "m_trials.csv")
    assert list(out["Normalised_PTP"].round(3)) == [0.1, 0.2], msg
