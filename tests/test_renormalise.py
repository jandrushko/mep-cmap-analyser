"""
Change normalisation across a study, from its saved results (renormalise).

The standard every test here holds it to: changing a study's references from
one method to another must give what analysing it with the other method in
the first place would have given. Each test writes a recording's results with
the analysis's own reference_pool, apply_normalisation and
pipeline_write_outputs, changes them with renormalise, and compares with the
same recording written directly with the new method.
"""
import json
import os

import numpy as np
import pytest

from mep_cmap import renormalise as RN
from mep_cmap.normalisation import apply_normalisation, compute_reference_value
from mep_cmap.pipeline import (LAT_COLS, group_key_for, pipeline_write_outputs,
                               reference_pool)

COL = {c: i for i, c in enumerate(LAT_COLS)}
PREFIX = "sub-01_ses-1_task-tms_desc-mepcmap"
LABELS = {"A": "Test pulse", "M": "Mmax"}
KINDS = {"A": "TMS", "B": "TMS", "C": "TMS", "M": "Peripheral nerve",
         "D": "Custom"}
#: B and C are paired-pulse groups normalised to the single-pulse MEPs (A);
#: D is normalised to an M-wave (M).
REFS = {"B": "A", "C": "A", "D": "M"}
NORM = set(RN.NORM_COLS)


def _rows(seed=1, exact=False, conditions=False):
    """Trial rows as the analysis builds them, before normalisation."""
    rng = np.random.default_rng(seed)
    spec = [("A", 1.6, 12), ("B", 0.6, 12), ("C", 2.1, 12), ("M", 8.0, 6),
            ("D", 3.0, 8)]
    rows = []
    for st, mu, n in spec:
        for k in range(n):
            ptp = float(mu * np.exp(rng.normal(0, 0.35)))
            if exact:
                ptp = round(ptp, 3)
            rms = round(float(rng.uniform(0.005, 0.02)), 4)
            r = [None] * len(LAT_COLS)
            r[COL["File"]] = "rec"
            r[COL["StimType"]] = st
            r[COL["Stim_Label"]] = LABELS.get(st, "")
            r[COL["Segment"]] = k + 1
            r[COL["PTP(mV)"]] = ptp
            r[COL["PreStimRMS"]] = rms
            r[COL["PTP_per_PreStimRMS"]] = round(ptp / rms, 4)
            r[COL["Adjusted_PTP_QR(mV)"]] = ptp * 0.97 + 0.0123456789
            r[COL["Outlier_Decision"]] = "Not flagged"
            r[COL["Condition"]] = ("pre" if k % 2 else "post") if (
                conditions and st == "B") else ""
            r[COL["Manual_Note"]] = "noisy, re-check" if k == 3 else None
            rows.append(r)
    # A large single-pulse MEP removed in review and another excluded in the
    # Data Inspector: neither may reach the reference.
    rows[0][COL["Outlier_Decision"]] = "Removed"
    rows[0][COL["PTP(mV)"]] = 6.5
    rows[1][COL["Outlier_Decision"]] = "Excluded"
    rows[2][COL["Outlier_Decision"]] = "Kept"
    return rows


CMAP = {"B·pre": ["B", "pre"], "B·post": ["B", "post"]}


def _session_dir(root):
    return os.path.join(str(root), "derivatives", "mep-cmap-analyser",
                        "sub-01", "ses-1", "emg")


def _write(root, rows, methods, conditions=False, channel=None, sidecar=True):
    """Normalise ``rows`` with ``methods`` ({group: (method, tol)}) and write
    them, and their session, as a run does."""
    rows = [list(r) for r in rows]
    refs = ({"B·pre": "A", "B·post": "A", "C": "A", "D": "M"} if conditions
            else dict(REFS))
    mm = {}
    for g in refs:
        m, tol = methods[g.split("·")[0]]
        mm[g] = {"method": m, "tolerance": tol}
    cfg = type("C", (), {"condition_map": CMAP if conditions else {}})()

    def key_of(row):
        return group_key_for(cfg, row[COL["StimType"]], row[COL["Condition"]])
    pool, _ = reference_pool(rows, COL, key_of)
    apply_normalisation(rows, COL, pool, refs, plateau_tolerance=0.10,
                        log_callback=lambda _m: None, key_of=key_of,
                        method_map=mm, label_map=LABELS)
    sdir = _session_dir(root)
    os.makedirs(sdir, exist_ok=True)
    prefix = PREFIX + (f"_channel-{channel}" if channel else "")
    pipeline_write_outputs(rows, os.path.join(sdir, "results"), prefix,
                           channel_label=channel or "EMG 1",
                           column_selection=["amplitude", "reference"])
    if sidecar:
        with open(os.path.join(sdir, "results", "trial-level",
                               f"{prefix}_trials.json"), "w", encoding="utf-8") as fh:
            json.dump({"TaskName": "tms"}, fh, indent=2)
    sp = os.path.join(sdir, f"{PREFIX}_session.json")
    if not os.path.exists(sp):
        with open(sp, "w", encoding="utf-8") as fh:
            json.dump({"version": "1.0", "reference_map": refs,
                       "reference_method_map": mm,
                       "latency_stim_map": dict(KINDS),
                       "condition_map": CMAP if conditions else {},
                       "plateau_tolerance": 10.0,
                       "custom_labels": LABELS}, fh, indent=2)
    return sdir


def _files(sdir, prefix=PREFIX):
    tl, sm = os.path.join(sdir, "results", "trial-level"), os.path.join(sdir, "results", "summary")
    return {"trials": os.path.join(tl, f"{prefix}_trials.csv"),
            "selected": os.path.join(tl, f"{prefix}_trials_selected.csv"),
            "summary": os.path.join(sm, f"{prefix}_summary.csv"),
            "with_outliers": os.path.join(sm, f"{prefix}_summary_with_outliers.csv")}


def _read(path):
    return RN._read_table(path)


def _bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


GEO = {"A": ("geomean", 10.0), "B": ("geomean", 10.0), "C": ("geomean", 10.0),
       "D": ("plateau", 10.0), "M": ("plateau", 10.0)}


def _with(**kw):
    out = dict(GEO)
    out.update(kw)
    return out


def _compare(got_path, want_path, tol):
    """Every cell outside the reference columns identical; the reference
    columns within ``tol`` (numbers) or identical (text)."""
    got, want = _read(got_path), _read(want_path)
    assert got.header == want.header
    assert len(got.rows) == len(want.rows)
    worst = 0.0
    for a, b in zip(got.rows, want.rows):
        for c, x, y in zip(got.header, a, b):
            base = c.replace("Mean_", "").replace("SD_", "")
            if base not in NORM:
                assert x == y, (c, x, y)
                continue
            fx, fy = RN._float(x), RN._float(y)
            if fx is None or fy is None:
                assert x == y, (c, x, y)
            else:
                worst = max(worst, abs(fx - fy))
                assert abs(fx - fy) <= tol, (c, x, y)
    return worst


# ─── reading and writing ─────────────────────────────────────────────────────

def test_a_file_read_and_written_again_is_unchanged(tmp_path):
    """The rewrite touches only the cells it changes: everything else comes
    out as pandas wrote it, quoting and line endings included."""
    sdir = _write(tmp_path, _rows(), GEO)
    for path in _files(sdir).values():
        assert RN._table_bytes(_read(path)) == _bytes(path), path


def test_a_json_file_keeps_its_style(tmp_path):
    p = tmp_path / "s.json"
    raw = json.dumps({"a": 1, "b": {"c": [1, 2]}, "µ": "x"}, indent=2).replace("\n", "\r\n")
    p.write_bytes(raw.encode("utf-8"))
    RN._write_json(str(p), json.loads(raw))
    assert p.read_bytes() == raw.encode("utf-8")


@pytest.mark.parametrize("cell,parsed", [
    ("geometric_mean of Test pulse (A)", ("geometric_mean", "A", "Test pulse")),
    ("plateau_mean of +", ("plateau_mean", "+", "")),
    ("peak of Mmax (M)", ("peak", "M", "Mmax")),
    ("A_plateau_mean", None),
    ("", None),
])
def test_the_reference_cell_is_read(cell, parsed):
    assert RN.parse_reference_type(cell) == parsed


# ─── the scan ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("method,tol", [("geomean", 10.0), ("mean", 10.0),
                                        ("median", 10.0), ("plateau", 10.0),
                                        ("plateau", 25.0)])
def test_every_method_the_analysis_saved_is_reproduced(tmp_path, method, tol):
    sdir = _write(tmp_path, _rows(), _with(B=(method, tol), C=(method, tol)))
    # the session names the tolerance it used, as tab 1a saves it
    (plan,) = RN.scan(os.path.join(str(tmp_path), "derivatives"))
    assert plan.status == RN.UNCHANGED, plan.note
    got = {t.group: (t.kind, t.method, t.tolerance) for t in plan.targets}
    assert got["B"][:2] == ("TMS", method) and got["C"][:2] == ("TMS", method)
    if method == "plateau":
        assert got["B"][2] == tol
    assert got["D"][:2] == ("Peripheral nerve", "plateau")
    assert plan.trials_path == _files(sdir)["trials"]


def test_a_changed_reference_value_is_not_reproduced(tmp_path):
    sdir = _write(tmp_path, _rows(), GEO)
    t = _read(_files(sdir)["trials"])
    i = t.col("Reference_Value(mV)")
    for r in t.rows:
        if r[i] and r[t.col("StimType")] == "B":
            r[i] = repr(float(r[i]) + 0.01)
    RN._write_bytes(t.path, RN._table_bytes(t))
    (plan,) = RN.scan(os.path.join(str(tmp_path), "derivatives"))
    assert plan.status == RN.CANNOT_REPRODUCE


def test_a_hand_edited_normalised_value_is_not_reproduced(tmp_path):
    sdir = _write(tmp_path, _rows(), GEO)
    t = _read(_files(sdir)["trials"])
    i = t.col("Normalised_PTP")
    r = next(r for r in t.rows if r[t.col("StimType")] == "C")
    r[i] = repr(float(r[i]) * 1.1)
    RN._write_bytes(t.path, RN._table_bytes(t))
    (plan,) = RN.scan(os.path.join(str(tmp_path), "derivatives"))
    assert plan.status == RN.CANNOT_REPRODUCE
    assert "Normalised_PTP" in plan.note


def test_a_file_from_before_1_5_0_is_named_not_changed(tmp_path):
    sdir = _write(tmp_path, _rows(), GEO)
    t = _read(_files(sdir)["trials"])
    t.header[t.col("Reference_Value(mV)")] = "Reference_Mean(mV)"
    i = t.col("Reference_Type")
    for r in t.rows:
        if r[i]:
            r[i] = "A_plateau_mean"
    RN._write_bytes(t.path, RN._table_bytes(t))
    before = _bytes(t.path)
    plans = RN.scan(os.path.join(str(tmp_path), "derivatives"))
    assert plans[0].status == RN.OLD_FORMAT
    res = RN.apply(os.path.join(str(tmp_path), "derivatives"), plans,
                   {RN.KIND_TMS: ("median", 10)})
    assert _bytes(t.path) == before and not res.archive_root


# ─── changing ────────────────────────────────────────────────────────────────

def _apply(tmp_path, choices, **kw):
    root = os.path.join(str(tmp_path), "derivatives")
    plans = RN.scan(root)
    return RN.apply(root, plans, choices, **kw), plans


@pytest.mark.parametrize("old,new", [
    (("geomean", 10.0), ("median", 10.0)),
    (("geomean", 10.0), ("plateau", 10.0)),
    (("mean", 10.0), ("geomean", 10.0)),
    (("plateau", 10.0), ("mean", 10.0)),
    (("median", 10.0), ("plateau", 20.0)),
])
def test_changing_gives_what_the_other_method_gives(tmp_path, old, new):
    """Amplitudes stored exactly (to the microvolt): every value agrees with
    a fresh analysis to the last decimal written, bar the 4th-decimal
    rounding of the normalised amplitude the change starts from."""
    rows = _rows(exact=True)
    sdir = _write(tmp_path / "a", rows, _with(B=old, C=old))
    want = _write(tmp_path / "b", rows, _with(B=new, C=new))
    res, _ = _apply(tmp_path / "a", {RN.KIND_TMS: new, RN.KIND_PNS: RN.KEEP})
    assert res.count(RN.CHANGED) == 1
    got, exp = _files(sdir), _files(want)
    for k in got:
        _compare(got[k], exp[k], tol=0.00025)
    # the reference itself is exact, every cell of it
    g, w = _read(got["trials"]), _read(exp["trials"])
    for c in ("Reference_Type", "Reference_Value(mV)", "Reference_N"):
        assert [r[g.col(c)] for r in g.rows] == [r[w.col(c)] for r in w.rows]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_full_precision_amplitudes_agree_to_half_a_microvolt(tmp_path, seed):
    """Real amplitudes have more digits than the file keeps. The reference
    then agrees with a fresh analysis to within the microvolt rounding, and
    so does each normalised amplitude, scaled."""
    rows = _rows(seed=seed)
    sdir = _write(tmp_path / "a", rows, GEO)
    want = _write(tmp_path / "b", rows, _with(B=("median", 10.0), C=("median", 10.0),
                                              D=("mean", 10.0)))
    _apply(tmp_path / "a", {RN.KIND_TMS: "median", RN.KIND_PNS: "mean"})
    g, w = _read(_files(sdir)["trials"]), _read(_files(want)["trials"])
    iv = g.col("Reference_Value(mV)")
    ratios = [g.col(c) for c in ("Normalised_PTP", "Normalised_PTP_per_PreStimRMS",
                                 "Normalised_Adjusted_PTP_QR")]
    for a, b in zip(g.rows, w.rows):
        if not b[iv]:
            assert a == b
            continue
        ref = float(b[iv])
        assert abs(float(a[iv]) - ref) <= 0.0005 + 0.00005
        # the reference's relative error, carried into every ratio
        for i in ratios:
            assert abs(float(a[i]) - float(b[i])) <= \
                abs(float(b[i])) * 0.00055 / ref + 0.0003, (g.header[i], a[i], b[i])


def test_removed_and_excluded_trials_stay_out_of_the_new_reference(tmp_path):
    rows = _rows(exact=True)
    sdir = _write(tmp_path, rows, GEO)
    _apply(tmp_path, {RN.KIND_TMS: ("plateau", 10.0)})
    kept = [r[COL["PTP(mV)"]] for r in rows if r[COL["StimType"]] == "A"
            and r[COL["Outlier_Decision"]] not in ("Removed", "Excluded")]
    want = compute_reference_value(kept, "plateau", 10.0)
    t = _read(_files(sdir)["trials"])
    vals = {r[t.col("Reference_Value(mV)")] for r in t.rows
            if r[t.col("StimType")] == "B"}
    assert vals == {repr(round(want["value"], 4))}


def test_conditions_are_followed(tmp_path):
    """B·pre and B·post are separate groups with their own references to A:
    the trial rows say StimType=B, Condition=pre, and the change must find
    them through the condition map."""
    rows = _rows(exact=True, conditions=True)
    sdir = _write(tmp_path / "a", rows, GEO, conditions=True)
    want = _write(tmp_path / "b", rows, _with(B=("median", 10.0), C=("median", 10.0)),
                  conditions=True)
    res, plans = _apply(tmp_path / "a", {RN.KIND_TMS: "median"})
    assert {t.group for t in plans[0].targets} == {"B·pre", "B·post", "C", "D"}
    for k, path in _files(sdir).items():
        _compare(path, _files(want)[k], tol=0.00025)


def test_keep_changes_nothing(tmp_path):
    sdir = _write(tmp_path, _rows(), GEO)
    before = {k: _bytes(p) for k, p in _files(sdir).items()}
    res, _ = _apply(tmp_path, {RN.KIND_TMS: RN.KEEP, RN.KIND_PNS: RN.KEEP})
    assert not res.archive_root
    assert {k: _bytes(p) for k, p in _files(sdir).items()} == before
    # and choosing what is already there is the same as keeping it
    res, _ = _apply(tmp_path, {RN.KIND_TMS: "geomean", RN.KIND_PNS: ("plateau", 10)})
    assert not res.archive_root


def test_only_the_chosen_kind_changes(tmp_path):
    sdir = _write(tmp_path, _rows(), GEO)
    t0 = _read(_files(sdir)["trials"])
    _apply(tmp_path, {RN.KIND_PNS: "median"})
    t1 = _read(_files(sdir)["trials"])
    i_st = t0.col("StimType")
    for a, b in zip(t0.rows, t1.rows):
        if a[i_st] == "D":
            assert a != b
        else:
            assert a == b


def test_the_record_of_what_was_done(tmp_path):
    """The session takes the new method (so a re-run gives the same), the
    sidecar and the session say what changed, and the archive holds every
    file as it was, with a manifest."""
    sdir = _write(tmp_path, _rows(), GEO)
    files = _files(sdir)
    sp = os.path.join(sdir, f"{PREFIX}_session.json")
    sj = os.path.join(sdir, "results", "trial-level", f"{PREFIX}_trials.json")
    before = {p: _bytes(p) for p in list(files.values()) + [sp, sj]}
    res, _ = _apply(tmp_path, {RN.KIND_TMS: "median"})
    sess = json.loads(_bytes(sp))
    assert sess["reference_method_map"]["B"] == {"method": "median", "tolerance": 10.0}
    assert sess["reference_method_map"]["D"]["method"] == "plateau"
    (rec,) = sess["normalisation_changes"]
    assert rec["groups"]["B"] == {"reference": "A", "kind": "TMS",
                                  "from": "geometric mean", "to": "median"}
    assert "D" not in rec["groups"]
    assert json.loads(_bytes(sj))["normalisation_changes"] == [rec]
    assert json.loads(_bytes(sj))["TaskName"] == "tms"
    root = os.path.join(str(tmp_path), "derivatives")
    for p, data in before.items():
        arch = os.path.join(res.archive_root, os.path.relpath(p, root))
        assert _bytes(arch) == data, p
    assert not os.path.commonpath([res.archive_root, root]) == root, \
        "the archive must sit beside derivatives, not inside it"
    with open(res.manifest, encoding="utf-8") as fh:
        assert len(fh.read().strip().splitlines()) == 1 + len(before)


def test_a_failure_puts_the_recording_back(tmp_path, monkeypatch):
    sdir = _write(tmp_path, _rows(), GEO)
    paths = list(_files(sdir).values()) + [os.path.join(sdir, f"{PREFIX}_session.json")]
    before = {p: _bytes(p) for p in paths}

    def boom(*_a, **_k):
        raise OSError("locked by OneDrive")
    monkeypatch.setattr(RN, "_update_session", boom)
    res, plans = _apply(tmp_path, {RN.KIND_TMS: "median"})
    assert plans[0].status == RN.FAILED and "locked" in plans[0].note
    assert {p: _bytes(p) for p in paths} == before


def test_a_session_shared_by_channels_is_archived_as_it_was(tmp_path):
    """Two channels of one recording share one session. The archive must hold
    the session from before the first channel was changed, not after."""
    rows = _rows()
    sdir = _write(tmp_path, rows, GEO, channel="EMG1")
    _write(tmp_path, _rows(seed=7), GEO, channel="EMG2")
    sp = os.path.join(sdir, f"{PREFIX}_session.json")
    original = _bytes(sp)
    res, plans = _apply(tmp_path, {RN.KIND_TMS: "median"})
    assert [p.status for p in plans] == [RN.CHANGED, RN.CHANGED]
    root = os.path.join(str(tmp_path), "derivatives")
    assert _bytes(os.path.join(res.archive_root, os.path.relpath(sp, root))) == original
    assert len(json.loads(_bytes(sp))["normalisation_changes"]) == 2


def test_stale_downstream_files_are_named(tmp_path):
    sdir = _write(tmp_path, _rows(), GEO)
    addon = os.path.join(sdir, "results", "add-ons", f"{PREFIX}_variability.csv")
    os.makedirs(os.path.dirname(addon))
    open(addon, "w").close()
    group = os.path.join(str(tmp_path), "derivatives", "group_level_LME_ready.csv")
    open(group, "w").close()
    res, _ = _apply(tmp_path, {RN.KIND_TMS: "median"})
    assert res.stale_addon_files == [addon]
    assert res.group_tables == [group]


def test_no_tk():
    """The web edition shares this module, so it must not need a display."""
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(RN))
    names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
             for a in n.names} | {n.module for n in ast.walk(tree)
                                  if isinstance(n, ast.ImportFrom) and n.module}
    assert not any("tkinter" in (x or "") for x in names)


# ─── the application ─────────────────────────────────────────────────────────

def _app_source():
    from pathlib import Path
    return (Path(RN.__file__).parent / "app.py").read_text(encoding="utf-8")


def test_it_is_on_the_file_menu_beside_the_study_re_run():
    src = _app_source()
    a = src.index('label="Re-run study from saved sessions')
    b = src.index('label="Change normalisation across study')
    # Beside it: "Bring study up to date" sits between the two.
    assert 0 < b - a < 600
    assert "command=self.renormalise_study" in src
    assert "ReprocessMixin, RenormaliseMixin" in src


def test_a_later_save_keeps_the_record():
    """The application builds a session from what it holds, so a key it did
    not know would be dropped by the next autosave. It now holds the record:
    loaded with the session, cleared for a new file, saved when present."""
    src = _app_source()
    assert 'self._normalisation_changes = list(sess.get("normalisation_changes") or [])' in src
    payload = src[src.index("def _session_payload"):src.index("def session_path(self)")]
    assert 'session["normalisation_changes"] = list(self._normalisation_changes)' in payload
    reset = src[src.index("def _reset_state_for_new_file"):]
    reset = reset[:reset.index("\n    def ")]
    assert "self._normalisation_changes = []" in reset


class _Var:
    def __init__(self, v=None):
        self.v = v

    def set(self, v):
        self.v = v

    def get(self):
        return self.v

    def configure(self, **kw):
        self.kw = kw


def test_the_open_recording_takes_the_new_method(tmp_path):
    """Its tab 1a and its in-memory maps are changed as its session was, so
    neither a save nor a Confirm puts the old method back."""
    from mep_cmap.renormalise_ui import RenormaliseMixin
    sdir = _write(tmp_path, _rows(), GEO)
    sp = os.path.join(sdir, f"{PREFIX}_session.json")

    class App(RenormaliseMixin):
        def session_path(self):
            return sp
    app = App()
    app.reference_map = dict(REFS)
    app.reference_method_map = {g: {"method": "geomean", "tolerance": 10.0} for g in REFS}
    app._chan_settings = {0: {"reference_map": dict(REFS),
                              "reference_method_map": dict(app.reference_method_map)}}
    widgets = {g: (_Var("Geometric mean"), None, _Var(10.0), _Var()) for g in REFS}
    app._lab_entry_method = widgets
    choices = {RN.KIND_TMS: ("plateau", 15.0)}
    res, _ = _apply(tmp_path, choices)
    assert app._renormalise_refresh_open(res, choices)
    assert app.reference_method_map["B"] == {"method": "plateau", "tolerance": 15.0}
    assert app.reference_method_map["D"] == {"method": "geomean", "tolerance": 10.0}
    assert app._chan_settings[0]["reference_method_map"]["C"]["method"] == "plateau"
    assert widgets["B"][0].get() == "Plateau mean" and widgets["B"][2].get() == 15.0
    assert widgets["D"][0].get() == "Geometric mean"
    assert len(app._normalisation_changes) == 1


def test_the_archive_is_outside_derivatives_wherever_the_folder_points(tmp_path):
    """Pointed at derivatives/mep-cmap-analyser rather than derivatives, the
    archive still goes beside derivatives: inside, the group merge would find
    the old trial files and count them twice."""
    _write(tmp_path, _rows(), GEO)
    root = os.path.join(str(tmp_path), "derivatives", "mep-cmap-analyser")
    res = RN.apply(root, RN.scan(root), {RN.KIND_TMS: "median"})
    assert os.path.dirname(os.path.dirname(res.archive_root)) == str(tmp_path)
    assert os.path.basename(os.path.dirname(res.archive_root)) == "superseded_derivatives"
