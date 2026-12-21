"""
Bring study up to date (mep_cmap.study_update and its wiring).

What is tested here, and why each matters:

* The settings it offers restore exactly as the session restores them. A
  default that drifted from app._apply_loaded_session would make the preview
  count recordings as differing (or not) when the re-run would do the
  opposite.
* Markers: automatic ones are re-detected only when something that could move
  them changed; hand-placed ones are kept; a pair is kept whole; hand-placed
  peak markers follow a changed filter to the new extreme and no further.
* The pipeline measures at the moved markers and reports the moves, so the
  session can save the positions the results were measured at.
* Outlier trials newly flagged during an update are kept, not saved as a
  decision nobody made, and mark the recording for review.
* The steps around each recording (mep_cmap.study_update_run) are shared with
  the browser edition, which runs straight from the saved session: preparing
  a saved session must leave exactly what preparing the loaded one does.
"""

import ast
import os
import re

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from mep_cmap import study_update as SU
from mep_cmap import study_update_run as SUR
from mep_cmap.pipeline import (PipelineConfig, pipeline_quantify_segments,
                               pipeline_resnap_peaks, window_samples)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _src(name):
    with open(os.path.join(ROOT, "mep_cmap", name), encoding="utf-8") as fh:
        return fh.read()


APP = _src("app.py")
PIPE = _src("pipeline.py")
INSPECTOR = _src("inspector.py")
REPROCESS_UI = _src("reprocess_ui.py")


def _between(src, start, end):
    a = src.index(start)
    return src[a:src.index(end, a + len(start))]


# ── the settings it offers ────────────────────────────────────────────────────

def _restore_defaults():
    """{key: (kind, default)} read from app._apply_loaded_session."""
    body = _between(APP, "def _apply_loaded_session", "\n    def ")
    out = {}
    for kind, key, default in re.findall(
            r'_([bifs])\("(\w+)",\s*([^)]+)\)', body):
        out[key] = (kind, ast.literal_eval(default.strip()))
    return out


def test_every_offered_setting_restores_with_the_default_used_here():
    restored = _restore_defaults()
    kinds = {"b": bool, "i": int, "f": float, "s": str}
    for key in SU.group_keys(SU.GROUP_IDS):
        assert key in restored, f"{key} is not restored from a session"
        kind, default = restored[key]
        assert SU.DEFAULTS[key] == default, (
            f"{key}: the session restores {default!r}, study_update assumes "
            f"{SU.DEFAULTS[key]!r}")
        assert type(SU.DEFAULTS[key]) is kinds[kind], key


def test_every_offered_setting_is_saved_with_the_session():
    payload = _between(APP, "def _session_payload", "def _rel(")
    for key in SU.group_keys(SU.GROUP_IDS):
        assert f'"{key}":' in payload, f"{key} is not saved in the session"


def test_every_offered_setting_has_a_variable_in_the_main_window():
    for key in SU.group_keys(SU.GROUP_IDS):
        assert re.search(rf"self\.{SU.var_name(key)}\s*=\s*tk\.\w+Var\(",
                         APP), f"no main-window variable for {key}"


def test_the_baseline_window_is_not_offered():
    """Every saved marker position is counted from it."""
    assert "prestim_ms" not in SU.group_keys(SU.GROUP_IDS)


def test_a_session_that_does_not_record_a_setting_reads_as_the_default():
    assert SU.session_value({"settings": {}}, "highpass") == 20
    assert SU.session_value({}, "filter_family") == "butter"
    assert SU.differences({"settings": {}}, {"highpass": 20}) == {}
    assert SU.differences({"settings": {}}, {"highpass": 10}) == {
        "highpass": (20, 10)}


def test_equal_values_are_not_differences():
    sess = {"settings": {"highpass": 20.0, "apply_notch": "false",
                         "outlier_threshold": 1.96, "onset_method": " bootstrap"}}
    targets = {"highpass": 20, "apply_notch": False,
               "outlier_threshold": 1.9600000000001, "onset_method": "bootstrap"}
    assert SU.differences(sess, targets) == {}


def test_differences_name_their_groups_and_whether_markers_move():
    diff = SU.differences({"settings": {"highpass": 20}},
                          {"highpass": 10, "outlier_threshold": 2.5})
    assert SU.changed_groups(diff) == ["filtering", "outliers"]
    assert SU.moves_markers(["filtering"])
    assert not SU.moves_markers(["outliers"])
    assert SU.describe({"highpass": (20, 10)}) == "highpass 20 → 10"


# ── versions ──────────────────────────────────────────────────────────────────

def test_versions_come_from_the_record_then_the_sidecar():
    v = SU.output_versions({"tool_version": "1.4.16"},
                           {"tool_version": "1.5.1",
                            "detection_version": "2026-modular-v6"})
    assert v == {"tool": "1.5.1", "detection": "2026-modular-v6"}
    assert SU.output_versions({"tool_version": "1.4.5"}, None) == {
        "tool": "1.4.5", "detection": None}


def test_an_older_version_is_named_and_the_current_one_is_not():
    cur = {"tool": "1.6.0", "detection": "v6"}
    assert SU.version_reasons(cur, "1.6.0", "v6") == []
    assert SU.version_reasons({"tool": "1.4.16", "detection": "v6"},
                              "1.6.0", "v6") == ["made with 1.4.16"]
    assert SU.version_reasons({"tool": "1.10.0", "detection": "v6"},
                              "1.6.0", "v6") == []
    assert SU.version_reasons({"tool": None}, "1.6.0", "v6") == [
        "analyser version not recorded"]
    assert "detector v5" in SU.version_reasons(
        {"tool": "1.6.0", "detection": "v5"}, "1.6.0", "v6")


def test_an_unrecorded_detector_counts_as_different():
    assert SU.detector_differs({"detection": None}, "v6")
    assert not SU.detector_differs({"detection": "v6"}, "v6")


def test_a_recording_is_out_of_date_for_any_of_the_reasons():
    current = {"tool": "1.6.0", "detection": "v6"}
    kw = dict(tool_version="1.6.0", detection_version="v6")
    assert not SU.plan_recording({}, {}, current, **kw)["out_of_date"]
    assert SU.plan_recording({}, {}, current, behind_columns=True,
                             **kw)["out_of_date"]
    assert SU.plan_recording({}, {"highpass": 10}, current,
                             **kw)["out_of_date"]
    assert SU.plan_recording({}, {}, {"tool": "1.5.1", "detection": "v6"},
                             **kw)["out_of_date"]


# ── markers: what an update does to them ─────────────────────────────────────

def test_marker_rules_follow_what_changed():
    current = {"detection": "v6"}
    old = {"detection": "v5"}
    assert SU.marker_plan(["filtering"], current, "v6") == {
        "redetect": "all", "resnap": True}
    assert SU.marker_plan(["onset"], current, "v6") == {
        "redetect": "all", "resnap": False}
    assert SU.marker_plan(["outliers"], current, "v6") == {
        "redetect": None, "resnap": False}
    assert SU.marker_plan([], old, "v6") == {
        "redetect": "stale", "resnap": False}


def _entry(**fields):
    manual = fields.pop("manual", ())
    e = dict(fields)
    if manual:
        e[SU.MARKER_SOURCE_KEY] = {f: "manual" for f in manual}
    return e


def test_automatic_markers_are_dropped_and_hand_placed_ones_kept():
    meta = {("A", 0): _entry(onset_idx=120, ptp_min_idx=150, ptp_max_idx=160,
                             mep_offset_idx=200, manual=("onset_idx",),
                             onset_auto_failed=True, exclude=True, note="x")}
    assert SU.drop_auto_markers(meta, "all", "v6") == 1
    e = meta[("A", 0)]
    assert e["onset_idx"] == 120
    for gone in ("ptp_min_idx", "ptp_max_idx", "mep_offset_idx",
                 "onset_auto_failed"):
        assert gone not in e
    # Not markers: an exclusion and a note are the analyst's and stay.
    assert e["exclude"] is True and e["note"] == "x"


def test_a_pair_with_one_hand_placed_member_is_kept_whole():
    """The analysis reads silent_end_idx whenever silent_start_idx exists."""
    meta = {("A", 0): _entry(silent_start_idx=220, silent_end_idx=300,
                             auc_start_idx=120, auc_end_idx=200,
                             manual=("silent_start_idx", "auc_end_idx"))}
    SU.drop_auto_markers(meta, "all", "v6")
    assert set(meta[("A", 0)]) >= {"silent_start_idx", "silent_end_idx",
                                   "auc_start_idx", "auc_end_idx"}


def test_stale_scope_spares_markers_from_the_current_detector():
    meta = {("A", 0): _entry(onset_idx=1, marker_detector_version="v6"),
            ("A", 1): _entry(onset_idx=2, marker_detector_version="v5"),
            ("A", 2): _entry(onset_idx=3)}
    assert SU.drop_auto_markers(meta, "stale", "v6") == 2
    assert meta[("A", 0)]["onset_idx"] == 1
    # Nothing left in either, so the entries go (see the next test).
    assert ("A", 1) not in meta and ("A", 2) not in meta


def test_a_trial_left_with_no_markers_loses_its_entry():
    """So the analysis treats it as unreviewed and detects its silent period
    and AUC, as for a trial never opened."""
    meta = {("A", 0): _entry(onset_idx=1, _geometry="g",
                             marker_detector_version="v5", _auc_csp_tried=True),
            ("A", 1): _entry(onset_idx=1, exclude=True),
            ("A", 2): _entry(onset_idx=1, note="artefact")}
    SU.drop_auto_markers(meta, "all", "v6")
    assert ("A", 0) not in meta
    assert meta[("A", 1)] == {"exclude": True}
    assert meta[("A", 2)] == {"note": "artefact"}


def test_no_scope_changes_nothing():
    meta = {("A", 0): _entry(onset_idx=1)}
    assert SU.drop_auto_markers(meta, None, "v6") == 0
    assert meta[("A", 0)] == {"onset_idx": 1}


def test_the_provenance_constants_match_the_inspector():
    assert f'MARKER_SOURCE_KEY = "{SU.MARKER_SOURCE_KEY}"' in INSPECTOR
    assert f'MARKER_DETECTOR_KEY = "{SU.MARKER_DETECTOR_KEY}"' in INSPECTOR
    landmarks = _between(INSPECTOR, "_LANDMARKS = (", ")")
    for f in SU.LANDMARKS:
        assert f"'{f}'" in landmarks


def test_the_reach_is_the_inspectors_snap_radius():
    sig = _between(INSPECTOR, "class DraggablePoint", "):")
    sig = _between(INSPECTOR, "def __init__(self, point", "):")
    assert f"radius={SU.SNAP_RADIUS}" in sig


# ── markers: following a changed filter ───────────────────────────────────────

FS = 2000.0


def _mep(n=600, at=260, fs=FS, seed=1):
    """A biphasic response with noise and a slow drift, at sample *at*."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    x = np.zeros(n)
    width = 0.004
    x += 0.8 * np.exp(-((t - at / fs) / width) ** 2)
    x -= 0.6 * np.exp(-((t - (at + 14) / fs) / width) ** 2)
    x += 0.3 * np.sin(2 * np.pi * 3 * t)             # movement drift
    x += rng.standard_normal(n) * 0.01
    return x


def _bandpass(x, lo, hi, fs=FS):
    return sosfiltfilt(butter(2, [lo, hi], btype="band", fs=fs,
                              output="sos"), x)


def test_a_hand_placed_peak_follows_a_changed_filter():
    raw = _mep()
    old = _bandpass(raw, 10, 500)
    new = _bandpass(raw, 50, 200)
    mx, mn = int(np.argmax(old)), int(np.argmin(old))
    entry = _entry(ptp_max_idx=mx, ptp_min_idx=mn,
                   manual=("ptp_max_idx", "ptp_min_idx"))
    moved, edge = SU.resnap_peaks(new, entry, offset=0)
    lo, hi = mx - SU.SNAP_RADIUS, mx + SU.SNAP_RADIUS
    want_max = lo + int(np.argmax(new[lo:hi + 1]))
    lo, hi = mn - SU.SNAP_RADIUS, mn + SU.SNAP_RADIUS
    want_min = lo + int(np.argmin(new[lo:hi + 1]))
    assert moved.get("ptp_max_idx", mx) == want_max
    assert moved.get("ptp_min_idx", mn) == want_min
    # The point of moving them: the amplitude read at the moved markers is
    # the new signal's peak-to-peak around the analyst's peaks, which reading
    # at the old positions is not.
    at_moved = new[want_max] - new[want_min]
    at_old = new[mx] - new[mn]
    assert at_moved >= at_old
    assert not edge


def test_an_automatic_peak_is_not_moved_it_is_re_detected():
    seg = _mep()
    entry = _entry(ptp_max_idx=10, ptp_min_idx=20)
    assert SU.resnap_peaks(seg, entry) == ({}, [])


def test_a_peak_that_runs_to_the_edge_of_the_reach_is_reported():
    seg = np.linspace(0.0, 1.0, 100)                  # rising forever
    entry = _entry(ptp_max_idx=50, ptp_min_idx=40,
                   manual=("ptp_max_idx", "ptp_min_idx"))
    moved, edge = SU.resnap_peaks(seg, entry)
    assert moved["ptp_max_idx"] == 50 + SU.SNAP_RADIUS
    assert "ptp_max_idx" in edge and "ptp_min_idx" in edge


def test_the_offset_converts_stored_positions_into_the_segment():
    seg = np.zeros(200)
    seg[105] = 1.0
    entry = _entry(ptp_max_idx=303, ptp_min_idx=310,
                   manual=("ptp_max_idx",))
    moved, _edge = SU.resnap_peaks(seg, entry, offset=200)
    assert moved["ptp_max_idx"] == 305                # 105 + 200


def _cfg(pre_ms, prestim_ms, window_map=None):
    cfg = PipelineConfig()
    cfg.pre_ms, cfg.post_ms, cfg.prestim_ms = pre_ms, 300.0, prestim_ms
    cfg.window_map = dict(window_map or {})
    return cfg


def _quantify(cfg, seg, meta):
    before = window_samples(cfg, "A", FS)[0]
    rows = pipeline_quantify_segments(
        "A", np.array([seg]), np.zeros((1, int(cfg.prestim_ms * FS / 1000))),
        out_set=set(), excluded_set=set(), segments_metadata=meta,
        ptp_start_idx=before + int(10 * FS / 1000),
        ptp_end_idx=before + int(50 * FS / 1000),
        fs=FS, cfg=cfg, custom_labels={}, name="t", auto_onsets={0: 20.0})
    return float(rows[4][0])


@pytest.mark.parametrize("pre_ms,window_map", [
    (100.0, None),                     # one epoch for every type
    (20.0, {"A": (60.0, 300.0)}),      # the type has its own
])
def test_the_pipeline_measures_at_the_moved_markers(pre_ms, window_map):
    cfg = _cfg(pre_ms, prestim_ms=100.0, window_map=window_map)
    before, after = window_samples(cfg, "A", FS)
    raw = _mep(n=before + after, at=before + int(30 * FS / 1000))
    old = _bandpass(raw, 10, 500)
    new = _bandpass(raw, 50, 200)
    offset = int(cfg.prestim_ms * FS / 1000) - before
    mx, mn = int(np.argmax(old)), int(np.argmin(old))
    meta = {("A", 0): _entry(ptp_max_idx=mx + offset, ptp_min_idx=mn + offset,
                             manual=("ptp_max_idx", "ptp_min_idx"))}
    saved = {k: dict(v) for k, v in meta.items()}

    updates, edges = pipeline_resnap_peaks(meta, {"A": [new]}, SU.SNAP_RADIUS,
                                           offset_for=lambda st: offset)
    assert meta[("A", 0)] is not saved[("A", 0)]
    ptp = _quantify(cfg, new, meta)
    m = meta[("A", 0)]
    assert ptp == pytest.approx(new[m["ptp_max_idx"] - offset]
                                - new[m["ptp_min_idx"] - offset])
    # What a re-run without the update would have measured: about 3% low on
    # this trace, from markers one to two samples off the new extremes.
    stale = _quantify(cfg, new, saved)
    assert updates, "the filter change moved no marker; the test proves nothing"
    assert ptp > stale + 0.01
    assert updates.get(("A", 0), {}) == {
        f: m[f] for f in ("ptp_max_idx", "ptp_min_idx")
        if m[f] != saved[("A", 0)][f]}
    assert not edges


def test_the_pipeline_leaves_markers_alone_unless_asked():
    assert PipelineConfig().marker_resnap_radius == 0
    assert "if cfg.marker_resnap_radius:" in PIPE
    assert "marker_resnap_radius=int(marker_resnap_radius or 0)" in PIPE


def test_the_moves_are_returned_with_the_outcome():
    assert '_outcome["marker_updates"] = _marker_updates' in PIPE
    assert '_outcome["marker_edges"] = _marker_edges' in PIPE


def test_the_resnap_runs_before_the_trials_are_measured():
    body = _between(PIPE, "if cfg.marker_resnap_radius:\n                _insp_sb_rs",
                    "pipeline_quantify_segments(")
    assert "# Parse inspector metadata" in body


# ── the application wiring ────────────────────────────────────────────────────

def test_the_menu_offers_it():
    menu = _between(APP, "def _build_menu", "def _")
    assert 'label="Bring study up to date\\u2026"' in menu
    assert "command=self.update_study" in menu


def test_the_snapshot_and_the_worker_carry_the_reach():
    snap = _between(APP, "def _snapshot_analysis_params", "return params")
    assert "marker_resnap_radius" in snap
    worker = _between(APP, "_outcome = run_pipeline(", "self.msg_q.put((\"done\"")
    assert 'marker_resnap_radius = params.get("marker_resnap_radius", 0)' in worker
    assert "self._study_update_save_markers(_ch, _outcome)" in worker
    assert "self._study_update_strip_undecided(_ch, _dec)" in worker


def test_the_session_keeps_the_update_history():
    payload = _between(APP, "def _session_payload", "return session")
    assert 'session["processing_updates"]' in payload
    restore = _between(APP, "def _apply_loaded_session", "\n    def ")
    assert 'sess.get("processing_updates")' in restore


def test_the_rerun_calls_the_hooks():
    load = _between(REPROCESS_UI, "def _reprocess_load", "def _reprocess_adopt")
    assert "self._study_update_prepare(file_id, plan)" in load
    # After the session is restored, or the restore would undo the settings.
    assert load.index("_load_file_entry(fe)") < load.index(
        "_study_update_prepare")
    compare = _between(REPROCESS_UI, "def _reprocess_compare",
                       "def _reprocess_read_trials")
    assert "self._study_update_review(file_id, changes)" in compare
    finish = _between(REPROCESS_UI, "def _reprocess_finish",
                      "def _reprocess_write_report")
    assert "self._study_update = None" in finish
    assert "self._study_update_finish(update, results)" in finish


def test_an_update_does_not_stop_for_an_undecided_outlier():
    cb = _between(APP, "def _review_outliers_cb", "def _build_menu")
    update = cb.index('getattr(self, "_study_update", None)')
    plain = cb.index("raise RuntimeError(")
    assert update < plain
    assert "self._study_update_note_undecided(_ch, unmatched)" in cb


class _Var:
    def __init__(self, v=None):
        self.v = v

    def get(self):
        return self.v

    def set(self, v):
        self.v = v


class _Q:
    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)


def _update(**kw):
    kw.setdefault("targets", {})
    kw.setdefault("groups", [])
    kw.setdefault("survey", {})
    kw.setdefault("tool_version", "1.7.0")
    kw.setdefault("detection_version", "v6")
    return SUR.StudyUpdate(**kw)


def _app_with_update(file_id="f1"):
    from mep_cmap.study_update_ui import StudyUpdateMixin
    app = StudyUpdateMixin()
    app.msg_q = _Q()
    app._study_update = _update()
    rec = app._study_update.start(file_id, {})
    return app, rec.history


def test_undecided_trials_are_kept_and_not_saved_as_decisions():
    app, entry = _app_with_update()
    flagged = [{"stim_type": "A", "index": 3, "stim_time_s": 12.5},
               {"stim_type": "A", "index": 7, "stim_time_s": 20.25}]
    kept = app._study_update_note_undecided("0", flagged)
    assert kept == flagged
    assert entry["flagged_trials_without_decision"] == 2
    decisions = {"A": [{"segment": 4, "stim_time_s": 12.5, "decision": "kept"},
                       {"segment": 8, "stim_time_s": 20.25, "decision": "kept"},
                       {"segment": 2, "stim_time_s": 5.0,
                        "decision": "removed"}]}
    out = app._study_update_strip_undecided(0, decisions)
    assert out == {"A": [{"segment": 2, "stim_time_s": 5.0,
                          "decision": "removed"}]}
    notes = app._study_update_review("f1", None)["notes"]
    assert any("no saved decision" in n for n in notes)


def test_moved_markers_are_written_back_into_the_session():
    app, entry = _app_with_update()
    shared = {"ptp_max_idx": 10, "ptp_min_idx": 20}
    app._chan_segment_meta = {0: {("A", 0): shared}}
    app.segments_metadata = {("A", 0): shared}
    app.channel_idx = 0
    app._study_update_save_markers(0, {
        "marker_updates": {("A", 0): {"ptp_max_idx": 12}},
        "marker_edges": [("A", 1, ["ptp_max_idx"])]})
    assert shared == {"ptp_max_idx": 12, "ptp_min_idx": 20}
    assert entry["peak_markers_moved"] == 1
    assert entry["peak_markers_at_reach_edge"] == 1
    assert "notes" in app._study_update_review("f1", None)


def test_outside_an_update_the_hooks_do_nothing():
    from mep_cmap.study_update_ui import StudyUpdateMixin
    app = StudyUpdateMixin()
    app._study_update = None
    dec = {"A": [{"segment": 1}]}
    assert app._study_update_strip_undecided(0, dec) is dec
    app._study_update_save_markers(0, {"marker_updates": {("A", 0): {}}})
    assert app._study_update_review("f1", {"columns": ["x"]}) == {
        "columns": ["x"]}


def test_a_review_flag_carries_the_updates_reasons():
    from mep_cmap import reprocess_runner as RR
    flag = RR.review_flag_for({"outcome": RR.CHANGED, "changes": {
        "columns": [], "notes": ["2 trial(s) were newly flagged"]}})
    assert "newly flagged" in flag[RR.REVIEW_FLAG]


def test_the_settings_are_imposed_and_markers_refreshed_on_load(tmp_path):
    """_study_update_prepare against a fake application: the settings land
    on the main-window variables, the automatic markers go, a copy of the
    recording's outputs is kept, and the history entry is recorded."""
    from mep_cmap.study_update_ui import StudyUpdateMixin
    deriv = tmp_path / "derivatives" / "mep-cmap-analyser" / "sub-01" / "emg"
    (deriv / "results" / "trial-level").mkdir(parents=True)
    session = deriv / "sub-01_rec_session.json"
    session.write_text("{}")
    (deriv / "results" / "trial-level" / "sub-01_rec_trials.csv").write_text("a\n")
    (deriv / "results" / "trial-level" / "sub-02_other_trials.csv").write_text("b\n")

    class FE:
        derivatives_json = str(session)
        basename = "rec"

    class DS:
        def get_file(self, key):
            return FE()

    class App(StudyUpdateMixin):
        def _reprocess_derivatives_root(self):
            return str(tmp_path / "derivatives")

        def _reprocess_saved_prefix(self, fe):
            return "sub-01_rec"

        def log(self, msg):
            pass

    app = App()
    app._dataset = DS()
    app.highpass = _Var(20)
    app.hp_order_var = _Var(2)
    app._chan_segment_meta = {0: {("A", 0): _entry(onset_idx=5, ptp_max_idx=9,
                                                   ptp_min_idx=7)}}
    app.segments_metadata = app._chan_segment_meta[0]
    app._processing_updates = []
    app._study_update = _update(
        targets={"highpass": 10, "hp_order": 4}, groups=["filtering"],
        survey={"f1": {"versions": {"tool": "1.6.0",
                                    "detection": "2026-modular-v6"},
                       "behind": False}},
        detection_version="2026-modular-v6", stamp="STAMP")
    app._study_update_prepare("f1", {"session": {"settings": {
        "highpass": 20, "hp_order": 2}}})

    assert app.highpass.get() == 10 and app.hp_order_var.get() == 4
    assert ("A", 0) not in app._chan_segment_meta[0]
    assert app._study_update_resnap == SU.SNAP_RADIUS
    h = app._processing_updates[-1]
    assert h["settings_changed"] == {"highpass": [20, 10], "hp_order": [2, 4]}
    assert h["trials_with_markers_redetected"] == 1
    kept = tmp_path / "superseded_derivatives" / "STAMP_update"
    copies = {p.name for p in kept.rglob("*") if p.is_file()}
    assert copies == {"sub-01_rec_session.json", "sub-01_rec_trials.csv"}


def test_it_is_registered_as_an_interface_module():
    with open(os.path.join(ROOT, "tests", "test_core_imports_without_tk.py"),
              encoding="utf-8") as fh:
        assert '"study_update_ui"' in fh.read()
    for core in (SU, SUR):
        src = open(core.__file__, encoding="utf-8").read()
        assert "tkinter" not in src


# ── recordings analysed on several channels ──────────────────────────────────

def test_the_oldest_channel_decides_the_recordings_versions():
    found = [{"tool": "1.6.0", "detection": "v6"},
             {"tool": "1.4.16", "detection": "v5"}]
    assert SU.oldest_versions(found, "v6") == {"tool": "1.4.16",
                                               "detection": "v5"}
    assert SU.oldest_versions([{"tool": "1.6.0", "detection": "v6"},
                               {"tool": None, "detection": None}], "v6") == {
        "tool": None, "detection": None}
    assert SU.oldest_versions([], "v6") == {"tool": None, "detection": None}


def _rerun_app(tmp_path, names):
    from mep_cmap.reprocess_ui import ReprocessMixin
    emg = tmp_path / "derivatives" / "mep-cmap-analyser" / "sub-01" / "emg"
    trial_dir = emg / "results" / "trial-level"
    trial_dir.mkdir(parents=True)
    (emg / "sub-01_rec_session.json").write_text("{}")
    for name, channel, ptp in names:
        (trial_dir / name).write_text(
            "File,Channel,StimType,Segment,PTP(mV)\n"
            f"rec,{channel},A,1,{ptp}\nrec,{channel},A,2,{ptp}\n")

    class FE:
        derivatives_json = str(emg / "sub-01_rec_session.json")

    app = ReprocessMixin()
    app.log = lambda msg: None
    return app, FE()


def test_every_channels_trial_file_is_read(tmp_path):
    app, fe = _rerun_app(tmp_path, [
        ("sub-01_rec_channel-TA_trials.csv", "TA", "1.0"),
        ("sub-01_rec_channel-Sol_trials.csv", "Sol", "2.0"),
        ("sub-02_other_channel-TA_trials.csv", "TA", "9.0")])
    paths = app._reprocess_trials_paths(fe)
    assert [os.path.basename(p) for p in paths] == [
        "sub-01_rec_channel-Sol_trials.csv", "sub-01_rec_channel-TA_trials.csv"]
    rows = app._reprocess_read_trials(fe)
    assert sorted({r["Channel"] for r in rows}) == ["Sol", "TA"]
    assert len(rows) == 4


def test_an_untagged_trial_file_is_still_found_first(tmp_path):
    app, fe = _rerun_app(tmp_path, [("sub-01_rec_trials.csv", "TA", "1.0")])
    assert [os.path.basename(p) for p in app._reprocess_trials_paths(fe)] == [
        "sub-01_rec_trials.csv"]


def test_a_change_on_the_second_channel_is_seen():
    """Without Channel in the key the channels' rows collide and only the
    first channel's trial 1 is ever compared."""
    from mep_cmap import reprocess_report as RP
    old = [{"File": "rec", "Channel": c, "StimType": "A", "Segment": "1",
            "PTP(mV)": "1.0"} for c in ("Sol", "TA")]
    new = [dict(r) for r in old]
    new[1]["PTP(mV)"] = "1.5"
    findings = RP.compare_trials(old, new)
    assert "Channel" in findings["identity"]
    assert findings["columns"] == ["PTP(mV)"]
    assert RP.needs_review(findings)


# ── the steps shared with the browser edition (study_update_run) ──────────────

def _saved_session():
    """A saved session as the file holds it: packed keys, two channels, the
    flat map mirroring channel 0."""
    def entries():
        return {
            "A:0": _entry(onset_idx=5, ptp_max_idx=9, ptp_min_idx=7),
            "A:1": _entry(onset_idx=5, ptp_max_idx=19, ptp_min_idx=17,
                          manual=("ptp_max_idx",)),
            "B:0": _entry(onset_idx=4, exclude=True,
                          **{SU.MARKER_DETECTOR_KEY: "v5"}),
        }
    return {"channel_idx": 0,
            "settings": {"highpass": 20, "hp_order": 2, "lowpass": 450},
            "segments_metadata": entries(),
            "chan_segment_meta": {"0": entries(), "1": entries()}}


def _unpacked(maps):
    out = {}
    for k, v in maps.items():
        st, i = k.rsplit(":", 1)
        out[(st, int(i))] = v
    return out


@pytest.mark.parametrize("groups,targets", [
    (["filtering"], {"highpass": 10, "hp_order": 4}),
    ([], {}),
])
def test_a_saved_session_is_prepared_like_a_loaded_one(groups, targets):
    """The browser prepares the saved session; the desktop prepares the maps
    it loaded from that session. Both must end with the same markers, the
    same settings and the same history."""
    import copy
    survey = {"f1": {"versions": {"tool": "1.4.6", "detection": "v5"}}}

    saved = _saved_session()
    web = _update(targets=targets, groups=groups, survey=survey)
    rec_web = web.start("f1", saved, when="t")
    rec_web.prepare_session(saved)

    loaded = _saved_session()
    desk = _update(targets=targets, groups=groups, survey=survey)
    rec_desk = desk.start("f1", copy.deepcopy(loaded), when="t")
    maps = {int(c): _unpacked(m) for c, m in loaded["chan_segment_meta"].items()}
    flat = dict(maps[0])                         # the desktop's shallow copy
    rec_desk.drop_markers(list(maps.values()) + [flat])
    settings = dict(loaded["settings"], **rec_desk.settings)

    assert saved["settings"] == settings
    for c in ("0", "1"):
        assert _unpacked(saved["chan_segment_meta"][c]) == maps[int(c)]
    assert _unpacked(saved["segments_metadata"]) == flat
    assert saved["processing_updates"] == [rec_desk.history]
    assert rec_web.history == rec_desk.history
    assert rec_web.resnap_radius == rec_desk.resnap_radius


def test_preparing_a_saved_session_drops_the_untrusted_markers():
    saved = _saved_session()
    upd = _update(targets={"highpass": 10}, groups=["filtering"],
                  survey={"f1": {"versions": {"tool": "1.6.0",
                                              "detection": "v6"}}})
    rec = upd.start("f1", saved)
    assert rec.resnap_radius == SU.SNAP_RADIUS
    # Three trials on each of two channels lose a marker. The flat map
    # mirrors channel 0: changed the same way, not counted twice.
    assert rec.prepare_session(saved) == 6
    for meta in SUR.session_marker_maps(saved):
        assert "A:0" not in meta                 # nothing of the analyst's left
        assert meta["A:1"]["ptp_max_idx"] == 19  # the hand-placed pair stays
        assert meta["A:1"]["ptp_min_idx"] == 17
        assert "onset_idx" not in meta["A:1"]
        assert meta["B:0"] == {"exclude": True,
                               SU.MARKER_DETECTOR_KEY: "v5"}
    assert saved["settings"]["highpass"] == 10
    assert saved["processing_updates"][-1]["settings_changed"] == {
        "highpass": [20, 10]}


def test_moved_markers_are_saved_into_a_saved_session():
    saved = _saved_session()
    rec = _update().start("f1", saved)
    msgs = rec.save_markers_to_session(saved, 0, {
        "marker_updates": {("A", 1): {"ptp_max_idx": 21}},
        "marker_edges": [("A", 2, ["ptp_max_idx"])]})
    assert saved["chan_segment_meta"]["0"]["A:1"]["ptp_max_idx"] == 21
    assert saved["segments_metadata"]["A:1"]["ptp_max_idx"] == 21
    assert saved["chan_segment_meta"]["1"]["A:1"]["ptp_max_idx"] == 19
    assert rec.history["peak_markers_moved"] == 1
    assert rec.history["peak_markers_at_reach_edge"] == 1
    assert msgs and "edge of its reach" in msgs[0]
    # Channel 1's moves go to channel 1 only: the flat map mirrors channel 0.
    rec.save_markers_to_session(saved, "1", {
        "marker_updates": {("A", 1): {"ptp_max_idx": 18}}})
    assert saved["chan_segment_meta"]["1"]["A:1"]["ptp_max_idx"] == 18
    assert saved["segments_metadata"]["A:1"]["ptp_max_idx"] == 21


def test_settings_are_read_through_the_front_end():
    held = {"highpass": "10", "hp_order": 4, "lowpass": None}
    got = SUR.targets_from(lambda k: held[k], ["filtering"])
    assert got["highpass"] == 10.0 and got["hp_order"] == 4
    assert "lowpass" not in got                  # None: left out
    assert "notch_freq" not in got               # missing: left out


def _outputs(tmp_path):
    emg = tmp_path / "derivatives" / "mep-cmap-analyser" / "sub-01" / "emg"
    files = {
        "sub-01_rec_session.json": "{}",
        "sub-01_rec_trials.json": '{"tool_version": "1.6.0"}',
        "sub-01_rec_notes.txt": "",
        "results/trial-level/sub-01_rec_channel-TA_trials.csv": "a\n",
        "results/trial-level/sub-01_rec_channel-TA_trials.json":
            '{"tool_version": "1.6.0"}',
        "results/trial-level/sub-01_rec_channel-Sol_trials.csv": "a\n",
        "results/trial-level/sub-01_rec_channel-Sol_trials.json":
            '{"tool_version": "1.4.16"}',
        "results/report/sub-01_rec_channel-Sol_reporting.json":
            '{"tool_version": "1.4.16", "detection_version": "v5"}',
        "results/report/sub-01_rec_channel-TA_reporting.json":
            '{"tool_version": "1.6.0", "detection_version": "v6"}',
        "results/trial-level/sub-02_other_trials.csv": "b\n",
        "figures/sub-01_rec_summary.csv": "c\n",
    }
    for rel, text in files.items():
        path = emg / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return emg, str(emg / "sub-01_rec_session.json")


def test_a_recordings_outputs_are_found_from_a_listing_or_the_disk(tmp_path):
    emg, session = _outputs(tmp_path)
    listed = [str(p) for p in emg.rglob("*") if p.is_file()]
    picked = {os.path.relpath(p, emg).replace(os.sep, "/")
              for p in SUR.output_files(session, listed)}
    assert picked == {
        "sub-01_rec_session.json", "sub-01_rec_trials.json",
        "results/trial-level/sub-01_rec_channel-TA_trials.csv",
        "results/trial-level/sub-01_rec_channel-TA_trials.json",
        "results/trial-level/sub-01_rec_channel-Sol_trials.csv",
        "results/trial-level/sub-01_rec_channel-Sol_trials.json",
        "results/report/sub-01_rec_channel-Sol_reporting.json",
        "results/report/sub-01_rec_channel-TA_reporting.json"}
    assert set(SUR.list_outputs(session)) == set(
        SUR.output_files(session, listed))
    assert SUR.output_files("no_session_name.json", listed) == []


def test_the_oldest_channel_on_disk_decides_the_versions(tmp_path):
    _emg, session = _outputs(tmp_path)
    assert SUR.recording_versions(session, "v6") == {"tool": "1.4.16",
                                                     "detection": "v5"}
    assert SUR.saved_prefix(session) == "sub-01_rec"


def test_copies_keep_their_place_beside_the_derivatives_folder(tmp_path):
    emg, session = _outputs(tmp_path)
    warned = []
    dest = SUR.keep_copies(session, str(tmp_path / "derivatives"), "STAMP",
                           warn=warned.append)
    assert dest == str(tmp_path / SUR.ARCHIVE_FOLDER / "STAMP_update")
    assert (tmp_path / SUR.ARCHIVE_FOLDER / "STAMP_update" / "derivatives"
            / "mep-cmap-analyser" / "sub-01" / "emg" / "results"
            / "trial-level" / "sub-01_rec_channel-TA_trials.csv").is_file()
    assert not warned
    outside = SUR.copy_destination(str(tmp_path.parent / "x.csv"),
                                   str(tmp_path / "derivatives"), dest,
                                   "sub-01_rec")
    assert outside == os.path.join(dest, "sub-01_rec", "x.csv")
    assert SUR.keep_copies(str(tmp_path / "nowhere" / "a_session.json"),
                           str(tmp_path / "derivatives"), "S") is None


def test_the_report_and_the_summary(tmp_path):
    upd = _update(groups=["filtering"])
    rec = upd.start("f1", {}, backup="/kept")
    rec.history["peak_markers_moved"] = 2
    rec.keep_undecided(0, [{"stim_type": "A", "index": 0, "stim_time_s": 1.0}])
    upd.start("f2", {})
    rows = upd.report_rows(lambda k: k.upper(), [
        {"key": "f1", "outcome": "changed"}])
    assert [r["File"] for r in rows] == ["F1", "F2"]
    assert rows[0]["Outcome"] == "changed" and rows[1]["Outcome"] == ""
    path = upd.write_report(str(tmp_path), rows)
    assert os.path.basename(path) == f"study_update_{upd.stamp}.csv"
    with open(path, encoding="utf-8") as fh:
        assert fh.readline().strip().split(",")[:3] == [
            "File", "Outcome", "MadeWith"]
    text = upd.summary(rows, path)
    assert "Settings imposed: Filtering" in text
    assert "Hand-placed peak markers moved: 2." in text
    assert "kept until reviewed: 1." in text
    assert "Previous results kept in: /kept" in text
    assert path in text


# ── detection preferences a recording was analysed with ──────────────────────
# The onset methods-median members are a preference, not a session setting.
# Re-run on a computer whose preferences differ, a study's onsets moved with
# nothing to say why: the browser's defaults and this machine's gave different
# latencies on the test study.

MEMBERS = "onset_methods_median_members"
MINE = ["bigoni", "rms_envelope", "cusum", "boyles"]
NOW = ["bigoni", "rms_envelope", "cusum", "boyles", "bigoni_walkback"]


def _recorded(tmp_path, members_by_channel):
    import json
    emg = tmp_path / "derivatives" / "mep-cmap-analyser" / "sub-01" / "emg"
    (emg / "results" / "trial-level").mkdir(parents=True, exist_ok=True)
    (emg / "results" / "report").mkdir(parents=True, exist_ok=True)
    (emg / "sub-01_rec_session.json").write_text("{}")
    for ch, members in members_by_channel.items():
        stem = f"sub-01_rec_channel-{ch}"
        (emg / "results" / "trial-level" / f"{stem}_trials.csv").write_text("a\n")
        det = {"onset_method": "methods_median"}
        if members is not None:
            det[MEMBERS] = members
        (emg / "results" / "report" / f"{stem}_reporting.json").write_text(
            json.dumps({"detection": det}))
    return str(emg / "sub-01_rec_session.json")


def test_the_members_are_read_from_every_channels_record(tmp_path):
    # The order they are listed in changes nothing.
    session = _recorded(tmp_path, {"TA": MINE, "Sol": list(reversed(MINE))})
    got = SUR.recorded_detection(session)
    assert list(got) == [MEMBERS] and sorted(got[MEMBERS]) == sorted(MINE)


def test_records_that_disagree_leave_it_to_the_preferences(tmp_path):
    session = _recorded(tmp_path, {"TA": MINE, "Sol": NOW})
    assert SUR.recorded_detection(session) == {}


def test_outputs_without_a_record_of_it_name_nothing(tmp_path):
    assert SUR.recorded_detection(_recorded(tmp_path, {"TA": None})) == {}
    assert SUR.recorded_detection(str(tmp_path / "missing_session.json")) == {}


def test_a_rerun_uses_the_recorded_members_and_says_so():
    use, note = SUR.detection_for_run({MEMBERS: MINE}, {MEMBERS: NOW})
    assert use == {MEMBERS: MINE}
    assert "as this recording was analysed" in note
    assert "bigoni_walkback" in note


def test_nothing_is_said_when_the_preference_agrees():
    use, note = SUR.detection_for_run({MEMBERS: MINE},
                                      {MEMBERS: list(reversed(MINE))})
    assert use == {MEMBERS: MINE} and note is None


def test_with_no_record_the_preference_is_used():
    assert SUR.detection_for_run({}, {MEMBERS: NOW}) == ({}, None)


def test_imposing_the_group_imposes_the_preference():
    use, note = SUR.detection_for_run({MEMBERS: MINE}, {MEMBERS: NOW},
                                      imposed={MEMBERS: NOW})
    assert use == {MEMBERS: NOW} and note is None


def test_the_members_belong_to_onset_detection_but_not_to_the_session():
    assert SU.group_of(MEMBERS) == "onset"
    assert SU.recorded_keys(["onset"]) == [MEMBERS]
    assert MEMBERS not in SU.group_keys(SU.GROUP_IDS)


def test_targets_take_the_members_from_the_preferences_now():
    got = SUR.targets_from(lambda k: SU.DEFAULTS[k], ["onset"], {MEMBERS: NOW})
    assert got[MEMBERS] == NOW
    assert MEMBERS not in SUR.targets_from(lambda k: SU.DEFAULTS[k],
                                           ["filtering"], {MEMBERS: NOW})


def test_differing_members_make_a_recording_out_of_date():
    targets = {MEMBERS: NOW}
    plan = SU.plan_recording({}, targets, {"tool": "1.6.0", "detection": "v6"},
                             tool_version="1.6.0", detection_version="v6",
                             recorded={MEMBERS: MINE})
    assert plan["differences"] == {MEMBERS: (MINE, NOW)}
    assert plan["groups"] == ["onset"] and plan["out_of_date"]
    # Unknown (no record), or the same members listed in another order:
    # nothing to report.
    for recorded in (None, {MEMBERS: list(reversed(NOW))}):
        assert not SU.plan_recording(
            {}, targets, {"tool": "1.6.0", "detection": "v6"},
            tool_version="1.6.0", detection_version="v6",
            recorded=recorded)["differences"]


def test_imposed_members_go_to_the_run_not_into_the_session():
    plan = SU.plan_recording({}, {MEMBERS: NOW, "onset_method": "bootstrap"},
                             {"tool": "1.6.0", "detection": "v6"},
                             tool_version="1.6.0", detection_version="v6",
                             recorded={MEMBERS: MINE})
    rec = SUR.RecordingUpdate(plan, tool_version="1.6.0",
                              detection_version="v6")
    assert rec.detection == {MEMBERS: NOW}
    assert MEMBERS not in rec.settings
    session = {"settings": {}}
    rec.prepare_session(session)
    assert MEMBERS not in session["settings"]
    assert rec.history["settings_changed"][MEMBERS] == [MINE, NOW]


def test_the_question_names_recordings_with_other_members():
    survey = {"f1": {"versions": {"tool": "1.6.0", "detection": "v6"},
                     "recorded": {MEMBERS: MINE}},
              "f2": {"versions": {"tool": "1.6.0", "detection": "v6"},
                     "recorded": {MEMBERS: NOW}}}
    per_group = {"onset": SUR.targets_from(lambda k: SU.DEFAULTS[k], ["onset"],
                                           {MEMBERS: NOW})}
    shown = SUR.preview({"f1": {}, "f2": {}}, survey, per_group, ["onset"],
                        tool_version="1.6.0", detection_version="v6")
    assert MEMBERS in shown["details"]["onset"]
    assert shown["details"]["onset"].startswith("1 recording differs")
    assert shown["outdated"] == ["f1"]


def test_the_desktop_rerun_runs_with_the_recorded_members():
    load = _between(REPROCESS_UI, "def _reprocess_load", "\n    def ")
    assert "SUR.detection_for_run(" in load and "SUR.recorded_detection(" in load
    assert "self._rerun_detection" in load
    finish = _between(REPROCESS_UI, "def _reprocess_finish", "\n    def ")
    assert "self._rerun_detection = None" in finish
    snap = _between(APP, "def _snapshot_analysis_params", "\n    def ")
    assert '**(getattr(self, "_rerun_detection", None) or {})' in snap
    ui = _src("study_update_ui.py")
    assert "SUR.recorded_detection(" in _between(ui, "def _study_update_survey", "\n    def ")
    assert "SUR.current_detection(prefs)" in _between(ui, "def _study_update_targets", "\n    def ")
