"""Outlier-review decisions are saved with the session and reused.

The answers used to survive only as "Removed" in the trials file, so every
re-run asked again, the batch re-runner refused any session analysed with
review on, and a flagged trial the analyst KEPT was written "Not flagged".
"""
import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mep_cmap import outlier_decisions as OD
from mep_cmap import pipeline, reprocess as R
from mep_cmap.pipeline import pipeline_review_outliers

APP = (Path(__file__).resolve().parents[1] / "mep_cmap" / "app.py").read_text(encoding="utf-8")


def _flag(i, t):
    return {"stim_type": "B", "index": i, "stim_time_s": t}


# ── recording and replaying ──────────────────────────────────────────────────

def test_entries_number_from_one_and_say_what_was_decided():
    e = OD.entries([4, 1], [4], stim_times=[0.5, 1.25, 2.0, 3.0, 4.123456789])
    assert e == [{"segment": 2, "stim_time_s": 1.25, "decision": "kept"},
                 {"segment": 5, "stim_time_s": 4.123457, "decision": "removed"}]


def test_replay_returns_the_same_objects_it_keeps():
    """The review step tells kept from removed by identity."""
    flagged = [_flag(1, 1.25), _flag(4, 4.1)]
    saved = OD.entries([1, 4], [4], [0, 1.25, 0, 0, 4.1])
    kept, unmatched = OD.replay(saved, flagged, fs=5000)
    assert kept == [flagged[0]] and kept[0] is flagged[0]
    assert unmatched == []


def test_a_trial_with_no_saved_decision_still_needs_a_person():
    flagged = [_flag(1, 1.25), _flag(7, 9.0)]
    saved = OD.entries([1], [], [0, 1.25])
    kept, unmatched = OD.replay(saved, flagged, fs=5000)
    assert [x["index"] for x in kept] == [1]
    assert [x["index"] for x in unmatched] == [7]


def test_the_same_number_at_a_different_time_is_a_different_trial():
    """If a crop or event change shifted the list, trial 2 is not trial 2."""
    saved = OD.entries([1], [1], [0, 1.25])
    _kept, unmatched = OD.replay(saved, [_flag(1, 1.40)], fs=5000)
    assert len(unmatched) == 1


def test_times_match_to_within_half_a_sample():
    saved = OD.entries([1], [], [0, 1.25])
    kept, unmatched = OD.replay(saved, [_flag(1, 1.25 + 0.4 / 5000)], fs=5000)
    assert len(kept) == 1 and not unmatched
    _k, unmatched = OD.replay(saved, [_flag(1, 1.25 + 0.6 / 5000)], fs=5000)
    assert len(unmatched) == 1


# ── the analysis ─────────────────────────────────────────────────────────────

def test_the_review_step_hands_over_stimulus_times():
    seen = {}

    def cb(flagged, fs, pre_ms, post_ms, unit):
        seen["flagged"] = flagged
        return [flagged[0]]

    segs = np.zeros((3, 10))
    rejected, _log = pipeline_review_outliers(
        "B", "file", segs, segs, [0, 2], np.ones(3), np.ones(3), np.ones(3), np.ones(3),
        SimpleNamespace(enable_outlier_review=True), 5000, 20, 100, "mV", cb,
        lambda m: None, stim_times=[1.0, 2.0, 3.0])
    assert [f["stim_time_s"] for f in seen["flagged"]] == [1.0, 3.0]
    assert rejected == [2]


def test_kept_trials_are_written_kept():
    src = inspect.getsource(pipeline.pipeline_quantify_segments)
    assert 'elif idx in (kept_set or set()): decision = "Kept"' in src
    assert 'elif idx in (out_set or set()): decision = "Kept"' not in src


def test_the_run_returns_its_decisions():
    src = inspect.getsource(pipeline.run_pipeline)
    assert '_outcome["outlier_decisions"] = _outlier_decisions_out' in src
    assert "stim_times=stim_ts" in src
    assert "rejected_outlier_log" not in src          # collected, never written


# ── the desktop session ──────────────────────────────────────────────────────

def _fn(name, nth=0):
    tree = ast.parse(APP)
    found = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    return ast.unparse(found[nth]), len(found)


def test_decisions_are_saved_and_restored():
    payload, _ = _fn("_session_payload")
    restore, _ = _fn("_apply_loaded_session")
    assert "'outlier_decisions'" in payload
    assert "sess.get('outlier_decisions')" in restore


def test_saved_decisions_are_reused_before_asking():
    cb, _ = _fn("_review_outliers_cb")
    assert "replay(" in cb
    assert cb.index("replay(") < cb.index("msg_q.put((")       # replay first
    assert "_unattended" in cb and "raise RuntimeError" in cb  # no dialog unattended


def test_there_is_one_review_dialog():
    _src, n = _fn("_review_outliers_gui")
    assert n == 1, "a second definition silently replaces the first"


# ── the batch re-runner ──────────────────────────────────────────────────────

def _sess(**kw):
    base = {"channel_choice": "Ch 3 - MEP", "channel_idx": 2,
            "marker_choice": "A", "analyse_channels": None,
            "settings": {"outlier_review": True}}
    base.update(kw)
    return base


CHANS = ["Ch 1", "Ch 2", "Ch 3 - MEP"]


def test_a_session_with_recorded_decisions_can_be_rerun():
    plan = R.plan_file(_sess(outlier_decisions={"2": {"B": OD.entries([1], [1], [0, 1.0])}}),
                       CHANS, path="x.txt")
    assert not any("outlier review" in n for n in plan["notes"])


def test_without_recorded_decisions_it_is_still_refused():
    plan = R.plan_file(_sess(), CHANS, path="x.txt")
    assert plan["status"] == R.SKIP and "outlier review" in plan["notes"][-1]
