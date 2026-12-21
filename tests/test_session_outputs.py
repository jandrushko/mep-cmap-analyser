"""A session and its outputs: one naming rule from 1.7.0, and both found before.

Before 1.7.0 the session was named by bids.make_bids_prefix and the outputs by
the analysis's own rule. For a BIDS file name ending ``_emg`` -- what BIDS-ify
writes -- they disagree:

    sub-01_ses-01_task-tms_session.json
    results/trial-level/sub-01_ses-01_task-tms_emg_trials.csv

Everything that went from a session to its outputs by the session's name
missed them: a study re-run had nothing to compare against and forked the
results, Change normalisation across study skipped the recording, and
archiving superseded outputs moved the current ones aside.
"""
import json
import os
import pathlib

from mep_cmap import archive_superseded as AR
from mep_cmap import bids as B
from mep_cmap import layout_migration as LM
from mep_cmap import pipeline as P
from mep_cmap import session_outputs as SO
from mep_cmap import study_update_run as SUR
from mep_cmap.bids import StudyMetadata

ROOT = pathlib.Path(__file__).resolve().parent.parent / "mep_cmap"
META = StudyMetadata(participant_id="sub-01", session="ses-01", task="tms")
BIDS_REC = "sub-01_ses-01_task-tms_emg.mat"
OLD = "sub-01_ses-01_task-tms"          # the session's name before 1.7.0
NEW = "sub-01_ses-01_task-tms_emg"      # the outputs' name, and now the session's


def _src(text):
    return (ROOT / text).read_text(encoding="utf-8").replace("\r\n", "\n")


def _body(src, start, end):
    a = src.index(start)
    return src[a:src.index(end, a)]


def _touch(path, text="x", mtime=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return str(path)


def _session(folder, prefix, recording=BIDS_REC, meta=META):
    from dataclasses import asdict
    return _touch(os.path.join(folder, prefix + "_session.json"), json.dumps(
        {"file_path": "../../../../rawdata/sub-01/ses-01/emg/" + recording,
         "study_metadata": asdict(meta) if meta else {}}))


def _emg(tmp_path):
    return os.path.join(str(tmp_path), "derivatives", "mep-cmap-analyser",
                        "sub-01", "ses-01", "emg")


def _trials(folder, prefix, mtime=None, family="trial-level"):
    return _touch(os.path.join(folder, "results", family,
                               f"{prefix}_trials.csv"), "a\n1\n", mtime)


# ── one rule ─────────────────────────────────────────────────────────────────

CASES = [(OLD, "sub-01_ses-01_task-tms_emg"),
         (OLD, OLD),
         ("sub-P01_ses-01_task-TMS", "P01_TMS_pre"),
         (OLD, "data_01"),
         ("", "rec")]


def test_the_two_rules_disagree_as_described():
    assert B.make_bids_prefix(OLD, NEW) == OLD
    assert B.analysis_prefix(OLD, NEW) == NEW
    assert B.make_bids_prefix("sub-P01_ses-01_task-TMS", "P01_TMS_pre") != \
        B.analysis_prefix("sub-P01_ses-01_task-TMS", "P01_TMS_pre")


def test_the_pipeline_names_outputs_by_the_shared_rule():
    for meta_prefix, stem in CASES:
        assert P._make_bids_prefix(meta_prefix, stem) == \
            B.analysis_prefix(meta_prefix, stem)


def test_a_new_session_is_named_as_its_outputs_are(tmp_path):
    for meta in (META, StudyMetadata(participant_id="sub-P01", task="TMS"),
                 None):
        for rec in (BIDS_REC, "P01_TMS_pre.smr", "data_01.txt"):
            src = os.path.join(str(tmp_path), "rawdata", rec)
            p = B.session_path_for(src, meta, str(tmp_path))
            assert SO.saved_prefix(p) == B.output_prefix_for(src, meta)
            # ...which is what the pipeline computes, metadata or none.
            assert B.output_prefix_for(src, meta) == P._make_bids_prefix(
                (meta or StudyMetadata()).bids_prefix(),
                pathlib.Path(src).stem)


def test_the_old_name_is_still_available(tmp_path):
    src = os.path.join(str(tmp_path), BIDS_REC)
    assert SO.saved_prefix(B.session_path_for(src, META, str(tmp_path))) == NEW
    assert SO.saved_prefix(B.session_path_for(
        src, META, str(tmp_path), old_rule=True)) == OLD


def test_every_place_a_session_may_be(tmp_path):
    src = os.path.join(str(tmp_path), BIDS_REC)
    got = B.session_paths_for(src, META, str(tmp_path))
    assert got == [
        B.session_path_for(src, META, str(tmp_path)),
        B.session_path_for(src, META, str(tmp_path), old_rule=True),
        B.session_path_for(src, META, str(tmp_path), legacy=True),
        B.session_path_for(src, META, str(tmp_path), legacy=True,
                           old_rule=True)]
    # Where the rules agree, each place is listed once.
    plain = os.path.join(str(tmp_path), OLD + ".mat")
    assert len(B.session_paths_for(plain, META, str(tmp_path))) == 2


def test_an_existing_session_keeps_its_name(tmp_path):
    src = os.path.join(str(tmp_path), BIDS_REC)
    new = B.session_path_for(src, META, str(tmp_path))
    old = B.session_path_for(src, META, str(tmp_path), old_rule=True)
    assert B.session_path_to_save(src, META, str(tmp_path)) == new
    _touch(old)
    assert B.session_path_to_save(src, META, str(tmp_path)) == old
    _touch(new)
    assert B.session_path_to_save(src, META, str(tmp_path)) == new


def test_a_session_in_the_old_layout_is_not_written_to_there(tmp_path):
    src = os.path.join(str(tmp_path), BIDS_REC)
    _touch(B.session_path_for(src, META, str(tmp_path), legacy=True,
                              old_rule=True))
    assert B.session_path_to_save(src, META, str(tmp_path)) == \
        B.session_path_for(src, META, str(tmp_path))


def test_a_session_saved_under_the_old_rule_is_found(tmp_path):
    from mep_cmap.bidsify import find_session_for
    src = os.path.join(str(tmp_path), "rawdata", BIDS_REC)
    for legacy in (False, True):
        old = _touch(B.session_path_for(src, META, str(tmp_path),
                                        legacy=legacy, old_rule=True))
        assert find_session_for(src, META, str(tmp_path)) == old
        os.remove(old)


def test_the_app_saves_through_the_rule_and_its_own_pin():
    body = _body(_src("app.py"), "    def session_path(self):",
                 "    def _owned_condition_rows")
    assert "session_path_to_save(" in body
    assert 'getattr(self, "_session_prefix_override", None)' in body
    assert "prefix_override=pinned" in body


def test_the_reset_clears_every_place():
    body = _body(_src("app.py"), "# 4. The saved session for this file.",
                 "for _sess in _sess_candidates:")
    assert "session_paths_for(" in body


# ── a session's outputs, found under either name ─────────────────────────────

def test_candidates_are_the_name_then_the_analysis(tmp_path):
    s = _session(_emg(tmp_path), OLD)
    assert SO.candidate_prefixes(s) == [OLD, NEW]
    s2 = _session(_emg(tmp_path), NEW)
    assert SO.candidate_prefixes(s2) == [NEW]


def test_a_session_naming_no_recording_has_only_its_name(tmp_path):
    s = _touch(os.path.join(_emg(tmp_path), "x_session.json"), "{}")
    assert SO.candidate_prefixes(s) == ["x"]
    assert SO.output_prefix(s) == "x"


def test_outputs_under_the_analysis_name_are_found(tmp_path):
    s = _session(_emg(tmp_path), OLD)
    t = _trials(_emg(tmp_path), NEW)
    assert SO.output_prefix(s) == NEW
    assert SUR.output_prefix(s) == NEW
    assert SUR.trials_paths(s) == [t]


def test_outputs_under_the_sessions_name_are_found(tmp_path):
    s = _session(_emg(tmp_path), OLD)
    t = _trials(_emg(tmp_path), OLD)
    assert SUR.output_prefix(s) == OLD
    assert SUR.trials_paths(s) == [t]


def test_with_no_outputs_the_sessions_name(tmp_path):
    s = _session(_emg(tmp_path), OLD)
    assert SUR.output_prefix(s) == OLD
    assert SUR.trials_paths(s) == []


def test_old_layout_beside_the_session(tmp_path):
    legacy = os.path.join(str(tmp_path), "derivatives", "sub-01", "ses-01")
    s = _session(legacy, OLD)
    t = _touch(os.path.join(legacy, NEW + "_trials.csv"))
    assert SUR.trials_paths(s) == [t]


def test_several_channels(tmp_path):
    s = _session(_emg(tmp_path), OLD)
    tl = os.path.join(_emg(tmp_path), "results", "trial-level")
    a = _touch(os.path.join(tl, NEW + "_channel-FDI_trials.csv"))
    b = _touch(os.path.join(tl, NEW + "_channel-ADM_trials.csv"))
    assert SUR.output_prefix(s) == NEW
    assert SUR.trials_paths(s) == sorted([a, b])


def test_a_non_bids_name(tmp_path):
    meta = StudyMetadata(participant_id="sub-P01", task="TMS")
    folder = os.path.join(str(tmp_path), "derivatives", "mep-cmap-analyser",
                          "sub-P01", "ses-01", "emg")
    old = B.make_bids_prefix(meta.bids_prefix(), "P01_TMS_pre")
    new = B.analysis_prefix(meta.bids_prefix(), "P01_TMS_pre")
    s = _session(folder, old, "P01_TMS_pre.smr", meta)
    t = _trials(folder, new)
    assert SUR.trials_paths(s) == [t]


def test_with_outputs_under_both_the_newer_set(tmp_path):
    s = _session(_emg(tmp_path), OLD)
    _trials(_emg(tmp_path), OLD, mtime=1_000_000)
    _trials(_emg(tmp_path), NEW, mtime=2_000_000)
    assert SUR.output_prefix(s) == NEW
    _trials(_emg(tmp_path), OLD, mtime=3_000_000)
    assert SUR.output_prefix(s) == OLD
    # A tie goes to the session's own name.
    _trials(_emg(tmp_path), NEW, mtime=3_000_000)
    assert SUR.output_prefix(s) == OLD


def test_versions_and_the_analysis_record_are_read(tmp_path):
    emg = _emg(tmp_path)
    s = _session(emg, OLD)
    _trials(emg, NEW)
    _touch(os.path.join(emg, "results", "trial-level", NEW + "_trials.json"),
           json.dumps({"tool_version": "1.6.0"}))
    _touch(os.path.join(emg, "results", "report", NEW + "_reporting.json"),
           json.dumps({"tool_version": "1.6.0", "detection_version": "d2",
                       "detection": {"onset_methods_median_members":
                                     ["bigoni", "cusum"]}}))
    assert SUR.recorded_detection(s) == {
        "onset_methods_median_members": ["bigoni", "cusum"]}
    assert SUR.recording_versions(s, "d2") == {"tool": "1.6.0",
                                               "detection": "d2"}


def test_copies_include_outputs_under_either_name(tmp_path):
    emg = _emg(tmp_path)
    meta = StudyMetadata(participant_id="sub-P01", task="TMS")
    old = B.make_bids_prefix(meta.bids_prefix(), "P01_TMS_pre")
    new = B.analysis_prefix(meta.bids_prefix(), "P01_TMS_pre")
    s = _session(emg, old, "P01_TMS_pre.smr", meta)
    t = _trials(emg, new)
    other = _trials(emg, "sub-P01_ses-01_task-TMS_post")
    got = SUR.list_outputs(s)
    assert s in got and t in got and other not in got


# ── what used the session's name ─────────────────────────────────────────────

def test_the_archive_keeps_current_results_named_otherwise(tmp_path):
    """The archive took them for files written under an old name and moved
    them aside: every recording BIDS-ify had named."""
    emg = _emg(tmp_path)
    _session(emg, OLD)
    t = _trials(emg, NEW)
    j = _touch(os.path.join(emg, "results", "trial-level",
                            NEW + "_trials.json"))
    plan = AR.plan_archive(os.path.join(str(tmp_path), "derivatives"))
    assert plan.items == []
    assert sorted(plan.current) == sorted([t, j])


def test_the_archive_supersedes_the_older_of_two_sets(tmp_path):
    emg = _emg(tmp_path)
    _session(emg, OLD)
    stale = _trials(emg, OLD, mtime=1_000_000)
    current = _trials(emg, NEW, mtime=2_000_000)
    plan = AR.plan_archive(os.path.join(str(tmp_path), "derivatives"))
    assert [i.path for i in plan.items] == [stale]
    assert plan.items[0].reason == AR.REASON_UNCLAIMED
    assert plan.current == [current]


def test_the_archive_still_supersedes_another_name(tmp_path):
    emg = _emg(tmp_path)
    _session(emg, NEW)
    current = _trials(emg, NEW)
    old_name = _trials(emg, "sub-01_ses-01_task-tms_measure-x")
    plan = AR.plan_archive(os.path.join(str(tmp_path), "derivatives"))
    assert [i.path for i in plan.items] == [old_name]
    assert plan.current == [current]


def test_renormalisation_finds_outputs_named_otherwise(tmp_path):
    from mep_cmap import renormalise as RN
    emg = _emg(tmp_path)
    s = _session(emg, OLD)
    t = _trials(emg, NEW)
    got = RN._trials_files(os.path.join(str(tmp_path), "derivatives"))
    assert got == [(emg, t, NEW, s)]


def test_a_legacy_session_moves_with_outputs_named_otherwise(tmp_path):
    meta = StudyMetadata(participant_id="sub-P01", task="TMS")
    legacy = os.path.join(str(tmp_path), "derivatives", "sub-P01", "ses-01")
    old = B.make_bids_prefix(meta.bids_prefix(), "P01_TMS_pre")
    new = B.analysis_prefix(meta.bids_prefix(), "P01_TMS_pre")
    s = _session(legacy, old, "P01_TMS_pre.smr", meta)
    t = _touch(os.path.join(legacy, new + "_trials.csv"))
    other = _touch(os.path.join(legacy, "sub-P01_ses-01_task-TMS_post"
                                "_trials.csv"))
    assert sorted(LM.recording_items(legacy, old)) == sorted([s, t])
    plan = LM.plan_migration(str(tmp_path))
    moved = sorted(src for src, _dst, _p in plan.moves)
    assert moved == sorted([s, t])
    assert other in plan.leftovers


def test_a_rerun_writes_outputs_back_where_they_are():
    src = _src("reprocess_ui.py")
    load = _body(src, "def _reprocess_load", "def _reprocess_adopt_flat_setup")
    assert "self._bids_prefix_override = self._reprocess_output_prefix(fe)" \
        in load
    assert "self._session_prefix_override = self._reprocess_saved_prefix(fe)" \
        in load
    finish = _body(src, "def _reprocess_finish", "update = getattr")
    assert "self._session_prefix_override = None" in finish
    assert "output_prefix(" in _body(src, "def _reprocess_output_prefix",
                                     "# ── finishing")
