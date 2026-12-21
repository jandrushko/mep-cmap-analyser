"""
mep_cmap.study_update
~~~~~~~~~~~~~~~~~~~~~
Bringing a study's analysed recordings up to date: outputs made by an older
version of the analyser, or settings the analyst wants changed across every
recording, re-run from each recording's saved session.

The re-run itself is the batch re-runner's (mep_cmap.reprocess and friends).
This module adds what an UPDATE needs on top of it, and is pure -- no Tk, no
files -- so all of it is tested directly:

1. Which outputs are behind: an older analyser version, an older detector,
   or settings that differ from the ones the analyst chose.
2. Which settings to change across the study, by group, and which
   recordings each change would touch.
3. What happens to the saved markers when the signal or the detection
   changes under them.

Why markers need rules
----------------------
A saved marker is a SAMPLE POSITION in one recording's waveform. Re-running
with the session reuses every one of them as it stands: that is how manual
edits survive a re-run. It is also how a detected marker outlives the signal
it was detected on. Change the filter and a stored automatic peak still
points at the sample that WAS the peak, which on the new trace is a sample or
two beside it, and the amplitude is read from there. Nothing announces it.

So an update applies three rules, and only when something that could move a
marker has changed (a marker-moving settings group, or the detector version):

* Automatic markers are dropped and detected again on the new signal. This is
  the rule the Data Inspector already applies when the detector version
  changes (inspector.stale_auto_markers), applied to every trial rather than
  only the ones someone opens.
* Hand-placed onsets, offsets, silent-period and AUC bounds stay where the
  analyst put them. They are judgements about timing, and a filter change
  does not move the moment a response begins by enough to overrule one.
* Hand-placed peak-to-peak markers move to the extreme of the NEW signal
  within the same reach the Inspector snaps to when a marker is dropped
  (+/- SNAP_RADIUS samples), and only when the filtering changed. The analyst
  chose which peak; the filter only moved where its extreme lies. A marker
  whose new extreme sits at the edge of that reach is reported for review:
  the extreme it was following may have moved further than the reach.

Markers come in pairs where the analysis reads them as pairs (both peak
markers, both silent-period ends, both AUC bounds). If either member was
placed by hand the pair is treated as hand-placed: dropping one half would
leave the analysis reading a pair with a member missing.
"""

from __future__ import annotations

import re

#: Written by the Data Inspector (inspector.MARKER_SOURCE_KEY). Repeated here
#: because the Inspector module imports Tk; tests check the two agree.
MARKER_SOURCE_KEY = "marker_source"
#: inspector.MARKER_DETECTOR_KEY, for the same reason.
MARKER_DETECTOR_KEY = "marker_detector_version"

#: How far a hand-placed peak marker may move to follow its extreme. The same
#: reach the Inspector's DraggablePoint snaps within when a marker is dropped.
SNAP_RADIUS = 8

#: Every landmark the Inspector stores (inspector._LANDMARKS).
LANDMARKS = ("ptp_min_idx", "ptp_max_idx", "onset_idx",
             "silent_start_idx", "silent_end_idx",
             "mep_offset_idx", "auc_start_idx", "auc_end_idx")

#: Read together by the analysis, so kept or dropped together.
PAIRS = (("ptp_min_idx", "ptp_max_idx"),
         ("silent_start_idx", "silent_end_idx"),
         ("auc_start_idx", "auc_end_idx"))

#: Notes the Inspector keeps about a detection on the OLD signal. They mean
#: nothing once the markers they describe have been dropped, and the
#: Inspector clears the same four when it re-detects.
DETECTION_NOTES = ("onset_auto_failed", "csp_detection_failed", "csp_reason",
                   "_auc_csp_tried")

#: What an entry holds besides markers that describes only those markers: the
#: Inspector's record of the epoch geometry they were placed in, and their
#: provenance. An entry left with nothing else is removed (drop_auto_markers).
BOOKKEEPING = frozenset(("_geometry", MARKER_DETECTOR_KEY, MARKER_SOURCE_KEY)
                        + DETECTION_NOTES)


# ── settings ──────────────────────────────────────────────────────────────────

#: (id, label, session keys, moves markers). The keys are the names the
#: session's "settings" block uses (app._session_payload).
#:
#: Offered: settings that are one value for a whole recording and that the
#: session restores. NOT offered: the pre-stimulus window for analysis, from
#: which every saved marker position is counted, so changing it would shift
#: every marker in the study; and the per-stimulus-type setup on tab 1a
#: (windows, latency profiles, references), which belongs to each recording.
GROUPS = (
    ("filtering", "Filtering",
     ("apply_filter", "apply_bandpass", "highpass", "lowpass",
      "filter_family", "filter_order", "use_advanced_bp", "hp_order",
      "lp_order", "cheby_ripple", "apply_notch", "notch_freq", "notch_q",
      "filter_harmonics", "apply_humbug", "humbug_harmonics"), True),
    ("amplitude_window", "Amplitude window",
     ("ptp_start", "ptp_end"), True),
    ("onset", "Onset detection",
     ("onset_method", "onset_bootstrap_crit", "onset_bootstrap_n",
      "onset_bigoni_smooth_ms", "onset_bigoni_min_run_ms",
      "onset_bigoni_walkback_sd", "onset_peak_fraction",
      "onset_min_amplitude", "onset_slope_threshold", "onset_anchor",
      "onset_anchor_halfwidth"), True),
    ("silent_period", "Silent period detection",
     ("csp_search_end_ms", "csp_min_silence_ms", "csp_min_return_ms",
      "csp_criterion", "csp_significance", "csp_n_boot",
      "csp_max_mep_offset_ms"), True),
    ("outliers", "Outlier screening threshold",
     ("outlier_threshold",), False),
)

GROUP_IDS = tuple(g[0] for g in GROUPS)

#: Detection settings kept in the analyst's preferences rather than in the
#: session, and the group each belongs to.
#:
#: A preference applies to every file the computer analyses, so re-running a
#: study after changing one, or on a computer set differently, would change
#: its onsets with nothing to say why. Every analysis record names them
#: (reporting.analysis_facts), so a re-run takes each recording's from its
#: record (study_update_run.recorded_detection), and imposing the group
#: imposes the preference as it is now. Unknown for outputs with no record.
RECORDED = {"onset_methods_median_members": "onset"}


def recorded_keys(group_ids):
    """The RECORDED settings in the named groups."""
    wanted = set(group_ids or ())
    return [k for k, gid in RECORDED.items() if gid in wanted]

#: What a session that does not record a setting restores it to. Must match
#: app._apply_loaded_session; tests read that method and compare.
DEFAULTS = {
    "apply_filter": True, "apply_bandpass": True, "apply_notch": False,
    "highpass": 20, "lowpass": 450, "notch_freq": 50, "notch_q": 30,
    "filter_order": 2, "filter_harmonics": False, "filter_family": "butter",
    "cheby_ripple": 1.0, "use_advanced_bp": False, "hp_order": 2,
    "lp_order": 2, "apply_humbug": False, "humbug_harmonics": 6,
    "ptp_start": 10, "ptp_end": 50,
    "outlier_threshold": 1.96,
    "onset_method": "bootstrap", "onset_bootstrap_crit": 1.96,
    "onset_bootstrap_n": 500, "onset_bigoni_smooth_ms": 0.5,
    "onset_bigoni_min_run_ms": 0.5, "onset_bigoni_walkback_sd": 1.0,
    "onset_anchor": False, "onset_anchor_halfwidth": 8.0,
    "onset_peak_fraction": 0.15, "onset_min_amplitude": 0.1,
    "onset_slope_threshold": 0.08,
    "csp_search_end_ms": 400, "csp_min_silence_ms": 25,
    "csp_min_return_ms": 40, "csp_criterion": 1.96,
    "csp_significance": 0.99, "csp_n_boot": 1000,
    "csp_max_mep_offset_ms": 100,
}

#: Session key -> application variable, where the two names differ.
VAR_NAMES = {"hp_order": "hp_order_var", "lp_order": "lp_order_var"}

#: Read and written with these types (the restore's _b/_i/_f/_s).
_KIND = {k: type(v) for k, v in DEFAULTS.items()}


def var_name(key):
    """The application attribute holding a session setting."""
    return VAR_NAMES.get(key, key)


def group_keys(group_ids):
    """Every session key in the named groups, in GROUPS order."""
    wanted = set(group_ids or ())
    return [k for gid, _l, keys, _m in GROUPS if gid in wanted for k in keys]


def group_of(key):
    if key in RECORDED:
        return RECORDED[key]
    for gid, _l, keys, _m in GROUPS:
        if key in keys:
            return gid
    return None


def group_label(gid):
    for g, label, _k, _m in GROUPS:
        if g == gid:
            return label
    return gid


def coerce(key, value):
    """A setting as the restore would read it. None if it cannot be read."""
    if key in RECORDED:
        if not isinstance(value, (list, tuple)):
            return None
        got = [str(v).strip() for v in value if str(v).strip()]
        return got or None
    kind = _KIND.get(key)
    try:
        if kind is bool:
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if kind is int:
            return int(round(float(value)))
        if kind is float:
            return float(value)
        return str(value).strip()
    except (TypeError, ValueError):
        return None


def _same(a, b):
    if isinstance(a, list) or isinstance(b, list):
        # Members of a median: the order they are listed in changes nothing.
        try:
            return sorted(a) == sorted(b)
        except TypeError:
            return False
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))
        except (TypeError, ValueError):
            return False
    return a == b


def session_value(session, key):
    """What re-running this session would use for *key* before any change."""
    settings = (session or {}).get("settings")
    if not isinstance(settings, dict) or key not in settings:
        return coerce(key, DEFAULTS.get(key))
    got = coerce(key, settings[key])
    return got if got is not None else coerce(key, DEFAULTS.get(key))


def differences(session, targets, recorded=None):
    """{key: (was, now)} for every target this session does not already use.

    *recorded* {setting: value} for the RECORDED settings, from the
    recording's analysis records; one it does not name is unknown and is not
    reported as differing.
    """
    out = {}
    for key, now in (targets or {}).items():
        now = coerce(key, now)
        was = (coerce(key, (recorded or {}).get(key)) if key in RECORDED
               else session_value(session, key))
        if now is not None and was is not None and not _same(was, now):
            out[key] = (was, now)
    return out


def changed_groups(diff):
    """The groups a differences() result touches, in GROUPS order."""
    keys = set(diff or ())
    return [gid for gid, _l, gkeys, _m in GROUPS
            if keys & (set(gkeys) | set(recorded_keys([gid])))]


def moves_markers(groups):
    """Whether any of these groups can move a marker."""
    moving = {gid for gid, _l, _k, m in GROUPS if m}
    return bool(moving & set(groups or ()))


def show(value):
    """A setting as the analyst would type it."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value)


def describe(diff):
    """'highpass 20 -> 10, lowpass 450 -> 500' for a differences() result."""
    return ", ".join(f"{k} {show(a)} → {show(b)}"
                     for k, (a, b) in diff.items())


# ── versions ──────────────────────────────────────────────────────────────────

def version_tuple(v):
    nums = tuple(int(x) for x in re.findall(r"\d+", str(v or "")))
    return nums or (0,)


def output_versions(trials_sidecar=None, record=None):
    """{"tool": ..., "detection": ...} recorded with a recording's outputs.

    The trial file's sidecar carries the analyser version on everything from
    the first release that wrote one; the analysis record (1.4.6 on) carries
    the detector version as well. Either may be absent.
    """
    tool = det = None
    for src in (record, trials_sidecar):
        if isinstance(src, dict):
            tool = tool or (str(src.get("tool_version") or "").strip() or None)
    if isinstance(record, dict):
        det = str(record.get("detection_version") or "").strip() or None
    return {"tool": tool, "detection": det}


def oldest_versions(found, detection_version=None):
    """One recording's versions from several output files (one per channel).

    The oldest analyser version wins, and an unrecorded one is older than
    any. Detector names have no order beyond "the current one or not", so
    where the files disagree the one reported is one that is NOT
    *detection_version*: the recording is behind if any channel is.
    """
    found = [v for v in (found or ()) if isinstance(v, dict)]
    if not found:
        return {"tool": None, "detection": None}
    tools = [v.get("tool") for v in found]
    tool = (None if any(t is None for t in tools)
            else min(tools, key=version_tuple))
    dets = [v.get("detection") for v in found]
    if any(d is None for d in dets):
        det = None
    else:
        behind = [d for d in dets if d != detection_version]
        det = behind[0] if behind else dets[0]
    return {"tool": tool, "detection": det}


def version_reasons(versions, tool_version, detection_version):
    """Why these outputs are behind the running analyser, as short phrases."""
    out = []
    tool = (versions or {}).get("tool")
    det = (versions or {}).get("detection")
    if not tool:
        out.append("analyser version not recorded")
    elif version_tuple(tool) < version_tuple(tool_version):
        out.append(f"made with {tool}")
    if detection_version and det and det != detection_version:
        out.append(f"detector {det}")
    return out


def detector_differs(versions, detection_version):
    """Whether the automatic markers may come from a different detector.

    Unknown counts as different: outputs that predate the analysis record
    predate the current detector too.
    """
    det = (versions or {}).get("detection")
    return not det or det != detection_version


# ── markers ───────────────────────────────────────────────────────────────────

def is_manual(entry, field):
    """inspector.marker_is_manual, without the Tk import."""
    try:
        return (entry or {}).get(MARKER_SOURCE_KEY, {}).get(field) == "manual"
    except AttributeError:
        return False


def _manual_fields(entry):
    """Landmarks to treat as hand-placed: placed by hand, or paired with one."""
    manual = {f for f in LANDMARKS if f in entry and is_manual(entry, f)}
    for a, b in PAIRS:
        if a in manual or b in manual:
            manual.update(f for f in (a, b) if f in entry)
    return manual


def marker_plan(groups, versions, detection_version):
    """What an update does to one recording's markers.

    ``redetect``: drop automatic markers -- all of them when settings that
    move markers changed, otherwise only those from another detector.
    ``resnap``: move hand-placed peak markers to the new signal's extreme,
    which only a filtering change calls for.
    """
    moving = moves_markers(groups)
    return {"redetect": "all" if moving else (
                "stale" if detector_differs(versions, detection_version)
                else None),
            "resnap": "filtering" in set(groups or ())}


def drop_auto_markers(meta, scope, detection_version):
    """Remove automatic markers so the re-run detects them again.

    ``meta`` maps a trial key to its marker dict and is changed in place.
    ``scope`` is "all" or "stale" (marker_plan). Returns the number of trials
    that lost at least one marker.

    A trial left with no markers and nothing of the analyst's (an exclusion,
    a note) loses its entry altogether. The analysis treats a trial with no
    entry as unreviewed and detects its silent period and AUC from scratch;
    an entry holding only bookkeeping would read as reviewed and skip that,
    on a signal nobody has reviewed.
    """
    if not scope:
        return 0
    n = 0
    for key, entry in list((meta or {}).items()):
        if not isinstance(entry, dict):
            continue
        if scope == "stale" and entry.get(MARKER_DETECTOR_KEY) == detection_version:
            continue
        keep = _manual_fields(entry)
        drop = [f for f in LANDMARKS if f in entry and f not in keep]
        if drop:
            n += 1
            for f in drop:
                entry.pop(f, None)
                src = entry.get(MARKER_SOURCE_KEY)
                if isinstance(src, dict):
                    src.pop(f, None)
        if drop or scope == "all":
            for f in DETECTION_NOTES:
                entry.pop(f, None)
        if not (set(entry) - BOOKKEEPING):
            del meta[key]
    return n


def peaks_to_resnap(entry):
    """The peak markers in this trial that an update re-places."""
    manual = _manual_fields(entry or {})
    return [f for f in ("ptp_max_idx", "ptp_min_idx") if f in manual]


def resnap_peaks(segment, entry, offset=0, radius=SNAP_RADIUS):
    """Hand-placed peak markers moved to the signal's extreme nearby.

    ``segment`` is the trial's waveform as the analysis measures it, and
    ``offset`` converts a stored marker (Data Inspector positions) into it:
    position in segment = stored - offset, as pipeline_quantify_segments
    converts them. Returns ``(new, at_edge)``: the stored positions that
    moved, and the fields whose new extreme lies at the edge of the reach.
    """
    fields = peaks_to_resnap(entry)
    n = len(segment) if segment is not None else 0
    if not fields or n == 0 or radius <= 0:
        return {}, []
    new, edge = {}, []
    for field in fields:
        try:
            old = int(entry[field])
        except (TypeError, ValueError):
            continue
        j = min(max(0, old - offset), n - 1)
        lo, hi = max(0, j - radius), min(n - 1, j + radius)
        window = segment[lo:hi + 1]
        pick = max if field == "ptp_max_idx" else min
        k = lo + pick(range(len(window)), key=lambda i: window[i])
        if k != j:
            new[field] = int(k + offset)
            if k in (lo, hi):
                edge.append(field)
    return new, edge


# ── one recording ─────────────────────────────────────────────────────────────

def plan_recording(session, targets, versions, *, tool_version,
                   detection_version, behind_columns=False, recorded=None):
    """Everything the update would do to one recording, before it runs."""
    diff = differences(session, targets, recorded)
    groups = changed_groups(diff)
    reasons = version_reasons(versions, tool_version, detection_version)
    if behind_columns:
        reasons.append("missing columns")
    if diff:
        reasons.append("settings differ")
    return {"differences": diff, "groups": groups, "reasons": reasons,
            "markers": marker_plan(groups, versions, detection_version),
            "out_of_date": bool(reasons)}


def history_entry(*, when, versions, tool_version, diff, redetected,
                  moved, at_edge, undecided):
    """The record of one update, appended to the session's history."""
    return {
        "date": when,
        "from_version": (versions or {}).get("tool"),
        "from_detection_version": (versions or {}).get("detection"),
        "to_version": tool_version,
        "settings_changed": {k: [a, b] for k, (a, b) in (diff or {}).items()},
        "trials_with_markers_redetected": int(redetected),
        "peak_markers_moved": int(moved),
        "peak_markers_at_reach_edge": int(at_edge),
        "flagged_trials_without_decision": int(undecided),
    }


def review_notes(*, at_edge, undecided):
    """Why a recording needs a look even if no value moved."""
    notes = []
    if undecided:
        notes.append(
            f"{undecided} trial(s) were newly flagged as outliers and have "
            f"no saved decision. They are kept for now; open the recording "
            f"with outlier review on to decide.")
    if at_edge:
        notes.append(
            f"{at_edge} hand-placed peak marker(s) followed the new signal "
            f"to the edge of their {SNAP_RADIUS}-sample reach. Check them in "
            f"the Data Inspector.")
    return notes
