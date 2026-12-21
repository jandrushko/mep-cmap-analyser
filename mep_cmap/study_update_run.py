"""
mep_cmap.study_update_run
~~~~~~~~~~~~~~~~~~~~~~~~~
Bring study up to date: everything around one recording's re-run that is not
an interface. Shared by both editions -- the desktop's File > Bring study up
to date (study_update_ui) and the browser edition -- so the two cannot drift
apart on what an update does.

:mod:`mep_cmap.study_update` decides what an update does: dictionaries in,
decisions out. This module carries the decisions out around the re-run:

* finding a recording's outputs, and the versions that made them;
* keeping a copy of those outputs before the re-run overwrites them;
* imposing the settings and dropping the markers the plan says to, either on
  a saved session (a front end that runs straight from the session file, as
  the browser does) or on the marker maps of a session already loaded (the
  desktop);
* during the run, keeping newly flagged outlier trials that nobody has
  decided, and saving back the peak markers the analysis moved;
* afterwards, the update report.

No Tk. Files are read and written with plain os calls, so the same code runs
on the desktop's disk and in the browser's in-memory file system. Where the
browser cannot walk the study itself, the rules also take a listing of paths
(:func:`output_files`).
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import shutil

from . import study_update as SU
from . import session_outputs as SO

#: A recording's outputs an update keeps a copy of, by extension.
OUTPUT_EXTENSIONS = (".csv", ".json", ".tsv")
#: Folder beside the study's derivatives folder that copies go into; the same
#: one Change normalisation across study uses.
ARCHIVE_FOLDER = "superseded_derivatives"
SESSION_SUFFIX = SO.SESSION_SUFFIX
TRIALS_SUFFIX = SO.TRIALS_SUFFIX


def _n(n, word, plural=None):
    return f"{n} {word if n == 1 else (plural or word + 's')}"


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def _read_json(path):
    """A JSON object from *path*, or None if it is missing or not an object."""
    if not path:
        return None
    try:
        from .utils import long_path
        with open(long_path(path), encoding="utf-8") as fh:
            got = json.load(fh)
        return got if isinstance(got, dict) else None
    except Exception:                                 # noqa: BLE001
        return None


# ── a recording's outputs ─────────────────────────────────────────────────────

def saved_prefix(session_path):
    """The prefix in the session file's own name.

    Where a re-run writes the session back to. Not necessarily where the
    recording's outputs are: see :func:`output_prefix`.
    """
    return SO.saved_prefix(session_path)


def output_prefix(session_path):
    """The prefix a recording's outputs are under: the session's own name or
    the one the analysis gave them (session_outputs.output_prefix). A re-run
    writes its outputs back under this one."""
    return SO.output_prefix(session_path)


def trials_paths(session_path):
    """Every trial file a recording's outputs hold, old layout or new, under
    either name (session_outputs.trials_paths).

    One per channel when several were analysed: the analysis then tags each
    pass, writing <prefix>_channel-<name>_trials.csv rather than
    <prefix>_trials.csv. An untagged file is preferred where both exist.
    """
    return SO.trials_paths(session_path)


def record_path(session_path, stem):
    """Where the analysis record <stem>_reporting.json is, or None."""
    base = os.path.dirname(session_path or "")
    if not (stem and base):
        return None
    name = f"{stem}_reporting.json"
    for cand in (os.path.join(base, "results", "report", name),
                 os.path.join(base, "results", name),
                 os.path.join(base, name)):
        if os.path.isfile(cand):
            return cand
    return None


def recording_versions(session_path, detection_version):
    """The versions a recording's outputs were made with.

    Read per channel when several were analysed (each pass writes its own
    trial file and analysis record), keeping the oldest: a recording is as out
    of date as its most out-of-date channel.
    """
    found = []
    for trials in trials_paths(session_path) or [None]:
        sidecar = _read_json(os.path.splitext(trials)[0] + ".json"
                             if trials else None)
        stem = (os.path.basename(trials)[:-len(TRIALS_SUFFIX)] if trials
                else output_prefix(session_path))
        found.append(SU.output_versions(
            sidecar, _read_json(record_path(session_path, stem))))
    return SU.oldest_versions(found, detection_version)


# ── detection preferences a recording was analysed with ─────────────────────

#: How the log names a RECORDED setting.
_RECORDED_LABEL = {"onset_methods_median_members": "Onset methods median"}


def recorded_detection(session_path):
    """{setting: value} for the RECORDED settings this recording's outputs
    were analysed with, read from its analysis records (one per channel).

    A setting no record names is left out, as is one the records disagree
    on: the re-run then uses the preference, as before.
    """
    found = {}
    for trials in trials_paths(session_path) or [None]:
        stem = (os.path.basename(trials)[:-len(TRIALS_SUFFIX)] if trials
                else output_prefix(session_path))
        record = _read_json(record_path(session_path, stem))
        det = record.get("detection") if isinstance(record, dict) else None
        if not isinstance(det, dict):
            continue
        for key in SU.RECORDED:
            got = SU.coerce(key, det.get(key))
            if got is not None:
                found.setdefault(key, []).append(got)
    return {key: vals[0] for key, vals in found.items()
            if all(SU._same(v, vals[0]) for v in vals)}


def current_detection(prefs):
    """{setting: value} for the RECORDED settings, as *prefs* hold them now."""
    from .detection.defaults import pref_key_for
    out = {}
    for key in SU.RECORDED:
        got = SU.coerce(key, getattr(prefs, pref_key_for(key), None))
        if got is not None:
            out[key] = got
    return out


def detection_for_run(recorded, current, imposed=None):
    """The RECORDED settings one recording's re-run uses, and a line for the
    log, or None.

    What the recording was analysed with (*recorded*), unless the update
    imposes the group (*imposed*, RecordingUpdate.detection). A setting with
    neither is left to the preferences (*current*), as an analysis by hand
    is. The line is written only where the recorded value is not the
    preference: an analyst who changed a preference is told why a re-run did
    not follow it.
    """
    use, notes = {}, []
    for key in SU.RECORDED:
        if imposed and key in imposed:
            use[key] = imposed[key]
            continue
        was = SU.coerce(key, (recorded or {}).get(key))
        if was is None:
            continue
        use[key] = was
        now = SU.coerce(key, (current or {}).get(key))
        if now is not None and not SU._same(was, now):
            notes.append(f"{_RECORDED_LABEL.get(key, key)}: {SU.show(was)}, "
                         f"as this recording was analysed (your preferences: "
                         f"{SU.show(now)})")
    return use, ("; ".join(notes) or None)


def _key(path):
    return os.path.normcase(os.path.normpath(path))


def output_files(session_path, paths):
    """Which of *paths* are this recording's outputs.

    Its session, and the tables and records named for it (under the
    session's own name or the analysis's, session_outputs), beside the
    session or anywhere under its results folder. Takes a listing, so a front
    end that cannot walk the study itself (the browser) can pass what it
    sees; :func:`list_outputs` passes what is on disk.
    """
    prefixes = SO.candidate_prefixes(session_path)
    if not prefixes:
        return []
    base = _key(os.path.dirname(session_path))
    results = _key(os.path.join(os.path.dirname(session_path), "results"))
    out = []
    for path in paths or ():
        folder, name = os.path.split(path)
        folder = _key(folder)
        if not (folder == base or folder == results
                or folder.startswith(results + os.sep)):
            continue
        if any(name.startswith(p + "_") for p in prefixes) and \
                name.lower().endswith(OUTPUT_EXTENSIONS):
            out.append(path)
    return list(dict.fromkeys(out))


def list_outputs(session_path):
    """:func:`output_files` over what is on disk: the session folder's own
    files and everything under its results folder."""
    base = os.path.dirname(session_path or "")
    if not (saved_prefix(session_path) and os.path.isdir(base)):
        return []
    found = [os.path.join(base, n) for n in sorted(os.listdir(base))
             if os.path.isfile(os.path.join(base, n))]
    for dirpath, dirs, names in os.walk(os.path.join(base, "results")):
        dirs.sort()
        found += [os.path.join(dirpath, n) for n in sorted(names)]
    return output_files(session_path, found)


def archive_folder(derivatives_root, stamp):
    """The folder this update's copies go into."""
    from .renormalise import _archive_base
    return os.path.join(_archive_base(derivatives_root), ARCHIVE_FOLDER,
                        f"{stamp}_update")


def copy_destination(path, derivatives_root, dest, prefix):
    """Where the copy of *path* goes inside *dest*: at the same place relative
    to the folder that holds the study's derivatives folder, or under the
    recording's *prefix* for a file outside it."""
    from .renormalise import _archive_base
    root = _archive_base(derivatives_root)
    try:
        rel = os.path.relpath(path, root)
    except ValueError:                                # another drive
        rel = ".."
    if rel.startswith(".."):
        rel = os.path.join(prefix, os.path.basename(path))
    return os.path.join(dest, rel)


def keep_copies(session_path, derivatives_root, stamp, warn=None):
    """Copy a recording's outputs aside before its re-run overwrites them.

    Returns the folder they went into, or None when the recording has no
    session folder to copy from. A file that cannot be copied is reported
    through ``warn(message)`` and the rest are still copied.
    """
    from .utils import long_path
    prefix = saved_prefix(session_path)
    base = os.path.dirname(session_path or "")
    if not (prefix and os.path.isdir(base)):
        return None
    dest = archive_folder(derivatives_root, stamp)
    for path in list_outputs(session_path):
        target = copy_destination(path, derivatives_root, dest, prefix)
        try:
            os.makedirs(long_path(os.path.dirname(target)), exist_ok=True)
            shutil.copy2(long_path(path), long_path(target))
        except Exception as exc:                      # noqa: BLE001 — reported
            if warn:
                warn(f"Could not keep a copy of {os.path.basename(path)}: "
                     f"{exc}")
    return dest


# ── the settings ──────────────────────────────────────────────────────────────

def targets_from(read, groups, current=None):
    """The value to impose for every setting in *groups*.

    ``read(key)`` gives the value as the front end holds it (the desktop's
    main window, the browser's settings); it may raise or return None for a
    setting it does not have, which is then left out. *current*
    (current_detection) gives the groups' RECORDED settings: imposing a
    group imposes those preferences as they are now.
    """
    out = {}
    for key in SU.group_keys(groups):
        try:
            got = SU.coerce(key, read(key))
        except Exception:                             # noqa: BLE001
            continue
        if got is not None:
            out[key] = got
    for key in SU.recorded_keys(groups):
        got = SU.coerce(key, (current or {}).get(key))
        if got is not None:
            out[key] = got
    return out


def plan_for(session, targets, survey_entry, *, tool_version,
             detection_version):
    """study_update.plan_recording, with what the survey found."""
    rec = survey_entry or {}
    return SU.plan_recording(session or {}, targets, rec.get("versions"),
                             tool_version=tool_version,
                             detection_version=detection_version,
                             behind_columns=rec.get("behind", False),
                             recorded=rec.get("recorded"))


# ── what the question shows ───────────────────────────────────────────────────

def heading(survey, keys, *, tool_version, detection_version):
    """The opening sentence: how many recordings, made with what."""
    keys = list(keys)
    made_with = {}
    for key in keys:
        v = (survey.get(key) or {}).get("versions") or {}
        if SU.version_reasons(v, tool_version, detection_version):
            label = v.get("tool") or "an unrecorded version"
            made_with[label] = made_with.get(label, 0) + 1
    n_cols = sum(1 for k in keys if (survey.get(k) or {}).get("behind"))
    one = len(keys) == 1
    head = (f"{_n(len(keys), 'recording')} can be re-run from "
            f"{'its saved session' if one else 'their saved sessions'}. "
            f"This is version {tool_version}.")
    if made_with:
        head += (" Made with an older version or detector: "
                 + ", ".join(f"{_n(c, 'recording')} with {v}"
                             for v, c in sorted(made_with.items())) + ".")
    elif keys:
        head += (" It was made with this version." if one else
                 " All of them were made with this version.")
    if n_cols:
        head += (f" {_n(n_cols, 'recording')} "
                 f"{'is' if n_cols == 1 else 'are'} missing columns this "
                 f"version writes.")
    return head


def group_detail(sessions, values, keys, survey=None):
    """How the recordings differ from *values* in one group, in a line.

    *sessions* {key: saved session}; *values* the group's {setting: value};
    *keys* the group's settings, in order; *survey* as for preview, for
    what each recording's analysis records name.
    """
    differs, n_rec = {}, 0
    for k, session in sessions.items():
        diff = SU.differences(session, values,
                              ((survey or {}).get(k) or {}).get("recorded"))
        if diff:
            n_rec += 1
        for key, (was, _now) in diff.items():
            differs.setdefault(key, {}).setdefault(SU.show(was), 0)
            differs[key][SU.show(was)] += 1
    if not n_rec:
        return "Every recording already uses these values."
    parts = []
    for key in keys:
        if key not in differs:
            continue
        was = "; ".join(f"{c} {'has' if c == 1 else 'have'} {v}"
                        for v, c in sorted(differs[key].items()))
        parts.append(f"{key} {SU.show(values.get(key))} ({was})")
    return (f"{_n(n_rec, 'recording')} "
            f"{'differs' if n_rec == 1 else 'differ'}: "
            + "; ".join(parts[:4]) + ("; …" if len(parts) > 4 else ""))


def preview(sessions, survey, per_group, ticked, *, tool_version,
            detection_version):
    """What the question shows for the groups ticked now.

    *per_group* {group: {setting: value}} as the front end holds them.
    Returns {"targets", "details": {group: line}, "outdated": [keys]}.
    """
    targets = {k: v for g in ticked for k, v in (per_group.get(g) or {}).items()}
    details = {gid: group_detail(sessions, per_group.get(gid) or {},
                                 list(keys) + SU.recorded_keys([gid]), survey)
               for gid, _label, keys, _m in SU.GROUPS}
    outdated = [k for k in sessions
                if plan_for(sessions[k], targets, survey.get(k),
                            tool_version=tool_version,
                            detection_version=detection_version)["out_of_date"]]
    return {"targets": targets, "details": details, "outdated": outdated}


# ── a saved session ───────────────────────────────────────────────────────────

def marker_key(key):
    """A marker map key as a saved session writes it: "<stim type>:<index>"."""
    if isinstance(key, str):
        return key
    stim_type, idx = key
    return f"{stim_type}:{int(idx)}"


def session_marker_maps(session, channel=None):
    """The marker maps of a saved session.

    Every channel's, and the flat map older readers use (it mirrors the
    channel the session was saved on). With *channel*, only the maps that
    hold that channel's markers.
    """
    maps = []
    per = (session or {}).get("chan_segment_meta")
    if isinstance(per, dict):
        for ch, meta in per.items():
            if isinstance(meta, dict) and (channel is None
                                           or str(ch) == str(channel)):
                maps.append(meta)
    flat = (session or {}).get("segments_metadata")
    if isinstance(flat, dict) and (
            channel is None
            or str((session or {}).get("channel_idx", 0)) == str(channel)):
        maps.append(flat)
    return maps


# ── one recording ─────────────────────────────────────────────────────────────

class RecordingUpdate:
    """One recording's update, from before its re-run to the report.

    ``history`` is the entry saved with the session. It is counted into while
    the recording runs, so the session written afterwards records the final
    counts.
    """

    def __init__(self, plan, *, versions=None, tool_version,
                 detection_version, when=None, backup=None):
        self.plan = plan
        self.detection_version = detection_version
        self.backup = backup
        self.history = SU.history_entry(
            when=when or _now(), versions=versions, tool_version=tool_version,
            diff=plan.get("differences"), redetected=0, moved=0, at_edge=0,
            undecided=0)
        #: {(channel, stim type): {(trial number, stim time)}}
        self.undecided = {}

    @property
    def settings(self):
        """{setting: value} to impose on this recording's session."""
        return {k: now for k, (_was, now)
                in (self.plan.get("differences") or {}).items()
                if k not in SU.RECORDED}

    @property
    def detection(self):
        """{setting: value} for the RECORDED settings imposed, which are
        preferences rather than session settings (detection_for_run)."""
        return {k: now for k, (_was, now)
                in (self.plan.get("differences") or {}).items()
                if k in SU.RECORDED}

    @property
    def resnap_radius(self):
        """The analysis's marker_resnap_radius for this recording."""
        return SU.SNAP_RADIUS if self.plan["markers"]["resnap"] else 0

    def drop_markers(self, maps):
        """Drop the markers the plan re-detects, in every map given once.

        Returns the number of trials that lost a marker.
        """
        n, seen = 0, set()
        for meta in maps:
            if not isinstance(meta, dict) or id(meta) in seen:
                continue
            seen.add(id(meta))
            n += SU.drop_auto_markers(meta, self.plan["markers"]["redetect"],
                                      self.detection_version)
        self.history["trials_with_markers_redetected"] += n
        return n

    def prepare_session(self, session):
        """Change a saved session as the plan says, before it runs.

        The settings imposed, the untrusted markers dropped, and this update
        added to the session's history. For a front end that runs straight
        from the saved session; the desktop applies the same steps to the
        session it has loaded. Returns the number of trials that lost a
        marker.
        """
        settings = session.get("settings")
        if not isinstance(settings, dict):
            settings = session["settings"] = {}
        settings.update(self.settings)
        # The flat map mirrors one channel's map. Its trials are that
        # channel's, so it is changed the same way but not counted again.
        flat = session.get("segments_metadata")
        per = session.get("chan_segment_meta")
        mirror = isinstance(per, dict) and str(
            session.get("channel_idx", 0)) in {str(c) for c in per}
        maps = session_marker_maps(session)
        n = self.drop_markers([m for m in maps if not (mirror and m is flat)])
        if mirror and isinstance(flat, dict):
            SU.drop_auto_markers(flat, self.plan["markers"]["redetect"],
                                 self.detection_version)
        history = session.get("processing_updates")
        if not isinstance(history, list):
            history = session["processing_updates"] = []
        history.append(self.history)
        return n

    def describe(self):
        """One line on what was imposed and refreshed, for the log."""
        bits = []
        if self.plan.get("differences"):
            bits.append(SU.describe(self.plan["differences"]))
        n = self.history["trials_with_markers_redetected"]
        if n:
            bits.append(f"automatic markers re-detected on {_n(n, 'trial')}")
        return "; ".join(bits)

    # during the run

    def keep_undecided(self, channel, unmatched):
        """Newly flagged trials with no saved decision, kept for now.

        An unattended re-run stops at such a trial; an update keeps it, does
        not save the keep as a decision (nobody made one), and marks the
        recording for review. Returns ``(trials to keep, message)``.
        """
        unmatched = list(unmatched or [])
        if not unmatched:
            return [], ""
        st = unmatched[0].get("stim_type")
        ids = self.undecided.setdefault((str(channel), st), set())
        ids.update((int(o["index"]) + 1, o.get("stim_time_s"))
                   for o in unmatched)
        self.history["flagged_trials_without_decision"] += len(unmatched)
        return unmatched, (f"{len(unmatched)} newly flagged trial(s) in "
                           f"'{st}' have no saved decision; kept for now and "
                           f"marked for review")

    def strip_undecided(self, channel, decisions):
        """The run's outlier decisions without the ones nobody made."""
        if not decisions:
            return decisions
        out = {}
        for st, entries in decisions.items():
            skip = self.undecided.get((str(channel), st), set())
            keep = [e for e in entries or []
                    if (int(e.get("segment", -1)), e.get("stim_time_s"))
                    not in skip]
            if keep:
                out[st] = keep
        return out

    def save_markers(self, outcome, maps, *, saved_form=False):
        """Write the peak markers the analysis moved into *maps*.

        *maps* are the analysed channel's marker maps: keyed (stim type,
        index) as loaded, or "<stim type>:<index>" as saved (*saved_form*).
        Returns a message for each trial whose marker ran to the edge of its
        reach.
        """
        updates = (outcome or {}).get("marker_updates") or {}
        edges = (outcome or {}).get("marker_edges") or []
        for key, new in updates.items():
            k = marker_key(key) if saved_form else key
            for meta in maps:
                entry = (meta or {}).get(k)
                if isinstance(entry, dict):
                    entry.update(new)
        self.history["peak_markers_moved"] += sum(len(v)
                                                  for v in updates.values())
        self.history["peak_markers_at_reach_edge"] += sum(len(e[2])
                                                          for e in edges)
        return [f"{st} trial {trial}: hand-placed {', '.join(fields)} moved "
                f"to the edge of its reach; check it"
                for st, trial, fields in edges]

    def save_markers_to_session(self, session, channel, outcome):
        """:meth:`save_markers` into a saved session's maps for *channel*."""
        return self.save_markers(outcome, session_marker_maps(session, channel),
                                 saved_form=True)

    # afterwards

    def review(self, changes):
        """The re-run's comparison, with this update's reasons for a look."""
        h = self.history
        notes = SU.review_notes(at_edge=h["peak_markers_at_reach_edge"],
                                undecided=h["flagged_trials_without_decision"])
        if not notes:
            return changes
        out = dict(changes or {"columns": []})
        out["notes"] = notes
        return out

    def report_row(self, name, outcome):
        h = self.history
        return {
            "File": name,
            "Outcome": outcome or "",
            "MadeWith": h.get("from_version") or "",
            "Detector": h.get("from_detection_version") or "",
            "SettingsChanged": SU.describe(self.plan.get("differences")),
            "TrialsWithMarkersRedetected": h["trials_with_markers_redetected"],
            "PeakMarkersMoved": h["peak_markers_moved"],
            "PeakMarkersAtReachEdge": h["peak_markers_at_reach_edge"],
            "FlaggedTrialsWithoutDecision": h["flagged_trials_without_decision"],
            "PreviousCopy": self.backup or "",
        }


# ── the whole study ───────────────────────────────────────────────────────────

class StudyUpdate:
    """One run of Bring study up to date.

    ``survey`` is {recording key: {"versions": recording_versions(...),
    "behind": missing columns}}, taken before anything runs.
    """

    def __init__(self, *, targets, groups, survey, tool_version,
                 detection_version, stamp=None):
        self.targets = dict(targets or {})
        self.groups = list(groups or [])
        self.survey = dict(survey or {})
        self.tool_version = tool_version
        self.detection_version = detection_version
        self.stamp = stamp or datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        self.files = {}
        self.current = None

    def plan(self, key, session):
        return plan_for(session, self.targets, self.survey.get(key),
                    tool_version=self.tool_version,
                    detection_version=self.detection_version)

    def start(self, key, session, *, backup=None, when=None):
        """Begin one recording. Returns its RecordingUpdate."""
        rec = RecordingUpdate(
            self.plan(key, session),
            versions=(self.survey.get(key) or {}).get("versions"),
            tool_version=self.tool_version,
            detection_version=self.detection_version, when=when,
            backup=backup)
        self.files[key] = rec
        self.current = key
        return rec

    def recording(self, key=None):
        """The RecordingUpdate for *key*, or the one running now."""
        return self.files.get(self.current if key is None else key)

    def report_rows(self, name_for, results):
        """One row per recording; *results* are the re-run's, with "key" and
        "outcome"."""
        by_key = {r["key"]: r for r in results or ()}
        return [rec.report_row(name_for(key),
                               (by_key.get(key) or {}).get("outcome"))
                for key, rec in self.files.items()]

    def write_report(self, folder, rows):
        """study_update_<stamp>.csv in *folder*. Returns its path; raises if
        it cannot be written."""
        path = os.path.join(folder, f"study_update_{self.stamp}.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def summary(self, rows, report_path=None):
        """Text for the closing summary."""
        moved = sum(r["PeakMarkersMoved"] for r in rows)
        undecided = sum(r["FlaggedTrialsWithoutDecision"] for r in rows)
        text = ""
        if self.groups:
            text += ("\nSettings imposed: "
                     + ", ".join(SU.group_label(g) for g in self.groups) + ".")
        if moved:
            text += f"\nHand-placed peak markers moved: {moved}."
        if undecided:
            text += (f"\nTrials newly flagged as outliers, kept until "
                     f"reviewed: {undecided}.")
        copies = {r["PreviousCopy"] for r in rows if r["PreviousCopy"]}
        if copies:
            text += f"\nPrevious results kept in: {sorted(copies)[0]}"
        if report_path:
            text += f"\nUpdate report: {report_path}"
        return text
