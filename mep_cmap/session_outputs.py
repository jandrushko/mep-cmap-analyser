"""
mep_cmap.session_outputs
~~~~~~~~~~~~~~~~~~~~~~~~
Which outputs belong to a saved session.

Before 1.7.0 a recording's session file and its outputs were named by two
different rules. The session took :func:`bids.make_bids_prefix`, which drops
an ``emg`` token from a BIDS file name and matches whole tokens; the analysis
took :func:`bids.analysis_prefix`, which keeps it and matches substrings. So
``sub-01_ses-01_task-tms_emg.mat`` was saved as
``sub-01_ses-01_task-tms_session.json`` with its outputs as
``sub-01_ses-01_task-tms_emg_trials.csv``, and non-BIDS names
(``P01_TMS_pre``, ``data_01``) disagree as well.

Everything that went from a session to its outputs by the session's own name
missed them. A study re-run had no earlier trial file to compare against and
wrote a second set of results beside the first; Bring study up to date read no
versions; Change normalisation across study skipped the recording; archiving
superseded outputs took the current ones for files written under an old name
and moved them aside.

From 1.7.0 a new session is named by the analysis's rule, so the two agree.
Sessions already on disk keep their names, and this module finds their outputs
under either: the session's own name, or the one the analysis gives them,
worked out from what the session records (the recording it was written for and
the metadata entered for it).

No Tk, nothing heavier than os and json, so the desktop, the browser edition
and the study-wide tools all use the same rule.
"""

from __future__ import annotations

import json
import os

SESSION_SUFFIX = "_session.json"
TRIALS_SUFFIX = "_trials.csv"
#: What the analysis adds to the prefix for each channel's outputs when
#: several channels are analysed.
CHANNEL_TAG = "_channel-"
#: Where a session's trial files are, relative to its folder, newest layout
#: first.
TRIAL_FOLDERS = (os.path.join("results", "trial-level"), "results", "")


def _lp(path):
    """Windows' extended-length form, so a deep study cannot hide a file."""
    try:
        from .utils import long_path
    except Exception:                                 # noqa: BLE001
        return path
    return long_path(path)


def saved_prefix(session_path):
    """The prefix in the session file's own name: ``<prefix>_session.json``."""
    name = os.path.basename(session_path or "")
    return name[:-len(SESSION_SUFFIX)] if name.endswith(SESSION_SUFFIX) else ""


def read_session(session_path):
    """The session as a dict, or None if it is missing or unreadable."""
    if not session_path:
        return None
    try:
        with open(_lp(session_path), encoding="utf-8") as fh:
            got = json.load(fh)
    except Exception:                                 # noqa: BLE001
        return None
    return got if isinstance(got, dict) else None


def analysis_prefix_of(session):
    """The prefix the analysis gives a session's outputs, or "".

    Worked out as the pipeline does it (bids.output_prefix_for), from the
    recording the session was written for and the metadata stored with it.
    "" when the session names no recording.
    """
    if not isinstance(session, dict):
        return ""
    stored = str(session.get("file_path") or "").replace("\\", "/")
    if not os.path.splitext(os.path.basename(stored))[0]:
        return ""
    from .bids import StudyMetadata, output_prefix_for
    meta = None
    stored_meta = session.get("study_metadata")
    if isinstance(stored_meta, dict) and stored_meta:
        # As text, null as empty: a hand-edited value must not stop a whole
        # study's outputs being found. The page's copy (naming.js) does the same.
        meta = StudyMetadata(**{
            k: "" if v is None else str(v) for k, v in stored_meta.items()
            if k in StudyMetadata.__dataclass_fields__})
    return output_prefix_for(os.path.basename(stored), meta)


def candidate_prefixes(session_path, session=None):
    """The prefixes a session's outputs may carry: its own name's, then the
    analysis's where that differs. *session* is the session's contents, if
    already read."""
    out = []
    saved = saved_prefix(session_path)
    if saved:
        out.append(saved)
    if session is None:
        session = read_session(session_path)
    computed = analysis_prefix_of(session)
    if computed and computed not in out:
        out.append(computed)
    return out


def trial_files(session_dir, prefix):
    """The trial files under *prefix* in a session folder, old layout or new.

    One per channel when several were analysed: the analysis then tags each
    pass, writing <prefix>_channel-<name>_trials.csv rather than
    <prefix>_trials.csv. An untagged file is preferred where both exist, and
    the newest layout where more than one holds any.
    """
    if not (prefix and session_dir):
        return []
    name = f"{prefix}{TRIALS_SUFFIX}"
    tagged = f"{prefix}{CHANNEL_TAG}"
    for rel in TRIAL_FOLDERS:
        folder = os.path.join(session_dir, rel) if rel else session_dir
        if os.path.isfile(_lp(os.path.join(folder, name))):
            return [os.path.join(folder, name)]
        try:
            found = sorted(f for f in os.listdir(_lp(folder))
                           if f.startswith(tagged) and f.endswith(TRIALS_SUFFIX))
        except OSError:
            continue
        if found:
            return [os.path.join(folder, f) for f in found]
    return []


def _mtime(path):
    try:
        return os.path.getmtime(_lp(path))
    except OSError:
        return 0.0


def output_prefix(session_path, session=None):
    """The prefix a session's outputs are under.

    Of :func:`candidate_prefixes`, the one with a trial file. Where both have
    one, the one whose trial file was written last: a session is saved again
    after every run, so the newest outputs are the ones it describes. (Two
    sets come from a study re-run before 1.7.0, which wrote under the
    session's name, or from an analysis after one, which wrote under its
    own.) With neither, the session's own name.
    """
    cands = candidate_prefixes(session_path, session)
    base = os.path.dirname(session_path or "")
    best = None
    for i, prefix in enumerate(cands):
        files = trial_files(base, prefix)
        if not files:
            continue
        key = (max(_mtime(f) for f in files), -i)
        if best is None or key > best[0]:
            best = (key, prefix)
    if best is not None:
        return best[1]
    return cands[0] if cands else ""


def trials_paths(session_path, session=None):
    """Every trial file a session's outputs hold: :func:`trial_files` under
    :func:`output_prefix`."""
    return trial_files(os.path.dirname(session_path or ""),
                       output_prefix(session_path, session))
