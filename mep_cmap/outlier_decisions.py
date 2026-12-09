"""
mep_cmap.outlier_decisions
~~~~~~~~~~~~~~~~~~~~~~~~~~
The analyst's outlier-review decisions, recorded and replayed.

Outlier review asks a person to keep or remove each flagged trial. Those
answers used to survive only as "Removed" in the trials file: the session did
not keep them, so a re-run asked again, and the batch re-runner had to refuse
any session analysed with review on, since re-running it would silently put
every removed trial back.

A decision is stored per flagged trial as its 1-based trial number within the
stimulus type, its stimulus time and the answer. Both identify the trial on
replay: a number alone would apply a decision to a different trial if the
recording, crop or event detection changed what the list contains.

Pure: no Tk, no files. Used by the desktop review step, the batch re-runner
and the browser build alike, so all three replay the same way.
"""
from __future__ import annotations

REMOVED = "removed"
KEPT = "kept"


def entries(flagged_indices, removed_indices, stim_times=None) -> list:
    """Decision entries for one stimulus type after a review.

    ``flagged_indices`` are the 0-based positions the screen flagged,
    ``removed_indices`` those the analyst removed, ``stim_times`` the
    stimulus time (s) of every trial in the type, by position.
    """
    removed = set(int(i) for i in (removed_indices or []))
    out = []
    for i in sorted(int(i) for i in (flagged_indices or [])):
        t = None
        if stim_times is not None and i < len(stim_times):
            t = round(float(stim_times[i]), 6)
        out.append({"segment": i + 1, "stim_time_s": t,
                    "decision": REMOVED if i in removed else KEPT})
    return out


def _same_trial(entry, item, tol_s):
    if int(entry.get("segment", -1)) != int(item["index"]) + 1:
        return False
    a, b = entry.get("stim_time_s"), item.get("stim_time_s")
    if a is None or b is None:
        # Older records, or a caller that did not supply times: the trial
        # number is all there is to go on.
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol_s


def replay(saved, flagged, fs=None):
    """Answer a review from saved decisions.

    ``flagged`` is the list the review step was given (dicts with "index" and,
    when known, "stim_time_s"). Returns ``(kept, unmatched)``: ``kept`` holds
    the flagged items a saved decision keeps, as the same objects (the review
    step identifies them by identity); ``unmatched`` holds the flagged items no
    saved decision covers, which still need a person. A trial is matched by
    number AND stimulus time, to within half a sample.
    """
    tol = 0.5 / float(fs) if fs else 1e-4
    kept, unmatched = [], []
    for item in flagged or []:
        hit = next((e for e in (saved or []) if _same_trial(e, item, tol)), None)
        if hit is None:
            unmatched.append(item)
        elif hit.get("decision") == KEPT:
            kept.append(item)
    return kept, unmatched
