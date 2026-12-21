"""
mep_cmap.renormalise
~~~~~~~~~~~~~~~~~~~~
Change how a whole study's normalisation references are summarised, from its
saved results, without re-running any recording.

Why this exists
---------------
The reference value of a normalised group (tab 1a) is a choice: the geometric
mean, the mean, the median or the plateau mean of the reference's trials. An
analyst who analysed a study one way and wants it another (the median as a
robustness check, the plateau to compare with an earlier paper) would
otherwise re-run every recording, which needs the recordings and can take
hours. Everything a reference is made from is already in each recording's
trial file: every trial's amplitude, its review decision and its group.

What it does
------------
For each recording's current trial file it reads, from the file itself, which
groups are normalised, to which reference and how (``Reference_Type``). Before
changing anything it checks that it can REPRODUCE the saved reference values,
and every saved normalised amplitude, from the saved trials. A file that does
not reproduce is left alone and named, so it can be re-run instead. For the
groups whose reference kind (TMS, peripheral nerve, custom) the analyst chose
to change, it then rewrites every value that depends on the reference:

* trials.csv and trials_selected.csv: ``Reference_Type``,
  ``Reference_Value(mV)``, ``Reference_N``, ``Normalised_PTP``,
  ``Normalised_PTP_per_PreStimRMS`` and ``Normalised_Adjusted_PTP_QR``;
* summary.csv and summary_with_outliers.csv: the means and SDs of those, and
  the reference columns;
* the recording's saved session (``reference_method_map``, per channel too),
  so a later re-run uses the new method;
* the trial sidecar (trials.json) and the session, which record what changed
  and when (``normalisation_changes``).

Every other cell is left as it was, byte for byte. Each file is copied beside
the derivatives folder first (``superseded_derivatives/<time>_renormalise/``,
never inside, where the group merge would find it), with a manifest.

The new values follow the analysis's own rules: the reference pool is
:func:`pipeline.reference_pool` (removed and excluded trials left out) and the
values are filled by :func:`normalisation.apply_normalisation`, as a run does.

Precision
---------
trials.csv stores each amplitude to the nearest microvolt. For a normalised
trial the amplitude is recovered more closely from its saved
``Normalised_PTP`` x ``Reference_Value(mV)``, which is what the analysis
divided; other trials, the reference's own among them, use the stored
amplitude. A new reference value can therefore differ from a full re-run by
up to half a microvolt (0.0005 mV). The reproduction check allows for exactly
that rounding and no more.

What it does not do
-------------------
* Re-run add-ons or the group analysis. Their outputs may hold the old values;
  the add-on files of every changed recording and the study's group tables
  are named in the result.
* Change a reference taken from another file (tab 1d pairs), a reference set
  from the full post-stimulus range (an M-wave before the PTP window), an
  averaged-mode file, or a file written before 1.5.0. These are named, for a
  re-run.

No Tk: the desktop dialog (renormalise_ui) and the web edition share this.
"""
from __future__ import annotations

import csv
import datetime as _dt
import glob
import io
import json
import math
import os
import re
import shutil
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from .normalisation import (EXCLUDED_DECISIONS, REFERENCE_METHOD_LABELS,
                            apply_normalisation, compute_reference_value)
from .pipeline import group_key_for, reference_pool

#: Leave a kind's references as they were analysed.
KEEP = "keep"

KIND_TMS = "TMS"
KIND_PNS = "Peripheral nerve"
KIND_CUSTOM = "Custom"
KINDS = (KIND_TMS, KIND_CUSTOM, KIND_PNS)

#: The trial columns that depend on the reference, in file order.
NORM_COLS = ("Reference_Type", "Reference_Value(mV)", "Reference_N",
             "Normalised_PTP", "Normalised_PTP_per_PreStimRMS",
             "Normalised_Adjusted_PTP_QR")

#: Summary column -> (trial column, statistic), as pipeline_write_outputs
#: builds them from the trials the results keep.
SUMMARY_COLS = {
    "Mean_Normalised_PTP": ("Normalised_PTP", "mean"),
    "SD_Normalised_PTP": ("Normalised_PTP", "sd"),
    "Reference_Type": ("Reference_Type", "first"),
    "Reference_Value(mV)": ("Reference_Value(mV)", "mean"),
    "Reference_N": ("Reference_N", "mean"),
    "Mean_Normalised_PTP_per_PreStimRMS": ("Normalised_PTP_per_PreStimRMS", "mean"),
    "SD_Normalised_PTP_per_PreStimRMS": ("Normalised_PTP_per_PreStimRMS", "sd"),
    "Mean_Normalised_Adjusted_PTP_QR": ("Normalised_Adjusted_PTP_QR", "mean"),
    "SD_Normalised_Adjusted_PTP_QR": ("Normalised_Adjusted_PTP_QR", "sd"),
}

#: Reference_Type tag -> method. A plateau tolerance of 0 is written "mean".
TAG_METHOD = {"geometric_mean": "geomean", "mean": "mean", "median": "median",
              "plateau_mean": "plateau", "peak": "plateau"}

#: Where a recording's result files may be, newest layout first, relative to
#: the folder holding its session (as reprocess_ui looks for them).
_FOLDERS = {
    "trials.csv": ("results/trial-level", "results", "."),
    "trials_selected.csv": ("results/trial-level", "results", "."),
    "trials.json": ("results/trial-level", "results", "."),
    "summary.csv": ("results/summary", "results", "."),
    "summary_with_outliers.csv": ("results/summary", "results", "."),
}

# File statuses.
CHANGED = "changed"
UNCHANGED = "unchanged"
NO_NORMALISATION = "none"
CANNOT_REPRODUCE = "cannot_reproduce"
OTHER_FILE = "other_file"
AVERAGED = "averaged"
OLD_FORMAT = "old_format"
NO_SESSION = "no_session"
FAILED = "failed"
NOT_TRIALS = "not_trials"      # dropped from the scan

STATUS_TEXT = {
    CHANGED: "changed",
    UNCHANGED: "nothing to change",
    NO_NORMALISATION: "no normalised groups",
    CANNOT_REPRODUCE: "its saved values could not be reproduced from its saved trials; re-run it instead",
    OTHER_FILE: "normalised to a reference in another file (tab 1d); left as it is",
    AVERAGED: "averaged mode: the reference is the mean waveform, so there is no method to change",
    OLD_FORMAT: "written before version 1.5.0; re-run it first (File > Re-run study from saved sessions)",
    NO_SESSION: "its saved session could not be read",
    FAILED: "failed; left as it was",
}


def kind_of(stim_kind) -> str:
    """TMS, Peripheral nerve or Custom, from a latency profile's stim type."""
    s = str(stim_kind or "").strip().lower()
    if s.startswith("peripheral"):
        return KIND_PNS
    if s.startswith("tms"):
        return KIND_TMS
    return KIND_CUSTOM


def describe_method(method, tolerance=None) -> str:
    """"geometric mean", "median", "plateau mean (10%)" ..."""
    label = REFERENCE_METHOD_LABELS.get(method, str(method)).lower()
    if method == "plateau":
        return f"{label} ({_num_text(tolerance if tolerance is not None else 10)}%)"
    return label


def _num_text(v) -> str:
    f = float(v)
    return str(int(f)) if f == int(f) else repr(f)


def parse_reference_type(cell):
    """``(tag, reference key, reference label)`` from a Reference_Type cell.

    The cell is method first: ``plateau_mean of Baseline (+)`` or ``mean of +``
    (normalisation.format_reference_type). None if it is blank or in the form
    written before 1.5.0 (``+_plateau_mean``).
    """
    s = str(cell or "").strip()
    if " of " not in s:
        return None
    tag, name = s.split(" of ", 1)
    tag = tag.strip()
    if tag not in TAG_METHOD and tag != "averaged":
        return None
    m = re.match(r"^(.*) \(([^()]*)\)$", name)
    if m:
        return tag, m.group(2), m.group(1)
    return tag, name, ""


# ─── reading and writing files exactly ───────────────────────────────────────

@dataclass
class _Table:
    path: str
    header: list
    rows: list            # lists of str
    newline: str = "\n"
    bom: bool = False

    def col(self, name):
        try:
            return self.header.index(name)
        except ValueError:
            return None


def _lp(path):
    from .utils import long_path
    return long_path(path)


def _read_bytes(path) -> bytes:
    with open(_lp(path), "rb") as fh:
        return fh.read()


def _read_table(path) -> _Table:
    raw = _read_bytes(path)
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig" if bom else "utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    rows = list(csv.reader(io.StringIO(text, newline="")))
    header, body = (rows[0], rows[1:]) if rows else ([], [])
    return _Table(path, header, body, newline, bom)


def _table_bytes(t: _Table) -> bytes:
    """The table as pandas writes it: minimal quoting, the file's own line
    ending. An untouched file read and written again is byte-identical."""
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator=t.newline)
    w.writerow(t.header)
    w.writerows(t.rows)
    data = buf.getvalue().encode("utf-8")
    return (b"\xef\xbb\xbf" + data) if t.bom else data


def _write_bytes(path, data: bytes):
    tmp = path + ".renormalise.tmp"
    with open(_lp(tmp), "wb") as fh:
        fh.write(data)
    os.replace(_lp(tmp), _lp(path))


def _write_json(path, obj):
    """Rewrite a JSON file in the style it was written in: indent, escaping,
    line endings (the app writes in text mode, so CRLF on Windows), BOM and
    final newline. Only the changed values then show in a comparison."""
    raw = _read_bytes(path)
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    m = re.search(r"\n( +)\"", text)
    indent = len(m.group(1)) if m else None
    data = json.dumps(obj, indent=indent,
                      ensure_ascii=not any(b > 127 for b in raw))
    if text.endswith("\n"):
        data += "\n"
    if "\r\n" in text:
        data = data.replace("\n", "\r\n")
    out = data.encode("utf-8")
    _write_bytes(path, (b"\xef\xbb\xbf" + out) if bom else out)


def _read_json(path):
    with open(_lp(path), encoding="utf-8-sig") as fh:
        return json.load(fh)


def _float(cell):
    try:
        v = float(cell)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _num(v) -> str:
    """A number as pandas writes it: the float's repr, '' when missing."""
    if v is None:
        return ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return ""
    return repr(f)


# ─── the plan ────────────────────────────────────────────────────────────────

@dataclass
class Target:
    """One normalised group of one recording."""
    group: str                 # group key (B, or B·haptic)
    ref: str                   # reference group key
    ref_label: str
    kind: str                  # kind of the REFERENCE
    method: str                # as saved: geomean | mean | median | plateau
    tolerance: float | None    # plateau tolerance, % (plateau only)
    value: float               # saved Reference_Value(mV)
    n: int                     # saved Reference_N

    @property
    def saved(self) -> str:
        return describe_method(self.method, self.tolerance)


@dataclass
class FilePlan:
    trials_path: str
    session_path: str = ""
    session_dir: str = ""
    prefix: str = ""
    status: str = UNCHANGED
    note: str = ""
    targets: list = field(default_factory=list)       # Target
    # carried from the scan to the apply step
    table: _Table | None = None
    key_of: object = None

    @property
    def ok(self) -> bool:
        return self.status in (UNCHANGED, CHANGED)

    @property
    def name(self) -> str:
        return os.path.basename(self.trials_path)


@dataclass
class Result:
    files: list = field(default_factory=list)          # FilePlan, after apply
    archive_root: str = ""
    manifest: str = ""
    stale_addon_files: list = field(default_factory=list)
    group_tables: list = field(default_factory=list)

    def count(self, status) -> int:
        return sum(1 for f in self.files if f.status == status)


def _session_dirs(derivatives_root):
    """Every folder holding a session, never inside an archive."""
    out = []
    for dirpath, dirnames, filenames in os.walk(derivatives_root):
        if any(f.endswith("_session.json") for f in filenames):
            out.append(dirpath)
        dirnames[:] = [d for d in dirnames
                       if not d.startswith("_archive") and d != "superseded_derivatives"]
    return sorted(out)


def _find(session_dir, prefix, suffix):
    for folder in _FOLDERS[suffix]:
        path = os.path.normpath(os.path.join(session_dir, folder, f"{prefix}_{suffix}"))
        if os.path.isfile(_lp(path)):
            return path
    return ""


def _trials_files(derivatives_root):
    """(session_dir, trials_path, prefix, session_path) for every current
    trial file: one per session, or one per channel of a multi-channel run
    (``<prefix>_channel-<name>``), the newest layout where both exist.

    Under the prefix the session's outputs are under, which for a session
    saved before 1.7.0 need not be its own name (session_outputs): taking the
    name skipped every recording whose outputs were named otherwise."""
    from .session_outputs import output_prefix
    out = []
    for session_dir in _session_dirs(derivatives_root):
        for sname in sorted(os.listdir(session_dir)):
            if not sname.endswith("_session.json"):
                continue
            spath = os.path.join(session_dir, sname)
            sprefix = output_prefix(spath)
            prefixes = {sprefix}
            for folder in _FOLDERS["trials.csv"]:
                pat = os.path.join(glob.escape(os.path.join(session_dir, folder)),
                                   glob.escape(sprefix) + "_channel-*_trials.csv")
                for p in glob.glob(pat):
                    prefixes.add(os.path.basename(p)[: -len("_trials.csv")])
            for prefix in sorted(prefixes):
                path = _find(session_dir, prefix, "trials.csv")
                if path:
                    out.append((session_dir, path, prefix, spath))
    return out


def _stim_kind_lookup(sess, default_kind):
    """group key -> kind, as tab 1a decides it: the group's own latency
    profile, then its stimulus type's, then the analyst's default."""
    kinds = {}
    for k, v in (sess.get("latency_stim_map") or {}).items():
        kinds.setdefault(str(k), v)
    for cs in (sess.get("chan_settings") or {}).values():
        for k, v in ((cs or {}).get("latency_stim_map") or {}).items():
            kinds.setdefault(str(k), v)
    cmap = sess.get("condition_map") or {}

    def lookup(key):
        if key in kinds:
            return kind_of(kinds[key])
        pair = cmap.get(key)
        base = str(pair[0]) if isinstance(pair, (list, tuple)) and pair else None
        if base is not None and base in kinds:
            return kind_of(kinds[base])
        return kind_of(default_kind)
    return lookup


def _tolerance_candidates(sess, group):
    """Plateau tolerances, %, that may have produced a saved plateau value:
    this group's own, then the session's global setting, then the default."""
    out = []
    for m in [sess.get("reference_method_map") or {}] + [
            (cs or {}).get("reference_method_map") or {}
            for cs in (sess.get("chan_settings") or {}).values()]:
        spec = m.get(group)
        if isinstance(spec, dict) and _float(spec.get("tolerance")) is not None:
            out.append(float(spec["tolerance"]))
    v = _float(sess.get("plateau_tolerance"))     # percent, as saved
    if v is not None:
        out.append(v)
    out.append(10.0)
    seen, uniq = set(), []
    for v in out:
        if v > 0 and v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


def _key_fn(t: _Table, sess):
    cfg = SimpleNamespace(condition_map=sess.get("condition_map") or {})
    i_st, i_cnd = t.col("StimType"), t.col("Condition")

    def key_of(row):
        return group_key_for(cfg, row[i_st], row[i_cnd] if i_cnd is not None else "")
    return key_of


def _working_rows(t: _Table):
    """Rows for the analysis code, with each amplitude as close to what the
    analysis measured as the file allows, and that value's rounding bound.

    A blank amplitude the analysis still gave a reference to was a NaN (the
    row was normalised to a NaN); any other blank was missing. Both are
    written blank, and they are told apart by that.
    """
    i_ptp, i_np = t.col("PTP(mV)"), t.col("Normalised_PTP")
    i_rv, i_rt = t.col("Reference_Value(mV)"), t.col("Reference_Type")
    rows, err = [], []
    for r in t.rows:
        row = list(r)
        ptp = _float(r[i_ptp])
        e = 0.0005
        if ptp is None:
            blank = not r[i_ptp].strip()
            ptp = (float("nan") if blank and i_rt is not None and r[i_rt].strip()
                   else None)
        else:
            nv = _float(r[i_np]) if i_np is not None else None
            rv = _float(r[i_rv]) if i_rv is not None else None
            if nv is not None and rv is not None and rv > 0:
                # What the analysis divided, from the two values it wrote,
                # both to 4 decimals: closer than the stored microvolt while
                # the reference is below about 9 mV.
                est = nv * rv
                bound = 0.00005 * rv + 0.00005 * abs(nv) + 1e-12
                if bound < e and abs(est - ptp) <= 0.0005 + bound + 1e-9:
                    ptp, e = est, bound
        row[i_ptp] = ptp
        rows.append(row)
        err.append(e)
    return rows, err


def _pool_with_bounds(rows, err, col, key_of):
    """reference_pool, with each value's rounding bound beside it.

    The bounds are collected by the same rule, row for row, so the two lists
    stay in step."""
    pool, _full = reference_pool(rows, col, key_of)
    bounds = {}
    i_dec, i_ptp = col["Outlier_Decision"], col["PTP(mV)"]
    for row, e in zip(rows, err):
        if row[i_dec] in EXCLUDED_DECISIONS:
            continue
        try:
            float(row[i_ptp])
        except (TypeError, ValueError):
            continue
        bounds.setdefault(key_of(row), []).append(e)
    return {k: list(zip(v, bounds.get(k, []))) for k, v in pool.items()}


def _reproduces(target, pairs):
    """Whether the saved reference follows from the saved trials."""
    pairs = [(v, e) for v, e in pairs
             if v is not None and math.isfinite(v) and v > 0]
    if not pairs:
        return False, ("no positive amplitude in its reference (set from the "
                       "full post-stimulus range?)")
    r = compute_reference_value([v for v, _ in pairs], target.method,
                                target.tolerance if target.method == "plateau" else 10.0)
    if r["n"] != target.n:
        return False, f"{r['n']} reference trials, saved {target.n}"
    if target.method == "geomean":
        bound = r["value"] * max(e / v for v, e in pairs)
    else:
        bound = max(e for _, e in pairs)
    if abs(r["value"] - target.value) > bound + 0.00006:
        return False, f"reference {r['value']:.4f} mV, saved {target.value:.4f} mV"
    return True, ""


def scan(derivatives_root, default_kind=KIND_TMS) -> list:
    """Every current trial file of the study, with its normalised groups and
    whether its saved values can be reproduced. Reads; writes nothing.

    ``default_kind`` is the stim type of a group whose session names none:
    the analyst's default latency profile, as tab 1a uses."""
    plans = []
    for sdir, path, prefix, sp in _trials_files(derivatives_root):
        plan = FilePlan(trials_path=path, session_path=sp, session_dir=sdir,
                        prefix=prefix)
        plans.append(plan)
        try:
            sess = _read_json(sp)
        except Exception as exc:                    # noqa: BLE001
            plan.status, plan.note = NO_SESSION, f"{STATUS_TEXT[NO_SESSION]} ({exc})"
            continue
        try:
            _scan_file(plan, sess, default_kind)
        except Exception as exc:                    # noqa: BLE001
            plan.status, plan.note = FAILED, f"{type(exc).__name__}: {exc}"
            plan.targets = []
    return [p for p in plans if p.status != NOT_TRIALS]


def _refuse(plan, status, detail=""):
    """Leave a file alone, saying why in words and then in particular."""
    note = STATUS_TEXT[status] + (f" ({detail})" if detail else "")
    plan.status, plan.note, plan.targets = status, note, []


def _is_trial_table(t: _Table) -> bool:
    """A MEP-CMAP trial table, not another tool's file with a similar name
    in the same folder (a twitch-torque session beside an EMG one)."""
    return all(t.col(c) is not None for c in ("File", "StimType", "PTP(mV)"))


def _scan_file(plan: FilePlan, sess, default_kind):
    t = _read_table(plan.trials_path)
    plan.table = t
    if not _is_trial_table(t):
        plan.status = NOT_TRIALS
        return
    if t.col("Reference_Type") is None:
        plan.status = NO_NORMALISATION
        return
    if t.col("Reference_Value(mV)") is None:
        return _refuse(plan, OLD_FORMAT)
    for need in ("StimType", "PTP(mV)", "Outlier_Decision", "File", "Segment",
                 "Reference_N", "Normalised_PTP"):
        if t.col(need) is None:
            return _refuse(plan, FAILED, f"no {need} column")
    key_of = _key_fn(t, sess)
    plan.key_of = key_of
    i_rt, i_rv, i_rn = (t.col("Reference_Type"), t.col("Reference_Value(mV)"),
                        t.col("Reference_N"))
    found = {}
    for r in t.rows:
        cell = r[i_rt].strip()
        if not cell:
            continue
        parsed = parse_reference_type(cell)
        if parsed is None:
            return _refuse(plan, OLD_FORMAT)
        if parsed[0] == "averaged":
            return _refuse(plan, AVERAGED)
        found.setdefault(key_of(r), set()).add((parsed, r[i_rv], r[i_rn]))
    if not found:
        plan.status = NO_NORMALISATION
        return
    present = {key_of(r) for r in t.rows}
    kind_for = _stim_kind_lookup(sess, default_kind)
    rows, err = _working_rows(t)
    col = {c: i for i, c in enumerate(t.header)}
    pool = _pool_with_bounds(rows, err, col, key_of)
    for g, sigs in sorted(found.items()):
        if len(sigs) != 1:
            return _refuse(plan, CANNOT_REPRODUCE,
                           f"group {g} has more than one reference")
        (tag, ref, label), value, n = next(iter(sigs))
        if ref not in present:
            return _refuse(plan, OTHER_FILE, f"group {g}, reference {ref}")
        tv, nv = _float(value), _float(n)
        if tv is None or nv is None or tv <= 0:
            return _refuse(plan, CANNOT_REPRODUCE,
                           f"group {g}: no saved reference value")
        target = Target(group=g, ref=ref, ref_label=label, kind=kind_for(ref),
                        method=TAG_METHOD[tag], tolerance=None, value=tv,
                        n=int(round(nv)))
        ok, why = False, ""
        tols = (_tolerance_candidates(sess, g) if target.method == "plateau"
                else [None])
        for tol in tols:
            target.tolerance = tol
            ok, why = _reproduces(target, pool.get(ref, []))
            if ok:
                break
        if not ok:
            return _refuse(plan, CANNOT_REPRODUCE, f"group {g} (reference {ref}): {why}")
        plan.targets.append(target)
    # Each trial's saved normalised amplitude must follow from its amplitude
    # and its group's saved reference: a hand-edited cell, or a trial the
    # analysis did not normalise, would otherwise be overwritten unnoticed.
    by_group = {tg.group: tg for tg in plan.targets}
    i_ptp, i_np = col["PTP(mV)"], col["Normalised_PTP"]
    for r in t.rows:
        tg = by_group.get(key_of(r))
        if tg is None:
            continue
        ptp = _float(r[i_ptp])
        if ptp is None:
            continue
        nv = _float(r[i_np])
        if nv is None or abs(ptp / tg.value - nv) > 0.0005 / tg.value + 0.00006:
            return _refuse(plan, CANNOT_REPRODUCE,
                           f"group {tg.group}: a trial's Normalised_PTP does not "
                           f"follow from its PTP and the saved reference")
    plan.status = UNCHANGED


def summarise(plans) -> dict:
    """{kind: {"groups": n, "files": m, "saved": {description: count}}} over
    the files that can be changed, for the dialog."""
    out = {}
    for p in plans:
        if not p.ok:
            continue
        seen = set()
        for t in p.targets:
            d = out.setdefault(t.kind, {"groups": 0, "files": 0, "saved": {}})
            d["groups"] += 1
            d["saved"][t.saved] = d["saved"].get(t.saved, 0) + 1
            if t.kind not in seen:
                d["files"] += 1
                seen.add(t.kind)
    return out


def _choice_for(target, choices):
    """(method, tolerance %) to change this group to, or None to keep it."""
    c = (choices or {}).get(target.kind, KEEP)
    if not c or c == KEEP:
        return None
    if isinstance(c, str):
        c = (c, 10.0)
    method = c[0]
    tol = float(c[1]) if c[1] is not None else 10.0
    if method == "plateau" and tol == 0:
        method = "mean"                   # what a 0% plateau is
    if method == target.method and (method != "plateau" or tol == target.tolerance):
        return None
    return method, (tol if method == "plateau" else 10.0)


def describe_choice(c) -> str:
    return describe_method(c[0], c[1])


def changes_for(plan, choices) -> list:
    """[(target, (method, tolerance %))] for the groups of one file that
    ``choices`` changes; empty if the file cannot be changed."""
    if not plan.ok:
        return []
    out = [(t, _choice_for(t, choices)) for t in plan.targets]
    return [(t, c) for t, c in out if c]


# ─── applying ────────────────────────────────────────────────────────────────

def apply(derivatives_root, plans, choices, *, archive_root=None, log=None,
          when=None) -> Result:
    """Change the chosen kinds' references in every file that can be changed.

    ``choices`` maps a kind to KEEP, a method, or ``(method, tolerance %)``.
    Each file is copied to the archive before it is first changed. Files are
    changed one recording at a time; a recording that fails is put back as it
    was and reported, and the rest go on.
    """
    log = log or (lambda _m: None)
    when = when or _dt.datetime.now()
    res = Result(files=list(plans))
    work = [(p, changes_for(p, choices)) for p in plans]
    work = [(p, c) for p, c in work if c]
    if not work:
        return res
    stamp = when.strftime("%Y%m%dT%H%M%S")
    res.archive_root = archive_root or os.path.join(
        _archive_base(derivatives_root), "superseded_derivatives",
        f"{stamp}_renormalise")
    os.makedirs(_lp(res.archive_root), exist_ok=True)
    archived = {}
    manifest_rows = []
    for p, changes in work:
        try:
            n_files = _apply_file(p, changes, derivatives_root, res.archive_root,
                                  when, archived, manifest_rows)
            p.status = CHANGED
            p.note = "; ".join(f"{t.group}: {t.saved} -> {describe_choice(c)}"
                               for t, c in changes)
            log(f"   {p.name}: {p.note} ({n_files} files)")
            res.stale_addon_files += _addon_files(p)
        except Exception as exc:                    # noqa: BLE001
            p.status, p.note = FAILED, f"{type(exc).__name__}: {exc}"
            log(f"   {p.name}: FAILED ({p.note}); put back as it was")
    res.group_tables = group_tables(derivatives_root)
    res.manifest = os.path.join(res.archive_root, "renormalise_manifest.csv")
    with open(_lp(res.manifest), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["OriginalPath", "ArchivePath", "Prefix", "Changes"])
        w.writerows(manifest_rows)
    return res


def _archive_base(derivatives_root):
    """The folder the archive goes in: beside the study's ``derivatives``
    folder, wherever below it the analyst pointed. Inside it, the group merge
    (which walks the whole derivatives tree) would find the old trial files
    and count them twice."""
    probe = os.path.abspath(derivatives_root)
    while True:
        if os.path.basename(probe).lower() == "derivatives":
            return os.path.dirname(probe)
        parent = os.path.dirname(probe)
        if parent == probe:
            return os.path.dirname(os.path.abspath(derivatives_root))
        probe = parent


def _siblings(p: FilePlan):
    """The recording's other files that carry reference values, that exist."""
    out = {}
    for suffix in ("trials_selected.csv", "summary.csv",
                   "summary_with_outliers.csv", "trials.json"):
        path = _find(p.session_dir, p.prefix, suffix)
        if path:
            out[suffix] = path
    return out


def _apply_file(p: FilePlan, changes, root, archive_root, when, archived,
                manifest_rows):
    t = p.table
    sib = _siblings(p)
    paths = [p.trials_path] + list(sib.values()) + [p.session_path]
    desc = "; ".join(f"{tg.group} ({tg.kind} reference {tg.ref}): {tg.saved} -> "
                     f"{describe_choice(c)}" for tg, c in changes)
    # Archived once, before anything is changed: a session shared by several
    # channels is archived as it was before the first of them.
    for path in paths:
        if path in archived:
            continue
        rel = os.path.relpath(path, os.path.abspath(root))
        dst = os.path.join(archive_root, rel)
        os.makedirs(_lp(os.path.dirname(dst)), exist_ok=True)
        shutil.copy2(_lp(path), _lp(dst))
        archived[path] = dst
        manifest_rows.append([rel.replace(os.sep, "/"),
                              os.path.relpath(dst, archive_root).replace(os.sep, "/"),
                              p.prefix, desc])
    before = {path: _read_bytes(path) for path in paths}
    try:
        changed_rows = _renormalise_trials(t, p.key_of, changes)
        _write_bytes(p.trials_path, _table_bytes(t))
        if "trials_selected.csv" in sib:
            _update_selected(sib["trials_selected.csv"], t)
        for s in ("summary.csv", "summary_with_outliers.csv"):
            if s in sib:
                _update_summary(sib[s], t, changed_rows)
        record = {"changed_at": when.isoformat(timespec="seconds"),
                  "by": "Change normalisation across study",
                  "tool_version": _tool_version(),
                  "groups": {tg.group: {"reference": tg.ref, "kind": tg.kind,
                                        "from": tg.saved, "to": describe_choice(c)}
                             for tg, c in changes}}
        if "trials.json" in sib:
            obj = _read_json(sib["trials.json"])
            obj.setdefault("normalisation_changes", []).append(record)
            _write_json(sib["trials.json"], obj)
        _update_session(p.session_path, changes, record)
    except Exception:
        for path, data in before.items():
            try:
                _write_bytes(path, data)
            except Exception:                      # noqa: BLE001
                pass
        raise
    return len(paths)


def _tool_version():
    try:
        from .bids import TOOL_VERSION
        return TOOL_VERSION
    except Exception:                               # noqa: BLE001
        return ""


def _renormalise_trials(t: _Table, key_of, changes):
    """Rewrite the reference columns of the changed groups in ``t``, through
    the analysis's own reference_pool and apply_normalisation. Returns the
    indices of the rows changed."""
    rows, _err = _working_rows(t)
    col = {c: i for i, c in enumerate(t.header)}
    targets = {tg.group for tg, _c in changes}
    changed = set()
    for i, row in enumerate(rows):
        if key_of(row) in targets:
            changed.add(i)
            for c in NORM_COLS:
                if c in col:
                    row[col[c]] = None
    pool, _full = reference_pool(rows, col, key_of)
    apply_normalisation(
        rows, col, pool,
        {tg.group: tg.ref for tg, _c in changes},
        log_callback=lambda _m: None,
        key_of=key_of,
        method_map={tg.group: {"method": c[0], "tolerance": c[1]}
                    for tg, c in changes},
        label_map={tg.ref: tg.ref_label for tg, _c in changes if tg.ref_label})
    i_n = col["Reference_N"]
    n_float = _int_written_as_float(t, i_n, changed)
    for i in changed:
        for c in NORM_COLS:
            if c not in col:
                continue
            v = rows[i][col[c]]
            if c == "Reference_Type":
                cell = "" if v is None else str(v)
            elif c == "Reference_N":
                cell = ("" if v is None
                        else (f"{int(v)}.0" if n_float else str(int(v))))
            else:
                cell = _num(v)
            t.rows[i][col[c]] = cell
    return changed


def _int_written_as_float(t, ci, changed):
    """Whether Reference_N is written '5.0' or '5'. pandas writes '5.0' when
    any row of the column is blank, which it always is in practice: the
    reference's own trials are never normalised."""
    existing = [r[ci] for r in t.rows if r[ci].strip()]
    if existing:
        return any("." in c for c in existing)
    return True


_ID_COLS = ("File", "StimType", "Segment", "Condition")


def _update_selected(path, t: _Table):
    """Copy the new values into the column-narrowed copy, row for row."""
    s = _read_table(path)
    if len(s.rows) != len(t.rows):
        raise ValueError(f"{os.path.basename(path)} does not match its trials file")
    common = [n for n in _ID_COLS if n in s.header and n in t.header]
    if not common:
        raise ValueError(f"{os.path.basename(path)} has no columns to match rows by")
    for a, b in zip(s.rows, t.rows):
        if any(a[s.header.index(n)] != b[t.header.index(n)] for n in common):
            raise ValueError(f"{os.path.basename(path)} rows do not match its trials file")
    for c in NORM_COLS:
        si, ti = s.col(c), t.col(c)
        if si is None or ti is None:
            continue
        for a, b in zip(s.rows, t.rows):
            a[si] = b[ti]
    _write_bytes(path, _table_bytes(s))


def _update_summary(path, t: _Table, changed_rows):
    """Recompute the reference columns of every summary row a changed trial
    belongs to, over the trials the results keep, as the analysis does (both
    summaries take them over kept trials; they differ only in their counts)."""
    s = _read_table(path)
    ti = {c: t.col(c) for c in ("File", "StimType", "Stim_Label", "Outlier_Decision")}
    groups = {}
    for i, r in enumerate(t.rows):
        k = (r[ti["File"]], r[ti["StimType"]],
             r[ti["Stim_Label"]] if ti["Stim_Label"] is not None else "")
        groups.setdefault(k, []).append(i)
    si = {c: s.col(c) for c in ("File", "StimType", "Stim_Label")}
    if si["File"] is None or si["StimType"] is None:
        raise ValueError(f"{os.path.basename(path)} has no File/StimType columns")
    for srow in s.rows:
        k = (srow[si["File"]], srow[si["StimType"]],
             srow[si["Stim_Label"]] if si["Stim_Label"] is not None else "")
        members = groups.get(k, [])
        if not any(i in changed_rows for i in members):
            continue
        kept = [t.rows[i] for i in members
                if t.rows[i][ti["Outlier_Decision"]] not in EXCLUDED_DECISIONS]
        for scol, (tcol, stat) in SUMMARY_COLS.items():
            sc, tc = s.col(scol), t.col(tcol)
            if sc is None or tc is None:
                continue
            if stat == "first":
                vals = [r[tc] for r in kept if r[tc].strip()]
                srow[sc] = vals[0] if vals else ""
                continue
            # numpy, as the analysis does, so the last digit agrees too
            vals = [v for v in (_float(r[tc]) for r in kept) if v is not None]
            if stat == "mean":
                srow[sc] = _num(float(np.nanmean(vals))) if vals else ""
            else:
                srow[sc] = (_num(float(np.nanstd(vals, ddof=1)))
                            if len(vals) > 1 else "")
    _write_bytes(path, _table_bytes(s))


def _update_session(path, changes, record):
    """The new method in reference_method_map, wherever the session names
    the group's reference (top level, and each channel's own setup), and the
    record of the change."""
    obj = _read_json(path)
    places = [obj] + [cs for cs in (obj.get("chan_settings") or {}).values()
                      if isinstance(cs, dict)]
    for tg, (method, tol) in changes:
        spec = {"method": method, "tolerance": tol}
        hit = False
        for place in places:
            if str((place.get("reference_map") or {}).get(tg.group, "")) == tg.ref:
                if not isinstance(place.get("reference_method_map"), dict):
                    place["reference_method_map"] = {}
                place["reference_method_map"][tg.group] = dict(spec)
                hit = True
        if not hit:
            if not isinstance(obj.get("reference_method_map"), dict):
                obj["reference_method_map"] = {}
            obj["reference_method_map"][tg.group] = dict(spec)
    obj.setdefault("normalisation_changes", []).append(record)
    _write_json(path, obj)


def _addon_files(p: FilePlan):
    """Add-on outputs of a changed recording, computed from the old values."""
    from .results_layout import ADDON_DIR, family_for
    out = []
    for folder in (os.path.join(p.session_dir, "results", ADDON_DIR),
                   os.path.join(p.session_dir, "results")):
        if not os.path.isdir(_lp(folder)):
            continue
        for n in sorted(os.listdir(_lp(folder))):
            full = os.path.join(folder, n)
            if (n.startswith(p.prefix + "_") and os.path.isfile(_lp(full))
                    and family_for(n) == ADDON_DIR
                    and not n.endswith("_session.json")):
                out.append(full)
    return out


def group_tables(derivatives_root):
    """Second Level group tables (group_level_LME_ready.csv) built from this
    study's trial files: in the derivatives folder, a folder or two above it,
    or below it outside the participant folders. They hold the old values, so
    Second Level and its add-ons should be run again."""
    from .group import GROUP_FILE
    root = os.path.abspath(derivatives_root)
    found = set()
    for d in (root, os.path.dirname(root), os.path.dirname(os.path.dirname(root))):
        p = os.path.join(d, GROUP_FILE)
        if os.path.isfile(_lp(p)):
            found.add(p)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if not d.startswith(("_archive", "sub-"))
                       and d != "superseded_derivatives"]
        if GROUP_FILE in filenames:
            found.add(os.path.join(dirpath, GROUP_FILE))
    return sorted(found)
