"""
mep_cmap.group
~~~~~~~~~~~~~~
Second Level (group) analysis without the interface.

Moved out of stage2.py, which keeps the window and its dialogues and calls
these, so the same group file can be built by the desktop and by the browser
build from one implementation. Nothing here changed in behaviour when it moved:
the desktop's outputs were fingerprinted before and after and are identical.
"""
import os
import re
import json
import pathlib

import numpy as np
import pandas as pd

from .results_layout import FAMILIES as _RL_FAMILIES
from .results_layout import sibling as _rl_sibling

# ─────────────────────────────────────────────────────────────────────────────
# Add-on sidecar join
# ─────────────────────────────────────────────────────────────────────────────
# Core first-level outputs sharing the session prefix, which must never be
# treated as add-on sidecars.
#
# Derived from the layout's own table of what this tool writes rather than
# listed by hand. The hand-written list had drifted: <prefix>_onset_methods.csv
# is five rows per trial, one per detection method, and joined as a sidecar it
# was de-duplicated down to whichever method came first, silently attaching one
# arbitrary method's latency to every trial and discarding the rest.
# <prefix>_averaged.csv had the same exposure. Deriving the list means a core
# output added to results_layout is excluded here the day it is written,
# instead of joining itself until someone notices.
#
# The two extras are not in FAMILIES: _trials_with_outliers.csv is the
# deprecated file older studies still carry, and _bootstrap.csv is not routed
# by family.
_S2_CORE_SUFFIXES = tuple(
    [f"_{_n}" for _n in _RL_FAMILIES if _n.endswith(".csv")]
    + ["_trials_with_outliers.csv", "_bootstrap.csv"]
)

#: Shipped demonstrations, not measurements. rectified_area exists to show an
#: add-on author the read-from-context / write-new-file shape, and it is
#: enabled exactly the way a real add-on is, so its numbers would otherwise
#: land in a manuscript's group table because someone clicked it once to see
#: what add-ons do. Excluded here rather than crippled at the source: it must
#: still emit correct join keys, because it is the file third-party add-ons are
#: copied from, and an author whose own copy is named for their own measurement
#: joins normally.
_S2_EXAMPLE_SUFFIXES = ("_rectified_area.csv",)

# A sidecar must carry these to be joinable per trial. Segment is 1-based and
# indexes segs_all, so it is stable even if a table is filtered or re-sorted.
# Condition joins alongside StimType: with conditions assigned, A·pre and
# A·post both decompose to StimType=A and both have a Segment 1, so joining on
# the pair alone would match an add-on's row for one condition against the
# core row for the other -- silently, and only for files where conditions were
# used. A file without conditions has an empty Condition throughout, which
# joins exactly as before.
_S2_JOIN_KEYS = ("StimType", "Segment")

#: Joined on as well when BOTH frames carry it. With conditions assigned, A·pre
#: and A·post both report StimType=A and both have a Segment 1, so joining on
#: the pair alone would match an add-on's row for one condition against the core
#: row for the other. Optional rather than required, because an add-on written
#: before conditions existed -- including any third-party one -- emits no such
#: column and must still join; and where no conditions were assigned there is
#: nothing to disambiguate. The case where its absence WOULD be wrong is
#: detected below rather than assumed away.
_S2_OPTIONAL_JOIN_KEYS = ("Condition",)


def _s2_core_prefix(base):
    """The session prefix a core trial file's sidecars are named after.

    Either core name yields the same prefix, because the add-on join is
    independent of which one the merge was built from.
    """
    for suf in ("_trials_selected.csv", "_trials.csv"):
        if base.endswith(suf):
            return base[: -len(suf)]
    return None


def _s2_addon_tag(fn, prefix):
    """The short name identifying an add-on, from its filename.

    ONE rule, used by both the picker and the join. If the picker derived
    names differently, it would offer add-ons that never join and hide ones
    that do -- a selection whose entries do not correspond to anything.
    """
    return fn[len(prefix) + 1:-4] if len(fn) > len(prefix) + 5 else "addon"


def _s2_is_addon_file(fn):
    """Whether a CSV sharing the session prefix is an add-on output.

    Core outputs and the shipped demonstration are excluded on exactly the
    same terms as in the join below.
    """
    if any(fn.endswith(suf) for suf in _S2_CORE_SUFFIXES):
        return False
    if any(fn.endswith(suf) for suf in _S2_EXAMPLE_SUFFIXES):
        return False
    return True


def _s2_discover_addons(rows):
    """{add-on tag: how many of these sessions have it}.

    Discovered from what is actually on disk rather than from a list of
    known add-ons: third-party add-ons are the normal case, and a picker that
    only offered the built-in ones would silently exclude exactly the outputs
    someone wrote themselves.

    The count is reported because add-ons need not be present in every
    session. Selecting one that only some sessions have is allowed -- it may
    be exactly what was intended -- but the analyst should be able to see it
    before choosing, since the missing rows arrive as NaN and are then
    indistinguishable from a measurement that failed.
    """
    from .results_layout import find_results, results_root_for

    counts = {}
    for row in rows:
        csv_path = row.get("_trials_csv", "")
        if not csv_path:
            continue
        prefix = _s2_core_prefix(os.path.basename(csv_path))
        if prefix is None:
            continue
        seen = set()
        try:
            found = find_results(results_root_for(csv_path), ".csv")
        except Exception:
            continue
        for path in found:
            fn = os.path.basename(path)
            if not fn.startswith(f"{prefix}_") or not _s2_is_addon_file(fn):
                continue
            seen.add(_s2_addon_tag(fn, prefix))
        for tag in seen:
            counts[tag] = counts.get(tag, 0) + 1
    return counts


def _s2_join_addon_sidecars(df, trials_csv_path, note, allowed=None):
    """Left-join any per-trial add-on outputs found under this session's results/.

    An add-on sidecar is any other CSV anywhere under the same results/ folder
    sharing the session prefix and carrying the (StimType, Segment) join keys —
    the columns an add-on emits so its per-trial rows can be matched back to
    core trials. Both the flat and the foldered layouts are searched.

    ``allowed`` is a set of add-on tags to join, or None for every one found.
    An EMPTY set therefore means "none", which is not the same as None and
    must not be collapsed into it.

    Purely additive: only columns absent from `df` are brought in, so an add-on
    can never overwrite a core measurement. Any sidecar that fails to load or
    join is skipped with a note; the group merge always proceeds.
    """
    from .results_layout import find_results, results_root_for

    base = os.path.basename(trials_csv_path)
    # Either core name, because the add-on join is independent of whether the
    # merge was built from the full trials.csv or its column-narrowed copy.
    # Without the second name a Selected run returned here immediately and
    # silently joined no add-on outputs at all -- the columns would simply not
    # be in the group file, with nothing said about it.
    prefix = _s2_core_prefix(base)
    if prefix is None:
        return df
    # Searched across the whole results tree, not just the folder the trials
    # file sits in. Add-ons write to results/add-ons/ while trials is in
    # results/trials/, so "beside the trials file" stopped being where the
    # sidecars are; a study written flat still has them in the root, and
    # find_results reads both and de-duplicates by name. report/ is excluded
    # there by folder, so a stacked report is never mistaken for a sidecar.
    res_root = results_root_for(trials_csv_path)

    keys = [k for k in _S2_JOIN_KEYS + _S2_OPTIONAL_JOIN_KEYS
            if k in df.columns]
    if len(keys) < len(_S2_JOIN_KEYS):
        return df
    if "File" in df.columns:
        keys = ["File"] + keys

    # Sorted by name after de-duplication, so the order sidecars are joined in
    # does not depend on which folder each happens to live in.
    _cands = [p for p in find_results(res_root, ".csv")
              if os.path.basename(p).startswith(f"{prefix}_")]
    for path in sorted(_cands, key=lambda p: os.path.basename(p)):
        fn = os.path.basename(path)
        if not _s2_is_addon_file(fn):
            continue
        # Not selected. Silent: the analyst chose this, and a note per
        # excluded add-on per session would bury the ones that mean something.
        if allowed is not None and _s2_addon_tag(fn, prefix) not in allowed:
            continue
        try:
            side = pd.read_csv(path)
        except Exception as e:
            note(f"{fn}: unreadable ({e})")
            continue
        # Silent by design, for now. Whether a sidecar was MEANT to join is not
        # inferable from its shape: variability writes six aggregate tables that
        # can never carry a Segment, and its jackknife has one row per trial
        # while being a leave-one-out statistic rather than a per-trial
        # measurement. Both a "missing key" note and a "one row per trial" test
        # fire on those, telling the user to re-run something that will never
        # change. The add-on knows; the joiner does not. See the open question
        # about declaring per-trial outputs in the add-on contract.
        if side.empty or not set(_S2_JOIN_KEYS).issubset(side.columns):
            continue

        use = [k for k in keys if k in side.columns]
        if not set(_S2_JOIN_KEYS).issubset(use):
            continue

        # Refuse rather than mis-join. If the core table distinguishes trials
        # only by Condition -- the same StimType and Segment appearing more than
        # once -- then a sidecar without that column cannot say which row it
        # describes, and a left join would silently attach one condition's
        # measurements to another's trial. Re-running the add-on produces the
        # column; guessing produces a plausible wrong number.
        if "Condition" in df.columns and "Condition" not in use:
            _amb = df.duplicated(subset=list(_S2_JOIN_KEYS), keep=False).any()
            if _amb:
                note(f"{fn}: this file has conditions assigned and the sidecar "
                     f"carries no Condition column, so its rows cannot be "
                     f"matched unambiguously — skipped.  Re-run the add-on.")
                continue

        # Already joined? Every non-key column present means this sidecar has
        # been merged into `df` on a previous pass. Skip it, otherwise its own
        # columns would collide with themselves and get namespaced twice.
        plain = [c for c in side.columns if c not in use]
        if plain and all(c in df.columns for c in plain):
            continue

        # Columns that clash with an existing name are NAMESPACED rather than
        # dropped. MEPFeatX, for example, emits its own 'Latency(ms)' computed
        # by a different algorithm than the core pipeline's; silently discarding
        # it would lose data, and silently overwriting would corrupt the core
        # measurement. It arrives as 'mepfeatx_Latency(ms)' instead.
        tag = _s2_addon_tag(fn, prefix)
        rename, new_cols = {}, []
        for c in side.columns:
            if c in use:
                continue
            target = c if c not in df.columns else f"{tag}_{c}"
            while target in df.columns or target in new_cols:
                target = f"{tag}_{target}"
            rename[c] = target
            new_cols.append(target)
        if not new_cols:
            continue

        # Merge on TEMPORARY normalised key columns. Coercing the real key
        # columns in place would rewrite core dtypes (e.g. 'Latency(ms)' holds
        # the string 'Not Detected' alongside floats), so the originals are left
        # exactly as read and the temp keys are dropped afterwards.
        def _norm(series, key):
            if key == "Segment":
                return pd.to_numeric(series, errors="coerce").astype("Int64")
            return series.astype(str).str.strip()

        tmp = [f"__s2join_{k}" for k in use]
        try:
            left  = df.copy()
            right = side.copy()
            for k, tk in zip(use, tmp):
                left[tk]  = _norm(left[k],  k)
                right[tk] = _norm(right[k], k)
            right = (right.rename(columns=rename)[new_cols + tmp]
                          .drop_duplicates(subset=tmp, keep="first"))

            # A sidecar whose keys don't actually line up would otherwise append
            # a block of all-NaN columns and look like it worked. Detect that and
            # skip loudly instead — a wrong File value is the usual cause.
            n_match = left[tmp].merge(right[tmp], on=tmp, how="inner").shape[0]
            if n_match == 0:
                note(f"{fn}: join keys matched no trials — skipped")
                continue

            merged = left.merge(right, on=tmp, how="left", validate="one_to_one")
            merged = merged.drop(columns=tmp)
        except Exception as e:
            note(f"{fn}: could not join ({e})")
            continue

        df = merged
        renamed = sum(1 for c, t in rename.items() if c != t)
        note(f"{fn}: +{len(new_cols)} column(s)"
             + (f" ({renamed} namespaced '{tag}_*' to avoid clashes)" if renamed else ""))

    return df

# ── Scanning a study for First Level outputs ─────────────────────────────────

def derivatives_dir(root_dir):
    """The derivatives folder of a study root, or the folder itself when it is one."""
    deriv_dir = os.path.join(root_dir, "derivatives")
    if not os.path.isdir(deriv_dir):
        # Try the folder itself as the derivatives root
        deriv_dir = root_dir
    return deriv_dir


def scan_sessions(root_dir):
    """One row per First Level output (*_trials.json sidecar) under the study."""
    deriv_dir = derivatives_dir(root_dir)
    found = []
    for dirpath, dirnames, filenames in os.walk(deriv_dir):
        for fn in filenames:
            if fn.endswith("_trials.json"):
                jpath = os.path.join(dirpath, fn)
                try:
                    with open(jpath, encoding="utf-8") as jf:
                        meta = json.load(jf)
                    # Fall back to parsing BIDS folder structure if metadata
                    # fields are blank (e.g. files processed before this fix)
                    _parts = pathlib.Path(dirpath).parts
                    _sub = next((p for p in _parts if p.startswith("sub-")), "")
                    _ses = next((p for p in _parts if p.startswith("ses-")), "")
                    # Several files can belong to one session (e.g. a
                    # 600-pulse protocol saved as six runs of 100 trials).
                    # Without a run discriminator they all collapse onto a
                    # single (participant_id, session) key and every row but
                    # one is silently dropped on rescan, so fall back to the
                    # filename's run- entity, then to the file stem.
                    _run = meta.get("run") or ""
                    if not _run:
                        _m = re.search(r"run-([A-Za-z0-9]+)", fn)
                        _run = _m.group(1) if _m else ""

                    # Limb and channel, so rows that differ can be told apart:
                    # a multi-channel run writes one set of derivatives per
                    # channel. Both come from the filename's BIDS entities, with
                    # the sidecar as a fallback.
                    _limb = meta.get("limb") or ""
                    if not _limb:
                        _m = re.search(r"limb-([A-Za-z0-9]+)", fn)
                        _limb = _m.group(1) if _m else ""
                    _chan = meta.get("channel") or ""
                    if not _chan:
                        _m = re.search(r"channel-([A-Za-z0-9]+)", fn)
                        _chan = _m.group(1) if _m else ""
                    found.append({
                        "include":        True,
                        "participant_id": meta.get("participant_id") or _sub,
                        "session":        meta.get("session")        or _ses,
                        "run":            _run,
                        "task":           meta.get("task",           ""),
                        "limb":           _limb,
                        "channel":        _chan,
                        "timepoint":      meta.get("timepoint",      ""),
                        "_json_path":     jpath,
                        "_trials_csv":    jpath.replace("_trials.json", "_trials.csv"),
                        # Resolved through the layout rather than by string
                        # surgery, so a flat-layout study finds its file.
                        "_trials_selected_csv": _rl_sibling(
                            jpath, "trials_selected.csv"),
                        # What this session SAID it selected (None: wrote no
                        # narrowed file, or predates the feature).
                        "_column_selection": meta.get("column_selection"),
                    })
                except Exception:
                    pass
    return found


def merge_rows(found, existing_rows, group_cols):
    """Merge a fresh scan with the table: known sessions keep their group
    assignments, new ones get empty group columns; sorted for display."""
    existing = {(r["participant_id"], r["session"], r.get("run", "")): r
                for r in existing_rows}
    merged = []
    for row in found:
        key = (row["participant_id"], row["session"], row.get("run", ""))
        if key in existing:
            # Keep existing group assignments, update metadata
            old = existing[key].copy()
            old.update({k: v for k, v in row.items()
                        if k not in group_cols})
            merged.append(old)
        else:
            # New row - add empty group columns
            for gc in group_cols:
                row[gc["name"]] = ""
            merged.append(row)

    # Sort by participant then session
    merged.sort(key=lambda r: (r["participant_id"], r["session"],
                               r.get("run", ""), r.get("limb", ""),
                               r.get("channel", "")))
    return merged


# ── Building the group file ──────────────────────────────────────────────────

def resolve_source(included, source):
    """Which trial file each session contributes: ``(key, message)``.

    ``key`` is "_trials_csv" or "_trials_selected_csv", or None when the
    trimmed file was asked for and cannot be honoured, with ``message`` naming
    the sessions at fault. Refused rather than fallen back or merged: a group
    file whose columns depend on which sessions were included silently changes
    the analysable variables, and an outer concat's NaN is indistinguishable
    from a measurement that failed. Compared on the recorded selection, not
    on CSV headers.
    """
    if (source or "Full") != "Trimmed":
        return "_trials_csv", ""

    missing, selections = [], {}
    for row in included:
        who = "/".join(filter(None, [row.get("participant_id", "?"),
                                     row.get("session", ""),
                                     row.get("run", ""),
                                     row.get("channel", "")]))
        path = row.get("_trials_selected_csv", "")
        if not path or not os.path.isfile(path):
            missing.append(who)
            continue
        sel = row.get("_column_selection")
        key = None if sel is None else tuple(sorted(sel))
        selections.setdefault(key, []).append(who)

    if missing:
        _shown = missing[:8]
        return None, (
            "These sessions have no trimmed trials file:\n\n"
            + "\n".join(_shown)
            + ("\n\u2026" if len(missing) > len(_shown) else "")
            + "\n\nRe-run First Level for them with the trimmed file on, "
              "or build from the Full trials file.")

    if len(selections) > 1:
        from .column_groups import GROUP_LABELS
        lines = []
        for key, whos in sorted(selections.items(),
                                key=lambda kv: (kv[0] is None, kv[0] or ())):
            if key is None:
                what = "no selection recorded"
            elif not key:
                what = "identifying columns only"
            else:
                what = ", ".join(GROUP_LABELS.get(k, k) for k in key)
            _shown = whos[:4]
            lines.append("  " + what + ":\n    "
                         + ", ".join(_shown)
                         + (", \u2026" if len(whos) > len(_shown) else ""))
        return None, (
            "These sessions did not select the same columns, so their "
            "rows cannot be stacked into one table:\n\n"
            + "\n".join(lines)
            + "\n\nRe-run the odd ones out with the same selection, "
              "or build from the Full trials file.")

    return "_trials_selected_csv", ""


def build_group_table(included, group_cols, src_key, include_addons=True,
                      addon_allow=None):
    """Stack the included sessions' trials with the study design columns.

    Returns ``(table, n_sessions, skipped, sidecar_notes)``; ``table`` is None
    when no session could be read.
    """
    group_col_names = [gc["name"] for gc in group_cols]
    all_frames = []
    skipped    = []
    sidecar_notes = []

    for row in included:
        csv_path = row.get(src_key, "")
        if not csv_path or not os.path.isfile(csv_path):
            skipped.append(row.get("participant_id", "?") + "/" +
                           row.get("session", "?"))
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            skipped.append(f"{row.get('participant_id','?')}: {e}")
            continue

        if df.empty:
            skipped.append(row.get("participant_id", "?") + " (empty CSV)")
            continue

        # Per-trial add-on outputs: additive only, and skipped entirely when
        # switched off, so an unreadable sidecar cannot fail a run that never
        # wanted it.
        if include_addons:
            _who = f"{row.get('participant_id','?')}/{row.get('session','?')}"
            df = _s2_join_addon_sidecars(
                df, csv_path,
                lambda m, w=_who: sidecar_notes.append(f"{w} {m}"),
                allowed=addon_allow)

        # Stim_Role from the Configure dialogue
        cfg = row.get("_config", {})
        df["Stim_Role"] = df["StimType"].map(
            lambda st: cfg.get(f"role_{st}", "None") if cfg else "None")

        # Design columns, in order: File, participant_id, [group cols],
        # session, task, timepoint, Limb, StimType, ... (inserted right to
        # left so index 0 stays File)
        for gc_name in reversed(group_col_names):
            df.insert(1, gc_name, row.get(gc_name, ""))
        df.insert(1, "participant_id", row.get("participant_id", ""))

        n_design = 2 + len(group_col_names)  # File + participant_id + group cols
        for i, col in enumerate(["session", "task", "timepoint"]):
            if col in df.columns:
                s = df.pop(col)
                df.insert(n_design + i, col, row.get(col, "") or s)
            else:
                df.insert(n_design + i, col, row.get(col, ""))

        if "Limb" in df.columns:
            limb = df.pop("Limb")
            df.insert(n_design + 3, "Limb", limb)

        all_frames.append(df)

    if not all_frames:
        return None, 0, skipped, sidecar_notes

    # Outer join, so sessions with different columns do not crash; missing
    # columns are filled with NaN.
    merged = pd.concat(all_frames, axis=0, ignore_index=True, sort=False)

    # Sort: participant -> session -> stim type -> segment
    sort_cols = [c for c in ["participant_id", "session", "StimType", "Segment"]
                 if c in merged.columns]
    if sort_cols:
        merged = merged.sort_values(sort_cols).reset_index(drop=True)
    return merged, len(all_frames), skipped, sidecar_notes


GROUP_FILE = "group_level_LME_ready.csv"


def write_group_table(table, deriv_dir):
    """Write the group file; returns its path. Errors propagate to the caller."""
    out_path = os.path.join(deriv_dir, GROUP_FILE)
    table.to_csv(out_path, index=False)
    return out_path


def summary_message(n_sessions, table, src_key, out_path, sidecar_notes,
                    include_addons, addon_allow, skipped):
    """The report shown when the group file has been written."""
    n_trials   = len(table)
    n_cols     = len(table.columns)
    msg = (f"Group analysis complete.\n\n"
           f"Sessions merged:  {n_sessions}\n"
           f"Total trials:     {n_trials}\n"
           f"Columns:          {n_cols}\n"
           f"Source:           "
           f"{'Trimmed trials file' if src_key == '_trials_selected_csv' else 'Full trials file'}\n\n"
           f"Saved to:\n{out_path}")
    if sidecar_notes:
        _shown = sidecar_notes[:8]
        msg += (f"\n\nAdd-on columns joined ({len(sidecar_notes)}):\n"
                + "\n".join(_shown)
                + ("\n\u2026" if len(sidecar_notes) > len(_shown) else ""))
    elif not include_addons:
        # Said explicitly, or "no add-on columns" is ambiguous between "none
        # were found" and "you turned them off".
        msg += "\n\nAdd-on columns: excluded."
    elif addon_allow is not None:
        msg += ("\n\nAdd-on columns: limited to "
                + (", ".join(sorted(addon_allow))
                   if addon_allow else "none")
                + ".")
    if skipped:
        msg += f"\n\nSkipped ({len(skipped)}):\n" + "\n".join(skipped)
    return msg


# ── The study design file (derivatives/study_design.json) ───────────────────

DESIGN_FILE = "study_design.json"


def design_dict(group_cols, group_vals, column_source, include_addons,
                addon_allow, rows):
    """What Save design writes."""
    return {
        "group_columns": group_cols,
        "group_values":  group_vals,
        # What the output table CONTAINS, not just how it is labelled: a study
        # rebuilt with a different column source or set of add-ons is a
        # different table.
        "column_source": column_source,
        "include_addons": bool(include_addons),
        # null means "whatever is present", deliberately not the same as a
        # list naming today's add-ons.
        "addon_allow": (None if addon_allow is None
                        else sorted(addon_allow)),
        "assignments": [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in rows
        ],
    }


def design_settings(design):
    """What Load design restores. A design saved before a setting existed
    restores as the defaults it was built under: Full columns, add-ons on,
    nothing excluded. "Selected", the option's earlier name, reads as Trimmed."""
    _src = design.get("column_source")
    if _src == "Selected":
        _src = "Trimmed"
    _allow = design.get("addon_allow")
    return {
        "group_columns": design.get("group_columns", []),
        "group_values":  design.get("group_values", {}),
        "column_source": _src if _src in ("Full", "Trimmed") else "Full",
        "include_addons": bool(design.get("include_addons", True)),
        "addon_allow": set(_allow) if isinstance(_allow, list) else None,
        "assignments": design.get("assignments", []),
    }
