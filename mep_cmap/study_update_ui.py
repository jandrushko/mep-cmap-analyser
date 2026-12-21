"""
mep_cmap.study_update_ui
~~~~~~~~~~~~~~~~~~~~~~~~
File > Bring study up to date: the batch re-run, for a study whose outputs are
behind -- an older analyser, an older detector, or settings the analyst now
wants applied to every recording.

The decisions are in mep_cmap.study_update (pure, tested there), and the
steps that carry them out are in mep_cmap.study_update_run, which the browser
edition runs too. What is left here is the desktop's part: the question, and
applying those steps to the session the main window has loaded. The re-run is
the batch re-runner's (reprocess_ui): this adds the question in front of it
and four hooks inside it --

* before each recording runs: keep a copy of its results and session, impose
  the chosen settings, drop the markers that can no longer be trusted;
* during it: save the peak markers the pipeline moved, and do not stop for a
  trial newly flagged as an outlier that has no saved decision;
* after it: say what changed, recording by recording, and why a recording
  needs a look even when no value moved.

Settings are taken from the main window as it stands. That is where they are
already set, explained and previewed; a second set of controls here would
only be a second place for them to disagree.
"""

from __future__ import annotations

import os
import tkinter as tk
from tkinter import messagebox

from . import reprocess as R
from . import reprocess_currency as CU
from . import study_update as SU
from . import study_update_run as SUR


def _versions():
    from .bids import TOOL_VERSION
    from .detection import DETECTION_VERSION
    return TOOL_VERSION, DETECTION_VERSION


def _n(n, word, plural=None):
    return f"{n} {word if n == 1 else (plural or word + 's')}"


class StudyUpdateMixin:
    """Re-run a study under a newer analyser or new settings."""

    # ── entry point ──────────────────────────────────────────────────────────

    def update_study(self):
        if getattr(self, "_dataset", None) is None:
            messagebox.showwarning(
                "No study open",
                "Open a study folder first. The update works from the saved "
                "session beside each recording.", parent=self.root)
            return
        if getattr(self, "_analysis_running", False):
            messagebox.showwarning(
                "Analysis in progress",
                "Wait for the current analysis to finish.", parent=self.root)
            return
        plans = self._reprocess_plan_all(None)
        if not plans:
            messagebox.showinfo(
                "Nothing to update",
                "No saved sessions were found for the files in this study.",
                parent=self.root)
            return
        plans = self._reprocess_answer_conflicts(plans)
        runnable = [(k, p) for k, p in plans.items()
                    if p["status"] in (R.OK, R.REPAIRED)]
        survey = self._study_update_survey(plans)
        choice = self._study_update_dialog(plans, runnable, survey)
        if not choice or not choice["run"]:
            return
        tool, det = _versions()
        self._study_update = SUR.StudyUpdate(
            targets=choice["targets"], groups=choice["groups"],
            survey=survey, tool_version=tool, detection_version=det)
        self._reprocess_archive_after = choice["archive"]
        self.log(f"\n⬆️  Bringing {_n(len(choice['run']), 'recording')} "
                 f"up to date."
                 + (" Settings imposed: "
                    + ", ".join(SU.group_label(g) for g in choice["groups"])
                    if choice["groups"] else ""))
        self._reprocess_execute(choice["run"])

    # ── what each recording was made with ────────────────────────────────────

    def _study_update_survey(self, plans):
        """{file_id: {"versions", "behind"}} for every planned recording."""
        try:
            records = self._reprocess_currency_records()
        except Exception:                             # noqa: BLE001
            records = []
        behind = set(CU.keys_needing_rerun(records))
        out = {}
        for key in plans:
            fe = self._dataset.get_file(key)
            out[key] = {"versions": self._study_update_versions(fe),
                        "behind": key in behind,
                        "recorded": SUR.recorded_detection(
                            getattr(fe, "derivatives_json", "") or "")
                        if fe is not None else {}}
        return out

    def _study_update_versions(self, fe):
        """The versions this recording's outputs were made with (the oldest
        channel's when several were analysed)."""
        if fe is None:
            return SU.output_versions()
        return SUR.recording_versions(getattr(fe, "derivatives_json", "") or "",
                                      _versions()[1])

    def _study_update_targets(self, groups):
        """The main window's current value of every setting in *groups*."""
        from .preferences import prefs
        return SUR.targets_from(
            lambda key: getattr(self, SU.var_name(key)).get(), groups,
            SUR.current_detection(prefs))

    def _study_update_plan(self, key, plan, survey, targets):
        tool, det = _versions()
        return SUR.plan_for(plan.get("session") or {}, targets,
                            survey.get(key), tool_version=tool,
                            detection_version=det)

    # ── the question ─────────────────────────────────────────────────────────

    def _study_update_dialog(self, plans, runnable, survey):
        """Choose settings and scope. Returns a choice dict, or None."""
        tool, det = _versions()
        refused = [(k, p) for k, p in plans.items() if p["status"] == R.SKIP]
        for key, plan in refused:
            self.log(f"   ⏭  {self._reprocess_name(key)}: "
                     + " ".join(plan.get("notes") or []))

        win = tk.Toplevel(self.root)
        win.title("Bring study up to date")
        win.transient(self.root)
        result = {"choice": None}
        ticks = {gid: tk.BooleanVar(value=False) for gid in SU.GROUP_IDS}
        scope = tk.StringVar(value="outdated")
        archive_var = tk.BooleanVar(value=False)

        bar = tk.Frame(win)
        bar.pack(side="bottom", fill="x", padx=14, pady=(6, 12))
        go_btn = tk.Button(bar, width=22)

        # Everything above the buttons scrolls. Five settings groups, the
        # scope, the notes and the refusal list do not fit a small display,
        # and a dialogue cut off at the bottom hides the very options it is
        # asking about.
        outer = tk.Frame(win)
        outer.pack(side="top", fill="both", expand=True)
        canvas = tk.Canvas(outer, highlightthickness=0, borderwidth=0)
        vbar = tk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vbar.set)
        vbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        body = tk.Frame(canvas)
        canvas.create_window((0, 0), window=body, anchor="nw")
        def _fit(_e=None):
            # Re-measured whenever the body changes size. Measured once, up
            # front, it read short in the application, whose fonts settle
            # after the first layout, and the bottom of the body was cut off.
            room = (int(win.winfo_screenheight() * 0.85)
                    - bar.winfo_reqheight() - 24)
            canvas.configure(scrollregion=canvas.bbox("all"),
                             width=body.winfo_reqwidth(),
                             height=min(body.winfo_reqheight(), room))

        body.bind("<Configure>", _fit)
        canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(
            -1 if e.delta > 0 else 1, "units"))
        body.bind("<MouseWheel>", lambda e: canvas.yview_scroll(
            -1 if e.delta > 0 else 1, "units"))

        head = SUR.heading(survey, [k for k, _p in runnable],
                           tool_version=tool, detection_version=det)
        tk.Label(body, justify="left", wraplength=660, text=head).pack(
            anchor="w", padx=14, pady=(12, 8))

        box = tk.LabelFrame(body,
                            text="Apply these settings to every recording")
        box.pack(fill="x", padx=14, pady=(0, 8))
        tk.Label(box, fg="#555", justify="left", wraplength=640,
                 text=("The values are the ones set in the main window now. "
                       "Change them there first, then tick a group here to "
                       "impose it. Unticked groups keep each recording's "
                       "own values.")).grid(row=0, column=0, columnspan=2,
                                            sticky="w", padx=8, pady=(4, 4))

        detail_vars = {}
        for r, (gid, label, _keys, _moves) in enumerate(SU.GROUPS, start=1):
            tk.Checkbutton(box, variable=ticks[gid], text=label,
                           command=lambda: _refresh()).grid(
                row=r, column=0, sticky="nw", padx=(8, 4), pady=1)
            detail_vars[gid] = tk.StringVar()
            tk.Label(box, textvariable=detail_vars[gid], fg="#666",
                     justify="left", anchor="w", wraplength=440).grid(
                row=r, column=1, sticky="w", padx=(0, 8), pady=1)

        sbox = tk.LabelFrame(body, text="Which recordings")
        sbox.pack(fill="x", padx=14, pady=(0, 8))
        rb_out = tk.Radiobutton(sbox, variable=scope, value="outdated",
                                justify="left", command=lambda: _refresh())
        rb_out.pack(anchor="w", padx=8, pady=2)
        tk.Radiobutton(sbox, variable=scope, value="all", justify="left",
                       command=lambda: _refresh(),
                       text=(f"Every recording  —  "
                             f"{_n(len(runnable), 'recording')}\n"
                             f"    For a change to how a value is computed "
                             f"that adds no column.")
                       ).pack(anchor="w", padx=8, pady=2)
        tk.Checkbutton(sbox, variable=archive_var, justify="left",
                       text=("Archive superseded outputs when the run "
                             "finishes")).pack(anchor="w", padx=8, pady=(2, 6))

        note = tk.Label(
            body, justify="left", wraplength=660, fg="#444",
            text=("Before a recording is re-run, its results and session are "
                  "copied to superseded_derivatives/ beside the derivatives "
                  "folder. When filtering, a window or detection settings "
                  "change, or the detector is newer, automatic markers are "
                  "detected again. Markers you placed by hand are kept; "
                  "hand-placed peak markers move to the new signal's peak "
                  f"within {SU.SNAP_RADIUS} samples when the filtering "
                  f"changes. A recording whose values change, or that needs "
                  f"a decision, is marked for review."))
        note.pack(anchor="w", padx=14, pady=(0, 8))

        if refused:
            tk.Label(body, justify="left", anchor="w",
                     text=f"Left alone ({len(refused)}), also in the log:"
                     ).pack(anchor="w", padx=14)
            frame = tk.Frame(body)
            frame.pack(fill="both", expand=True, padx=14, pady=(2, 0))
            scroll = tk.Scrollbar(frame)
            scroll.pack(side="right", fill="y")
            text = tk.Text(frame, height=5, width=80, wrap="word",
                           yscrollcommand=scroll.set)
            text.pack(side="left", fill="both", expand=True)
            scroll.config(command=text.yview)
            for key, plan in refused:
                text.insert("end", f"{self._reprocess_name(key)}\n    "
                                   + " ".join(plan.get("notes") or [])
                                   + "\n\n")
            text.config(state="disabled")

        state = {}
        sessions = {k: (p.get("session") or {}) for k, p in runnable}
        # Read once: the main window cannot change while this is open.
        per_group = {gid: self._study_update_targets([gid])
                     for gid in SU.GROUP_IDS}

        def _refresh():
            groups = [g for g in SU.GROUP_IDS if ticks[g].get()]
            shown = SUR.preview(sessions, survey, per_group, groups,
                                tool_version=tool, detection_version=det)
            targets = shown["targets"]
            for gid, text in shown["details"].items():
                detail_vars[gid].set(text)
            late = set(shown["outdated"])
            outdated = [(k, p) for k, p in runnable if k in late]
            rb_out.config(
                state=("normal" if outdated else "disabled"),
                text=(f"Only what is out of date  —  "
                      f"{_n(len(outdated), 'recording')}\n"
                      f"    Made with an older version or detector, missing "
                      f"columns, or differing\n    in a ticked group."))
            if not outdated and scope.get() == "outdated":
                scope.set("all")
            run = outdated if scope.get() == "outdated" else runnable
            go_btn.config(text=f"Update {_n(len(run), 'recording')}",
                          state=("normal" if run else "disabled"))
            state.update(groups=groups, targets=targets, run=run)

        def _go():
            _refresh()
            if not state["run"]:
                return
            result["choice"] = {"run": state["run"],
                                "groups": state["groups"],
                                "targets": state["targets"],
                                "archive": bool(archive_var.get())}
            win.destroy()

        go_btn.config(command=_go)
        tk.Button(bar, text="Cancel", width=12,
                  command=win.destroy).pack(side="right")
        go_btn.pack(side="right", padx=(0, 8))
        _refresh()

        # The window follows the canvas, which _fit sizes to the content and
        # never taller than most of the screen: past that the body scrolls and
        # the buttons stay where they are.
        win.update_idletasks()
        _fit()
        win.grab_set()
        self.root.wait_window(win)
        return result["choice"]

    # ── during the run ───────────────────────────────────────────────────────

    def _study_update_prepare(self, file_id, plan):
        """Called by _reprocess_load once the session is restored."""
        upd = getattr(self, "_study_update", None)
        if not upd:
            return
        fe = self._dataset.get_file(file_id)
        rec = upd.start(file_id, plan.get("session") or {},
                        backup=self._study_update_backup(fe, upd.stamp))

        # The steps RecordingUpdate.prepare_session takes on a saved session,
        # applied to the one the main window has loaded.
        for key, now in rec.settings.items():
            var = getattr(self, SU.var_name(key), None)
            if var is not None and hasattr(var, "set"):
                var.set(now)
        maps = list((getattr(self, "_chan_segment_meta", None) or {}).values())
        maps.append(getattr(self, "segments_metadata", None))
        rec.drop_markers(maps)
        self._study_update_resnap = rec.resnap_radius
        # The same dict is saved with the session and counted into during the
        # run, so the autosave after the run records the final counts.
        if not isinstance(getattr(self, "_processing_updates", None), list):
            self._processing_updates = []
        self._processing_updates.append(rec.history)

        text = rec.describe()
        if text:
            self.log("      " + text)

    def _study_update_backup(self, fe, stamp):
        """Copy this recording's results and session aside. Returns the folder."""
        if fe is None:
            return None
        return SUR.keep_copies(
            getattr(fe, "derivatives_json", "") or "",
            self._reprocess_derivatives_root(), stamp,
            warn=lambda msg: self.log(f"   ⚠️  {msg}"))

    def _study_update_file(self):
        """The RecordingUpdate running now, or None outside an update."""
        upd = getattr(self, "_study_update", None)
        return upd.recording() if upd else None

    def _study_update_note_undecided(self, ch, unmatched):
        """Keep newly flagged trials for now and remember they are undecided.

        Called on the worker thread by _review_outliers_cb. Returns the trials
        to keep, which is all of them.
        """
        rec = self._study_update_file()
        if rec is None:
            return list(unmatched or [])
        kept, msg = rec.keep_undecided(ch, unmatched)
        if msg:
            self.msg_q.put(("log", f"   ⚠️  {msg}"))
        return kept

    def _study_update_strip_undecided(self, ch, decisions):
        """The run's outlier decisions without the ones nobody made."""
        rec = self._study_update_file()
        return decisions if rec is None else rec.strip_undecided(ch, decisions)

    def _study_update_save_markers(self, ch, outcome):
        """Write the pipeline's moved peak markers back into the session."""
        rec = self._study_update_file()
        if rec is None:
            return
        try:
            ch = int(ch)
        except (TypeError, ValueError):
            pass
        maps = [(getattr(self, "_chan_segment_meta", None) or {}).get(ch)]
        if ch == getattr(self, "channel_idx", None):
            maps.append(getattr(self, "segments_metadata", None))
        for msg in rec.save_markers(outcome, maps):
            self.msg_q.put(("log", f"   ⚠️  {msg}"))

    def _study_update_review(self, file_id, changes):
        """Add the update's own reasons for a review to the comparison."""
        upd = getattr(self, "_study_update", None)
        rec = upd.recording(file_id) if upd else None
        return changes if rec is None else rec.review(changes)

    # ── afterwards ───────────────────────────────────────────────────────────

    def _study_update_finish(self, upd, results):
        """Write the update report. Returns text for the closing summary."""
        self._study_update_resnap = 0
        rows = upd.report_rows(self._reprocess_name, results)
        if not rows:
            return ""
        root = (self.derivatives_path.get().strip()
                or os.path.dirname(self._dataset.json_path or "") or ".")
        try:
            path = upd.write_report(root, rows)
        except Exception as exc:                      # noqa: BLE001 — reported
            self.log(f"   ⚠️  Could not write the update report: {exc}")
            path = None
        return upd.summary(rows, path)
