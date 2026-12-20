"""
mep_cmap.renormalise_ui
~~~~~~~~~~~~~~~~~~~~~~~
File > Change normalisation across study...

The dialog for :mod:`renormalise`, which does the work: choose, for each kind
of reference in the study (TMS, custom, peripheral nerve), how its value is
summarised, and every recording whose saved results allow it is changed in
place, the old files archived beside the derivatives folder.

A mixin on the application, as ReprocessMixin is, because it needs the
application's derivatives folder, log and open recording.
"""
from __future__ import annotations

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import renormalise as RN
from .normalisation import REFERENCE_METHOD_LABELS, REFERENCE_METHODS

KEEP_LABEL = "Keep as analysed"

_KIND_TEXT = {
    RN.KIND_TMS: "TMS references",
    RN.KIND_CUSTOM: "Custom references",
    RN.KIND_PNS: "Peripheral-nerve references (M-waves)",
}


def _n(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


class RenormaliseMixin:
    """File > Change normalisation across study."""

    def renormalise_study(self):
        root = self._renormalise_root()
        if not root:
            return
        self.log(f"\n\U0001F4D0 Change normalisation across study: reading "
                 f"the saved results under {root}")
        try:
            from .preferences import prefs
            default_kind = (prefs.default_latency_key or (RN.KIND_TMS,))[0]
        except Exception:                           # noqa: BLE001
            default_kind = RN.KIND_TMS
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            plans = RN.scan(root, default_kind=default_kind)
        finally:
            self.root.config(cursor="")
        changeable = [p for p in plans if p.ok and p.targets]
        left_alone = [p for p in plans if not p.ok]
        for p in left_alone:
            self.log(f"   ⏭  {p.name}: {p.note}")
        if not changeable:
            self._renormalise_nothing(plans, left_alone)
            return
        choices = self._renormalise_dialog(plans, changeable, left_alone)
        if not choices:
            self.log("   Cancelled; nothing changed.")
            return
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            result = RN.apply(root, plans, choices, log=self.log)
        finally:
            self.root.config(cursor="")
        open_changed = self._renormalise_refresh_open(result, choices)
        self._renormalise_report(result, open_changed)

    # ── where ────────────────────────────────────────────────────────────────

    def _renormalise_root(self):
        """The study's derivatives folder: the one the re-run uses, or asked."""
        root = ""
        try:
            root = self._reprocess_derivatives_root()
        except Exception:                           # noqa: BLE001
            pass
        if not root or root == "." or not os.path.isdir(root):
            root = filedialog.askdirectory(
                parent=self.root,
                title="Choose the study's MEP-CMAP derivatives folder")
        return root or ""

    # ── nothing to do ────────────────────────────────────────────────────────

    def _renormalise_nothing(self, plans, left_alone):
        counts = {}
        for p in left_alone:
            counts[p.status] = counts.get(p.status, 0) + 1
        lines = [f"    {n}  {RN.STATUS_TEXT[s]}" for s, n in sorted(counts.items())]
        if not plans:
            msg = "No recording with saved results was found in this folder."
        elif not left_alone:
            msg = (f"None of the {len(plans)} recording(s) found has a "
                   f"normalised group, so there is nothing to change.")
        else:
            msg = ("No recording can be changed from its saved results:\n\n"
                   + "\n".join(lines)
                   + "\n\nThe log lists each file.")
        messagebox.showinfo("Change normalisation across study", msg,
                            parent=self.root)

    # ── the choice ───────────────────────────────────────────────────────────

    def _renormalise_dialog(self, plans, changeable, left_alone):
        """{kind: KEEP | (method, tolerance %)}, or None if cancelled."""
        summary = RN.summarise(plans)
        win = tk.Toplevel(self.root)
        win.title("Change normalisation across study")
        win.transient(self.root)
        result = {"choices": None}
        label_to_method = {REFERENCE_METHOD_LABELS[m]: m for m in REFERENCE_METHODS}
        rows = {}

        bar = tk.Frame(win)
        bar.pack(side="bottom", fill="x", padx=14, pady=(6, 12))

        head = (f"{_n(len(changeable), 'recording')} "
                f"{'has' if len(changeable) == 1 else 'have'} normalised groups "
                f"whose reference can be recomputed from their saved results. "
                f"Nothing is re-run and no recording is needed: each reference "
                f"is summarised again from the trials saved with it, removed "
                f"and excluded trials left out, and every value that depends "
                f"on it is rewritten.")
        tk.Label(win, justify="left", wraplength=680, text=head).pack(
            anchor="w", padx=14, pady=(12, 8))

        box = tk.LabelFrame(win, text="How each kind of reference is summarised")
        box.pack(fill="x", padx=14, pady=(0, 8))
        for r, kind in enumerate(k for k in RN.KINDS if k in summary):
            d = summary[kind]
            now = ", ".join(f"{m} ({n})" for m, n in sorted(d["saved"].items()))
            tk.Label(box, justify="left", anchor="w",
                     text=(f"{_KIND_TEXT[kind]}\n    "
                           f"{_n(d['groups'], 'normalised group')} in "
                           f"{_n(d['files'], 'recording')}; now: {now}")
                     ).grid(row=r, column=0, sticky="w", padx=8, pady=4)
            v_m = tk.StringVar(value=KEEP_LABEL)
            cb = ttk.Combobox(box, textvariable=v_m, state="readonly", width=18,
                              values=[KEEP_LABEL] + [REFERENCE_METHOD_LABELS[m]
                                                     for m in REFERENCE_METHODS])
            cb.grid(row=r, column=1, padx=6, sticky="w")
            v_t = tk.DoubleVar(value=10.0)
            sb = tk.Spinbox(box, from_=0, to=50, increment=1, width=5,
                            textvariable=v_t, state="disabled")
            sb.grid(row=r, column=2, padx=(6, 2), sticky="w")
            tk.Label(box, text="% plateau tolerance", fg="#666").grid(
                row=r, column=3, padx=(0, 8), sticky="w")

            def _sync(_e=None, v_m=v_m, sb=sb):
                sb.configure(state=("normal" if label_to_method.get(v_m.get())
                                    == "plateau" else "disabled"))
            cb.bind("<<ComboboxSelected>>", _sync)
            rows[kind] = (v_m, v_t)

        note = ("Rewritten in each changed recording: its trial table and "
                "selected-columns copy (reference type, value and N, and every "
                "normalised amplitude), both summaries (the same, with their "
                "means and SDs), and its saved session, so a re-run gives the "
                "same values. Each file is copied first to "
                "superseded_derivatives beside the derivatives folder.\n\n"
                "Amplitudes are saved to the nearest microvolt, so a new "
                "reference can differ from a full re-run by up to 0.0005 mV.\n\n"
                "Add-on outputs and Second Level group tables are not "
                "rewritten; they are listed afterwards, to run again.")
        tk.Label(win, justify="left", wraplength=680, fg="#444", text=note).pack(
            anchor="w", padx=14, pady=(0, 8))

        shown = [p for p in left_alone if p.status != RN.NO_NORMALISATION]
        if shown:
            tk.Label(win, justify="left", anchor="w",
                     text=f"Left alone ({len(shown)}), also in the log:"
                     ).pack(anchor="w", padx=14)
            frame = tk.Frame(win)
            frame.pack(fill="both", expand=True, padx=14, pady=(2, 0))
            scroll = tk.Scrollbar(frame)
            scroll.pack(side="right", fill="y")
            text = tk.Text(frame, height=7, width=72, wrap="word",
                           yscrollcommand=scroll.set)
            text.pack(side="left", fill="both", expand=True)
            scroll.config(command=text.yview)
            for p in shown:
                text.insert("end", f"{p.name}\n    {p.note}\n\n")
            text.config(state="disabled")

        def _choices():
            out = {}
            for kind, (v_m, v_t) in rows.items():
                method = label_to_method.get(v_m.get())
                if not method:
                    out[kind] = RN.KEEP
                    continue
                try:
                    tol = float(v_t.get())
                except (tk.TclError, TypeError, ValueError):
                    tol = None
                if method == "plateau" and (tol is None or not 0 <= tol <= 50):
                    messagebox.showerror(
                        "Plateau tolerance",
                        "The plateau tolerance is a percentage from 0 to 50.",
                        parent=win)
                    return None
                out[kind] = (method, tol if method == "plateau" else 10.0)
            return out

        def _go():
            choices = _choices()
            if choices is None:
                return
            n_groups = n_files = 0
            per_kind = {}
            for p in plans:
                ch = RN.changes_for(p, choices)
                if ch:
                    n_files += 1
                    n_groups += len(ch)
                for t, c in ch:
                    per_kind.setdefault(t.kind, {}).setdefault(
                        RN.describe_choice(c), 0)
                    per_kind[t.kind][RN.describe_choice(c)] += 1
            if not n_groups:
                messagebox.showinfo(
                    "Nothing to change",
                    "Every reference is already summarised the way chosen "
                    "(or set to Keep as analysed).", parent=win)
                return
            lines = [f"    {_KIND_TEXT[k]}: {_n(n, 'group')} to {m}"
                     for k, d in per_kind.items() for m, n in d.items()]
            if not messagebox.askyesno(
                    "Change normalisation across study",
                    f"Change {_n(n_groups, 'normalised group')} in "
                    f"{_n(n_files, 'recording')}?\n\n" + "\n".join(lines)
                    + "\n\nThe files as they are now are kept in "
                      "superseded_derivatives.", parent=win):
                return
            result["choices"] = choices
            win.destroy()

        tk.Button(bar, text="Cancel", width=12, command=win.destroy).pack(side="right")
        tk.Button(bar, text="Change…", width=16, command=_go).pack(
            side="right", padx=(0, 8))

        win.update_idletasks()
        max_h = int(self.root.winfo_screenheight() * 0.8)
        win.geometry(f"{max(720, win.winfo_reqwidth())}x"
                     f"{min(win.winfo_reqheight(), max_h)}")
        win.grab_set()
        self.root.wait_window(win)
        return result["choices"]

    # ── after ────────────────────────────────────────────────────────────────

    def _renormalise_refresh_open(self, result, choices):
        """Bring the recording open now into line with its changed session.

        The application rebuilds a session from what it holds whenever it
        saves, and tab 1a rebuilds the method map from its widgets when it is
        confirmed. Either would put the old method back over the new one, so
        both are changed as the session file was. True if it was changed."""
        try:
            open_sp = os.path.normcase(os.path.abspath(self.session_path()))
        except Exception:                           # noqa: BLE001
            return False
        hit = False
        for p in result.files:
            if (p.status != RN.CHANGED or os.path.normcase(
                    os.path.abspath(p.session_path)) != open_sp):
                continue
            hit = True
            for tg, (method, tol) in RN.changes_for(p, choices):
                spec = {"method": method, "tolerance": tol}
                if str((self.reference_map or {}).get(tg.group, "")) == tg.ref:
                    if not isinstance(self.reference_method_map, dict):
                        self.reference_method_map = {}
                    self.reference_method_map[tg.group] = dict(spec)
                    w = (getattr(self, "_lab_entry_method", None) or {}).get(tg.group)
                    if w:
                        v_meth, _cb, v_plat, plat_sb = w
                        try:
                            v_meth.set(REFERENCE_METHOD_LABELS[method])
                            v_plat.set(tol)
                            plat_sb.configure(state=("normal" if method == "plateau"
                                                     else "disabled"))
                        except tk.TclError:
                            pass
                for cs in (getattr(self, "_chan_settings", None) or {}).values():
                    if (isinstance(cs, dict) and str(
                            (cs.get("reference_map") or {}).get(tg.group, "")) == tg.ref):
                        if not isinstance(cs.get("reference_method_map"), dict):
                            cs["reference_method_map"] = {}
                        cs["reference_method_map"][tg.group] = dict(spec)
        if hit:
            try:
                self._normalisation_changes = list(
                    RN._read_json(open_sp).get("normalisation_changes") or [])
            except Exception:                       # noqa: BLE001
                pass
        return hit

    def _renormalise_report(self, result, open_changed):
        changed = result.count(RN.CHANGED)
        failed = [p for p in result.files if p.status == RN.FAILED]
        lines = [f"Changed {_n(changed, 'recording')}."]
        if failed:
            lines.append(f"{_n(len(failed), 'recording')} failed and "
                         f"{'was' if len(failed) == 1 else 'were'} put back as "
                         f"{'it was' if len(failed) == 1 else 'they were'} "
                         f"(see the log).")
        if result.archive_root:
            lines.append(f"\nThe files as they were: {result.archive_root}")
            self.log(f"   Archived: {result.archive_root} (manifest: "
                     f"{os.path.basename(result.manifest)})")
        if result.stale_addon_files:
            lines.append(f"\n{_n(len(result.stale_addon_files), 'add-on output')} "
                         f"of the changed recordings "
                         f"{'was' if len(result.stale_addon_files) == 1 else 'were'} "
                         f"made from the old values: run those add-ons again.")
            for f in result.stale_addon_files:
                self.log(f"   ⚠️  made from the old values: {f}")
        if result.group_tables:
            lines.append(f"\n{_n(len(result.group_tables), 'Second Level group table')} "
                         f"{'holds' if len(result.group_tables) == 1 else 'hold'} "
                         f"the old values: run Second Level, and its add-ons, again.")
            for f in result.group_tables:
                self.log(f"   ⚠️  group table with the old values: {f}")
        if open_changed:
            lines.append("\nThe recording open now was among those changed; "
                         "tab 1a shows its new method.")
        self.log(f"   Done: {changed} changed, {len(failed)} failed.")
        (messagebox.showwarning if failed else messagebox.showinfo)(
            "Change normalisation across study", "\n".join(lines),
            parent=self.root)
