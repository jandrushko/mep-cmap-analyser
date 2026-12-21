"""The analysis core must import without Tkinter.

The browser build runs mep_cmap under Pyodide, which has no Tk, and it
pulls the core straight from this repository at a release tag. If a
non-GUI module starts importing tkinter (directly, or through compat or
another shared helper), the web version breaks silently at its next
build. This test makes that visible on the desktop side first.

Runs in a subprocess so blocking tkinter cannot leak into other tests.
"""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Interface modules. These may import tkinter; everything else may not.
GUI_MODULES = {
    "app", "bidsify_dialog", "bidsify_tab", "conditions_tab",
    "event_source_dialog", "filter_preview", "format_wizard", "inspector",
    "overlay", "preview", "renormalise_ui", "reprocess_ui", "stage2",
    "study_update_ui",
    "stim_params_dialog", "tk_compat", "tooltips",
}

_PROBE = textwrap.dedent("""
    import sys, json, importlib, pkgutil
    sys.modules["tkinter"] = None
    sys.modules["tkinter.ttk"] = None
    import mep_cmap
    failed = {}
    for m in pkgutil.iter_modules(mep_cmap.__path__):
        try:
            importlib.import_module("mep_cmap." + m.name)
        except Exception as e:
            failed[m.name] = type(e).__name__ + ": " + str(e)[:200]
    print(json.dumps(failed))
""")


def test_core_modules_import_without_tkinter():
    out = subprocess.run(
        [sys.executable, "-c", _PROBE], cwd=ROOT,
        capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    failed = json.loads(out.stdout.strip().splitlines()[-1])
    core_failures = {k: v for k, v in failed.items() if k not in GUI_MODULES}
    assert not core_failures, (
        "Non-GUI modules must import without tkinter (the browser build "
        f"depends on it): {core_failures}"
    )
