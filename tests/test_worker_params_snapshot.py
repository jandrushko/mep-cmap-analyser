"""Every setting the analysis worker reads must be put in its snapshot.

_analysis_worker reads settings with params.get(key, default). A key that
_snapshot_analysis_params never sets is not an error: the default is used,
silently, whatever the analyst chose on screen. That is how the seven
silent-period settings and "Generate individual plots" stopped reaching the
analysis while the Data Inspector, which reads the widgets directly, showed
the chosen values. This compares the two by parsing app.py.
"""
import ast
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "mep_cmap" / "app.py"

# Read by the worker but legitimately not snapshot keys.
_NOT_FROM_SNAPSHOT = {
    # set by the batch re-runner / BIDS paths, absent on an ordinary run
    "bids_prefix_override",
}


def _function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in app.py")


def _snapshot_keys(fn):
    for node in ast.walk(fn):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "params"
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "dict"):
            return {kw.arg for kw in node.value.keywords if kw.arg}
    raise AssertionError("`params = dict(...)` not found in the snapshot")


def _worker_reads(fn):
    keys = set()
    for node in ast.walk(fn):
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id == "params"
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)):
            keys.add(node.slice.value)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "params"
                and node.args and isinstance(node.args[0], ast.Constant)):
            keys.add(node.args[0].value)
    return keys


def _detection_pref_keys():
    from mep_cmap.detection.defaults import prefs_detection_snapshot
    from mep_cmap.preferences import prefs
    return set(prefs_detection_snapshot(prefs))


def test_worker_reads_only_snapshotted_settings():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    snap = _snapshot_keys(_function(tree, "_snapshot_analysis_params"))
    reads = _worker_reads(_function(tree, "_analysis_worker"))
    missing = sorted(reads - snap - _detection_pref_keys() - _NOT_FROM_SNAPSHOT)
    assert not missing, (
        "The analysis worker reads these settings but the snapshot never "
        f"sets them, so the analysis silently uses defaults: {missing}")


def test_silent_period_settings_reach_the_analysis():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    snap = _snapshot_keys(_function(tree, "_snapshot_analysis_params"))
    assert {"csp_search_end_ms", "csp_min_silence_ms", "csp_min_return_ms",
            "csp_criterion", "csp_significance", "csp_n_boot",
            "csp_max_mep_offset_ms", "csp_types",
            "generate_individual_plots", "enable_auc"} <= snap
