"""Every setting a session saves must be read back when it is loaded.

_session_payload wrote the epoch window as pre_ms/post_ms while
_apply_loaded_session read pre_time/post_time, found nothing, and fell back
to 20/400. Nothing failed: restored sessions and batch re-runs simply used a
different window from the one the analyst saved. This compares the two
functions' keys by parsing app.py, so a key renamed on one side only is
caught here rather than in someone's results.
"""
import ast
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "mep_cmap" / "app.py"


def _function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in app.py")


def _saved_setting_keys(fn):
    """Keys of the dict literal assigned to ``s`` in _session_payload."""
    for node in ast.walk(fn):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "s"
                and isinstance(node.value, ast.Dict)):
            return {k.value for k in node.value.keys
                    if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    raise AssertionError("settings dict `s = {...}` not found")


def _read_setting_keys(fn):
    """String keys read from ``s`` via _b/_i/_f/_s(...) or s.get(...)."""
    keys = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        first = node.args[0]
        if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
            continue
        f = node.func
        if isinstance(f, ast.Name) and f.id in {"_b", "_i", "_f", "_s"}:
            keys.add(first.value)
        elif (isinstance(f, ast.Attribute) and f.attr == "get"
              and isinstance(f.value, ast.Name) and f.value.id == "s"):
            keys.add(first.value)
    return keys


def test_every_saved_setting_is_restored():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    saved = _saved_setting_keys(_function(tree, "_session_payload"))
    read = _read_setting_keys(_function(tree, "_apply_loaded_session"))
    missing = sorted(saved - read)
    assert not missing, (
        "These settings are written to the session but never read back, so "
        f"loading a session silently replaces them with defaults: {missing}")


def test_the_epoch_window_is_among_them():
    # The case that started it, asserted directly so the test above cannot
    # pass by both sides losing the key.
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    saved = _saved_setting_keys(_function(tree, "_session_payload"))
    read = _read_setting_keys(_function(tree, "_apply_loaded_session"))
    assert {"pre_ms", "post_ms"} <= saved & read
