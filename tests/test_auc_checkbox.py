"""Tab 1c "Compute AUC" decides whether AUC is measured and written.

The checkbox was only ever read by the Data Inspector, so trial and summary
files carried AUC whether it was ticked or not. It is meant to switch the AUC
analysis, and its saved results, on and off.
"""
import ast
import inspect
from dataclasses import fields
from pathlib import Path

from mep_cmap import pipeline
from mep_cmap.pipeline import PipelineConfig, run_pipeline

APP = Path(__file__).resolve().parents[1] / "mep_cmap" / "app.py"


def test_config_carries_the_setting_defaulting_on():
    f = {x.name: x for x in fields(PipelineConfig)}
    assert "enable_auc" in f and f["enable_auc"].default is True


def test_run_pipeline_accepts_it_and_hands_it_to_the_config():
    sig = inspect.signature(run_pipeline)
    assert sig.parameters["enable_auc"].default is True
    src = inspect.getsource(run_pipeline)
    assert "enable_auc=bool(enable_auc)" in src, (
        "run_pipeline takes enable_auc but never puts it on the config")


def _auc_blocks():
    """Source of each AUC block: from `auc_val = None` to its first measure."""
    src = inspect.getsource(pipeline)
    out, start = [], 0
    while True:
        i = src.find("auc_val = None", start)
        if i < 0:
            return out
        out.append(src[i:i + 900])
        start = i + 1


def test_every_auc_block_checks_the_setting_before_measuring():
    blocks = _auc_blocks()
    assert len(blocks) >= 2, "expected the per-trial and averaged AUC blocks"
    for b in blocks:
        gate = b.find('getattr(cfg, "enable_auc", True)')
        assert gate >= 0, "an AUC block measures area without checking the setting"
        first_measure = min(i for i in (b.find("compute_auc("), b.find("_np_trapz("))
                            if i >= 0)
        assert gate < first_measure, "the setting is checked after AUC is measured"


def test_the_worker_passes_it():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    worker = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_analysis_worker")
    kws = {kw.arg for n in ast.walk(worker) if isinstance(n, ast.Call)
           for kw in n.keywords
           if isinstance(n.func, ast.Name) and n.func.id == "run_pipeline"}
    assert "enable_auc" in kws, "the worker never passes the checkbox on"
