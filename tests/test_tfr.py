"""The filter preview's time-frequency maths lives in the core (mep_cmap.tfr).

Moved from nested functions inside the desktop's filter-preview window so the
browser edition shows the same view from the same code. Before the move, its
power was compared with the window's own functions (both methods, scale
normalisation, linear and log axes, two sampling rates): identical.
"""
import builtins
import importlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_core_imports_without_tkinter(monkeypatch):
    real = builtins.__import__

    def guard(name, *a, **k):
        if name == "tkinter" or name.startswith("tkinter."):
            raise ImportError("tkinter blocked")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", guard)
    sys.modules.pop("mep_cmap.tfr", None)
    importlib.import_module("mep_cmap.tfr")


def test_the_window_delegates():
    src = (ROOT / "mep_cmap" / "filter_preview.py").read_text(encoding="utf-8")
    assert "from . import tfr as _tfr" in src
    for gone in ("def _morlet_kernel", "def _build_kernel_cache", "def _morlet_tfr_fast"):
        assert gone not in src, f"the window has its own copy again: {gone}"


def test_a_burst_is_found_at_its_frequency():
    from mep_cmap import tfr
    fs, pre, post = 5000.0, 100.0, 300.0
    n = int((pre + post) * fs / 1000)
    t = np.arange(n) / fs * 1000 - pre
    rng = np.random.default_rng(1)
    segs = [rng.normal(0, 0.05, n) + np.where((t > 10) & (t < 60), np.sin(2 * np.pi * 120 * t / 1000), 0)
            for _ in range(5)]
    freqs = tfr.frequencies(10, 1000, fs / 2, False)
    P, note = tfr.power(segs, fs, freqs, "eeglab", fixed_ms=40.0)
    assert note is None and P.shape == (100, n)
    P, unit = tfr.baseline(P, tfr.time_axis(pre, post, n), pre, True)
    assert unit == "dB"
    _m, peak, _com = tfr.marginal(P, tfr.time_axis(pre, post, n), freqs, 2.0, 80.0, post)
    assert abs(peak - 120) < 15


def test_one_trial_names_itself():
    from mep_cmap import tfr
    segs = [np.random.default_rng(i).normal(size=500) for i in range(3)]
    _P, note = tfr.power(segs, 5000.0, tfr.frequencies(10, 500, 2500, True), "cycles", average=False, trial=7)
    assert note == "Trial 3/3"
