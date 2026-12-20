"""
Reference value choice, Reference_Type format and the figures folder (Dec 2026).

A colleague's check of a summary file found three things.

* Normalised PTP did not match Mean_PTP / Baseline mean. The reference was
  compute_mmax's plateau mean (the trials within 10% of the largest), which
  suits an M-wave recruitment curve and not a TMS test pulse. The reference
  value is now chosen per normalised group: mean, median or plateau mean, the
  tolerance applying to the plateau only. Groups with no choice saved keep the
  plateau rule, so saved sessions reproduce their results.
* Reference_Type read "+_plateau_mean", which Excel parses as a formula and
  shows as #NAME?. It is now method first: "plateau_mean of Baseline (+)".
* figures/ showed removed and excluded trials. Its traces are now the trials
  the results keep, and stale figures are cleared before any are written.

Reference_Mean(mV) became Reference_Value(mV), since a median under "Mean"
would misdescribe it; tab 1d still reads files written before the rename.
"""

import os
import pathlib

import numpy as np
import pandas as pd
import pytest

from mep_cmap.pipeline import (LAT_COLS, clean_trace_stats,
                               clear_stale_figures, reference_pool)
from mep_cmap import normalisation as N

COL = {c: i for i, c in enumerate(LAT_COLS)}
PKG = pathlib.Path(__file__).resolve().parents[1] / "mep_cmap"

# The baseline from the colleague's file, in shape: a variable MEP sample
# whose top few trials sit well above its mean.
BASELINE = [0.10, 0.12, 0.14, 0.15, 0.16, 0.18, 0.20, 0.30, 0.31, 0.32]


def _row(stim, ptp, rms=0.001, label=""):
    r = [None] * len(LAT_COLS)
    r[COL["StimType"]] = stim
    r[COL["Stim_Label"]] = label
    r[COL["PTP(mV)"]] = ptp
    r[COL["PreStimRMS"]] = round(rms, 4)          # as the pipeline writes it
    r[COL["PTP_per_PreStimRMS"]] = round(ptp / rms, 4)   # full-precision RMS
    r[COL["Outlier_Decision"]] = "Not flagged"
    return r


def _run(method_map=None, plateau_tolerance=0.10, targets=("T",)):
    rows = [_row("+", v) for v in BASELINE] + \
           [_row(t, 0.14, rms=0.000577) for t in targets]
    ptps = {"+": list(BASELINE)}
    N.apply_normalisation(rows, COL, ptps, {t: "+" for t in targets},
                          plateau_tolerance=plateau_tolerance,
                          log_callback=lambda _: None,
                          method_map=method_map,
                          label_map={"+": "Baseline"})
    return [r for r in rows if r[COL["StimType"]] in targets]


# ── the reference value ──────────────────────────────────────────────────────

def test_mean_median_and_plateau():
    m = N.compute_reference_value(BASELINE, "mean")
    assert m["value"] == pytest.approx(np.mean(BASELINE))
    assert m["n"] == len(BASELINE) and m["method"] == "mean"
    md = N.compute_reference_value(BASELINE, "median")
    assert md["value"] == pytest.approx(np.median(BASELINE))
    assert md["method"] == "median"
    p = N.compute_reference_value(BASELINE, "plateau", 10)
    assert p["value"] == pytest.approx(np.mean([0.30, 0.31, 0.32]))
    assert p["method"] == "plateau_mean" and p["n"] == 3


def test_geometric_mean():
    g = N.compute_reference_value(BASELINE, "geomean")
    assert g["value"] == pytest.approx(np.exp(np.mean(np.log(BASELINE))))
    assert g["n"] == len(BASELINE) and g["method"] == "geometric_mean"
    # below the arithmetic mean on a right-skewed sample, and far less moved
    # by one large trial
    assert g["value"] < np.mean(BASELINE)
    big = BASELINE + [1.5]
    assert (N.compute_reference_value(big, "geomean")["value"] / g["value"]
            < np.mean(big) / np.mean(BASELINE))
    # unusable values are dropped first, as for the other methods
    r = N.compute_reference_value([None, np.nan, 0.0, -1.0, 0.2, 0.8], "geomean")
    assert r["value"] == pytest.approx(0.4) and r["n"] == 2
    assert N.REFERENCE_METHOD_LABELS["geomean"] == "Geometric mean"
    assert N.reference_method_spec({"method": "geomean"}) == ("geomean", 10.0)


def test_a_zero_tolerance_plateau_is_a_mean():
    r = N.compute_reference_value(BASELINE, "plateau", 0)
    assert r["method"] == "mean"
    assert r["value"] == pytest.approx(np.mean(BASELINE))


def test_unusable_values_are_dropped_and_none_left_is_said():
    r = N.compute_reference_value([None, np.nan, 0.0, -1.0, 0.2], "mean")
    assert r["value"] == pytest.approx(0.2) and r["n"] == 1
    assert N.compute_reference_value([0.0, None], "median")["method"] == "no_data"


def test_defaults_follow_the_reference_stim_type():
    # an M-wave reference is the plateau of a recruitment curve; a TMS or
    # custom reference is summarised by its geometric mean (1.5.1)
    assert N.default_reference_method("Peripheral nerve") == "plateau"
    assert N.default_reference_method("TMS") == "geomean"
    assert N.default_reference_method("Custom") == "geomean"
    assert N.default_reference_method(None) == "geomean"


def test_a_saved_row_keeps_its_method_whatever_the_default():
    # a session saved in 1.5.0 stored "mean" for its TMS rows; a session saved
    # before 1.5.0 stored nothing, which runs as the plateau rule
    (row,) = _run(method_map={"T": {"method": "mean", "tolerance": 10}})
    assert row[COL["Reference_Value(mV)"]] == round(np.mean(BASELINE), 4)
    (row,) = _run()
    assert row[COL["Reference_Value(mV)"]] == round(np.mean([0.30, 0.31, 0.32]), 4)


def test_a_spec_reads_safely():
    assert N.reference_method_spec(None) is None
    assert N.reference_method_spec({"method": "median"}) == ("median", 10.0)
    assert N.reference_method_spec({"method": "plateau", "tolerance": 15}) \
        == ("plateau", 15.0)
    # Anything unrecognised is the plateau rule every older session used.
    assert N.reference_method_spec({"method": "??"})[0] == "plateau"


# ── Reference_Type ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("key", ["+", "=", "-", "@", "?", ">", "A"])
def test_reference_type_never_starts_like_a_formula(key):
    cell = N.format_reference_type("plateau_mean", key, "Baseline")
    assert cell[0].isalpha()
    assert cell == f"plateau_mean of Baseline ({key})"


def test_reference_type_without_a_label_names_the_key():
    assert N.format_reference_type("mean", "+") == "mean of +"
    assert N.format_reference_type("mean", "B", "B") == "mean of B"


# ── apply_normalisation ──────────────────────────────────────────────────────

def test_a_mean_reference_matches_a_manual_check():
    (row,) = _run({"T": {"method": "mean"}})
    ref = np.mean(BASELINE)
    assert row[COL["Reference_Value(mV)"]] == round(ref, 4)
    assert row[COL["Normalised_PTP"]] == round(0.14 / ref, 4)
    assert row[COL["Reference_Type"]] == "mean of Baseline (+)"
    assert row[COL["Reference_N"]] == len(BASELINE)


def test_a_group_without_a_choice_keeps_the_plateau_rule():
    (row,) = _run(None)
    ref = np.mean([0.30, 0.31, 0.32])
    assert row[COL["Reference_Value(mV)"]] == round(ref, 4)
    assert row[COL["Reference_Type"]] == "plateau_mean of Baseline (+)"


def test_two_groups_can_summarise_one_reference_differently():
    rows = _run({"T": {"method": "median"}, "U": {"method": "mean"}},
                targets=("T", "U"))
    by = {r[COL["StimType"]]: r for r in rows}
    assert by["T"][COL["Reference_Value(mV)"]] == round(np.median(BASELINE), 4)
    assert by["U"][COL["Reference_Value(mV)"]] == round(np.mean(BASELINE), 4)


def test_normalised_per_rms_agrees_with_per_rms_over_reference():
    # PreStimRMS 0.000577 is written as 0.0006: one significant figure.
    # Dividing by that cell put this column about 4% away from a manual check.
    (row,) = _run({"T": {"method": "mean"}})
    ref = row[COL["Reference_Value(mV)"]]
    expected = row[COL["PTP_per_PreStimRMS"]] / np.mean(BASELINE)
    assert row[COL["Normalised_PTP_per_PreStimRMS"]] == round(expected, 4)
    assert ref == round(np.mean(BASELINE), 4)


def _pool_row(stim, ptp, decision, seg):
    r = _row(stim, ptp)
    r[COL["Outlier_Decision"]] = decision
    r[COL["File"]] = "f"
    r[COL["Segment"]] = seg
    return r


def test_the_pipeline_pool_leaves_out_removed_and_excluded_trials():
    # The case that found it, from a real study: the largest test-pulse MEP
    # was removed in outlier review and, alone within 10% of the peak, set the
    # plateau reference by itself (4.23 mV, n 1) where the kept trials give
    # 3.31 mV (n 3). Up to 1.4.16 the pool took every trial.
    kept = [3.43, 3.33, 3.18, 3.07, 2.96]
    rows = ([_pool_row("B", v, "Not flagged", i) for i, v in enumerate(kept)]
            + [_pool_row("B", 4.23, "Removed", 10),
               _pool_row("B", 9.99, "Excluded", 11),
               _pool_row("B", 2.50, "Kept", 12),
               _pool_row("C", 1.00, "Not flagged", 13)])
    full = {("f", "B", 10): 4.5, ("f", "B", 0): 3.6}
    win, fullp = reference_pool(rows, COL, lambda r: r[COL["StimType"]], full)
    assert win["B"] == kept + [2.50]          # Kept is in, Removed/Excluded out
    assert win["C"] == [1.00]
    assert fullp == {"B": [3.6]}              # the removed trial's full PTP too
    r = N.compute_reference_value(win["B"], "plateau", 10)
    assert r["value"] == pytest.approx(np.mean([3.43, 3.33, 3.18]))
    assert r["n"] == 3


def test_the_pipeline_uses_the_pool_and_the_chosen_methods():
    src = (PKG / "pipeline.py").read_text(encoding="utf-8")
    assert "reference_pool(\n            latency_manual" in src.replace("\r\n", "\n")
    assert "method_map=cfg.reference_method_map" in src
    assert "label_map=cfg.custom_labels" in src


# ── tab 1d ───────────────────────────────────────────────────────────────────

def _trials(path, stim, ptps, label="", legacy=False):
    df = pd.DataFrame({
        "File": "f", "StimType": stim, "Stim_Label": label,
        "PTP(mV)": ptps, "PreStimRMS": 0.0006,
        "PTP_per_PreStimRMS": [round(p / 0.000577, 4) for p in ptps],
        "Outlier_Decision": "Not flagged"})
    if legacy:
        df["Reference_Mean(mV)"] = ""
    df.to_csv(path, index=False)
    return path


def test_tab_1d_mean_and_the_old_column_name(tmp_path):
    main = _trials(tmp_path / "main_trials.csv", "T", [0.14, 0.14],
                   legacy=True)
    ref = _trials(tmp_path / "ref_trials.csv", "+", BASELINE, "Baseline")
    N.apply_normalisation_pair(str(main), str(ref), stim_map={"T": "+"},
                               method="mean")
    df = pd.read_csv(main)
    assert "Reference_Mean(mV)" not in df.columns
    assert df["Reference_Value(mV)"].iloc[0] == round(np.mean(BASELINE), 4)
    assert df["Reference_Type"].iloc[0] == "mean of Baseline (+)"
    assert df["Normalised_PTP"].iloc[0] == round(0.14 / np.mean(BASELINE), 4)


def test_tab_1d_without_a_method_is_the_plateau_rule(tmp_path):
    main = _trials(tmp_path / "main_trials.csv", "T", [0.14])
    ref = _trials(tmp_path / "ref_trials.csv", "+", BASELINE)
    N.apply_normalisation_pair(str(main), str(ref), stim_map={"T": "+"})
    df = pd.read_csv(main)
    assert df["Reference_Type"].iloc[0] == "plateau_mean of +"


# ── figures ──────────────────────────────────────────────────────────────────

def test_figures_draw_only_the_trials_the_results_keep():
    segs_all = np.array([[0, 1, 0], [0, 2, 0], [0, 50, 0], [0, 3, 0]],
                        dtype=float)
    stats = {"A": {"segs_all": segs_all, "outlier_set": {2}}}
    entry = ("A", None, segs_all, segs_all.mean(axis=0), 99.0, np.arange(3))
    (out,) = clean_trace_stats([entry], stats, {"A": {3}},
                               log_callback=lambda _: None)
    _st, _segs, kept, mean_tr, mean_ptp, _ax = out
    assert kept.tolist() == [[0, 1, 0], [0, 2, 0]]
    assert mean_tr.tolist() == [0, 1.5, 0]
    assert mean_ptp == pytest.approx(1.5)


def test_a_type_with_nothing_left_is_left_off_and_said():
    segs_all = np.ones((2, 3))
    said = []
    out = clean_trace_stats(
        [("A", None, segs_all, segs_all[0], 0.0, np.arange(3))],
        {"A": {"segs_all": segs_all, "outlier_set": {0}}}, {"A": {1}},
        log_callback=said.append)
    assert out == [] and said


def test_stale_figures_are_cleared_for_this_recording_only(tmp_path):
    fo, fa = tmp_path / "figures", tmp_path / "figures_with_outliers"
    fo.mkdir(), fa.mkdir()
    p = "sub-01_ses-01_task-x_run-1"
    mine = [fo / f"{p}_traces.png", fo / f"{p}_stim-A_traces.png",
            fa / f"{p}_stim-A_traces_all.png"]
    theirs = [fo / "sub-01_ses-01_task-x_run-10_traces.png",
              fo / "sub-02_ses-01_task-x_traces.png",
              fa / "sub-01_ses-01_task-x_run-10_stim-A_traces_all.png"]
    for f in mine + theirs:
        f.write_bytes(b"")
    assert clear_stale_figures(str(fo), str(fa), p) == len(mine)
    assert not any(f.exists() for f in mine)
    assert all(f.exists() for f in theirs)


def test_clearing_happens_before_any_figure_is_written():
    src = (PKG / "pipeline.py").read_text(encoding="utf-8")
    clear = src.index("    clear_stale_figures(figures_out, figures_all, _bids_prefix)")
    stage4 = src.index("Stage 4: Save \"with-outliers\"")
    assert clear < stage4
    assert src.count("clear_stale_figures(figures_out, figures_all, _bids_prefix)") == 1
