"""What the trial file holds must not depend on the computer that wrote it.

A re-run is compared with the trial file it replaces, as text
(reprocess_report). Two columns were written at full precision, and a z-score
on two trials was rounding error divided by rounding error, so the same study
re-run on another computer, or in the browser, read as changed.
"""
import csv

import numpy as np

from mep_cmap import pipeline as P


def _row(**values):
    row = [""] * len(P.LAT_COLS)
    for name, value in values.items():
        row[P.LAT_COLS.index(name)] = value
    return row


def _trials(rows, tmp_path):
    P.pipeline_write_outputs(rows, str(tmp_path), "sub-01_task-tms")
    found = list(tmp_path.rglob("sub-01_task-tms_trials.csv"))
    assert len(found) == 1, found
    with open(found[0], encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _rows():
    out = []
    for i, (ptp, auc, adj) in enumerate([
            (1.2345678912345, 0.0123456789012345, 1.1111111111111112),
            (1.3456789123456, 0.0134567891234561, 1.2222222222222223),
            (1.4567891234567, 0.0145678912345671, 1.3333333333333335)]):
        out.append(_row(**{
            "File": "rec.mat", "StimType": "A", "Segment": i + 1,
            "PTP(mV)": ptp, "AUC(mV*s)": auc, "Adjusted_PTP_QR(mV)": adj,
            "Outlier_Decision": "keep"}))
    return out


def test_area_and_compensated_amplitude_are_written_to_six_decimals(tmp_path):
    rows = _trials(_rows(), tmp_path)
    assert [r["AUC(mV*s)"] for r in rows] == ["0.012346", "0.013457", "0.014568"]
    assert [r["Adjusted_PTP_QR(mV)"] for r in rows] == [
        "1.111111", "1.222222", "1.333333"]
    assert [r["PTP(mV)"] for r in rows] == ["1.235", "1.346", "1.457"]


def test_a_difference_in_the_last_bit_no_longer_reaches_the_file(tmp_path):
    a = _rows()
    b = _rows()
    for row in b:
        for col in ("AUC(mV*s)", "Adjusted_PTP_QR(mV)"):
            i = P.LAT_COLS.index(col)
            row[i] = float(np.nextafter(row[i], np.inf))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert _trials(a, tmp_path / "a") == _trials(b, tmp_path / "b")


def test_the_rows_keep_full_precision(tmp_path):
    rows = _rows()
    P.pipeline_write_outputs(rows, str(tmp_path), "sub-01_task-tms")
    assert rows[0][P.LAT_COLS.index("AUC(mV*s)")] == 0.0123456789012345


# ── detrended z-scores ─────────────────────────────────────────────────────────

def test_two_trials_have_no_detrended_z():
    # A line through two points leaves residuals of rounding error; their SD
    # is rounding error too, and the ratio was 0.707 on one computer and
    # 1.414 on another.
    z = P._detrended_z(np.array([1e-17, -1e-17]), np.array([1.2, 1.4]))
    assert np.isnan(z).all()


def test_trials_on_a_line_have_no_detrended_z():
    values = np.array([1.0, 1.1, 1.2, 1.3])
    x = np.arange(4.0)
    slope, icp = np.polyfit(x, values, 1)
    z = P._detrended_z(values - (slope * x + icp), values)
    assert np.isnan(z).all()


def test_scattered_trials_keep_their_detrended_z():
    values = np.array([1.0, 1.4, 0.9, 1.3, 1.1])
    x = np.arange(5.0)
    slope, icp = np.polyfit(x, values, 1)
    resid = values - (slope * x + icp)
    z = P._detrended_z(resid, values)
    assert np.allclose(z, resid / resid.std(ddof=1))


def _pooled(ptps):
    times = {st: np.arange(len(v), dtype=float) + 10 * k
             for k, (st, v) in enumerate(ptps.items())}
    auto, manual = [], []
    for st, values in ptps.items():
        for i, _v in enumerate(values):
            auto.append(_row(StimType=st, Segment=i + 1))
            manual.append(_row(StimType=st, Segment=i + 1))
    P.pipeline_compute_pooled_stats(
        {st: np.asarray(v, dtype=float) for st, v in ptps.items()},
        times, auto, manual)
    return manual


def test_a_two_trial_type_is_written_blank_and_the_session_still_scored():
    rows = _pooled({"A": [1.2, 1.4], "B": [0.5, 0.9, 0.6, 0.8]})
    wz = P.LAT_COLS.index("PTP_Detrended_WithinCond_Z")
    sz = P.LAT_COLS.index("PTP_Detrended_Session_Z")
    by_type = {}
    for r in rows:
        by_type.setdefault(r[P.LAT_COLS.index("StimType")], []).append(r)
    assert [r[wz] for r in by_type["A"]] == [None, None]
    assert all(isinstance(r[wz], float) for r in by_type["B"])
    assert all(isinstance(r[sz], float) for r in rows)
    # The detrended amplitude is still written: with two trials it is their mean.
    wc = P.LAT_COLS.index("PTP_Detrended_WithinCond(mV)")
    assert [r[wc] for r in by_type["A"]] == [1.3, 1.3]


def test_a_single_trial_has_no_detrended_z():
    rows = _pooled({"A": [1.2]})
    assert rows[0][P.LAT_COLS.index("PTP_Detrended_WithinCond_Z")] is None
    assert rows[0][P.LAT_COLS.index("PTP_Detrended_Session_Z")] is None
