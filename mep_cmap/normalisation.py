"""
mep_cmap.normalisation
~~~~~~~~~~~~~~~~~~~~~~
M-wave / Mmax normalisation and paired-pulse ratio computation.

  • compute_mmax          — robust plateau detection on a recruitment curve
  • apply_normalisation   — fill Reference_* and Normalised_PTP columns in
                            the trial-level row lists produced by pipeline.py
  • fit_qr_compensation   — per-sample quantile-regression compensation for
                            spinal motoneurone excitability (Carson, 2026)
  • apply_emg_compensation — fill Adjusted_PTP_QR(mV) + EMGComp_* diagnostic
                            columns in the trial-level row lists

EMG excitability compensation
-----------------------------
Implements the quantile-regression (QR) method of Carson (2026, J Physiol
604.14, 5731–5757) for compensating MEP/evoked-response amplitude for the
positive covariation with pre-stimulus ('background') r.m.s. EMG that reflects
the momentary excitability of the spinal motoneurone pool. Per participant
sample (one StimType at a single TMS intensity) the amplitude is regressed on
pre-stimulus RMS via median (tau=0.5) quantile regression; each trial's
residual is expressed relative to an uncertainty-weighted reference value
(a blend of the regression intercept and the central tendency of the fitted
values). The adjusted amplitude is the estimate of what the response would
have been had background excitability been at that common reference level.
Units are unchanged (mV).

Correspondence with the author's reference code
-----------------------------------------------
Verified against ``annotated_QR_example_code.R`` and ``example_data.csv``
(Carson 2026, https://doi.org/10.5281/zenodo.20037178). Because QR estimates a
conditional MEDIAN, the reference value must be anchored on ``median(fitted)``
and the second standard error evaluated at the RMS value that produces it, not
on the arithmetic mean of the raw amplitudes. Anchoring on the mean inflates
the reference for right-skewed MEP samples (mean > median) and pushes every
adjusted value upward. On the author's example data the median anchor
reproduces his reference value of 27.15 uV exactly; a mean anchor gives 35.84.
The corresponding LSR script (``annotated_LSR_example_code.R``) uses
``mean(fitted)``, which for least squares is identically ``mean(y)`` — the two
scripts are consistent, they simply match the central tendency to the model.
"""

from __future__ import annotations
import numpy as np


# ─── Mmax plateau detection ───────────────────────────────────────────────────

def compute_mmax(
        ptp_values: np.ndarray | list,
        plateau_tolerance: float = 0.10,
        min_plateau_trials: int = 1,
) -> dict:
    """
    Robustly estimate Mmax from an array of M-wave PTP amplitudes.

    Handles three real-world scenarios:
      1. Full recruitment curve  → find and average the plateau
      2. A few supramaximal pulses → average those
      3. Single M-wave           → use that value directly

    Algorithm
    ---------
    1.  Find peak PTP (single largest value).
    2.  "Plateau trials" = trials within ``plateau_tolerance`` × peak of peak.
    3.  If ≥ 3 plateau trials  → Mmax = mean of plateau trials.
    4.  Elif 2 plateau trials  → Mmax = mean of those 2.
    5.  Else (only 1 near peak) → Mmax = peak value.

    Parameters
    ----------
    ptp_values        : array of M-wave PTP amplitudes (mV)
    plateau_tolerance : fraction of peak within which trials count as plateau
                        (default 0.10 = 10% of peak)
    min_plateau_trials: minimum trials needed to use mean rather than peak
                        (default 1 — always try to average if possible)

    Returns
    -------
    dict with keys:
        mmax          : float — estimated Mmax in mV
        method        : str   — "plateau_mean" / "peak"
        n_plateau     : int   — number of trials contributing to estimate
        peak_ptp      : float — single largest PTP observed
        plateau_tol   : float — tolerance used
    """
    vals = np.asarray(ptp_values, dtype=float)
    vals = vals[np.isfinite(vals) & (vals > 0)]

    if len(vals) == 0:
        return dict(mmax=np.nan, method="no_data",
                    n_plateau=0, peak_ptp=np.nan, plateau_tol=plateau_tolerance)

    peak_ptp = float(np.max(vals))
    threshold = peak_ptp * (1.0 - plateau_tolerance)
    plateau   = vals[vals >= threshold]
    n_plateau = int(len(plateau))

    if n_plateau >= min_plateau_trials and n_plateau > 1:
        mmax   = float(np.mean(plateau))
        method = "plateau_mean"
    else:
        mmax   = peak_ptp
        method = "peak"
        n_plateau = 1

    return dict(
        mmax        = mmax,
        method      = method,
        n_plateau   = n_plateau,
        peak_ptp    = peak_ptp,
        plateau_tol = plateau_tolerance,
    )


# ─── Apply normalisation to trial row lists ───────────────────────────────────

# ─── Reference value: mean, median or plateau ─────────────────────────────────
#
# How the reference condition is summarised is a choice, made per normalised
# condition on tab 1a (and per pair on tab 1d). Before it existed every
# reference was summarised by compute_mmax's plateau rule, which is right for
# an M-wave recruitment curve and wrong for a TMS test pulse: on a variable MEP
# baseline it averages only the trials within 10% of the largest one, so the
# denominator was the top fifth of the baseline rather than the baseline.
#
# MEP amplitudes are right-skewed (close to log-normal) and vary several-fold
# from trial to trial, so the geometric mean is the natural summary of a TMS
# reference: a single large MEP moves it far less than the arithmetic mean,
# and a ratio of geometric means treats inhibition and facilitation of the
# same size alike (0.5 and 2.0 are equally far from 1). It is the default for
# a TMS or custom reference from 1.5.1.

#: The choices, in the order the interfaces list them.
REFERENCE_METHODS = ("geomean", "mean", "median", "plateau")

#: What the interfaces show for each choice.
REFERENCE_METHOD_LABELS = {
    "geomean": "Geometric mean",
    "mean": "Mean",
    "median": "Median",
    "plateau": "Plateau mean",
}

#: Plateau tolerance, in percent, when none is given.
DEFAULT_PLATEAU_TOLERANCE_PCT = 10.0


def default_reference_method(stim_kind) -> str:
    """The method a new tab 1a row starts on, from its reference's stim type.

    A peripheral-nerve reference is an M-wave, where Mmax is the plateau of a
    recruitment curve; anything else (a TMS test pulse, a custom type) is a
    sample of one condition, which is summarised by its geometric mean (the
    mean up to 1.5.0). Only a new row takes the default: a saved row keeps the
    method saved with it.
    """
    return ("plateau"
            if str(stim_kind or "").strip().lower().startswith("peripheral")
            else "geomean")


def reference_method_spec(spec, fallback_tolerance_pct=None):
    """One entry of a reference method map, as (method, tolerance_pct).

    ``spec`` is ``{"method": ..., "tolerance": percent}``. A missing entry
    returns None, so the caller can apply its own rule; an unknown method
    reads as plateau, the behaviour every saved session was produced with.
    """
    if not spec:
        return None
    if isinstance(spec, str):
        spec = {"method": spec}
    method = str(spec.get("method") or "").strip().lower()
    if method not in REFERENCE_METHODS:
        method = "plateau"
    tol = spec.get("tolerance")
    try:
        tol = float(tol)
    except (TypeError, ValueError):
        tol = (DEFAULT_PLATEAU_TOLERANCE_PCT if fallback_tolerance_pct is None
               else float(fallback_tolerance_pct))
    return method, tol


def compute_reference_value(values, method: str = "plateau",
                            tolerance_pct: float = DEFAULT_PLATEAU_TOLERANCE_PCT
                            ) -> dict:
    """Summarise a reference condition's amplitudes.

    Returns ``{"value", "n", "method", "peak"}`` where ``method`` is the tag
    written to Reference_Type: ``geometric_mean``, ``mean``, ``median``,
    ``plateau_mean`` or ``peak`` (the plateau rule's fallback when only one
    trial is near the peak). Values that are missing, non-finite or not above zero are dropped
    first, as they always were.

    A plateau tolerance of 0 is a simple mean, as it was when the global
    tolerance was 0.
    """
    vals = np.asarray([v for v in (values or [])
                       if v is not None and np.isfinite(v) and v > 0],
                      dtype=float)
    if vals.size == 0:
        return dict(value=np.nan, n=0, method="no_data", peak=np.nan)
    method = (method or "plateau").strip().lower()
    peak = float(np.max(vals))
    if method == "median":
        return dict(value=float(np.median(vals)), n=int(vals.size),
                    method="median", peak=peak)
    if method == "geomean":
        return dict(value=float(np.exp(np.mean(np.log(vals)))),
                    n=int(vals.size), method="geometric_mean", peak=peak)
    if method == "mean" or (method == "plateau" and not tolerance_pct):
        return dict(value=float(np.mean(vals)), n=int(vals.size),
                    method="mean", peak=peak)
    r = compute_mmax(vals, plateau_tolerance=float(tolerance_pct) / 100.0)
    return dict(value=float(r["mmax"]), n=int(r["n_plateau"]),
                method=r["method"], peak=peak)


def format_reference_type(method_tag: str, ref_key, ref_label="") -> str:
    """The Reference_Type cell: method first, then the reference.

    ``plateau_mean of Baseline (+)``, or ``mean of +`` when the reference has
    no label of its own. Starting with the method keeps the cell text in a
    spreadsheet: a stimulus key such as ``+`` or ``=`` at the start of a cell
    is read by Excel as a formula, which is how ``+_plateau_mean`` came to
    show as #NAME?.
    """
    key = "" if ref_key is None else str(ref_key)
    lbl = "" if ref_label is None else str(ref_label).strip()
    name = f"{lbl} ({key})" if lbl and lbl != key else key
    return f"{method_tag} of {name}" if name else str(method_tag)


def apply_normalisation(
        latency_rows: list[list],
        col: dict,
        stim_ptps:    dict[str, list[float]],
        reference_map: dict[str, str],
        plateau_tolerance: float = 0.10,
        log_callback=print,
        key_of=None,
        method_map: dict | None = None,
        label_map: dict | None = None,
) -> None:
    """
    Fill normalisation columns in-place in the trial row list.

    For each stim type with a reference designation, computes:
        Normalised_PTP = trial PTP / reference value

    The reference value is the geometric mean, the mean, the median or the
    plateau mean of the reference's trials, chosen per normalised group in
    ``method_map``. A
    group with no entry there uses the plateau rule at ``plateau_tolerance``,
    which is what every session saved before the choice existed was run
    with, so a re-run reproduces its results.

    Parameters
    ----------
    latency_rows    : list of rows indexed by col dict
    col             : {column_name: row_index}
    stim_ptps       : {group_key: [ptp_val, ...]} -- the reference pool. The
                      caller leaves out Removed and Excluded trials.
    reference_map   : {group_key: ref_group_key}  —  "" / None = no normalisation
    plateau_tolerance: fraction of peak for plateau detection (0 = simple
                      mean), for groups with no ``method_map`` entry
    key_of          : row -> the group key reference_map is keyed by. Defaults
                      to the StimType column, which is the group key only for
                      a recording without conditions. With conditions a row
                      says StimType=B, Condition=haptic while tab 1a says
                      B·haptic, so the caller passes the rule that rebuilds the
                      key (pipeline.group_key_for); without it every
                      condition-split row was skipped and left blank.
    method_map      : {group_key: {"method": "geomean"|"mean"|"median"|
                      "plateau", "tolerance": percent}}
    label_map       : {group_key: label}, for naming the reference in
                      Reference_Type

    Anything designated on tab 1a that cannot be applied is logged with a ⚠️:
    a reference with no usable trials, and a group that ends up with no
    normalised trial. A blank Normalised_PTP column is never silent.
    """
    if not latency_rows or not reference_map:
        return
    label_map = label_map or {}
    _fallback_pct = float(plateau_tolerance or 0.0) * 100.0

    def _method_for(target):
        spec = reference_method_spec((method_map or {}).get(target),
                                     fallback_tolerance_pct=_fallback_pct)
        return spec if spec is not None else ("plateau", _fallback_pct)

    # ── Compute the reference value for each (reference, method) pair ────────
    # Keyed by the method as well as the reference, because two groups may
    # share a reference and summarise it differently.
    ref_values: dict[tuple, tuple] = {}   # {(ref, method, tol): (value, n, tag)}
    target_key: dict[str, tuple] = {}     # {target: (ref, method, tol)}
    _warned: set = set()
    for target, ref_st in sorted(reference_map.items()):
        if not ref_st:
            continue
        if ref_st not in stim_ptps:
            if ref_st not in _warned:
                _users = sorted(k for k, v in reference_map.items() if v == ref_st)
                log_callback(
                    f"⚠️  Normalisation: reference '{ref_st}' (chosen on tab 1a "
                    f"for {', '.join(_users)}) has no trials in this file, so "
                    f"{'that group is' if len(_users) == 1 else 'those groups are'} "
                    f"not normalised.")
                _warned.add(ref_st)
            continue
        method, tol = _method_for(target)
        k = (ref_st, method, tol if method == "plateau" else None)
        target_key[target] = k
        if k in ref_values:
            continue
        r = compute_reference_value(stim_ptps[ref_st], method, tol)
        if r["n"] == 0:
            if ref_st not in _warned:
                _users = sorted(t for t, v in reference_map.items() if v == ref_st)
                log_callback(
                    f"⚠️  Normalisation: reference '{ref_st}' has no usable PTP "
                    f"values (none above zero), so {', '.join(_users)} "
                    f"{'is' if len(_users) == 1 else 'are'} not normalised.")
                _warned.add(ref_st)
            continue
        ref_values[k] = (r["value"], r["n"], r["method"])
        if r["method"] in ("plateau_mean", "peak"):
            log_callback(
                f"📐 Reference '{ref_st}': {r['value']:.3f} mV  "
                f"({r['method']}, {r['n']} trial(s), "
                f"plateau ≥ {100 - tol:g}% of peak {r['peak']:.3f} mV)")
        else:
            log_callback(
                f"📐 Reference '{ref_st}': {r['value']:.3f} mV  "
                f"({r['method']} of {r['n']} trials)")

    # ── Fill rows ─────────────────────────────────────────────────────────────
    ri_type      = col["Reference_Type"]
    ri_mean      = col["Reference_Value(mV)"]
    ri_n         = col["Reference_N"]
    ri_norm      = col["Normalised_PTP"]
    ri_ptp       = col["PTP(mV)"]
    ri_sttype    = col["StimType"]
    ri_rms       = col.get("PreStimRMS")
    ri_ptp_rms   = col.get("PTP_per_PreStimRMS")
    ri_norm_rms  = col.get("Normalised_PTP_per_PreStimRMS")
    ri_adj       = col.get("Adjusted_PTP_QR(mV)")
    ri_norm_adj  = col.get("Normalised_Adjusted_PTP_QR")

    if key_of is None:
        def key_of(row):
            return row[ri_sttype]
    n_done: dict[str, int] = {}

    for row in latency_rows:
        st  = key_of(row)
        k   = target_key.get(st)
        if k is None or k not in ref_values:
            continue
        ptp = row[ri_ptp]
        try:
            ptp_f = float(ptp)
        except (TypeError, ValueError):
            continue

        mean_ref, n_ref, method = ref_values[k]
        if not np.isfinite(mean_ref) or mean_ref <= 0:
            continue
        ref_st = k[0]

        row[ri_type] = format_reference_type(method, ref_st,
                                             label_map.get(ref_st, ""))
        row[ri_mean] = round(mean_ref, 4)
        row[ri_n]    = n_ref
        row[ri_norm] = round(ptp_f / mean_ref, 4)
        n_done[st] = n_done.get(st, 0) + 1
        # Normalised_PTP / PreStimRMS. Derived from the row's own
        # PTP_per_PreStimRMS, which was computed from the full-precision
        # pre-stimulus RMS: the PreStimRMS cell is rounded to 4 decimals, and
        # at the sub-microvolt levels of a quiet baseline that leaves one
        # significant figure, so dividing by the cell made this column
        # disagree with PTP_per_PreStimRMS / Reference_Value.
        if ri_norm_rms is not None:
            _done = False
            if ri_ptp_rms is not None:
                try:
                    _pr = float(row[ri_ptp_rms])
                    if np.isfinite(_pr):
                        row[ri_norm_rms] = round(_pr / mean_ref, 4)
                        _done = True
                except (TypeError, ValueError):
                    pass
            if not _done and ri_rms is not None:
                try:
                    _rms = float(row[ri_rms])
                    row[ri_norm_rms] = (round(ptp_f / mean_ref / _rms, 4)
                                        if _rms > 0 else None)
                except (TypeError, ValueError):
                    pass
        # Normalised_Adjusted_PTP_QR = Adjusted_PTP_QR / raw reference value.
        # Denominator is deliberately the RAW reference (M-wave/Mmax is not
        # excitability-compensated), so this is the excitability-compensated PTP
        # expressed as a fraction of the reference response.
        if ri_norm_adj is not None and ri_adj is not None:
            try:
                _adj = float(row[ri_adj])
                row[ri_norm_adj] = round(_adj / mean_ref, 4)
            except (TypeError, ValueError):
                pass

    # A group set to be normalised to a reference that WAS found, yet with no
    # trial normalised, is the silent failure this check exists for: the rows
    # did not match tab 1a's group key. Say so rather than leave a blank column.
    for target, ref_st in sorted(reference_map.items()):
        if ref_st and target_key.get(target) in ref_values \
                and not n_done.get(target):
            log_callback(
                f"⚠️  Normalisation: '{target}' was set to be normalised to "
                f"'{ref_st}', but no '{target}' trial was normalised. Its "
                f"Normalised_PTP column is blank.")


# ─── EMG excitability compensation (Carson 2026, quantile regression) ──────────

def fit_qr_compensation(
        rms:  np.ndarray | list,
        ptp:  np.ndarray | list,
        tau:  float = 0.5,
        min_trials: int = 8,
        low_n_trials: int = 15,
) -> dict:
    """
    Per-sample quantile-regression compensation of evoked-response amplitude
    for pre-stimulus ('background') r.m.s. EMG (Carson, 2026).

    Regresses ``ptp`` on ``rms`` using median (tau=0.5) quantile regression,
    then expresses each trial's residual relative to an uncertainty-weighted
    reference value. The reference is a blend of the regression intercept and
    the central tendency of the FITTED values, weighted by the relative
    standard error of the fitted ordinate at the intercept (RMS = 0) versus at
    the RMS value that yields that central tendency:

        ct        = median(fitted)            (QR estimates a conditional median)
        x_ct      = RMS at which fitted == ct (identically median(RMS), see note)
        SEi       = SE of the fitted ordinate at RMS = 0     (the intercept)
        SEc       = SE of the fitted ordinate at RMS = x_ct
        SET       = SEi + SEc
        Wi        = 1 - SEi/SET + SEc/SET     (weight on the intercept)
        Wc        = SEi/SET - SEc/SET         (weight on the central tendency)
        reference = Wi * intercept + Wc * ct
        adjusted  = residual + reference

    Because the fitted values are a monotone linear function of RMS, the median
    of the fitted values is attained at the median of RMS, so ``x_ct`` is
    computed as ``median(rms)`` directly. This is algebraically identical to the
    author's ``(median(fitted) - intercept) / slope`` and avoids dividing by a
    near-zero slope.

    Matching the anchor to the model matters. QR centres its residuals on the
    conditional median, so anchoring the reference on the arithmetic mean of the
    raw amplitudes mixes scales: MEP samples are strongly right-skewed, mean >
    median, and every adjusted value in the sample is inflated by the
    difference. The equivalent LSR implementation anchors on ``mean(fitted)``,
    which for least squares is identically ``mean(y)``.

    As the standard error of the intercept grows, Wi -> 0 and the reference
    converges on the central tendency of the fitted values. Independently, as
    the slope tends to zero the intercept itself converges on that central
    tendency, so the reference converges regardless of Wi. The scheme is
    self-limiting in both cases: where no association is present, the
    adjustment vanishes.

    Standard errors of the fitted ordinate are computed analytically from the
    parameter covariance: SE_fit(x) = sqrt([1, x] · cov(β) · [1, x]ᵀ). The
    author converts rq() prediction CIs to SEs instead; only the RATIOS
    SEi/SET and SEc/SET enter the weights, so any common scaling cancels.

    Parameters
    ----------
    rms          : pre-stimulus r.m.s. EMG per trial (same order as ``ptp``)
    ptp          : evoked-response peak-to-peak amplitude per trial (mV)
    tau          : quantile for QR (0.5 = median; matches Carson 2026)
    min_trials   : minimum trials required to attempt a fit (paper floor = 8)
    low_n_trials : below this n the fit is still performed but ``low_n`` is set,
                   because with two parameters the standard errors, and hence
                   Wi, are unstable (the paper's median sample was 20 trials)

    Returns
    -------
    dict with keys:
        status      : "ok" | "insufficient_n" | "degenerate_rms" | "error"
                      | "unavailable"
        method      : "qr" (with a suffix for non-ok status)
        n           : int   — trials used in the fit
        low_n       : bool  — n < low_n_trials (weights poorly determined)
        slope       : float — QR slope, amplitude units per RMS unit | None
                      (PTP and PreStimRMS share a unit, so a slope of ~26
                      corresponds to the paper's 26 µV per µV)
        intercept   : float — QR intercept (mV)         | None
        w_intercept : float — Wi in [0, 1]              | None
        central     : float — median of the fitted values (mV) | None
        adjustment  : float — reference - median(fitted), mV | None
        pseudo_r2   : float — Koenker–Machado pseudo-R²  | None
        rho_pre     : float — Spearman rho(ptp, rms) before adjustment
        rho_post    : float — Spearman rho(adjusted, rms) (≈ 0 when adequate)
        reference   : float — reference value (mV)      | None
        adjusted    : list[float] — per-trial adjusted amplitude (mV);
                      falls back to the raw ptp values for any non-"ok" status
    """
    rms = np.asarray(rms, dtype=float)
    ptp = np.asarray(ptp, dtype=float)

    def _fallback(status: str, suffix: str) -> dict:
        # No adjustment possible → adjusted == raw (clearly flagged via status).
        return dict(
            status=status, method=f"qr_{suffix}", n=int(len(ptp)),
            low_n=bool(len(ptp) < low_n_trials),
            slope=None, intercept=None, w_intercept=None, central=None,
            adjustment=0.0, pseudo_r2=None, rho_pre=None, rho_post=None,
            reference=(float(np.median(ptp)) if len(ptp) else None),
            adjusted=ptp.tolist(),
        )

    if len(ptp) < min_trials:
        return _fallback("insufficient_n", "insufficient_n")
    if not np.all(np.isfinite(rms)) or not np.all(np.isfinite(ptp)):
        # Callers pass pre-cleaned arrays; guard anyway.
        return _fallback("error", "error")
    if np.std(rms) < 1e-12:
        # Predictor has (near) zero variance — regression is undefined.
        return _fallback("degenerate_rms", "degenerate_rms")

    try:
        import statsmodels.api as sm
    except Exception:
        return _fallback("unavailable", "unavailable")

    try:
        X = sm.add_constant(rms)                       # columns [const, rms]
        res = sm.QuantReg(ptp, X).fit(q=tau, max_iter=5000)
        b0 = float(res.params[0])
        b1 = float(res.params[1])
        cov = np.asarray(res.cov_params(), dtype=float)

        def _se_fit(x0: float) -> float:
            v = np.array([1.0, x0])
            return float(np.sqrt(max(v @ cov @ v, 0.0)))

        fitted = np.asarray(res.predict(X), dtype=float)

        # QR estimates a conditional median, so the reference is anchored on the
        # median of the fitted values and the second SE evaluated at the RMS
        # that produces it. fitted is monotone in rms, so that RMS is median(rms)
        # exactly — algebraically identical to the author's
        # (median(fitted) - intercept) / slope, without the near-zero division.
        x_ct = float(np.median(rms))
        ct   = b0 + b1 * x_ct                          # == median(fitted)

        se_i = _se_fit(0.0)
        se_c = _se_fit(x_ct)
        se_t = se_i + se_c
        if not np.isfinite(se_t) or se_t <= 0:
            return _fallback("error", "error")

        w_i = 1.0 - (se_i / se_t) + (se_c / se_t)      # weight on intercept
        # SEi >= SEc in every well-behaved fit, so Wi is confined to [0, 1];
        # clamp as a cheap guard against a pathological covariance estimate and
        # keep the two weights complementary.
        w_i = float(np.clip(w_i, 0.0, 1.0))
        w_c = 1.0 - w_i                                # weight on median(fitted)
        reference = w_i * b0 + w_c * ct

        residuals = ptp - fitted
        adjusted = residuals + reference

        try:
            pseudo_r2 = float(res.prsquared)
        except Exception:
            pseudo_r2 = None

        # rho before and after adjustment: the association being removed, and
        # the residual association left behind (should be ~0 when adequate).
        rho_pre = rho_post = None
        try:
            from scipy.stats import spearmanr
            if np.std(ptp) > 1e-12:
                _rho, _ = spearmanr(ptp, rms)
                rho_pre = float(_rho) if np.isfinite(_rho) else None
            if np.std(adjusted) > 1e-12:
                _rho, _ = spearmanr(adjusted, rms)
                rho_post = float(_rho) if np.isfinite(_rho) else None
        except Exception:
            pass

        return dict(
            status="ok", method="qr", n=int(len(ptp)),
            low_n=bool(len(ptp) < low_n_trials),
            slope=round(b1, 6), intercept=round(b0, 6),
            w_intercept=round(w_i, 4), central=round(ct, 6),
            adjustment=round(reference - ct, 4),
            pseudo_r2=(round(pseudo_r2, 4) if pseudo_r2 is not None else None),
            rho_pre=(round(rho_pre, 4) if rho_pre is not None else None),
            rho_post=(round(rho_post, 4) if rho_post is not None else None),
            reference=round(reference, 6),
            adjusted=[round(float(a), 6) for a in adjusted],
        )
    except Exception:
        return _fallback("error", "error")


# Outlier_Decision values that take a trial out of the regression sample.
# "Kept" means flagged by the z-screen but retained by the reviewer, and
# "Not flagged" was never flagged; both belong in the fit. Retaining as many
# datapoints as possible is one of the stated benefits of the method, so only
# trials actively removed or excluded are dropped.
EXCLUDED_DECISIONS: tuple[str, ...] = ("Removed", "Excluded")


def apply_emg_compensation(
        latency_rows: list[list],
        col: dict,
        exclude_stims=None,
        method: str = "qr",
        tau: float = 0.5,
        min_trials: int = 8,
        extra_group_cols=None,
        excluded_decisions: tuple[str, ...] = EXCLUDED_DECISIONS,
        log_callback=print,
) -> None:
    """
    Fill EMG-excitability-compensation columns in-place in a trial row list.

    Groups rows by StimType (each StimType is assumed to be a single TMS
    intensity — the paper's requirement, since MEP amplitude variance changes
    with stimulator output) plus any columns named in ``extra_group_cols``, and
    fits :func:`fit_qr_compensation` on each group. A group must be a single
    *sample* in the paper's sense: one participant, one intensity, one block or
    condition. If a recording contains, say, pre- and post-intervention trials
    under one StimType label, pass the column that distinguishes them via
    ``extra_group_cols`` so they are fitted separately, as the paper does.

    Trials whose Outlier_Decision is in ``excluded_decisions`` are left out of
    the fit and receive no compensation values. All other trials, including
    those flagged by the z-screen but kept, contribute to the fit.

    Columns written (by name; silently skipped if absent from ``col``):
        Adjusted_PTP_QR(mV), EMGComp_Method, EMGComp_N, EMGComp_Slope,
        EMGComp_Intercept, EMGComp_InterceptWeight, EMGComp_Adjustment(mV),
        EMGComp_PseudoR2, EMGComp_Rho_Pre, EMGComp_Rho_Post

    Parameters
    ----------
    latency_rows       : list of rows indexed by ``col``
    col                : {column_name: row_index}
    exclude_stims      : iterable of StimType values to skip (M-wave / Mmax
                         references — not spinally mediated and often
                         multi-intensity)
    method             : compensation backend; only "qr" is supported in v1
    tau                : quantile for QR (0.5 = median)
    min_trials         : minimum trials per sample to attempt a fit
    extra_group_cols   : additional column names forming the sample key
    excluded_decisions : Outlier_Decision values that drop a trial from the fit
    """
    if not latency_rows:
        return
    if method != "qr":
        log_callback(f"⚠️  EMG compensation: unknown method '{method}' — skipped")
        return

    exclude = set(exclude_stims or ())

    ri_st   = col.get("StimType")
    ri_ptp  = col.get("PTP(mV)")
    ri_rms  = col.get("PreStimRMS")
    ri_out  = col.get("Outlier_Decision")
    ri_adj  = col.get("Adjusted_PTP_QR(mV)")
    if ri_st is None or ri_ptp is None or ri_rms is None or ri_adj is None:
        return  # required columns not present in this schema

    ri_meth = col.get("EMGComp_Method")
    ri_n    = col.get("EMGComp_N")
    ri_slp  = col.get("EMGComp_Slope")
    ri_int  = col.get("EMGComp_Intercept")
    ri_wi   = col.get("EMGComp_InterceptWeight")
    ri_adjm = col.get("EMGComp_Adjustment(mV)")
    ri_pr2  = col.get("EMGComp_PseudoR2")
    ri_rho0 = col.get("EMGComp_Rho_Pre")
    ri_rho  = col.get("EMGComp_Rho_Post")

    ri_extra = [col[c] for c in (extra_group_cols or ()) if c in col]
    dropped  = set(excluded_decisions or ())

    def _in_sample(row) -> bool:
        return ri_out is None or row[ri_out] not in dropped

    # ── Group trial indices by sample key ─────────────────────────────────────
    groups: dict = {}
    for i, row in enumerate(latency_rows):
        st = row[ri_st]
        if st in exclude:
            continue
        if not _in_sample(row):
            continue
        try:
            _p = float(row[ri_ptp])
            _r = float(row[ri_rms])
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(_p) and np.isfinite(_r)):
            continue
        key = (st,) + tuple(row[j] for j in ri_extra)
        groups.setdefault(key, []).append(i)

    # ── Fit + write per group ─────────────────────────────────────────────────
    for key, idxs in groups.items():
        st    = key[0]
        label = " / ".join(str(k) for k in key
                           if k is not None and str(k) not in ("", "n/a"))
        rms_vals = [float(latency_rows[i][ri_rms]) for i in idxs]
        ptp_vals = [float(latency_rows[i][ri_ptp]) for i in idxs]

        r = fit_qr_compensation(rms_vals, ptp_vals, tau=tau, min_trials=min_trials)

        adj = r["adjusted"]
        for k, i in enumerate(idxs):
            row = latency_rows[i]
            row[ri_adj] = adj[k]
            if ri_meth is not None: row[ri_meth] = r["method"]
            if ri_n    is not None: row[ri_n]    = r["n"]
            if ri_slp  is not None: row[ri_slp]  = r["slope"]
            if ri_int  is not None: row[ri_int]  = r["intercept"]
            if ri_wi   is not None: row[ri_wi]   = r["w_intercept"]
            if ri_adjm is not None: row[ri_adjm] = r["adjustment"]
            if ri_pr2  is not None: row[ri_pr2]  = r["pseudo_r2"]
            if ri_rho0 is not None: row[ri_rho0] = r["rho_pre"]
            if ri_rho  is not None: row[ri_rho]  = r["rho_post"]

        if r["status"] == "ok":
            log_callback(
                f"🧮 EMG compensation '{label}': n={r['n']}, "
                f"slope={r['slope']:.3f}, Wi={r['w_intercept']:.2f}, "
                f"adjustment={r['adjustment']:+.4f} mV, "
                f"pseudo-R²={r['pseudo_r2']}, "
                f"rho {r['rho_pre']} → {r['rho_post']}"
            )
            if r["low_n"]:
                log_callback(
                    f"⚠️  EMG compensation '{label}': only {r['n']} trials — the "
                    f"intercept weighting is poorly determined below ~15 "
                    f"(Carson's median sample was 20)"
                )
            if r["rho_post"] is not None and abs(r["rho_post"]) > 0.10:
                log_callback(
                    f"⚠️  EMG compensation '{label}': residual rho="
                    f"{r['rho_post']:+.2f} — the association was not fully "
                    f"removed; inspect the fit before using adjusted values"
                )
            if r["slope"] is not None and r["slope"] < 0:
                log_callback(
                    f"ℹ️  EMG compensation '{label}': slope is negative, so the "
                    f"reference sits above the sample median and adjusted "
                    f"amplitudes are LARGER than unadjusted. This is expected "
                    f"(74 of Carson's 182 participants behaved this way)."
                )
        else:
            log_callback(
                f"🧮 EMG compensation '{label}': {r['status']} "
                f"(n={r['n']}) — adjusted = raw amplitude"
            )


#: Renamed with the mean / median / plateau choice: a median under a "Mean"
#: heading would misdescribe the column. Files written before the rename are
#: read through this, so tab 1d can still update them.
LEGACY_REFERENCE_COLUMNS = {"Reference_Mean(mV)": "Reference_Value(mV)"}


def upgrade_reference_columns(df):
    """Rename pre-rename reference columns in a trials or summary table.

    In place, and returns the table. Where both the old and new names exist
    the new one wins and the old one is dropped.
    """
    for old, new in LEGACY_REFERENCE_COLUMNS.items():
        if old in df.columns:
            if new in df.columns:
                df.drop(columns=[old], inplace=True)
            else:
                df.rename(columns={old: new}, inplace=True)
    return df


def apply_normalisation_pair(main_csv: str, ref_csv: str,
                             stim_map: dict | None = None,
                             plateau_tol: float = 0.10,
                             method: str | None = None) -> str:
    """Apply normalisation from ref_csv to main_csv.

    stim_map : {main_stim_type: ref_stim_type} or None.
        When None, all trials in ref_csv are used as the reference pool.
        When provided, each main stim type is normalised using only the
        corresponding ref stim type trials from ref_csv.
        A ref_stim_type of None means skip that main stim type.
    plateau_tol : fraction of the peak for the plateau rule.
    method : "geomean", "mean", "median" or "plateau". None is the plateau
        rule, which is what this tab did before the choice existed.

    The reference pool is the reference's trials not marked Removed or
    Excluded.
    """
    import os
    import pandas as _pd
    import numpy as _np

    _method = (method or "plateau").strip().lower()
    if _method not in REFERENCE_METHODS:
        _method = "plateau"
    _tol_pct = float(plateau_tol or 0.0) * 100.0

    df_main = upgrade_reference_columns(_pd.read_csv(main_csv))
    df_ref  = _pd.read_csv(ref_csv)

    _ptp_col   = "PTP(mV)"
    _norm_col  = "Normalised_PTP"
    _rtype_col = "Reference_Type"
    _rmean_col = "Reference_Value(mV)"
    _rn_col    = "Reference_N"

    for col in [_norm_col, _rtype_col, _rmean_col, _rn_col,
                "Normalised_PTP_per_PreStimRMS",
                "Normalised_Adjusted_PTP_QR"]:
        if col not in df_main.columns:
            df_main[col] = ""
        df_main[col] = df_main[col].astype(object)

    has_stim_col = "StimType" in df_main.columns and "StimType" in df_ref.columns

    def _norm_per_rms(mask, ref_value):
        """Normalised_PTP_per_PreStimRMS from the row's PTP_per_PreStimRMS.

        That column was computed from the full-precision pre-stimulus RMS;
        the PreStimRMS cell is rounded, so dividing by it disagreed with
        PTP_per_PreStimRMS / Reference_Value. Older files without the column
        fall back to PreStimRMS.
        """
        if "PTP_per_PreStimRMS" in df_main.columns:
            _pr = _pd.to_numeric(df_main.loc[mask, "PTP_per_PreStimRMS"],
                                 errors="coerce")
            df_main.loc[mask, "Normalised_PTP_per_PreStimRMS"] = \
                (_pr / ref_value).round(4)
        elif "PreStimRMS" in df_main.columns:
            _rms = _pd.to_numeric(df_main.loc[mask, "PreStimRMS"],
                                  errors="coerce")
            _p = _pd.to_numeric(df_main.loc[mask, _ptp_col], errors="coerce")
            df_main.loc[mask, "Normalised_PTP_per_PreStimRMS"] = \
                ((_p / ref_value) / _rms).round(4)

    def _update_summary(summary_csv, trials_df):
        """Recompute normalisation columns in a summary CSV from updated trials data."""
        if not os.path.isfile(summary_csv):
            return
        df_sum = upgrade_reference_columns(_pd.read_csv(summary_csv))
        for col in ["Mean_Normalised_PTP", "SD_Normalised_PTP",
                    "Reference_Type", "Reference_Value(mV)", "Reference_N",
                    "Mean_PTP_per_PreStimRMS", "SD_PTP_per_PreStimRMS",
                    "Mean_Normalised_PTP_per_PreStimRMS", "SD_Normalised_PTP_per_PreStimRMS",
                    "Mean_Normalised_Adjusted_PTP_QR", "SD_Normalised_Adjusted_PTP_QR"]:
            if col not in df_sum.columns:
                df_sum[col] = _np.nan
            df_sum[col] = df_sum[col].astype(object)

        clean = trials_df[~trials_df["Outlier_Decision"].isin(EXCLUDED_DECISIONS)].copy()
        for col in ["Normalised_PTP", "PTP_per_PreStimRMS",
                    "Normalised_PTP_per_PreStimRMS",
                    "Normalised_Adjusted_PTP_QR",
                    "Reference_Value(mV)", "Reference_N"]:
            if col in clean.columns:
                clean[col] = _pd.to_numeric(clean[col], errors='coerce')

        # Match on Condition as well as StimType when both tables carry it:
        # a summary row per condition (A·haptic, A·no_haptic) matched on
        # StimType alone was given the mean of every A trial, conditions
        # pooled. Missing conditions read as "" on both sides.
        _by_cond = ("Condition" in df_sum.columns
                    and "Condition" in clean.columns)
        if _by_cond:
            _clean_cond = clean["Condition"].fillna("").astype(str) \
                .replace({"n/a": ""})
        for idx, row in df_sum.iterrows():
            st   = row.get("StimType", "")
            grp  = clean[clean["StimType"] == st] if "StimType" in clean.columns                        else clean
            if _by_cond:
                _c = row.get("Condition", "")
                _c = "" if (_c is None or (isinstance(_c, float)
                                           and _np.isnan(_c))) else str(_c)
                _c = "" if _c == "n/a" else _c
                grp = grp[_clean_cond.loc[grp.index] == _c]
            if len(grp) == 0:
                continue
            # Normalised_PTP
            _g = grp["Normalised_PTP"].dropna() if "Normalised_PTP" in grp.columns else _pd.Series(dtype=float)
            if len(_g) > 0:
                df_sum.at[idx, "Mean_Normalised_PTP"] = round(float(_g.mean()), 4)
                df_sum.at[idx, "SD_Normalised_PTP"]   = round(float(_g.std(ddof=1)), 4) if len(_g) > 1 else _np.nan
            # Reference info — take first non-null value
            for _rc in ["Reference_Type", "Reference_Value(mV)", "Reference_N"]:
                if _rc in grp.columns:
                    _rv = grp[_rc].dropna()
                    _rv = _rv[_rv.astype(str) != ""]
                    if len(_rv) > 0:
                        df_sum.at[idx, _rc] = _rv.iloc[0]
            # PTP_per_PreStimRMS
            _g2 = grp["PTP_per_PreStimRMS"].dropna() if "PTP_per_PreStimRMS" in grp.columns else _pd.Series(dtype=float)
            if len(_g2) > 0:
                df_sum.at[idx, "Mean_PTP_per_PreStimRMS"] = round(float(_g2.mean()), 4)
                df_sum.at[idx, "SD_PTP_per_PreStimRMS"]   = round(float(_g2.std(ddof=1)), 4) if len(_g2) > 1 else _np.nan
            # Normalised_PTP_per_PreStimRMS
            _g3 = grp["Normalised_PTP_per_PreStimRMS"].dropna() if "Normalised_PTP_per_PreStimRMS" in grp.columns else _pd.Series(dtype=float)
            if len(_g3) > 0:
                df_sum.at[idx, "Mean_Normalised_PTP_per_PreStimRMS"] = round(float(_g3.mean()), 4)
                df_sum.at[idx, "SD_Normalised_PTP_per_PreStimRMS"]   = round(float(_g3.std(ddof=1)), 4) if len(_g3) > 1 else _np.nan
            # Normalised_Adjusted_PTP_QR (re-derived against the new reference)
            _g4 = grp["Normalised_Adjusted_PTP_QR"].dropna() if "Normalised_Adjusted_PTP_QR" in grp.columns else _pd.Series(dtype=float)
            if len(_g4) > 0:
                df_sum.at[idx, "Mean_Normalised_Adjusted_PTP_QR"] = round(float(_g4.mean()), 4)
                df_sum.at[idx, "SD_Normalised_Adjusted_PTP_QR"]   = round(float(_g4.std(ddof=1)), 4) if len(_g4) > 1 else _np.nan

        df_sum.to_csv(summary_csv, index=False)

    def _label_of(ref_st):
        if "Stim_Label" not in df_ref.columns:
            return ""
        _l = df_ref.loc[df_ref["StimType"] == ref_st, "Stim_Label"].dropna()
        _l = _l[_l.astype(str).str.strip() != ""]
        return str(_l.iloc[0]) if len(_l) else ""

    if stim_map and has_stim_col:
        # Per-stim-type normalisation
        msgs = []
        for main_st, ref_st in stim_map.items():
            if ref_st is None:
                continue  # user chose to skip this stim type

            # Reference pool: clean trials of ref_st in df_ref
            ref_mask = (df_ref["StimType"] == ref_st) & \
                       (~df_ref["Outlier_Decision"].isin(EXCLUDED_DECISIONS))
            ref_ptps = _pd.to_numeric(
                df_ref.loc[ref_mask, _ptp_col], errors='coerce').dropna().tolist()

            if not ref_ptps:
                msgs.append(f"⚠️  No clean {ref_st} trials in reference")
                continue

            result   = compute_reference_value(ref_ptps, _method, _tol_pct)
            ref_mean = result["value"]
            ref_n    = result["n"]
            ref_type = format_reference_type(result["method"], ref_st,
                                             _label_of(ref_st))

            if not _np.isfinite(ref_mean) or ref_mean <= 0:
                msgs.append(f"⚠️  Could not compute a reference value for {ref_st}")
                continue

            # Apply to matching main stim type
            main_mask = (df_main["StimType"] == main_st) & \
                        (~df_main["Outlier_Decision"].isin(EXCLUDED_DECISIONS))
            ptps = _pd.to_numeric(df_main.loc[main_mask, _ptp_col], errors='coerce')
            df_main.loc[main_mask, _norm_col]  = (ptps / ref_mean).round(4)
            df_main.loc[main_mask, _rtype_col] = ref_type
            df_main.loc[main_mask, _rmean_col] = round(ref_mean, 4)
            df_main.loc[main_mask, _rn_col]    = ref_n
            _norm_per_rms(main_mask, ref_mean)
            # Normalised_Adjusted_PTP_QR = Adjusted_PTP_QR / raw reference value
            if "Adjusted_PTP_QR(mV)" in df_main.columns:
                _adj_vals = _pd.to_numeric(df_main.loc[main_mask, "Adjusted_PTP_QR(mV)"], errors="coerce")
                df_main.loc[main_mask, "Normalised_Adjusted_PTP_QR"] = \
                    (_adj_vals / ref_mean).round(4)
            msgs.append(f"✓  {main_st} → {ref_type} "
                        f"({ref_mean:.3f} mV, n={ref_n})")

        df_main.to_csv(main_csv, index=False)
        # Update summary files
        # Resolved through the layout, not by editing the path.
        # Summary and trials no longer share a folder.
        from .results_layout import sibling as _sib
        _summary_csv_ps      = _sib(main_csv, "summary.csv")
        _summary_with_out_ps = _sib(main_csv, "summary_with_outliers.csv")
        _update_summary(_summary_csv_ps, df_main)
        # summary_with_outliers built from same trials df (all rows, clean filtering inside)
        _update_summary(_summary_with_out_ps, df_main)
        return f"✅  {os.path.basename(main_csv)}:\n" + "\n".join(f"    {m}" for m in msgs)

    else:
        # Single pool — use all clean ref trials regardless of stim type
        ref_mask = ~df_ref["Outlier_Decision"].isin(EXCLUDED_DECISIONS)
        ref_ptps = _pd.to_numeric(
            df_ref.loc[ref_mask, _ptp_col], errors='coerce').dropna().tolist()

        if not ref_ptps:
            return (f"⚠️  {os.path.basename(ref_csv)}: "
                    f"no clean trials found in reference file")

        result   = compute_reference_value(ref_ptps, _method, _tol_pct)
        ref_mean = result["value"]
        ref_n    = result["n"]
        _stem    = os.path.basename(ref_csv)
        for _sfx in ("_trials.csv", ".csv"):
            if _stem.endswith(_sfx):
                _stem = _stem[:-len(_sfx)]
                break
        ref_type = format_reference_type(result["method"], _stem)

        if not _np.isfinite(ref_mean) or ref_mean <= 0:
            return (f"⚠️  {os.path.basename(ref_csv)}: "
                    f"could not compute a reference value")

        mask = ~df_main["Outlier_Decision"].isin(EXCLUDED_DECISIONS)
        ptps = _pd.to_numeric(df_main.loc[mask, _ptp_col], errors='coerce')
        df_main.loc[mask, _norm_col]  = (ptps / ref_mean).round(4)
        df_main.loc[mask, _rtype_col] = ref_type
        df_main.loc[mask, _rmean_col] = round(ref_mean, 4)
        df_main.loc[mask, _rn_col]    = ref_n
        _norm_per_rms(mask, ref_mean)
        # Normalised_Adjusted_PTP_QR = Adjusted_PTP_QR / raw reference value
        if "Adjusted_PTP_QR(mV)" in df_main.columns:
            _adj_vals = _pd.to_numeric(df_main.loc[mask, "Adjusted_PTP_QR(mV)"], errors="coerce")
            df_main.loc[mask, "Normalised_Adjusted_PTP_QR"] = \
                (_adj_vals / ref_mean).round(4)

        df_main.to_csv(main_csv, index=False)

    # _trials_with_outliers.csv removed — _trials.csv contains all trials

    # ── Update summary files ─────────────────────────────────────────────
    from .results_layout import sibling as _sib
    _summary_csv      = _sib(main_csv, "summary.csv")
    _summary_with_out = _sib(main_csv, "summary_with_outliers.csv")
    _update_summary(_summary_csv, df_main)
    # summary_with_outliers uses same df (all rows, clean filtering inside _update_summary)
    _update_summary(_summary_with_out, df_main)

    return (f"✅ {os.path.basename(main_csv)}: "
            f"normalised to {ref_type} = {ref_mean:.4f} mV "
            f"(N={ref_n}, from {os.path.basename(ref_csv)})")
