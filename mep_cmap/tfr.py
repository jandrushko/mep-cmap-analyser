"""Time-frequency (Morlet wavelet) power for the filter preview.

Moved from the desktop's filter-preview window (filter_preview.py, where it
lived as nested functions inside the Tk dialog) so the browser edition shows
the same view from the same code. The maths is unchanged; the kernel cache
now includes the sampling rate in its key, since it is no longer inside one
window that fixes it. No Tkinter, no plotting.

Defaults are the window's: fixed 40 ms windows ("eeglab"), else 6 cycles;
100 frequencies from 10 Hz to min(1000 Hz, Nyquist); raw signal; averaged
across trials; dB baseline; robust 2-98 % colour limits; marginal 2-80 ms.
"""
import numpy as np

EPS = 1e-12
N_FREQS = 100
DEFAULTS = {"method": "eeglab", "w_cycles": 6.0, "fixed_ms": 40.0, "norm_scale": False,
            "log_freq": False, "baseline_norm": True, "use_raw": True, "colours": "robust",
            "average": True, "fmin": 10.0, "fmax": 1000.0,
            "marg_start_ms": 2.0, "marg_end_ms": 80.0, "marg_stat": "mean"}

_kernel_cache = {}


def morlet_kernel(f0_hz, fs, s_samples, L=None):
    s_samples = float(max(s_samples, 1e-9))
    if L is None: L = int(np.ceil(12.0 * s_samples)) | 1
    half = L//2; n = np.arange(-half, half+1); tt = n/fs
    gauss = np.exp(-0.5*(n/s_samples)**2); carrier = np.exp(1j*2*np.pi*f0_hz*tt)
    w = gauss*carrier
    w /= np.sqrt(np.sum(np.abs(w)**2) + 1e-20)
    return w


def build_kernel_cache(freqs_arr, seg_len_n, method, fs, w_cycles=6.0,
                       fixed_ms=40.0, norm_scale=False):
    """A list of (N_fft, pad, kern_fft), one per frequency, cached by every
    parameter that shapes the kernels (sampling rate included)."""
    from scipy.fft import next_fast_len, fft as _sfft
    key = (method, float(fs), round(w_cycles, 4), round(fixed_ms, 4),
           norm_scale, seg_len_n, tuple(np.round(freqs_arr, 4)))
    if key in _kernel_cache:
        return _kernel_cache[key]

    entries = []
    if method == "fixed":
        s_const = (float(fixed_ms) / 1000.0 / 6.0) * fs
        L_const = int(np.ceil(12.0 * s_const)) | 1
    for f0 in freqs_arr:
        if method == "cycles":
            s = (float(w_cycles) / (2.0 * np.pi * float(f0))) * fs
            wv = morlet_kernel(f0, fs, s)
        else:
            wv = morlet_kernel(f0, fs, s_const, L=L_const)
        wv_r = np.conj(wv[::-1])
        pad = len(wv) // 2
        N = next_fast_len(seg_len_n + 2 * pad + len(wv_r))
        k_buf = np.zeros(N, dtype=np.complex128)
        k_buf[:len(wv_r)] = wv_r
        entries.append((N, pad, _sfft(k_buf)))
    _kernel_cache[key] = entries
    return entries


def morlet_power(x, fs, freqs_arr, method, w_cycles=6.0, fixed_ms=40.0, norm_scale=False):
    """Power, frequencies x samples, by cached kernel FFTs (each frequency at
    its own optimal FFT length)."""
    from scipy.fft import fft as _sfft, ifft as _sifft
    x = np.asarray(x, float)
    n = x.size
    freqs_arr = np.asarray(freqs_arr)
    entries = build_kernel_cache(freqs_arr, n, method, fs, w_cycles, fixed_ms, norm_scale)
    P = np.empty((len(freqs_arr), n), dtype=np.float64)
    for i, (N, pad, KERN) in enumerate(entries):
        s_buf = np.zeros(N, dtype=float)
        seg_padded = np.pad(x, (pad, pad), 'reflect')
        s_buf[:len(seg_padded)] = seg_padded
        coef = _sifft(_sfft(s_buf) * KERN)
        c = coef[pad:pad + n]
        if norm_scale:
            s = (float(w_cycles) / (2.0 * np.pi * float(freqs_arr[i]))) * fs
            c = c / np.sqrt(max(s, 1e-12))
        P[i, :] = np.abs(c) ** 2
    return P


def cycles_power(x, fs, freqs, w_cycles, norm_scale=False):
    return morlet_power(x, fs, np.asarray(freqs), "cycles", w_cycles=w_cycles, norm_scale=norm_scale)


def fixed_window_power(x, fs, freqs, fixed_ms):
    return morlet_power(x, fs, np.asarray(freqs), "fixed", fixed_ms=fixed_ms)


def uniform_length(segments, desired_len):
    """Every segment padded (reflect) or trimmed to *desired_len* samples."""
    segs = []
    for seg in segments:
        seg = np.asarray(seg, float)
        if len(seg) == desired_len:
            segs.append(seg)
        elif len(seg) > desired_len:
            segs.append(seg[:desired_len])
        else:
            segs.append(np.pad(seg, (0, desired_len-len(seg)), mode="reflect"))
    return segs


def frequencies(fmin_req, fmax_req, nyq, log_spaced, n_freqs=N_FREQS):
    """The frequency grid, clamped to (1 Hz, Nyquist]."""
    fmin = max(1.0, min(float(fmin_req), nyq-1.0))
    fmax = max(fmin+1.0, min(float(fmax_req), nyq))
    return (np.logspace(np.log10(fmin), np.log10(fmax), n_freqs)
            if log_spaced else np.linspace(fmin, fmax, n_freqs))


def power(segs, fs, freqs, method, w_cycles=6.0, fixed_ms=40.0, norm_scale=False,
          average=True, trial=0):
    """Trial-averaged (or one trial's) power, and the note naming the trial."""
    def one(s):
        if method == "eeglab":
            return fixed_window_power(s, fs, freqs, fixed_ms)
        return cycles_power(s, fs, freqs, w_cycles=w_cycles, norm_scale=bool(norm_scale))
    if average:
        return np.mean([one(s) for s in segs], axis=0), None
    cur = max(0, min(len(segs)-1, int(trial)))
    return one(segs[cur]), f"Trial {cur+1}/{len(segs)}"


def time_axis(pre_ms, post_ms, n):
    return np.linspace(-pre_ms, post_ms, n, endpoint=True)


def baseline(P, t_axis, pre_ms, baseline_norm=True):
    """(P, unit): clamped against log(0); in dB relative to the early
    pre-stimulus baseline when *baseline_norm*."""
    P = np.maximum(P, EPS)
    if baseline_norm:
        bmask = (t_axis >= -pre_ms) & (t_axis <= -pre_ms/2.0)
        if not bmask.any(): bmask = (t_axis >= -pre_ms) & (t_axis <= -2*pre_ms/3.0)
        B = np.maximum(P[:, bmask].mean(axis=1, keepdims=True), EPS)
        return 10.0*np.log10(P/B), "dB"
    return P, "a.u."


def colour_limits(P, mode="robust"):
    """(vmin, vmax, note)."""
    if mode == "robust":
        vmin = float(np.nanpercentile(P, 2.0)); vmax = float(np.nanpercentile(P, 98.0)); note = " (robust 2\u201398%)"
    else:
        vmin = float(np.nanmin(P)); vmax = float(np.nanmax(P)); note = " (full range)"
    if not np.isfinite(vmin) or not np.isfinite(vmax) or (vmin == vmax):
        vmin, vmax = (0.0, 1.0) if not np.isfinite(vmin+vmax) else (vmin-1.0, vmax+1.0)
    return vmin, vmax, note


def marginal(P, t_axis, freqs, start_ms, end_ms, post_ms, stat="mean", baseline_norm=True):
    """The frequency marginal over a time window: (marg, peak_freq, com_freq)."""
    win = (t_axis >= start_ms) & (t_axis <= end_ms)
    if not np.any(win): win = (t_axis >= 0.0) & (t_axis <= post_ms)
    W = P[:, win]
    if stat == "max": marg = np.max(W, axis=1)
    elif stat == "p95": marg = np.percentile(W, 95, axis=1)
    else: marg = np.mean(W, axis=1)
    peak_freq = float(freqs[int(np.argmax(marg))])
    marg_lin = np.power(10.0, marg/10.0) if baseline_norm else (marg+0.0)
    com_freq = float(np.sum(freqs*marg_lin)/np.sum(marg_lin))
    return marg, peak_freq, com_freq
