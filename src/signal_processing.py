"""Resampling and anti-aliased rate reduction."""
import numpy as np
from scipy.signal import cheby1, sosfiltfilt


def common_segments(t_a, x_a, t_g, x_g, rate_hz, max_gap_s):
    """Put two irregularly sampled 3-axis signals on one uniform grid.

    Recordings are cut wherever either sensor has a gap longer than max_gap_s,
    so interpolation never invents motion across a dropout.
    Returns a list of (T, 6) arrays.
    """
    def pieces(t):
        cut = np.flatnonzero(np.diff(t) > max_gap_s) + 1
        return [(p[0], p[-1]) for p in np.split(t, cut) if len(p) > 1]

    out = []
    for a0, a1 in pieces(t_a):
        for g0, g1 in pieces(t_g):
            lo, hi = max(a0, g0), min(a1, g1)
            n = int(np.floor((hi - lo) * rate_hz + 1e-6)) + 1
            if hi <= lo or n < 2:
                continue
            grid = lo + np.arange(n) / rate_hz
            cols = [np.interp(grid, t_a, x_a[:, i]) for i in range(3)]
            cols += [np.interp(grid, t_g, x_g[:, i]) for i in range(3)]
            out.append(np.stack(cols, 1))
    return out


def antialias(x, factor):
    """Zero-phase low-pass below the NEW Nyquist frequency (no decimation yet)."""
    if factor == 1:
        return x
    sos = cheby1(8, 0.05, 0.8 / factor, output="sos")
    return sosfiltfilt(sos, x, axis=0, padlen=min(len(x) - 1, 30 * factor))


def reduced_windows(segment, factor, length, step):
    """Filter the segment, cut windows at the base rate, then keep every k-th sample.

    Cutting first means every sampling rate is scored on the same moments in time.
    """
    y = antialias(segment, factor)
    starts = range(0, len(y) - length + 1, step)
    w = [y[s:s + length:factor] for s in starts]
    return np.stack(w) if w else np.empty((0, -(-length // factor), y.shape[1]))
