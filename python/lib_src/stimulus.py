# Copyright 2026 XMOS LIMITED.
# This Software is subject to the terms of the XMOS Public Licence: Version 1.
"""
Test signals of the lib_src filter scaling and saturation spec. All are int64 arrays of
Q31 samples at the filter's input rate.
"""
import numpy as np

INT32_MAX = 2**31 - 1
INT32_MIN = -(2**31)


def adversarial(branch_taps, factor=1, negative=False, pad=None):
    """Input that drives one polyphase branch to its largest sum, FS * L1.

    ``branch_taps`` are the branch's coefficients in delay order (tap k multiplies the
    input k samples back). For an interpolator by ``factor`` the input is at the low rate
    and each branch tap is one low-rate sample apart; for a decimator pass the whole
    prototype with factor 1. With ``negative`` the signs flip and the negative samples
    are -2**31. Zeros of length ``pad`` (default the branch length) surround the burst.
    """
    c = np.asarray(branch_taps, dtype=np.int64)[::-1]
    s = np.where(c >= 0, 1, -1) * (-1 if negative else 1)
    burst = np.where(s > 0, INT32_MAX, INT32_MIN if negative else -INT32_MAX)
    pad = len(c) if pad is None else pad
    z = np.zeros(pad, dtype=np.int64)
    return np.concatenate([z, burst, z])


def fs4_upsampler(n):
    """Full-scale [1, 1, -1, -1]: a sine at fs/4 with peak sqrt(2) FS."""
    return np.resize(np.array([INT32_MAX, INT32_MAX, -INT32_MAX, -INT32_MAX], dtype=np.int64), n)


def fs4_downsampler(factor, n):
    """Full-scale square wave at f_out/4: 2*factor samples high, 2*factor low at f_in."""
    period = np.concatenate([np.full(2 * factor, INT32_MAX), np.full(2 * factor, -INT32_MAX)])
    return np.resize(period.astype(np.int64), n)


def dc(level, n):
    return np.full(n, level, dtype=np.int64)


def sine(freq, fs, n, dbfs=-6.0):
    t = np.arange(n) / fs
    return np.round(10 ** (dbfs / 20) * INT32_MAX * np.sin(2 * np.pi * freq * t)).astype(np.int64)


def recovery(burst, freq, fs, n):
    """The adversarial ``burst`` followed by a -6 dBFS sine of ``n`` samples."""
    return np.concatenate([np.asarray(burst, dtype=np.int64), sine(freq, fs, n)])
