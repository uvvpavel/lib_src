# Copyright 2026 XMOS LIMITED.
# This Software is subject to the terms of the XMOS Public Licence: Version 1.
"""
Spec tests (filter scaling and saturation contract) on the bit-exact host models.

Each filter is an adapter giving its model, the exact reference (lib_src.spec_ref) using
the same integer coefficients, its polyphase branches and its rates (up by ``up``, then
down by ``down``). Every test runs with both coefficient sets. Known spec bugs not yet
fixed are strict xfails.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest
from scipy import signal

from lib_src import headroom, spec_ref, stimulus

SETS = ["abs", "hr"]


@dataclass
class Filter:
    name: str
    up: int
    down: int
    fs_in: int
    run: Callable             # (set, x) -> y
    ref: Callable             # (set, x) -> y
    branches: Callable        # (set) -> list of branch tap arrays in delay order
    taps_float: Callable      # (set) -> prototype at the up rate, xup gain included
    clamp: tuple = spec_ref.CPU_CLAMP
    tol: int = 1              # LSB: 1 on CPU engines, the per-product rounding bound on the VPU
    xfail: dict = None        # test name -> reason

    @property
    def fs_out(self):
        return self.fs_in * self.up // self.down


FILTERS = [
]


def params(test):
    out = []
    for f in FILTERS:
        for s in SETS:
            marks = []
            if f.xfail and test in f.xfail:
                marks.append(pytest.mark.xfail(strict=True, reason=f.xfail[test]))
            out.append(pytest.param(f, s, id=f"{f.name}-{s}", marks=marks))
    return out


def trim(f, y, r):
    n = min(len(y), len(r))
    return np.asarray(y)[:n], np.asarray(r)[:n]


@pytest.mark.parametrize("f,s", params("adversarial"))
def test_adversarial(f, s):
    """Every branch at its largest magnitude: clamped reference within tolerance, no sign flips.

    Each burst is tried at every input alignment so it lines up with each output phase.
    """
    for taps in f.branches(s):
        for negative in (False, True):
            for shift in range(f.down):
                x = stimulus.adversarial(taps, negative=negative, pad=len(taps) + shift)
                x = x[:len(x) - len(x) % f.down]
                y, r = trim(f, f.run(s, x), f.ref(s, x))
                assert spec_ref.sign_flips(y, r) == 0
                assert spec_ref.max_abs_error(y, r) <= f.tol


@pytest.mark.parametrize("f,s", params("recovery"))
def test_saturation_recovery(f, s):
    """Once the burst has left the delay lines, output equals a run of the sine alone."""
    taps = max(f.branches(s), key=lambda b: np.abs(b).sum())
    burst = stimulus.adversarial(taps, pad=0)
    burst = np.concatenate([burst, np.zeros((-len(burst)) % (f.up * f.down), np.int64)])
    tail = stimulus.sine(1000, f.fs_in, 4096)
    y = f.run(s, np.concatenate([burst, tail]))
    ref = f.run(s, np.concatenate([np.zeros(len(burst), np.int64), tail]))
    settle_in = len(burst) + len(f.taps_float(s)) // f.up + 1
    start = settle_in * f.up // f.down
    assert np.array_equal(y[start:], ref[start:])


@pytest.mark.parametrize("f,s", params("fs4"))
def test_fs4(f, s):
    """Set H: no output saturates. Set A: outputs saturate cleanly and never wrap."""
    n = 64 * len(f.taps_float(s))
    n -= n % (f.up * f.down)
    x = stimulus.fs4_upsampler(n) if f.up > 1 else stimulus.fs4_downsampler(f.down, n)
    y, r = trim(f, f.run(s, x), f.ref(s, x))
    if s == "hr":
        assert np.abs(y[len(y) // 2:]).max() < spec_ref.INT32_MAX
    assert spec_ref.sign_flips(y, r) == 0
    assert spec_ref.max_abs_error(y, r) <= f.tol


@pytest.mark.parametrize("f,s", params("dc"))
def test_idle_and_dc(f, s):
    """Zero in gives exactly zero out; DC output matches the rounded reference.

    CPU engines match exactly; the VPU rounds each product, so it matches within its bound.
    """
    n = 8 * len(f.taps_float(s))
    n -= n % (f.up * f.down)
    assert not np.any(f.run(s, stimulus.dc(0, n)))
    for level in (1, -1, 2**30, -(2**30)):
        x = stimulus.dc(level, n)
        y, r = trim(f, f.run(s, x), f.ref(s, x))
        assert spec_ref.max_abs_error(y, r) <= (0 if f.tol == 1 else f.tol), f"DC {level}"


def response_db(h_up, f):
    _, r = signal.freqz(h_up / f.up, worN=[2 * np.pi * 1000 / (f.fs_in * f.up)])
    return 20 * np.log10(np.abs(r[0]))


@pytest.mark.parametrize("f,s", params("level"))
def test_passband_level(f, s):
    """A 1 kHz -6 dBFS sine comes out at the filter's quantised response, within 0.05 dB.

    Set A is 0 dB within the design ripple; Set H is the Set A level scaled by the headroom gain.
    """
    x = stimulus.sine(1000, f.fs_in, 16000 - 16000 % (f.up * f.down))
    y = f.run(s, x).astype(np.float64)
    seg = y[len(y) // 4:]
    t = np.arange(len(seg)) / f.fs_out
    basis = np.column_stack([np.sin(2 * np.pi * 1000 * t), np.cos(2 * np.pi * 1000 * t)])
    amp = np.hypot(*np.linalg.lstsq(basis, seg, rcond=None)[0])
    level_db = 20 * np.log10(amp / (10 ** (-6 / 20) * spec_ref.INT32_MAX))
    assert abs(level_db - response_db(f.taps_float(s), f)) < 0.05
    h_abs = f.taps_float("abs") / f.up
    if s == "abs":
        ripple_db = 20 * np.log10(headroom.peak_gain(h_abs))
        assert abs(level_db) <= max(ripple_db, 0.05) + 0.05
    else:
        g = headroom.headroom_gain(headroom.peak_gain(h_abs))
        assert abs(level_db - (response_db(f.taps_float("abs"), f) + 20 * np.log10(g))) < 0.05
