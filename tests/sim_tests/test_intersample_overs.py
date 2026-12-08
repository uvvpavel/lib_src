# Copyright 2026 XMOS LIMITED.
# This Software is subject to the terms of the XMOS Public Licence: Version 1.
"""
Check both coefficient sets on the host C models and the generated VPU voice coefficients.

With the default (headroom) set, full-scale signals with intersample peaks must not saturate
and converting paths must attenuate by the 3.1 dB headroom. With the absolute-level set
(SRC_COEFS_ABSOLUTE_LEVEL=1) the passband gain must be unity.
"""
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from lib_src import coefs, headroom, spec_ref, stimulus
from lib_src.voice import design

TEST_DIR = Path(__file__).resolve().parent
LIB_DIR = TEST_DIR.parents[1] / "lib_src"

HEADROOM_DB = headroom.HEADROOM_DB
SR_LIST = (44100, 48000, 88200, 96000, 176400, 192000)
NUM_SAMPLES = 8190            # Multiple of 3 for the DS3 model
SAT_LEVEL = 0x7FFFFF00        # Largest 24-bit output; also below the 32-bit FF3 saturation level
FS4_FULL_SCALE = [2**31 - 1, 2**31 - 1, -2**31, -2**31]
TONE_HZ = 1000
TONE_AMPLITUDE = 0.5
LEVEL_TOL_DB = 0.05

# Model name: (include dirs, source globs), relative to TEST_DIR
MODELS = {
}


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """Build every host model with both coefficient sets: {(name, absolute_level): binary}."""
    cc = shutil.which("cc") or shutil.which("gcc")
    assert cc, "No host C compiler found"
    out_dir = tmp_path_factory.mktemp("src_models")
    binaries = {}
    for name, (includes, globs) in MODELS.items():
        sources = [str(s) for g in globs for s in sorted(TEST_DIR.glob(g))]
        inc_flags = [f"-I{TEST_DIR / i}" for i in includes] + [f"-I{LIB_DIR / 'api'}"]
        for absolute in (0, 1):
            binary = out_dir / f"{name}_{absolute}"
            cmd = [cc, "-O2", "-w", "-D__int64=int64_t", f"-DSRC_COEFS_ABSOLUTE_LEVEL={absolute}",
                   *inc_flags, *sources, "-o", str(binary), "-lm"]
            result = subprocess.run(cmd, capture_output=True, text=True)
            assert result.returncode == 0, result.stderr
            binaries[(name, absolute)] = binary
    return binaries


def write_dat(path, samples):
    path.write_text("\n".join(str(int(s)) for s in samples) + "\n")


def read_dat(path):
    return np.loadtxt(path, dtype=np.int64, ndmin=1)


def tone(rate, num_samples):
    n = np.arange(num_samples)
    return np.round(TONE_AMPLITUDE * (2**31 - 1) * np.sin(2 * np.pi * TONE_HZ * n / rate))


def fs4_pattern(num_samples):
    return np.resize(FS4_FULL_SCALE, num_samples)


def tone_level_db(samples, rate):
    """Level of the TONE_HZ component relative to the input tone, from a fit over the settled half."""
    y = samples[len(samples) // 2:].astype(np.float64)
    w = 2 * np.pi * TONE_HZ / rate * np.arange(len(y))
    basis = np.stack([np.sin(w), np.cos(w), np.ones_like(w)], axis=1)
    coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
    return 20 * math.log10(math.hypot(coef[0], coef[1]) / (TONE_AMPLITUDE * (2**31 - 1)))


def settled_peak(samples):
    """Peak over the settled half; the abrupt full-scale onset is a step, not a passband signal."""
    return np.abs(samples[len(samples) // 2:]).max()


def run_model(binary, args, cwd):
    result = subprocess.run([str(binary), *args], input=" ", capture_output=True, text=True, cwd=cwd)
    assert result.returncode == 0 and "ERROR" not in result.stdout, result.stdout + result.stderr


def trim(y, r):
    n = min(len(y), len(r))
    return np.asarray(y)[:n], np.asarray(r)[:n]
