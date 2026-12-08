"""
waveforms.py -- turn a description ("1 MHz sine at 2.5 GS/s") into DAC codes.

The Proteus plays back a *segment*: a list of samples clocked out at the
sample rate. Two hardware rules shape everything here:

  1. Segment length must be a whole multiple of the granularity
     (we use 64 samples, which satisfies every Proteus model) and at
     least the minimum length (we use 1024 samples).
  2. For a waveform to loop without a glitch, the segment must hold a
     whole number of cycles. So we pick the cycle count first and let
     the actual frequency land as close as possible to the request.

DAC codes are unsigned: 16-bit mode uses 0..65535 (mid-scale 32768),
8-bit mode uses 0..255 (mid-scale 128). Samples go over the wire
little-endian, 2 bytes each in 16-bit mode, 1 byte in 8-bit mode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

GRANULARITY = 64
MIN_LENGTH = 1024
MAX_LENGTH = 64_000_000  # keep downloads sane; memory is larger on most units


@dataclass
class SegmentPlan:
    length: int            # samples in the segment
    cycles: int            # whole cycles that fit
    actual_freq: float     # frequency you'll really get, Hz


def plan_segment(freq: float, sample_rate: float, min_cycles: int = 1) -> SegmentPlan:
    """Choose a segment length holding whole cycles, as close to `freq` as possible.

    Strategy: try cycle counts 1, 2, 3 ... and keep the one whose rounded
    length gives the smallest frequency error. More cycles = finer frequency
    resolution, at the cost of memory.
    """
    if freq <= 0 or sample_rate <= 0:
        raise ValueError("frequency and sample rate must be positive")
    if freq > sample_rate / 2:
        raise ValueError(f"{freq} Hz is above Nyquist ({sample_rate / 2} Hz)")

    best: SegmentPlan | None = None
    for cycles in range(max(1, min_cycles), 4097):
        ideal = cycles * sample_rate / freq
        length = max(MIN_LENGTH, round(ideal / GRANULARITY) * GRANULARITY)
        if length > MAX_LENGTH:
            break
        actual = cycles * sample_rate / length
        if best is None or abs(actual - freq) < abs(best.actual_freq - freq):
            best = SegmentPlan(length, cycles, actual)
        if abs(actual - freq) / freq < 1e-6:
            break
    if best is None:
        raise ValueError("frequency too low for available memory at this sample rate")
    return best


def shape(name: str, n: int, cycles: int, duty: float = 0.5, seed: int = 0) -> np.ndarray:
    """Return n samples in the range -1..+1 for the named shape."""
    phase = (np.arange(n) * cycles / n) % 1.0  # 0..1 sawtooth, `cycles` times
    name = name.lower()
    if name == "sine":
        return np.sin(2 * np.pi * phase)
    if name == "square":
        return np.where(phase < 0.5, 1.0, -1.0)
    if name == "pulse":
        return np.where(phase < duty, 1.0, -1.0)
    if name == "triangle":
        return 1 - 4 * np.abs(phase - 0.5)
    if name in ("ramp", "sawtooth"):
        return 2 * phase - 1
    if name == "dc":
        return np.zeros(n)
    if name == "noise":
        return np.clip(np.random.default_rng(seed).normal(0, 0.3, n), -1, 1)
    raise ValueError(f"unknown shape '{name}'")


def pad_to_granularity(x: np.ndarray) -> np.ndarray:
    """Pad an arbitrary user waveform to a legal segment length (repeats last value)."""
    n = max(MIN_LENGTH, math.ceil(len(x) / GRANULARITY) * GRANULARITY)
    if n == len(x):
        return x
    return np.concatenate([x, np.full(n - len(x), x[-1] if len(x) else 0.0)])


def to_dac_bytes(x: np.ndarray, dac_bits: int) -> bytes:
    """Map -1..+1 floats to unsigned DAC codes and pack little-endian."""
    x = np.clip(np.asarray(x, dtype=float), -1.0, 1.0)
    full = 2**dac_bits - 1
    codes = np.round((x + 1.0) / 2.0 * full)
    dtype = "<u2" if dac_bits == 16 else "u1"
    return codes.astype(dtype).tobytes()
