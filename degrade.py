"""Simulated real-world problems, applied to the RAW signals of a whole recording (before preprocessing).

  rotation  phone held at another angle: one fixed rotation per recording, same for acc and gyro
  sampling  lower sampling rate: anti-alias low-pass + keep every k-th reading, then interpolate back to 50 Hz
  sensor    cheap sensor: per-axis gain error and bias (fixed per recording), white noise, clipping

Random draws are seeded per (factor, recording) and shared by all levels, so levels differ only in severity.
"""
import numpy as np
from scipy.signal import decimate
from scipy.spatial.transform import Rotation

from config import FACTORS, ROTATION_DEG, SAMPLING_K, SEED, SENSOR


def rng(factor, exp):
    return np.random.default_rng([SEED, FACTORS.index(factor), exp])


def rotate(acc, gyro, exp, level):
    axis = rng("rotation", exp).standard_normal(3)
    R = Rotation.from_rotvec(np.deg2rad(ROTATION_DEG[level]) * (axis / np.linalg.norm(axis))).as_matrix()
    return acc @ R.T, gyro @ R.T


def downsample(x, k):
    t = np.arange(len(x))
    y = decimate(x, k, ftype="iir", zero_phase=True, axis=0)      # y[i] ~ x[i*k], low-passed
    return np.column_stack([np.interp(t, t[::k], y[:, c]) for c in range(x.shape[1])])


def sensor_faults(acc, gyro, exp, level):
    p, r = SENSOR[level], rng("sensor", exp)
    out = []
    for x, kind in ((acc, "acc"), (gyro, "gyro")):
        gain, bias, noise = r.standard_normal(3), r.standard_normal(3), r.standard_normal(x.shape)
        y = x * (1 + p["gain"] * gain) + p[f"bias_{kind}"] * bias + p[f"noise_{kind}"] * noise
        clip = p[f"clip_{kind}"]
        out.append(y if clip is None else np.clip(y, -clip, clip))
    return out


def degrade(factor, level):
    """-> function (acc, gyro, exp) -> degraded (acc, gyro)."""
    if factor == "rotation":
        return lambda acc, gyro, exp: rotate(acc, gyro, exp, level)
    if factor == "sampling":
        return lambda acc, gyro, exp: (downsample(acc, SAMPLING_K[level]), downsample(gyro, SAMPLING_K[level]))
    return lambda acc, gyro, exp: sensor_faults(acc, gyro, exp, level)
