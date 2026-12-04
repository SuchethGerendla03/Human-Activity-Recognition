"""Raw recordings -> 2.56 s windows -> 111 features per window (the Anguita et al. 2013 pipeline).

  raw acc [g] + gyro [rad/s] at 50 Hz           (degradations are applied here, see degrade.py)
  -> median filter (3) + Butterworth low-pass 20 Hz            remove noise
  -> Butterworth low-pass 0.3 Hz of acc = gravity; body acceleration = acc - gravity
  -> windows of 128 readings, step 64, fully inside one of the 6 activities
  -> 111 statistics per window, UNSCALED (scaling is fit on training data only)
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, medfilt, sosfiltfilt
from scipy.stats import kurtosis, skew

from config import FS, LABELS, RAW_DIR, STEP, WIN

NOISE_FILTER = butter(3, 20.0, btype="low", fs=FS, output="sos")
GRAVITY_FILTER = butter(3, 0.3, btype="low", fs=FS, output="sos")
AXES = "XYZ"
# The 111 features: time-domain statistics per signal (below, 81), axis correlations of body acceleration and
# gyroscope (6), and 3 frequency statistics for every signal except gravity (24)
ALL = ["mean", "std", "min", "max", "median", "iqr", "energy", "skewness", "kurtosis", "meanCross"]
TIME_FEATURES = {
    "bodyAcc-X": ["std", "min", "median", "iqr", "energy", "skewness", "kurtosis", "meanCross"],
    "bodyAcc-Y": ALL[1:],
    "bodyAcc-Z": ALL[1:],
    "gravity-X": ["mean", "std", "iqr"],
    "gravity-Y": ["mean", "std", "energy"],
    "gravity-Z": ["mean", "std", "energy"],
    "gyro-X": ALL,
    "gyro-Y": ALL,
    "gyro-Z": ALL,
    "bodyAccMag": ["min", "max", "median", "iqr", "energy", "skewness", "kurtosis", "meanCross"],
    "gyroMag": ["mean", "std", "min", "iqr", "energy", "skewness", "kurtosis", "meanCross"],
}


def load_raw():
    """-> label segments (exp, user, activity, start, end; 0-based, end-exclusive), {exp: (user, acc, gyro)}."""
    labels = np.loadtxt(RAW_DIR / "labels.txt", dtype=int)
    labels[:, 3] -= 1
    recordings = {}
    for exp, user in np.unique(labels[:, :2], axis=0):
        acc = np.loadtxt(RAW_DIR / f"acc_exp{exp:02d}_user{user:02d}.txt")
        gyro = np.loadtxt(RAW_DIR / f"gyro_exp{exp:02d}_user{user:02d}.txt")
        recordings[int(exp)] = (int(user), acc, gyro)
    return labels, recordings


def denoise(x):
    return sosfiltfilt(NOISE_FILTER, medfilt(x, kernel_size=[3, 1]), axis=0)


def make_windows(labels, recordings, degrade=None):
    """Filter each recording and cut it into windows; degrade(acc, gyro, exp) is applied to the raw signals first.

    Windows depend only on the labels, so every degraded version has the same rows as the clean one.
    -> ids (subject, exp, start, activity) and total acc, body acc, gyro windows, each (n, 128, 3).
    """
    ids, windows = [], []
    for exp, (user, acc, gyro) in sorted(recordings.items()):
        if degrade:
            acc, gyro = degrade(acc, gyro, exp)
        total = denoise(acc)
        body = total - sosfiltfilt(GRAVITY_FILTER, total, axis=0)
        gyro = denoise(gyro)
        for _, _, activity, start, end in labels[(labels[:, 0] == exp) & np.isin(labels[:, 2], LABELS)]:
            for s in range(start, end - WIN + 1, STEP):
                ids.append((user, exp, s, activity))
                windows.append((total[s:s + WIN], body[s:s + WIN], gyro[s:s + WIN]))
    total, body, gyro = (np.array(w) for w in zip(*windows))
    return pd.DataFrame(ids, columns=["subject", "exp", "start", "activity"]), total, body, gyro


def time_stats(x):
    q75, q25 = np.percentile(x, [75, 25], axis=1)
    centred = x - x.mean(1, keepdims=True)
    return {"mean": x.mean(1), "std": x.std(1, ddof=1), "min": x.min(1), "max": x.max(1),
            "median": np.median(x, axis=1), "iqr": q75 - q25, "energy": (x * x).mean(1),
            "skewness": np.nan_to_num(skew(x, axis=1)), "kurtosis": np.nan_to_num(kurtosis(x, axis=1)),
            "meanCross": (np.sign(centred[:, 1:]) != np.sign(centred[:, :-1])).mean(1)}


def freq_stats(x):
    power = np.abs(np.fft.rfft(x, axis=1))[:, 1:65] ** 2       # FFT bins 1..64 = 0.39-25 Hz (DC dropped)
    freqs = np.arange(1, 65) * FS / x.shape[1]
    total = power.sum(1)
    p = power / np.where(total > 0, total, 1)[:, None]
    return {"domFreq": freqs[power.argmax(1)], "meanFreq": (p * freqs).sum(1),
            "specEntropy": -(p * np.log(np.where(p > 0, p, 1))).sum(1) / np.log(64)}


def corr(u, v):
    u, v = u - u.mean(1, keepdims=True), v - v.mean(1, keepdims=True)
    den = np.sqrt((u * u).sum(1) * (v * v).sum(1))
    return np.where(den > 0, (u * v).sum(1) / np.where(den > 0, den, 1), 0.0)


def extract_features(total, body, gyro):
    """Windows (n, 128, 3) -> DataFrame with the 111 unscaled features."""
    gravity = total - body
    signals = {f"{name}-{a}": arr[:, :, i] for name, arr in (("bodyAcc", body), ("gravity", gravity), ("gyro", gyro))
               for i, a in enumerate(AXES)}
    signals["bodyAccMag"] = np.linalg.norm(body, axis=2)        # magnitudes do not depend on phone orientation
    signals["gyroMag"] = np.linalg.norm(gyro, axis=2)
    feats = {}
    for name, x in signals.items():
        stats = time_stats(x)
        feats.update({f"{name}-{k}": stats[k] for k in TIME_FEATURES[name]})
    for name, arr in (("bodyAcc", body), ("gyro", gyro)):
        for i, j in ((0, 1), (0, 2), (1, 2)):
            feats[f"{name}-corr-{AXES[i]}{AXES[j]}"] = corr(arr[:, :, i], arr[:, :, j])
    for name, x in signals.items():
        if not name.startswith("gravity"):
            feats.update({f"{name}-{k}": v for k, v in freq_stats(x).items()})
    return pd.DataFrame(feats)
