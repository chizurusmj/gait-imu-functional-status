"""Raw recordings -> aligned signals, walking interval, gait measures and analysis windows."""
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from . import config as cfg

# walking-interval detector
STD_WIN = 50              # 0.1-s rolling standard deviation
SMOOTH_WIN = 250          # 0.5-s moving average of the envelope
THRESHOLD_FRAC = 0.15     # threshold = P15 + 0.15 (P85 - P15)
GAP_CLOSE_S = 0.4         # above-threshold segments closer than this are merged
MIN_RUN_S = 1.0           # shorter segments are discarded

# low-pass filter of the analysis signals
CUTOFF_HZ, FILTER_ORDER = 10.0, 4

# stride-period search band (s): one stride of one foot at any plausible walking speed
STRIDE_BAND = (0.6, 2.0)


def load_sensor(path):
    """-> (time_ms, values (n, 6)); rows in which all six axes are zero are removed."""
    frame = pd.read_csv(path)
    time = pd.to_numeric(frame["time_ms"], errors="coerce").to_numpy(dtype=float)
    values = frame[cfg.AXES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    keep = ~(values == 0.0).all(axis=1) & np.isfinite(values).all(axis=1) & np.isfinite(time)
    return time[keep], values[keep]


def load_trial(participant, trial, recordings_dir=None):
    """Align the three sensors of one trial to a common 2-ms grid.

    For each grid point the first sample at or after it is taken (no interpolation).
    Returns (grid in ms, {sensor: values (n, 6)}).
    """
    folder = (cfg.RECORDINGS_DIR if recordings_dir is None else recordings_dir) / participant / trial
    data = {sensor: load_sensor(folder / f"{sensor}.csv") for sensor in cfg.SENSORS}
    start = max(t[0] for t, _ in data.values())
    stop = min(t[-1] for t, _ in data.values())
    grid = np.arange(start, stop + 0.1, 1000.0 / cfg.FS)
    aligned = {}
    for sensor, (t, values) in data.items():
        idx = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
        aligned[sensor] = values[idx]
    return grid, aligned


def magnitudes(values):
    """(n, 6) -> acceleration and angular-velocity magnitudes."""
    return np.linalg.norm(values[:, :3], axis=1), np.linalg.norm(values[:, 3:], axis=1)


def _envelope(acc_norm, gyro_norm):
    a = pd.Series(acc_norm).rolling(STD_WIN, center=True, min_periods=1).std()
    g = pd.Series(gyro_norm).rolling(STD_WIN, center=True, min_periods=1).std()
    env = a / (a.median() + 1e-9) + g / (g.median() + 1e-9)
    return env.rolling(SMOOTH_WIN, center=True, min_periods=1).mean().to_numpy()


def _runs_above(mask, gap_close, min_run):
    if not mask.any():
        return []
    idx = np.flatnonzero(mask)
    breaks = np.flatnonzero(np.diff(idx) > gap_close)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return [(s, e) for s, e in zip(starts, ends) if e - s >= min_run]


def walking_interval(values):
    """Walking onset and offset (sample indices, offset inclusive) of an unfiltered (n, 6) signal.

    Returns None if no walking segment is found.
    """
    env = _envelope(*magnitudes(values))
    base, high = np.percentile(env, 15), np.percentile(env, 85)
    runs = _runs_above(env >= base + THRESHOLD_FRAC * (high - base),
                       int(GAP_CLOSE_S * cfg.FS), int(MIN_RUN_S * cfg.FS))
    if not runs:
        return None
    return runs[0][0], runs[-1][1]


def _autocorr(x):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    return ac / (ac[0] + 1e-12)


def stride_period(gyro_norm, band=STRIDE_BAND):
    """Lag (s) of the autocorrelation peak of a foot angular-velocity magnitude within `band`."""
    ac = _autocorr(gyro_norm)
    lo, hi = int(band[0] * cfg.FS), min(int(band[1] * cfg.FS), len(ac) - 1)
    if hi <= lo:
        return float("nan")
    return (lo + int(np.argmax(ac[lo:hi]))) / cfg.FS


def window_bounds(onset, offset, n_samples, length=cfg.WINDOW_SAMPLES):
    """-> {window: (start, stop)}, stop exclusive, clamped to the recording."""
    centre = (onset + offset) // 2
    bounds = {"head": (onset, onset + length),
              "mid": (centre - length // 2, centre - length // 2 + length),
              "tail": (offset + 1 - length, offset + 1),
              "full": (onset, offset + 1)}
    out = {}
    for name, (a, b) in bounds.items():
        if name == "full":
            out[name] = (max(0, a), min(n_samples, b))
        else:
            a = max(0, min(a, n_samples - length))
            out[name] = (a, a + length)
    return out


def lowpass(values):
    """Fourth-order zero-phase Butterworth low-pass filter (10 Hz) along time."""
    b, a = butter(FILTER_ORDER, CUTOFF_HZ / (0.5 * cfg.FS), btype="low")
    return filtfilt(b, a, values, axis=0).astype(np.float32)


def with_magnitudes(block):
    """(n, 6) filtered axes -> (8, n) analysis channels (six axes and the two magnitudes)."""
    acc = np.linalg.norm(block[:, :3], axis=1, keepdims=True)
    gyr = np.linalg.norm(block[:, 3:], axis=1, keepdims=True)
    return np.concatenate([block, acc, gyr], axis=1).T.astype(np.float32)
