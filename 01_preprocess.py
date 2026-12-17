"""Walking intervals, gait measures and the analysis windows of every recording.

For each participant and trial the three sensors are aligned to a 2-ms grid. The walking
interval is detected on the unfiltered waist signal and the walking duration on each unfiltered
foot signal; the stride period is the autocorrelation peak of each foot angular-velocity
magnitude within the walking interval. The filtered recordings (10 Hz) with their two magnitudes
are cut into the head, mid and tail 6-s windows and the full walking interval.

Writes
    outputs/walking.csv                      one row per participant and trial
    outputs/windows/bank_{head,mid,tail}.npy (participants, 3 sensors, 4 trials, 8 channels, 3000)
    outputs/windows/bank_full.npy            same, zero-padded to the longest walking interval
    outputs/windows/valid_len_full.npy       (participants, 4 trials) real length of each full window

    python 01_preprocess.py [--jobs 16]
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("GAIT_DATA_DIR", ROOT / "data"))
OUT_DIR = Path(os.environ.get("GAIT_OUT_DIR", ROOT / "outputs"))
PARTICIPANTS_CSV = DATA_DIR / "participants.csv"
RECORDINGS_DIR = DATA_DIR / "recordings"
WINDOW_DIR = OUT_DIR / "windows"
WALKING_CSV = OUT_DIR / "walking.csv"

FS = 500.0                                                   # Hz
TRIALS = ["F1", "F2", "N1", "N2"]                            # two fast and two usual-speed trials
SENSORS = ["waist", "left", "right"]                         # waist, left foot, right foot
AXES = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
WINDOW_SAMPLES = 3000                                        # 6 s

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


def load_cohort():
    cohort = pd.read_csv(PARTICIPANTS_CSV, dtype={"id": str})
    return cohort.sort_values("id").reset_index(drop=True)


def load_sensor(path):
    """-> (time_ms, values (n, 6)); rows in which all six axes are zero are removed."""
    frame = pd.read_csv(path)
    time = pd.to_numeric(frame["time_ms"], errors="coerce").to_numpy(dtype=float)
    values = frame[AXES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    keep = ~(values == 0.0).all(axis=1) & np.isfinite(values).all(axis=1) & np.isfinite(time)
    return time[keep], values[keep]


def load_trial(participant, trial, recordings_dir=None):
    """Align the three sensors of one trial to a common 2-ms grid.

    For each grid point the first sample at or after it is taken (no interpolation).
    Returns (grid in ms, {sensor: values (n, 6)}).
    """
    folder = (RECORDINGS_DIR if recordings_dir is None else recordings_dir) / participant / trial
    data = {sensor: load_sensor(folder / f"{sensor}.csv") for sensor in SENSORS}
    start = max(t[0] for t, _ in data.values())
    stop = min(t[-1] for t, _ in data.values())
    grid = np.arange(start, stop + 0.1, 1000.0 / FS)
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
                       int(GAP_CLOSE_S * FS), int(MIN_RUN_S * FS))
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
    lo, hi = int(band[0] * FS), min(int(band[1] * FS), len(ac) - 1)
    if hi <= lo:
        return float("nan")
    return (lo + int(np.argmax(ac[lo:hi]))) / FS


def window_bounds(onset, offset, n_samples, length=WINDOW_SAMPLES):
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
    b, a = butter(FILTER_ORDER, CUTOFF_HZ / (0.5 * FS), btype="low")
    return filtfilt(b, a, values, axis=0).astype(np.float32)


def with_magnitudes(block):
    """(n, 6) filtered axes -> (8, n) analysis channels (six axes and the two magnitudes)."""
    acc = np.linalg.norm(block[:, :3], axis=1, keepdims=True)
    gyr = np.linalg.norm(block[:, 3:], axis=1, keepdims=True)
    return np.concatenate([block, acc, gyr], axis=1).T.astype(np.float32)


def process_participant(participant):
    fixed = {w: np.zeros((3, 4, 8, WINDOW_SAMPLES), np.float32) for w in ("head", "mid", "tail")}
    full, rows = [], []
    for ti, trial in enumerate(TRIALS):
        grid, raw = load_trial(participant, trial)
        onset, offset = walking_interval(raw["waist"])
        bounds = window_bounds(onset, offset, len(grid))
        filtered = {s: lowpass(raw[s]) for s in SENSORS}
        full.append([with_magnitudes(filtered[s][slice(*bounds["full"])]) for s in SENSORS])
        for w in fixed:
            for si, s in enumerate(SENSORS):
                fixed[w][si, ti] = with_magnitudes(filtered[s][slice(*bounds[w])])

        row = {"id": participant, "trial": trial, "n_samples": len(grid),
               "onset": int(onset), "offset": int(offset),
               **{f"{w}_start": int(b[0]) for w, b in bounds.items()}}
        for foot in ("left", "right"):
            span = walking_interval(raw[foot])
            row[f"{foot}_duration_s"] = round((span[1] - span[0]) / FS, 3) if span else np.nan
            gyro_norm = magnitudes(raw[foot])[1][onset:offset + 1]
            row[f"{foot}_stride_period_s"] = stride_period(gyro_norm)
        rows.append(row)
    return fixed, full, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()

    ids = load_cohort().id.tolist()
    results = Parallel(n_jobs=args.jobs, verbose=5)(delayed(process_participant)(p) for p in ids)

    WINDOW_DIR.mkdir(parents=True, exist_ok=True)
    for w in ("head", "mid", "tail"):
        np.save(WINDOW_DIR / f"bank_{w}.npy", np.stack([r[0][w] for r in results]))
    valid = np.array([[trial[0].shape[1] for trial in r[1]] for r in results], dtype=np.int32)
    bank = np.zeros((len(ids), 3, 4, 8, int(valid.max())), np.float32)
    for i, r in enumerate(results):
        for ti, trial in enumerate(r[1]):
            for si, block in enumerate(trial):
                bank[i, si, ti, :, :block.shape[1]] = block
    np.save(WINDOW_DIR / "bank_full.npy", bank)
    np.save(WINDOW_DIR / "valid_len_full.npy", valid)

    pd.DataFrame([row for r in results for row in r[2]]).to_csv(WALKING_CSV, index=False)
    print(f"full windows: {valid.min()}-{valid.max()} samples")
    print("wrote", WINDOW_DIR, "and", WALKING_CSV)


if __name__ == "__main__":
    main()
