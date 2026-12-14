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

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from gaitfs import config as cfg
from gaitfs import preprocessing as pre
from gaitfs.cohort import load_cohort


def process_participant(participant):
    fixed = {w: np.zeros((3, 4, 8, cfg.WINDOW_SAMPLES), np.float32) for w in ("head", "mid", "tail")}
    full, rows = [], []
    for ti, trial in enumerate(cfg.TRIALS):
        grid, raw = pre.load_trial(participant, trial)
        onset, offset = pre.walking_interval(raw["waist"])
        bounds = pre.window_bounds(onset, offset, len(grid))
        filtered = {s: pre.lowpass(raw[s]) for s in cfg.SENSORS}
        full.append([pre.with_magnitudes(filtered[s][slice(*bounds["full"])]) for s in cfg.SENSORS])
        for w in fixed:
            for si, s in enumerate(cfg.SENSORS):
                fixed[w][si, ti] = pre.with_magnitudes(filtered[s][slice(*bounds[w])])

        row = {"id": participant, "trial": trial, "n_samples": len(grid),
               "onset": int(onset), "offset": int(offset),
               **{f"{w}_start": int(b[0]) for w, b in bounds.items()}}
        for foot in ("left", "right"):
            span = pre.walking_interval(raw[foot])
            row[f"{foot}_duration_s"] = round((span[1] - span[0]) / cfg.FS, 3) if span else np.nan
            gyro_norm = pre.magnitudes(raw[foot])[1][onset:offset + 1]
            row[f"{foot}_stride_period_s"] = pre.stride_period(gyro_norm)
        rows.append(row)
    return fixed, full, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()

    ids = load_cohort().id.tolist()
    results = Parallel(n_jobs=args.jobs, verbose=5)(delayed(process_participant)(p) for p in ids)

    cfg.WINDOW_DIR.mkdir(parents=True, exist_ok=True)
    for w in ("head", "mid", "tail"):
        np.save(cfg.WINDOW_DIR / f"bank_{w}.npy", np.stack([r[0][w] for r in results]))
    valid = np.array([[trial[0].shape[1] for trial in r[1]] for r in results], dtype=np.int32)
    bank = np.zeros((len(ids), 3, 4, 8, int(valid.max())), np.float32)
    for i, r in enumerate(results):
        for ti, trial in enumerate(r[1]):
            for si, block in enumerate(trial):
                bank[i, si, ti, :, :block.shape[1]] = block
    np.save(cfg.WINDOW_DIR / "bank_full.npy", bank)
    np.save(cfg.WINDOW_DIR / "valid_len_full.npy", valid)

    pd.DataFrame([row for r in results for row in r[2]]).to_csv(cfg.WALKING_CSV, index=False)
    print(f"full windows: {valid.min()}-{valid.max()} samples")
    print("wrote", cfg.WINDOW_DIR, "and", cfg.WALKING_CSV)


if __name__ == "__main__":
    main()
