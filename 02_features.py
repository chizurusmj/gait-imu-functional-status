"""Extract the signal features of every window.

Each extractor is applied to every participant, trial, sensor and channel. The full window is
cut to its real length first and only receives the length-invariant extractors.

Writes outputs/features/X_{window}_{extractor}.npy, shape (participants, 4 trials, 3 sensors,
8 channels, D).

    python 02_features.py [--windows head,mid,tail,full] [--jobs 24]
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import time

import numpy as np
from joblib import Parallel, delayed

from gaitfs import config as cfg
from gaitfs.data import extractors_for
from gaitfs.features import EXTRACTORS


def participant_features(window, row, name, dim):
    bank = np.load(cfg.WINDOW_DIR / f"bank_{window}.npy", mmap_mode="r")
    valid = np.load(cfg.WINDOW_DIR / "valid_len_full.npy") if window == "full" else None
    out = np.empty((4, 3, 8, dim), dtype=np.float32)
    for trial in range(4):
        stop = int(valid[row, trial]) if valid is not None else bank.shape[-1]
        for sensor in range(3):
            for channel in range(8):
                sig = np.asarray(bank[row, sensor, trial, channel, :stop], dtype=np.float64)
                out[trial, sensor, channel] = np.nan_to_num(EXTRACTORS[name](sig), nan=0.0, posinf=0.0, neginf=0.0)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", default=",".join(cfg.WINDOWS))
    parser.add_argument("--jobs", type=int, default=24)
    args = parser.parse_args()

    cfg.FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    for window in args.windows.split(","):
        bank = np.load(cfg.WINDOW_DIR / f"bank_{window}.npy", mmap_mode="r")
        stop = int(np.load(cfg.WINDOW_DIR / "valid_len_full.npy")[0, 0]) if window == "full" else bank.shape[-1]
        probe = np.asarray(bank[0, 0, 0, 0, :stop], dtype=np.float64)
        for name in extractors_for(window):
            path = cfg.FEATURE_DIR / f"X_{window}_{name}.npy"
            if path.exists():
                continue
            start = time.time()
            dim = len(EXTRACTORS[name](probe))
            rows = Parallel(n_jobs=args.jobs)(delayed(participant_features)(window, r, name, dim)
                                              for r in range(bank.shape[0]))
            np.save(path, np.stack(rows))
            print(f"  {window:4s} {name:20s} D={dim:4d}  {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
