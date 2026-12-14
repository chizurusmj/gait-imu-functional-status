"""MiniRocket on the windowed sensor signals (supplementary methods).

One sample per participant: the two trials of the selected speed and every sensor of the sensor
set are stacked along the channel axis. The full walking interval is used either zero-padded
to the longest interval (full_pad) or linearly resampled to 3,000 samples (full_resamp).
MiniRocket (10,000 features) and the standardisation are fitted on the outer training fold only;
the classifier is a class-balanced RidgeClassifierCV, as recommended by the MiniRocket authors.

Requires third_party/minirocket_multivariate.py (see third_party/README.md).
Writes outputs/classification/results/rocket_minirocket_<window>_<sensors>_<speed>.json

    python 07_classify_minirocket.py [--jobs 4] [--threads 4]
"""
import argparse
import sys
import time

import joblib
import numba
import numpy as np
from numba import njit
from sklearn.linear_model import RidgeClassifierCV

from gaitfs import classification as clf
from gaitfs import config as cfg

sys.path.insert(0, str(cfg.ROOT / "third_party"))
import minirocket_multivariate as MR  # noqa: E402

WINDOW_VARIANTS = ["mid", "head", "tail", "full_pad", "full_resamp"]
ALPHAS = np.logspace(-3, 3, 10)
N_FEATURES = 10_000
RESAMPLE_LEN = 3000


@njit
def _seed_numba(seed):
    np.random.seed(seed)


def load_signals(variant, sensor_set, condition):
    """-> (participants, channels, length) float32."""
    window = "full" if variant.startswith("full") else variant
    bank = np.load(cfg.WINDOW_DIR / f"bank_{window}.npy", mmap_mode="r")
    valid = np.load(cfg.WINDOW_DIR / "valid_len_full.npy") if window == "full" else None
    out = []
    for row in range(bank.shape[0]):
        blocks = []
        for trial in cfg.CONDITIONS[condition]:
            stop = int(valid[row, trial]) if valid is not None else bank.shape[-1]
            for sensor in cfg.SENSOR_SETS[sensor_set]:
                block = np.asarray(bank[row, sensor, trial, :, :stop], dtype=np.float32)
                if variant == "full_resamp":
                    old, new = np.linspace(0, 1, block.shape[1]), np.linspace(0, 1, RESAMPLE_LEN)
                    block = np.stack([np.interp(new, old, ch) for ch in block]).astype(np.float32)
                elif variant == "full_pad":
                    padded = np.zeros((block.shape[0], bank.shape[-1]), dtype=np.float32)
                    padded[:, :block.shape[1]] = block
                    block = padded
                blocks.append(block)
        out.append(np.concatenate(blocks, axis=0))
    return np.stack(out)


def run_one(variant, sensor_set, condition, threads):
    numba.set_num_threads(threads)
    name = f"rocket_minirocket_{variant}_{sensor_set}_{condition}"
    if (clf.RESULTS / f"{name}.json").exists():
        return
    start = time.time()
    y = clf.labels()
    signals = load_signals(variant, sensor_set, condition)
    predictions, folds = [], []
    for i, (train, test) in enumerate(clf.outer_folds(y)):
        np.random.seed(0)
        _seed_numba(0)
        params = MR.fit(np.ascontiguousarray(signals[train]), num_features=N_FEATURES)
        f_train = MR.transform(np.ascontiguousarray(signals[train]), params)
        f_test = MR.transform(np.ascontiguousarray(signals[test]), params)
        mean, std = f_train.mean(0), f_train.std(0) + 1e-8
        model = RidgeClassifierCV(alphas=ALPHAS, class_weight="balanced").fit((f_train - mean) / std, y[train])
        x_test = (f_test - mean) / std
        predictions += clf.prediction_rows(y, test, model.predict(x_test), model.decision_function(x_test), i)
        folds.append({"outer": i, "alpha": float(model.alpha_), "n_features": int(f_train.shape[1])})
    clf.save_result(name, "rocket", predictions,
                    {"model": "minirocket", "bank": variant, "sensor": sensor_set, "condition": condition,
                     "channels": int(signals.shape[1]), "length": int(signals.shape[2]), "folds": folds,
                     "seconds": round(time.time() - start, 1)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    configs = [(v, s, c) for v in WINDOW_VARIANTS for s in cfg.SENSOR_SETS for c in ("F", "N")]
    joblib.Parallel(n_jobs=args.jobs, verbose=5)(joblib.delayed(run_one)(*c, args.threads) for c in configs)


if __name__ == "__main__":
    main()
