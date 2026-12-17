"""Classification of abnormal function versus healthy control from the signal features.

120 configurations: 4 windows x 5 sensor sets x 2 walking speeds x 3 classifiers (RF, RBF-SVM,
LightGBM). For each configuration the features of every extractor, both trials of the selected
speed, the eight channels and the selected sensors are concatenated, and performance is
estimated by nested cross-validation.

Writes outputs/classification/results/primary_<model>_<window>_<sensors>_<speed>.json

    python 05_classify_features.py [--jobs 12]
"""
import argparse
import json
import os
import time
import warnings
from itertools import product
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("GAIT_DATA_DIR", ROOT / "data"))
OUT_DIR = Path(os.environ.get("GAIT_OUT_DIR", ROOT / "outputs"))
PARTICIPANTS_CSV = DATA_DIR / "participants.csv"
FEATURE_DIR = OUT_DIR / "features"
CLF_DIR = OUT_DIR / "classification"

WINDOWS = ["head", "mid", "tail", "full"]                    # head is the primary window
SENSOR_SETS = {"waist": [0], "left": [1], "right": [2], "rl": [1, 2], "wrl": [0, 1, 2]}
CONDITIONS = {"F": [0, 1], "N": [2, 3]}  # F1, F2, N1, N2

# Feature files from 02_features.py. Keep the column order alphabetical.
FULL_FEATURES = [
    "autocorr_gait", "catch22", "cwt_map", "cwt_power", "dwt_stats", "emd_energy",
    "entropy_complexity", "fft_bandpower", "gait_domain", "hjorth", "mfcc", "raw_downsample",
    "stft_stats", "swt_stats", "time_stats", "wavelet_entropy", "welch_spectral", "wpt_energy",
]
FIXED_FEATURES = sorted(FULL_FEATURES + [
    "dwt_stats_win", "fft_win", "hjorth_win", "stft_map", "time_stats_win", "welch_win",
])

SEED = 0
N_OUTER, N_INNER = 5, 4
RESULTS = CLF_DIR / "results"

K_GRID = [50, 150, 400]                      # number of features kept after the ANOVA F ranking
MODEL_GRID = {
    "svm_rbf": [{"C": c, "gamma": g} for c in (0.3, 1.0, 3.0, 10.0) for g in ("scale", 0.001)],
    "rf": [{"max_features": mf, "min_samples_leaf": leaf} for mf in ("sqrt", 0.1) for leaf in (1, 2, 5)],
    "lgbm": [{"num_leaves": nl, "learning_rate": lr} for nl in (7, 15, 31) for lr in (0.03, 0.1)],
}


def load_cohort():
    cohort = pd.read_csv(PARTICIPANTS_CSV, dtype={"id": str})
    return cohort.sort_values("id").reset_index(drop=True)


def extractors_for(window):
    return FULL_FEATURES if window == "full" else FIXED_FEATURES


def feature_tensor(window, extractor):
    """(participants, 4 trials, 3 sensors, 8 channels, D) feature tensor."""
    return np.load(FEATURE_DIR / f"X_{window}_{extractor}.npy", mmap_mode="r")


def feature_matrix(window, extractor, condition, sensor_set):
    """Flatten the trials of `condition` and the sensors of `sensor_set` into one row per participant."""
    tensor = np.take(feature_tensor(window, extractor), CONDITIONS[condition], axis=1)
    tensor = np.take(tensor, SENSOR_SETS[sensor_set], axis=2)
    out = tensor.reshape(tensor.shape[0], -1).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def all_features(window, sensor_set, condition):
    """Every extractor of a window concatenated, in alphabetical order of the extractors."""
    return np.concatenate([feature_matrix(window, name, condition, sensor_set)
                           for name in extractors_for(window)], axis=1)


def labels():
    """1 = abnormal function, 0 = healthy control, in cohort order."""
    return load_cohort().abnormal.to_numpy().astype(int)


def outer_folds(y):
    """Participant-level stratified 5-fold split over the whole cohort: [(train, test), ...]."""
    splitter = StratifiedKFold(N_OUTER, shuffle=True, random_state=SEED)
    return [(train, test) for train, test in splitter.split(np.zeros(len(y)), y)]


def inner_folds(train, y):
    """Stratified 4-fold split of the outer training participants: [(fit, validation), ...]."""
    splitter = StratifiedKFold(N_INNER, shuffle=True, random_state=SEED)
    return [(train[a], train[b]) for a, b in splitter.split(train, y[train])]


def make_model(name, hp):
    if name == "svm_rbf":
        return SVC(kernel="rbf", class_weight="balanced", random_state=SEED, **hp)
    if name == "rf":
        return RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", n_jobs=1,
                                      random_state=SEED, **hp)
    if name == "lgbm":
        return LGBMClassifier(n_estimators=300, min_child_samples=10, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.7, class_weight="balanced", n_jobs=1, random_state=SEED,
                              verbose=-1, **hp)
    raise KeyError(name)


def rank_and_scale(X, y, train):
    """ANOVA F ranking of the standardised columns and the standardisation, from `train` only."""
    mean = X[train].mean(axis=0)
    std = X[train].std(axis=0) + 1e-8
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)                   # constant columns get NaN scores
        scores, _ = f_classif((X[train] - mean) / std, y[train])
    return np.argsort(np.nan_to_num(scores, nan=-np.inf))[::-1], (mean, std)


def fit_score(name, hp, k, X, y, train, test, ranking, scaling):
    """Fit on the top-k columns of `ranking`; -> (predictions, scores, model, columns)."""
    columns = ranking[:k]
    mean, std = scaling
    a = (X[train][:, columns] - mean[columns]) / std[columns]
    b = (X[test][:, columns] - mean[columns]) / std[columns]
    model = make_model(name, hp).fit(a, y[train])
    score = model.predict_proba(b)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(b)
    return model.predict(b), score, model, columns


def nested_cv(X, y, model_name):
    """Nested cross-validation: the number of features and the hyperparameters are chosen by the
    inner-fold macro-F1, refitted on the outer training fold and applied to the outer test fold."""
    grid = [(k, hp) for k in K_GRID for hp in MODEL_GRID[model_name]]
    predictions, folds = [], []
    for i, (train, test) in enumerate(outer_folds(y)):
        splits = inner_folds(train, y)
        cache = [rank_and_scale(X, y, fit) for fit, _ in splits]
        best, best_score = grid[0], -np.inf
        for k, hp in grid:
            scores = [f1_score(y[val], fit_score(model_name, hp, k, X, y, fit, val, rank, scale)[0],
                               average="macro", zero_division=0)
                      for (fit, val), (rank, scale) in zip(splits, cache)]
            if np.mean(scores) > best_score:
                best, best_score = (k, hp), float(np.mean(scores))
        ranking, scaling = rank_and_scale(X, y, train)
        pred, score, _, columns = fit_score(model_name, best[1], best[0], X, y, train, test, ranking, scaling)
        predictions += prediction_rows(y, test, pred, score, i)
        folds.append({"outer": i, "k": best[0], **best[1], "inner_macro_f1": best_score,
                      "selected_columns": [int(c) for c in columns]})
    return predictions, folds


def metrics(y, pred, score):
    return {"n": len(y), "acc": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y, pred, average="macro", zero_division=0)),
            "auc": float(roc_auc_score(y, score)),
            "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def prediction_rows(y, test, pred, score, outer, **extra):
    return [{"row": int(i), "outer": outer, "y": int(y[i]), "prediction": int(p), "score": float(s), **extra}
            for i, p, s in zip(test, pred, score)]


def save_result(name, family, predictions, details):
    """Pool the outer-fold predictions, compute the metrics and write results/<name>.json."""
    y = [p["y"] for p in predictions]
    result = {"name": name, "family": family,
              **metrics(y, [p["prediction"] for p in predictions], [p["score"] for p in predictions]),
              **details, "predictions": predictions}
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, path)
    print(f"{name}: accuracy {result['acc']:.3f}  ROC-AUC {result['auc']:.3f}", flush=True)
    return result


def run_one(window, sensor_set, condition, model_name):
    name = f"primary_{model_name}_{window}_{sensor_set}_{condition}"
    if (RESULTS / f"{name}.json").exists():
        return
    start = time.time()
    y = labels()
    X = all_features(window, sensor_set, condition)
    predictions, folds = nested_cv(X, y, model_name)
    save_result(name, "primary", predictions,
                {"model": model_name, "bank": window, "sensor": sensor_set, "condition": condition,
                 "dim": int(X.shape[1]), "folds": folds, "seconds": round(time.time() - start, 1)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    configs = product(WINDOWS, SENSOR_SETS, CONDITIONS, MODEL_GRID)
    joblib.Parallel(n_jobs=args.jobs, verbose=5)(joblib.delayed(run_one)(*c) for c in configs)


if __name__ == "__main__":
    main()
