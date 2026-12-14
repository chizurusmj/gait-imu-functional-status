"""Classification of abnormal function versus healthy control from the signal features.

120 configurations: 4 windows x 5 sensor sets x 2 walking speeds x 3 classifiers (RF, RBF-SVM,
LightGBM). For each configuration the features of every extractor, both trials of the selected
speed, the eight channels and the selected sensors are concatenated, and performance is
estimated by nested cross-validation (gaitfs.classification.nested_cv).

Writes outputs/classification/results/primary_<model>_<window>_<sensors>_<speed>.json

    python 05_classify_features.py [--jobs 12]
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import time
import warnings

import joblib

from gaitfs import classification as clf
from gaitfs import config as cfg
from gaitfs.data import all_features

warnings.filterwarnings("ignore")


def run_one(window, sensor_set, condition, model_name):
    name = f"primary_{model_name}_{window}_{sensor_set}_{condition}"
    if (clf.RESULTS / f"{name}.json").exists():
        return
    start = time.time()
    y = clf.labels()
    X = all_features(window, sensor_set, condition)
    predictions, folds = clf.nested_cv(X, y, model_name)
    clf.save_result(name, "primary", predictions,
                    {"model": model_name, "bank": window, "sensor": sensor_set, "condition": condition,
                     "dim": int(X.shape[1]), "folds": folds, "seconds": round(time.time() - start, 1)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    configs = [(w, s, c, m) for w in cfg.WINDOWS for s in cfg.SENSOR_SETS for c in ("F", "N")
               for m in ("svm_rbf", "rf", "lgbm")]
    joblib.Parallel(n_jobs=args.jobs, verbose=5)(joblib.delayed(run_one)(*c) for c in configs)


if __name__ == "__main__":
    main()
