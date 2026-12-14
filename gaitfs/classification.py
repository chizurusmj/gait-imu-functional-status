"""Shared pieces of the classification analyses: labels, folds, models, metrics and result files."""
import json
import os
import warnings
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from . import config as cfg
from .cohort import load_cohort

SEED = 0
N_OUTER, N_INNER = 5, 4
RESULTS = cfg.CLF_DIR / "results"

K_GRID = [50, 150, 400]                      # number of features kept after the ANOVA F ranking
MODEL_GRID = {
    "svm_rbf": [{"C": c, "gamma": g} for c in (0.3, 1.0, 3.0, 10.0) for g in ("scale", 0.001)],
    "rf": [{"max_features": mf, "min_samples_leaf": leaf} for mf in ("sqrt", 0.1) for leaf in (1, 2, 5)],
    "lgbm": [{"num_leaves": nl, "learning_rate": lr} for nl in (7, 15, 31) for lr in (0.03, 0.1)],
}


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


def load_results(prefix):
    return [json.loads(p.read_text()) for p in sorted(Path(RESULTS).glob(f"{prefix}*.json"))]
