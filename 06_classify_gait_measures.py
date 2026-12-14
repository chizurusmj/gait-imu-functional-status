"""Comparison classifiers trained on gait measures alone.

An RBF-kernel SVM on (a) the four trial-wise walking durations and (b) the 12 trial-wise gait
measures (walking duration, stride count and stride period of each trial), with the same outer
and inner folds as the feature-based classifiers; C and gamma are chosen by inner-fold macro-F1
and no feature selection is applied.

Writes outputs/classification/results/baseline_svm_{duration,gait3}_all.json

    python 06_classify_gait_measures.py
"""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from gaitfs import classification as clf
from gaitfs.cohort import load_cohort
from gaitfs.data import walking_table

GRID = [{"C": c, "gamma": g} for c in (0.3, 1.0, 3.0, 10.0) for g in ("scale", 0.001)]


def trialwise(measures):
    table = walking_table()
    wide = table.pivot_table(index="id", columns="trial", values=measures)
    return wide.loc[load_cohort().id].to_numpy(dtype=np.float32)


def svm(hp):
    return make_pipeline(StandardScaler(), SVC(class_weight="balanced", random_state=clf.SEED, **hp))


def main():
    y = clf.labels()
    inputs = {"duration_all": trialwise(["walking_duration_s"]),
              "gait3_all": trialwise(["walking_duration_s", "stride_count", "stride_period_s"])}
    for label, X in inputs.items():
        assert np.isfinite(X).all()
        predictions, folds = [], []
        for i, (train, test) in enumerate(clf.outer_folds(y)):
            splits = clf.inner_folds(train, y)
            best, best_score = None, -np.inf
            for hp in GRID:
                score = np.mean([f1_score(y[val], svm(hp).fit(X[fit], y[fit]).predict(X[val]), average="macro")
                                 for fit, val in splits])
                if score > best_score:
                    best, best_score = hp, float(score)
            model = svm(best).fit(X[train], y[train])
            predictions += clf.prediction_rows(y, test, model.predict(X[test]), model.decision_function(X[test]), i)
            folds.append({"outer": i, **best, "inner_macro_f1": best_score})
        clf.save_result(f"baseline_svm_{label}", "baseline", predictions,
                        {"model": "svm_rbf", "features": label, "dim": int(X.shape[1]), "folds": folds})


if __name__ == "__main__":
    main()
