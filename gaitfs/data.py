"""Loading the cohort, gait measures and feature tensors in the fixed participant order."""
import numpy as np
import pandas as pd

from . import config as cfg
from .cohort import load_cohort
from .features import EXTRACTORS, LENGTH_INVARIANT

GAIT_MEASURES = [("walking_duration_s", "Walking duration (s)"), ("stride_count", "Stride count"),
                 ("stride_period_s", "Stride period (s)")]
TRIAL_SETS = [("All four trials", ["F1", "F2", "N1", "N2"]), ("Usual speed", ["N1", "N2"]), ("Fast", ["F1", "F2"])]


def walking_table():
    """Per participant and trial: walking duration and stride period averaged over the two feet,
    and stride count = walking duration / stride period."""
    table = pd.read_csv(cfg.WALKING_CSV, dtype={"id": str})
    table["walking_duration_s"] = table[["left_duration_s", "right_duration_s"]].mean(axis=1)
    table["stride_period_s"] = table[["left_stride_period_s", "right_stride_period_s"]].mean(axis=1).round(4)
    table["stride_count"] = table.walking_duration_s / table.stride_period_s
    return table


def participant_means(measure, trials, ids=None):
    """Mean of a per-trial gait measure over `trials`, one value per participant in cohort order."""
    ids = load_cohort().id if ids is None else ids
    table = walking_table()
    return table[table.trial.isin(trials)].groupby("id")[measure].mean().loc[ids].to_numpy()


def covariates():
    """Group indicators and covariates of the cohort (one row per participant)."""
    cohort = load_cohort()
    out = pd.DataFrame({
        "abn": cohort.abnormal.to_numpy(),
        "fall": ((cohort.abnormal == 1) & (cohort.fall_injury == 1)).astype(int).to_numpy(),
        "age": cohort.age.to_numpy(float), "female": cohort.female.to_numpy(),
        "height": cohort.height_cm.to_numpy(float), "weight": cohort.weight_kg.to_numpy(float),
    })
    out["bmi"] = out.weight / (out.height / 100) ** 2
    return out


def extractors_for(window):
    return sorted(EXTRACTORS) if window != "full" else list(LENGTH_INVARIANT)


def feature_tensor(window, extractor):
    """(participants, 4 trials, 3 sensors, 8 channels, D) feature tensor."""
    return np.load(cfg.FEATURE_DIR / f"X_{window}_{extractor}.npy", mmap_mode="r")


def feature_matrix(window, extractor, condition, sensor_set):
    """Flatten the trials of `condition` and the sensors of `sensor_set` into one row per participant."""
    tensor = np.take(feature_tensor(window, extractor), cfg.CONDITIONS[condition], axis=1)
    tensor = np.take(tensor, cfg.SENSOR_SETS[sensor_set], axis=2)
    out = tensor.reshape(tensor.shape[0], -1).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def all_features(window, sensor_set, condition):
    """Every extractor of a window concatenated, in alphabetical order of the extractors."""
    return np.concatenate([feature_matrix(window, name, condition, sensor_set)
                           for name in extractors_for(window)], axis=1)


def column_layout(window, n_trials=2, n_sensors=3):
    """(extractor, dimension, first column) of each block of `all_features`."""
    layout, start = [], 0
    for name in extractors_for(window):
        dim = feature_tensor(window, name).shape[-1]
        layout.append((name, dim, start))
        start += n_trials * n_sensors * 8 * dim
    return layout
