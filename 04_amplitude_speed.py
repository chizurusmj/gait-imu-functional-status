"""Relation of the head-window amplitude tests to walking speed.

Each amplitude test (12 amplitude features x 3 sensors x 8 channels) is correlated
with walking speed across participants (Spearman; BH-FDR across the tests). All participants
walk the same course, so walking speed is the inverse of walking duration and each
correlation equals minus the correlation with walking duration. The relation between the
age- and sex-adjusted group difference of each test and its speed correlation is summarised by
the Spearman correlation across the tests and by the share of tests passing FDR within bands
of the speed correlation.

Reads outputs/stats/signal_features_adjusted.csv (03_group_comparisons.py).
Writes outputs/stats/amplitude_speed_tests.csv

    python 04_amplitude_speed.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("GAIT_DATA_DIR", ROOT / "data"))
OUT_DIR = Path(os.environ.get("GAIT_OUT_DIR", ROOT / "outputs"))
PARTICIPANTS_CSV = DATA_DIR / "participants.csv"
WALKING_CSV = OUT_DIR / "walking.csv"
FEATURE_DIR = OUT_DIR / "features"
STATS_DIR = OUT_DIR / "stats"

TRIALS = ["F1", "F2", "N1", "N2"]                            # two fast and two usual-speed trials
SENSORS = ["waist", "left", "right"]                         # waist, left foot, right foot
AXES = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
CHANNELS = AXES + ["acc_norm", "gyro_norm"]

# Each index refers to a column returned by the extractor in 02_features.py.
AMPLITUDE = [
    ("time", "time_stats", {0: "std", 1: "mean_abs", 5: "p90_abs"}),
    ("time", "hjorth", {0: "log_var"}),
    ("spectral", "fft_bandpower", {0: "b0.5-1Hz", 1: "b1-2Hz", 2: "b2-3Hz",
                                    3: "b3-5Hz", 4: "b5-8Hz", 5: "b8-15Hz"}),
    ("spectral", "welch_spectral", {7: "log_Pmax"}),
    ("spectral", "mfcc", {0: "cep0_mean"}),
]

BANDS = [("<=0.2", -1.0, 0.2), ("0.2-0.4", 0.2, 0.4), ("0.4-0.6", 0.4, 0.6), (">0.6", 0.6, 1.0)]


def load_cohort():
    cohort = pd.read_csv(PARTICIPANTS_CSV, dtype={"id": str})
    return cohort.sort_values("id").reset_index(drop=True)


def feature_tensor(window, extractor):
    """(participants, 4 trials, 3 sensors, 8 channels, D) feature tensor."""
    return np.load(FEATURE_DIR / f"X_{window}_{extractor}.npy", mmap_mode="r")


def bh_fdr(pvals):
    """Benjamini-Hochberg adjusted p values."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    adjusted = np.empty(n)
    running = 1.0
    for rank, idx in zip(range(n, 0, -1), order[::-1]):
        running = min(running, p[idx] * n / rank)
        adjusted[idx] = running
    return adjusted


def main():
    table = pd.read_csv(WALKING_CSV, dtype={"id": str})
    table["walking_duration_s"] = table[["left_duration_s", "right_duration_s"]].mean(axis=1)
    trials = table.pivot_table(index="id", columns="trial", values="walking_duration_s")
    duration = trials.loc[load_cohort().id, TRIALS].to_numpy().mean(axis=1)
    rows = []
    for domain, extractor, dims in AMPLITUDE:
        T = np.asarray(feature_tensor("head", extractor), dtype=np.float64).mean(axis=1)
        for di, dim in dims.items():
            for s, sensor in enumerate(SENSORS):
                for c, channel in enumerate(CHANNELS):
                    r, p = stats.spearmanr(T[:, s, c, di], duration)
                    rows.append(dict(domain=domain, feature=extractor, dim=dim, sensor=sensor, channel=channel,
                                     rho_speed=-r, p=p))
    tests = pd.DataFrame(rows)
    tests["q"] = bh_fdr(tests.p.to_numpy())
    groups = pd.read_csv(STATS_DIR / "signal_features_adjusted.csv")
    groups = groups[groups.window == "head"][["feature", "dim", "sensor", "channel", "A_delta_adj", "A_q_adj"]]
    tests = tests.merge(groups, on=["feature", "dim", "sensor", "channel"], how="left")
    tests = tests[tests.A_delta_adj.notna()].reset_index(drop=True)          # constant features are not tested
    tests["group_sig"] = tests.A_q_adj < 0.05
    tests.to_csv(STATS_DIR / "amplitude_speed_tests.csv", index=False)

    print(f"amplitude tests correlated with walking speed: {int((tests.q < 0.05).sum())} of {len(tests)} with q < 0.05;"
          f" median rho {tests.rho_speed.median():.2f}")
    print(f"Spearman correlation across tests, adjusted delta vs rho: "
          f"{stats.spearmanr(tests.rho_speed, tests.A_delta_adj)[0]:.2f}")
    for name, lo, hi in BANDS:
        band = tests[(tests.rho_speed > lo) & (tests.rho_speed <= hi)]
        print(f"  rho {name:8s} {int(band.group_sig.sum()):3d} of {len(band):3d} passed FDR;"
              f" median adjusted delta {band.A_delta_adj.median():+.2f}")
    print(f"largest amplitude difference: adjusted delta {tests.A_delta_adj.min():+.3f}")


if __name__ == "__main__":
    main()
