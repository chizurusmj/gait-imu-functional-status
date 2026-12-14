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
import numpy as np
import pandas as pd
from scipy import stats

from gaitfs import config as cfg
from gaitfs.cohort import load_cohort
from gaitfs.data import feature_tensor, walking_table
from gaitfs.features import AMPLITUDE, FEATURE_NAMES
from gaitfs.stats import bh_fdr

BANDS = [("<=0.2", -1.0, 0.2), ("0.2-0.4", 0.2, 0.4), ("0.4-0.6", 0.4, 0.6), (">0.6", 0.6, 1.0)]


def main():
    trials = walking_table().pivot_table(index="id", columns="trial", values="walking_duration_s")
    duration = trials.loc[load_cohort().id, cfg.TRIALS].to_numpy().mean(axis=1)
    rows = []
    for domain, family in FEATURE_NAMES.items():
        for extractor, dims in family.items():
            T = np.asarray(feature_tensor("head", extractor), dtype=np.float64).mean(axis=1)
            for di, dim in enumerate(dims):
                if dim not in AMPLITUDE[domain]:
                    continue
                for s, sensor in enumerate(cfg.SENSORS):
                    for c, channel in enumerate(cfg.CHANNELS):
                        r, p = stats.spearmanr(T[:, s, c, di], duration)
                        rows.append(dict(domain=domain, feature=extractor, dim=dim, sensor=sensor, channel=channel,
                                         rho_speed=-r, p=p))
    tests = pd.DataFrame(rows)
    tests["q"] = bh_fdr(tests.p.to_numpy())
    groups = pd.read_csv(cfg.STATS_DIR / "signal_features_adjusted.csv")
    groups = groups[groups.window == "head"][["feature", "dim", "sensor", "channel", "A_delta_adj", "A_q_adj"]]
    tests = tests.merge(groups, on=["feature", "dim", "sensor", "channel"], how="left")
    tests = tests[tests.A_delta_adj.notna()].reset_index(drop=True)          # constant features are not tested
    tests["group_sig"] = tests.A_q_adj < 0.05
    tests.to_csv(cfg.STATS_DIR / "amplitude_speed_tests.csv", index=False)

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
