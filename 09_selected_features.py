"""Which features did the waist-plus-feet classifiers select?

The columns selected in each outer fold of the 24 waist-plus-feet configurations (4 windows x
2 speeds x 3 classifiers; 120 fitted models) are decoded into extractor, trial, sensor, channel
and dimension, and counted by sensor and channel.

Reads outputs/classification/results/primary_*_wrl_*.json (05_classify_features.py).
Writes outputs/classification/selected_features_wrl.csv

    python 09_selected_features.py
"""
import numpy as np
import pandas as pd

from gaitfs import classification as clf
from gaitfs import config as cfg
from gaitfs.data import all_features, column_layout
from gaitfs.stats import cliffs_delta


def main():
    y = clf.labels()
    rows = []
    for result in clf.load_results("primary_"):
        if result["sensor"] != "wrl":
            continue
        layout = column_layout(result["bank"])
        X = all_features(result["bank"], "wrl", result["condition"])
        for fold in result["folds"]:
            for rank, col in enumerate(fold["selected_columns"]):
                name, dim, start = next(b for b in layout if b[2] <= col < b[2] + 48 * b[1])
                r = col - start
                trial, r = divmod(r, 3 * 8 * dim)
                sensor, r = divmod(r, 8 * dim)
                channel, d = divmod(r, dim)
                rows.append(dict(bank=result["bank"], condition=result["condition"], model=result["model"],
                                 outer=fold["outer"], rank=rank, column=col, family=name, trial=trial,
                                 sensor=cfg.SENSORS[sensor], channel=cfg.CHANNELS[channel], dim=d,
                                 delta=cliffs_delta(X[:, col], y)[0]))
    S = pd.DataFrame(rows)
    S.to_csv(cfg.CLF_DIR / "selected_features_wrl.csv", index=False)

    waist = S[S.sensor == "waist"]
    feet = S[S.sensor != "waist"]
    n_models = S.groupby(["bank", "condition", "model", "outer"]).ngroups
    print(f"{n_models} fitted models, {len(S)} selected features")
    print(f"waist share: {100 * len(waist) / len(S):.0f}%  (fast {100 * (S[S.condition == 'F'].sensor == 'waist').mean():.0f}%,"
          f" usual {100 * (S[S.condition == 'N'].sensor == 'waist').mean():.0f}%)")
    print("waist features by channel (%):", (100 * waist.channel.value_counts(normalize=True)).round(1).to_dict())
    cwt = waist[waist.family == "cwt_map"]
    freq = 0.5 + 0.5 * (cwt["dim"] // 24)
    print(f"waist CWT-map features: {100 * len(cwt) / len(waist):.0f}% of waist features,"
          f" {100 * freq.between(4, 5).mean():.0f}% at 4-5 Hz")
    print(f"waist features lower in the abnormal-function group: {100 * (waist.delta < 0).mean():.0f}%")
    print("foot features by channel (%):", (100 * feet.channel.value_counts(normalize=True)).round(1).to_dict())


if __name__ == "__main__":
    main()
