"""Group comparisons of the gait measures and the time- and frequency-domain signal features.

Contrast A: abnormal function versus healthy control.
Contrast B: within the abnormal-function group, fall/injury history versus none.

Every variable is compared with the Mann-Whitney U test and Cliff's delta (unadjusted) and with
rank-based analysis of covariance on age and sex (adjusted). Benjamini-Hochberg correction is
applied across the nine gait-measure estimates (three measures x all/usual/fast trials) and,
for the signal features, within each window and domain. For the gait measures, differences in
original units come from linear regression with HC3 standard errors, with sensitivity models
(height, body mass index, a spline in age, group-by-age and group-by-sex interactions) and a
comparison within age bands.

Writes outputs/stats/{gait_measures_adjusted, gait_measures_age_bands, signal_features_adjusted}.csv

    python 03_group_comparisons.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("GAIT_DATA_DIR", ROOT / "data"))
OUT_DIR = Path(os.environ.get("GAIT_OUT_DIR", ROOT / "outputs"))
PARTICIPANTS_CSV = DATA_DIR / "participants.csv"
WALKING_CSV = OUT_DIR / "walking.csv"
FEATURE_DIR = OUT_DIR / "features"
STATS_DIR = OUT_DIR / "stats"

SENSORS = ["waist", "left", "right"]                         # waist, left foot, right foot
AXES = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
CHANNELS = AXES + ["acc_norm", "gyro_norm"]
WINDOWS = ["head", "mid", "tail", "full"]                    # head is the primary window

GAIT_MEASURES = [("walking_duration_s", "Walking duration (s)"), ("stride_count", "Stride count"),
                 ("stride_period_s", "Stride period (s)")]
TRIAL_SETS = [("All four trials", ["F1", "F2", "N1", "N2"]), ("Usual speed", ["N1", "N2"]), ("Fast", ["F1", "F2"])]

# names of the time-domain and frequency-domain features used in the group comparisons
FEATURE_NAMES = {
    "time": {
        "time_stats": ["std", "mean_abs", "skew", "kurtosis", "zero_cross", "p90_abs"],
        "hjorth": ["log_var", "mobility", "complexity"],
        "entropy_complexity": ["spectral_ent", "sample_ent", "perm_ent", "svd_ent",
                               "higuchi_fd", "petrosian_fd", "dfa"],
        "catch22": [f"c22_{i:02d}" for i in range(22)],
    },
    "spectral": {
        "fft_bandpower": ["b0.5-1Hz", "b1-2Hz", "b2-3Hz", "b3-5Hz", "b5-8Hz", "b8-15Hz"],
        "welch_spectral": ["centroid", "spread", "entropy", "flatness", "rolloff85",
                           "spec_skew", "peak_freq", "log_Pmax"],
        "stft_stats": [f"band_{i}Hz" for i in range(16)] + ["temporal_power_cv"],
        "mfcc": [f"cep{i}_mean" for i in range(10)] + [f"cep{i}_std" for i in range(10)],
    },
}


def load_cohort():
    cohort = pd.read_csv(PARTICIPANTS_CSV, dtype={"id": str})
    return cohort.sort_values("id").reset_index(drop=True)


def walking_table():
    """Per participant and trial: walking duration and stride period averaged over the two feet,
    and stride count = walking duration / stride period."""
    table = pd.read_csv(WALKING_CSV, dtype={"id": str})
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


def cliffs_delta(Y, g):
    """Cliff's delta of each column of Y, group 1 versus group 0."""
    Y = np.asarray(Y).reshape(len(g), -1)
    a, b = Y[g == 1], Y[g == 0]
    return np.array([np.sign(a[:, j][:, None] - b[:, j][None, :]).mean() for j in range(Y.shape[1])])


def rank_ancova(Y, g, Z):
    """Rank-based analysis of covariance (Conover and Iman 1982), one test per column of Y.

    Each column is replaced by its mid-ranks and regressed on [1, g, Z] by ordinary least squares
    with the classical standard error. 2*beta/n is the covariate-adjusted Cliff's delta (with g as
    the only predictor it equals Cliff's delta). Returns adjusted delta, its 95% CI and the p value.
    """
    Y = np.asarray(Y, dtype=float).reshape(len(g), -1)
    n = len(g)
    R = np.apply_along_axis(stats.rankdata, 0, Y)
    X = np.column_stack([np.ones(n), g, Z])
    XtXi = np.linalg.inv(X.T @ X)
    B = XtXi @ X.T @ R
    E = R - X @ B
    df = n - X.shape[1]
    se = np.sqrt((E ** 2).sum(axis=0) / df * XtXi[1, 1])
    tcrit = stats.t.ppf(0.975, df)
    p = 2 * stats.t.sf(np.abs(B[1] / se), df)
    k = 2 / n
    return k * B[1], k * (B[1] - tcrit * se), k * (B[1] + tcrit * se), p


def fit_ols(frame, formula):
    return smf.ols(formula, frame).fit(cov_type="HC3", use_t=True)


def gait_measures(cov, contrasts):
    rows = []
    for cname, (mask, gv) in contrasts.items():
        d0 = cov[mask].reset_index(drop=True)
        g = d0[gv].to_numpy()
        for measure, label in GAIT_MEASURES:
            for tname, trials in TRIAL_SETS:
                d = d0.copy()
                d["y"] = participant_means(measure, trials)[mask]
                y = d.y.to_numpy()
                _, lo0, hi0, _ = (v[0] for v in rank_ancova(y, g, np.empty((len(g), 0))))
                da, lo, hi, p_adj = (v[0] for v in rank_ancova(y, g, d[["age", "female"]].to_numpy()))
                crude, ols = fit_ols(d, f"y ~ {gv}"), fit_ols(d, f"y ~ {gv} + age + female")
                ci, ci0 = ols.conf_int().loc[gv], crude.conf_int().loc[gv]
                height, bmi = fit_ols(d, f"y ~ {gv} + age + female + height"), fit_ols(d, f"y ~ {gv} + age + female + bmi")
                spline = fit_ols(d, f"y ~ {gv} + cr(age, df=4) + female")
                rows.append(dict(
                    contrast=cname, measure=label, trials=tname, n1=int(g.sum()), n0=int((1 - g).sum()),
                    med1=np.median(y[g == 1]), med0=np.median(y[g == 0]),
                    delta=cliffs_delta(y, g)[0], delta_lo=lo0, delta_hi=hi0,
                    p_mw=stats.mannwhitneyu(y[g == 1], y[g == 0]).pvalue,
                    delta_adj=da, delta_adj_lo=lo, delta_adj_hi=hi, p_adj=p_adj,
                    p_ols=ols.pvalues[gv], diff_crude=crude.params[gv], diff_crude_lo=ci0[0], diff_crude_hi=ci0[1],
                    diff_adj=ols.params[gv],
                    diff_lo=ci[0], diff_hi=ci[1],
                    diff_adj_height=height.params[gv], p_adj_height=height.pvalues[gv],
                    diff_adj_bmi=bmi.params[gv], p_adj_bmi=bmi.pvalues[gv],
                    diff_adj_spline=spline.params[gv], p_adj_spline=spline.pvalues[gv],
                    p_int_age=fit_ols(d, f"y ~ {gv} * age + female").pvalues[f"{gv}:age"],
                    p_int_sex=fit_ols(d, f"y ~ {gv} * female + age").pvalues[f"{gv}:female"]))
    out = pd.DataFrame(rows)
    for key in ("p_mw", "p_adj", "p_ols"):
        out[key.replace("p_", "q_")] = out.groupby("contrast")[key].transform(bh_fdr)
    out.to_csv(STATS_DIR / "gait_measures_adjusted.csv", index=False)

    band = pd.cut(cov.age, [0, 69, 79, 200], labels=["<70", "70-79", ">=80"]).to_numpy()
    rows = []
    for measure, label in GAIT_MEASURES:
        y = participant_means(measure, TRIAL_SETS[0][1])
        for b in ["<70", "70-79", ">=80"]:
            a, c = y[(band == b) & (cov.abn == 1)], y[(band == b) & (cov.abn == 0)]
            rows.append(dict(measure=label, band=b, n_abn=len(a), n_ctrl=len(c),
                             delta=float(np.sign(a[:, None] - c[None, :]).mean()), p=stats.mannwhitneyu(a, c).pvalue))
    pd.DataFrame(rows).to_csv(STATS_DIR / "gait_measures_age_bands.csv", index=False)
    return out


def signal_features(cov, contrasts):
    out = []
    for window in WINDOWS:
        for domain, family in FEATURE_NAMES.items():
            cols, meta = [], []
            for extractor, dims in family.items():
                T = np.asarray(feature_tensor(window, extractor)).mean(axis=1)      # mean over the four trials
                for s, sensor in enumerate(SENSORS):
                    for c, channel in enumerate(CHANNELS):
                        for di, dim in enumerate(dims):
                            v = T[:, s, c, di].astype(np.float64)
                            if v.std() < 1e-12:                                    # constant: not tested
                                continue
                            cols.append(v)
                            meta.append((extractor, dim, sensor, channel))
            Y = np.column_stack(cols)
            frame = pd.DataFrame(meta, columns=["feature", "dim", "sensor", "channel"])
            frame.insert(0, "domain", domain)
            frame.insert(0, "window", window)
            for cname, (mask, gv) in contrasts.items():
                g, Yc = cov[gv].to_numpy()[mask], Y[mask]
                frame[f"{cname}_delta"] = cliffs_delta(Yc, g)
                frame[f"{cname}_p"] = [stats.mannwhitneyu(Yc[g == 1, j], Yc[g == 0, j]).pvalue for j in range(Yc.shape[1])]
                da, _, _, p = rank_ancova(Yc, g, cov[["age", "female"]].to_numpy()[mask])
                frame[f"{cname}_delta_adj"], frame[f"{cname}_p_adj"] = da, p
                frame[f"{cname}_q"] = bh_fdr(frame[f"{cname}_p"].to_numpy())
                frame[f"{cname}_q_adj"] = bh_fdr(p)
            out.append(frame)
            print(f"  {window:4s} {domain:8s} tests {len(frame):5d}  A: FDR {int((frame.A_q_adj < .05).sum()):4d}"
                  f"  B: FDR {int((frame.B_q_adj < .05).sum())}")
    frame = pd.concat(out, ignore_index=True)
    frame.to_csv(STATS_DIR / "signal_features_adjusted.csv", index=False)
    return frame


if __name__ == "__main__":
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    cov = covariates()
    contrasts = {"A": (np.ones(len(cov), bool), "abn"), "B": (cov.abn.to_numpy() == 1, "fall")}
    result = gait_measures(cov, contrasts)
    print(result[["contrast", "measure", "trials", "delta", "delta_adj", "delta_adj_lo", "delta_adj_hi", "q_adj",
                  "diff_adj", "diff_lo", "diff_hi"]].round(3).to_string(index=False))
    signal_features(cov, contrasts)
