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
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from gaitfs import config as cfg
from gaitfs.data import GAIT_MEASURES, TRIAL_SETS, covariates, feature_tensor, participant_means
from gaitfs.features import FEATURE_NAMES
from gaitfs.stats import bh_fdr, cliffs_delta, rank_ancova

COV = covariates()
CONTRASTS = {"A": (np.ones(len(COV), bool), "abn"), "B": (COV.abn.to_numpy() == 1, "fall")}


def gait_measures():
    rows = []
    for cname, (mask, gv) in CONTRASTS.items():
        d0 = COV[mask].reset_index(drop=True)
        g = d0[gv].to_numpy()
        for measure, label in GAIT_MEASURES:
            for tname, trials in TRIAL_SETS:
                d = d0.copy()
                d["y"] = participant_means(measure, trials)[mask]
                y = d.y.to_numpy()
                _, lo0, hi0, _ = (v[0] for v in rank_ancova(y, g, np.empty((len(g), 0))))
                da, lo, hi, p_adj = (v[0] for v in rank_ancova(y, g, d[["age", "female"]].to_numpy()))
                fit = lambda formula: smf.ols(formula, d).fit(cov_type="HC3", use_t=True)
                crude, ols = fit(f"y ~ {gv}"), fit(f"y ~ {gv} + age + female")
                ci, ci0 = ols.conf_int().loc[gv], crude.conf_int().loc[gv]
                height, bmi = fit(f"y ~ {gv} + age + female + height"), fit(f"y ~ {gv} + age + female + bmi")
                spline = fit(f"y ~ {gv} + cr(age, df=4) + female")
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
                    p_int_age=fit(f"y ~ {gv} * age + female").pvalues[f"{gv}:age"],
                    p_int_sex=fit(f"y ~ {gv} * female + age").pvalues[f"{gv}:female"]))
    out = pd.DataFrame(rows)
    for key in ("p_mw", "p_adj", "p_ols"):
        out[key.replace("p_", "q_")] = out.groupby("contrast")[key].transform(lambda s: bh_fdr(s.to_numpy()))
    out.to_csv(cfg.STATS_DIR / "gait_measures_adjusted.csv", index=False)

    band = pd.cut(COV.age, [0, 69, 79, 200], labels=["<70", "70-79", ">=80"]).to_numpy()
    rows = []
    for measure, label in GAIT_MEASURES:
        y = participant_means(measure, TRIAL_SETS[0][1])
        for b in ["<70", "70-79", ">=80"]:
            a, c = y[(band == b) & (COV.abn == 1)], y[(band == b) & (COV.abn == 0)]
            rows.append(dict(measure=label, band=b, n_abn=len(a), n_ctrl=len(c),
                             delta=float(np.sign(a[:, None] - c[None, :]).mean()), p=stats.mannwhitneyu(a, c).pvalue))
    pd.DataFrame(rows).to_csv(cfg.STATS_DIR / "gait_measures_age_bands.csv", index=False)
    return out


def signal_features():
    out = []
    for window in cfg.WINDOWS:
        for domain, family in FEATURE_NAMES.items():
            cols, meta = [], []
            for extractor, dims in family.items():
                T = np.asarray(feature_tensor(window, extractor)).mean(axis=1)      # mean over the four trials
                for s, sensor in enumerate(cfg.SENSORS):
                    for c, channel in enumerate(cfg.CHANNELS):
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
            for cname, (mask, gv) in CONTRASTS.items():
                g, Yc = COV[gv].to_numpy()[mask], Y[mask]
                frame[f"{cname}_delta"] = cliffs_delta(Yc, g)
                frame[f"{cname}_p"] = [stats.mannwhitneyu(Yc[g == 1, j], Yc[g == 0, j]).pvalue for j in range(Yc.shape[1])]
                da, _, _, p = rank_ancova(Yc, g, COV[["age", "female"]].to_numpy()[mask])
                frame[f"{cname}_delta_adj"], frame[f"{cname}_p_adj"] = da, p
                frame[f"{cname}_q"] = bh_fdr(frame[f"{cname}_p"].to_numpy())
                frame[f"{cname}_q_adj"] = bh_fdr(p)
            out.append(frame)
            print(f"  {window:4s} {domain:8s} tests {len(frame):5d}  A: FDR {int((frame.A_q_adj < .05).sum()):4d}"
                  f"  B: FDR {int((frame.B_q_adj < .05).sum())}")
    frame = pd.concat(out, ignore_index=True)
    frame.to_csv(cfg.STATS_DIR / "signal_features_adjusted.csv", index=False)
    return frame


if __name__ == "__main__":
    cfg.STATS_DIR.mkdir(parents=True, exist_ok=True)
    result = gait_measures()
    print(result[["contrast", "measure", "trials", "delta", "delta_adj", "delta_adj_lo", "delta_adj_hi", "q_adj",
                  "diff_adj", "diff_lo", "diff_hi"]].round(3).to_string(index=False))
    signal_features()
