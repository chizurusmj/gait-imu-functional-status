"""Print the numbers of tables 4-8 and of the classification results in the text.

    python 10_tables.py
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from gaitfs import classification as clf
from gaitfs import config as cfg
from gaitfs.cohort import load_cohort
from gaitfs.stats import cliffs_delta

pd.set_option("display.width", 200)
iqr = lambda v, d=1: f"{np.nanmedian(v):.{d}f} [{np.nanpercentile(v, 25):.{d}f}-{np.nanpercentile(v, 75):.{d}f}]"


def participants():
    print("=== Table 4: participant characteristics (healthy control | abnormal function) ===")
    c = load_cohort()
    ctrl, abn = c.abnormal == 0, c.abnormal == 1
    for col, label, d in (("age", "Age (years)", 0), ("height_cm", "Height (cm)", 1), ("weight_kg", "Body weight (kg)", 1)):
        a, b = c.loc[abn, col].to_numpy(), c.loc[ctrl, col].to_numpy()
        print(f"  {label:28s} {iqr(b, d):24s} {iqr(a, d):24s} delta {cliffs_delta(np.r_[a, b], np.r_[np.ones(len(a)), np.zeros(len(b))])[0]:+.2f}"
              f"  p {stats.mannwhitneyu(a, b).pvalue:.3g}")
    women = c.groupby("abnormal").female.agg(["sum", "mean"])
    p_sex = stats.chi2_contingency(pd.crosstab(c.female, c.abnormal))[1]
    print(f"  {'Women, n (%)':28s} {women.loc[0, 'sum']} ({100 * women.loc[0, 'mean']:.1f}){'':14s}"
          f" {women.loc[1, 'sum']} ({100 * women.loc[1, 'mean']:.1f})  p {p_sex:.2f}")
    for col, label, d in (("cs30", "CS30 (stands)", 0), ("tug_s", "TUG, faster trial (s)", 1)):
        if col in c:
            print(f"  {label:28s} {iqr(c.loc[ctrl, col], d):24s} {iqr(c.loc[abn, col], d)}")
    print(f"  fall or injury: {int(c.loc[abn, 'fall_injury'].sum())} of {int(abn.sum())}")
    if "failed_tests" in c:
        print("  tests not passed:", c.loc[abn, "failed_tests"].value_counts().to_dict())


def gait_measures():
    print("\n=== Table 5: gait measures, abnormal function vs healthy control (four-trial means) ===")
    G = pd.read_csv(cfg.STATS_DIR / "gait_measures_adjusted.csv")
    G = G[(G.contrast == "A") & (G.trials == "All four trials")]
    for _, r in G.iterrows():
        print(f"  {r.measure:22s} median {r.med0:.2f} | {r.med1:.2f}")
        print(f"    unadjusted  delta {r.delta:.2f} ({r.delta_lo:.2f}-{r.delta_hi:.2f})"
              f"  difference {r.diff_crude:.3f} ({r.diff_crude_lo:.3f}-{r.diff_crude_hi:.3f})  q {r.q_mw:.2g}")
        print(f"    adjusted    delta {r.delta_adj:.2f} ({r.delta_adj_lo:.2f}-{r.delta_adj_hi:.2f})"
              f"  difference {r.diff_adj:.3f} ({r.diff_lo:.3f}-{r.diff_hi:.3f})  q {r.q_adj:.2g}")


def feature_tests():
    print("\n=== Table 6: head-window signal-feature tests ===")
    from gaitfs.features import AMPLITUDE
    F = pd.read_csv(cfg.STATS_DIR / "signal_features_adjusted.csv")
    H = F[F.window == "head"].copy()
    H["amp"] = [d in AMPLITUDE[dom] for d, dom in zip(H["dim"], H.domain)]
    for domain in ("time", "spectral"):
        for label, part in (("all", H[H.domain == domain]), ("amplitude", H[(H.domain == domain) & H.amp]),
                            ("other", H[(H.domain == domain) & ~H.amp])):
            sig = part.A_q_adj < 0.05
            print(f"  {domain:8s} {label:9s} tests {len(part):5d}  A p<.05 {int((part.A_p_adj < .05).sum()):4d}"
                  f"  A q<.05 {int(sig.sum()):4d} ({int((sig & (part.A_delta_adj < 0)).sum())} negative)"
                  f"  B p<.05 {int((part.B_p_adj < .05).sum()):3d}  B q<.05 {int((part.B_q_adj < .05).sum())}")
        part = H[H.domain == domain]
        print(f"  {domain:8s} unadjusted: A p<.05 {int((part.A_p < .05).sum())}, q<.05 {int((part.A_q < .05).sum())};"
              f" B p<.05 {int((part.B_p < .05).sum())}, q<.05 {int((part.B_q < .05).sum())}")
    amp = F.assign(amp=[d in AMPLITUDE[dom] for d, dom in zip(F["dim"], F.domain)])
    amp = amp[amp.amp & (amp.A_q_adj < 0.05)]
    print(f"  all four windows: {int((amp.A_delta_adj < 0).sum())} of {len(amp)} significant amplitude tests negative")


def frame(prefix):
    return pd.DataFrame([{k: v for k, v in r.items() if k not in ("predictions", "folds")}
                         for r in clf.load_results(prefix)])


def classification():
    R = frame("primary_")
    print(f"\n=== Table 7: mean (maximum) over {len(R) // 3} configurations per classifier ===")
    show = lambda g: "  ".join(f"{m} {g[m]['mean']:.3f} ({g[m]['max']:.3f})" for m in ("acc", "macro_f1", "auc"))
    for model in ("rf", "svm_rbf", "lgbm"):
        g = R[R.model == model][["acc", "macro_f1", "auc"]].agg(["mean", "max"])
        print(f"  {model:8s} {show(g)}")
    print(f"  all healthy control: accuracy {(clf.labels() == 0).mean():.3f}")
    print("\n=== Table 8: mean (maximum) by sensor set ===")
    for s in ("waist", "left", "right", "rl", "wrl"):
        print(f"  {s:6s} {show(R[R.sensor == s][['acc', 'macro_f1', 'auc']].agg(['mean', 'max']))}")

    key = ["model", "bank", "condition"]
    pair = R[R.sensor == "rl"].set_index(key).join(R[R.sensor == "wrl"].set_index(key), rsuffix="_w")
    print(f"\nwaist added to both feet: ROC-AUC {pair.auc.mean():.3f} -> {pair.auc_w.mean():.3f},"
          f" higher in {int((pair.auc_w > pair.auc).sum())} of {len(pair)};"
          f" accuracy {pair.acc.mean():.3f} and {pair.acc_w.mean():.3f}")
    speed = R.pivot_table(index=["model", "bank", "sensor"], columns="condition", values="auc")
    print(f"usual vs fast: ROC-AUC {R[R.condition == 'N'].auc.mean():.3f} vs {R[R.condition == 'F'].auc.mean():.3f},"
          f" higher in {int((speed.N > speed.F).sum())} of {len(speed)};"
          f" accuracy {R[R.condition == 'N'].acc.mean():.3f} and {R[R.condition == 'F'].acc.mean():.3f}")
    win = R.groupby("bank")[["acc", "auc"]].mean()
    print(f"windows: accuracy {win.acc.min():.3f}-{win.acc.max():.3f}; ROC-AUC {win.auc.min():.3f}-{win.auc.max():.3f}")

    print("\nbest configurations by accuracy:")
    print(R.sort_values(["acc", "auc"], ascending=False).head(3)[["name", "acc", "auc"]].round(3).to_string(index=False))
    best = R.sort_values(["acc", "auc"], ascending=False).iloc[0]
    (tn, fp), (fn, tp) = best.confusion
    ci = lambda k, n: "{:.1f}-{:.1f}".format(*(100 * np.array(proportion_confint(k, n, method="wilson"))))
    print(f"  {best['name']}: identified {tp} of {tp + fn} abnormal and {tn} of {tn + fp} control;"
          f" sensitivity {100 * tp / (tp + fn):.1f}% ({ci(tp, tp + fn)}), specificity {100 * tn / (tn + fp):.1f}% ({ci(tn, tn + fp)}),"
          f" PPV {100 * tp / (tp + fp):.1f}% ({ci(tp, tp + fp)}), NPV {100 * tn / (tn + fn):.1f}% ({ci(tn, tn + fn)})")

    print("\ncomparison classifiers (accuracy, ROC-AUC):")
    for _, r in frame("baseline_").iterrows():
        print(f"  {r['name']:28s} {r.acc:.3f} ({r.auc:.3f})")
    for prefix, label in (("rocket_", "MiniRocket"), ("deep_cnn", "CNN"), ("deep_bilstm", "BiLSTM")):
        F = frame(prefix)
        if len(F):
            b = F.loc[F.acc.idxmax()]
            print(f"  {label:28s} highest accuracy {b.acc:.3f} ({b.auc:.3f}) over {len(F)} configurations")


if __name__ == "__main__":
    participants()
    gait_measures()
    feature_tests()
    classification()
