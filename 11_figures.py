"""Figures 2-4 and supplementary figure S1 of the paper.

Reads the outputs of 01-09; writes outputs/figures/*.png and *.pdf.

    python 11_figures.py [figure2 figure3 figure4 figureS1]
"""
import logging
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy import stats
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_curve

from gaitfs import classification as clf
from gaitfs import config as cfg
from gaitfs.cohort import load_cohort
from gaitfs.data import GAIT_MEASURES, TRIAL_SETS, participant_means
from gaitfs.features import AMPLITUDE

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
WIDTH = 6.02                                    # journal text width (in); figures print at their true size
BLUE, ORANGE, MUTED, GREY = "#2a78d6", "#eb6834", "#8a8984", "#d2d2d2"
BLUE_L, ORANGE_L = "#a9cbf1", "#f6b89c"
TEMPORAL_VARIABILITY = {"temporal_power_cv"} | {f"cep{i}_std" for i in range(10)}
TITLE = {"Walking duration (s)": "Walking Duration (s)", "Stride count": "Stride Count",
         "Stride period (s)": "Stride Period (s)", "All four trials": "All Four Trials",
         "Usual speed": "Usual Speed", "Fast": "Fast"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
    "text.color": "black", "axes.linewidth": 0.8, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "axes.grid": False, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "pdf.fonttype": 42, "legend.frameon": False,
})


def span(values, lo, hi, pad):
    """Default axis range (lo, hi), widened if the data fall outside it."""
    values = np.asarray(values, float)
    return min(lo, np.nanmin(values) - pad), max(hi, np.nanmax(values) + pad)


def panel(ax, letter, x=-0.03, dy=3):
    ax.annotate(letter, (x, 1), xycoords="axes fraction", xytext=(0, dy), textcoords="offset points",
                fontsize=10, fontweight="bold", ha="right", va="bottom", annotation_clip=False)


def heading(ax, title, subtitle):
    ax.annotate(title, (-0.72, 1), xycoords="axes fraction", xytext=(0, 13), textcoords="offset points",
                ha="left", va="bottom", fontsize=7.5, fontweight="bold", annotation_clip=False)
    ax.annotate(subtitle, (-0.72, 1), xycoords="axes fraction", xytext=(0, 3), textcoords="offset points",
                ha="left", va="bottom", fontsize=7, annotation_clip=False)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def signed(v):
    return f"{v:+.2f}".replace("-", "−")


def bracket(ax, x0, x1, y, text, h=0.025):
    lo, hi = ax.get_ylim()
    d = h * (hi - lo)
    ax.plot([x0, x0, x1, x1], [y - d, y, y, y - d], color="black", lw=0.8, clip_on=False)
    ax.text((x0 + x1) / 2, y + 0.2 * d, text, ha="center", va="bottom", fontsize=8 if text != "ns" else 7)


def save(fig, name):
    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
    for a in fig.axes:
        a.grid(False)
    fig.savefig(cfg.FIG_DIR / f"{name}.png", dpi=300, facecolor="white")
    fig.savefig(cfg.FIG_DIR / f"{name}.pdf", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def gait_stats(contrast):
    G = pd.read_csv(cfg.STATS_DIR / "gait_measures_adjusted.csv")
    return G[G.contrast == contrast].set_index(["measure", "trials"])


# ---------------------------------------------------------------- figure 2
def figure2():
    """Participants and gait measures."""
    cohort = load_cohort()
    ctrl, abn = (cohort.abnormal == 0).to_numpy(), (cohort.abnormal == 1).to_numpy()
    fig = plt.figure(figsize=(WIDTH, 7.4))
    # A: age, height and body weight
    grid = GridSpec(1, 3, figure=fig, left=0.045, right=0.64, top=0.925, bottom=0.775, wspace=0.18)
    for k, (col, label) in enumerate((("age", "Age (years)"), ("height_cm", "Height (cm)"),
                                      ("weight_kg", "Body Weight (kg)"))):
        ax = fig.add_subplot(grid[0, k])
        v = cohort[col].to_numpy(float)
        a, b = v[ctrl], v[abn]
        x = np.linspace(v.min() - 0.05 * np.ptp(v), v.max() + 0.05 * np.ptp(v), 300)
        top = 0
        for values, c in ((a, BLUE), (b, ORANGE)):
            density = gaussian_kde(values)(x)
            ax.fill_between(x, density, color=c, alpha=0.30, lw=0, zorder=2)
            ax.plot(x, density, color=c, lw=1.2, zorder=3)
            ax.axvline(np.median(values), color=c, lw=0.9, ls=(0, (3, 2)), zorder=1)
            top = max(top, density.max())
        ax.set_ylim(0, top * 1.32)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(label)
        s = stars(stats.mannwhitneyu(b, a).pvalue)
        ax.text(0.03, 0.98, s, transform=ax.transAxes, ha="left", va="top", fontsize=8 if s != "ns" else 7)
        if k == 0:
            panel(ax, "A", x=-0.02)
    handles = [plt.Line2D([], [], ls="", marker="s", ms=4, color=c) for c in (BLUE, ORANGE)]
    ax.legend(handles, [f"Healthy Control (n = {int(ctrl.sum())})", f"Abnormal Function (n = {int(abn.sum())})"],
              loc="upper right", bbox_to_anchor=(1.04, 1.30), fontsize=6.5, handletextpad=0.2, labelspacing=0.25,
              borderaxespad=0)
    # B: tests not passed
    ax = fig.add_axes([0.82, 0.775, 0.155, 0.15])
    label = lambda k: f"{k} Only" if "+" not in k else "All Three" if k.count("+") == 2 else k.replace("+", " + ")
    items = sorted(((label(k), int(v)) for k, v in cohort.loc[abn, "failed_tests"].value_counts().items()),
                   key=lambda t: t[1])
    ax.barh(range(len(items)), [v for _, v in items], height=0.62, color=ORANGE, zorder=2)
    for y, (_, v) in enumerate(items):
        ax.text(v + 1.5, y, str(v), va="center", fontsize=7)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([n for n, _ in items])
    ax.tick_params(axis="y", length=0)
    top = 40 * np.ceil(max(v for _, v in items) * 1.15 / 40)
    ax.set_xlim(0, top)
    ax.set_xticks(np.linspace(0, top, 3))
    ax.set_xlabel("Abnormal Function (n)")
    ax.set_title("Tests Failed", fontsize=7.5, pad=4)
    ax.spines["left"].set_visible(False)
    panel(ax, "B", x=-0.72)
    # C-E: gait measures (four-trial means)
    G = gait_stats("A")
    grid = GridSpec(1, 3, figure=fig, left=0.10, right=0.97, top=0.70, bottom=0.50, wspace=0.42)
    for k, (measure, label) in enumerate(GAIT_MEASURES):
        ax = fig.add_subplot(grid[0, k])
        v = participant_means(measure, TRIAL_SETS[0][1])
        rng = np.random.default_rng(k)
        for gi, (values, c) in enumerate(((v[ctrl], BLUE), (v[abn], ORANGE))):
            ax.scatter(gi + rng.normal(0, 0.075, len(values)), values, s=5, color=c, alpha=0.5, linewidths=0, zorder=2)
            ax.boxplot(values, positions=[gi], widths=0.52, showfliers=False, patch_artist=True, zorder=3,
                       medianprops=dict(color="black", lw=1.4), boxprops=dict(facecolor="none", color="black", lw=0.8),
                       whiskerprops=dict(color="black", lw=0.8), capprops=dict(color="black", lw=0.8))
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Healthy\nControl", "Abnormal\nFunction"])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylabel(TITLE[label])
        lo, hi = np.nanmin(v), np.nanmax(v)
        pad = 0.06 * (hi - lo)
        ax.set_ylim(lo - pad, hi + 4.5 * pad)
        bracket(ax, 0, 1, hi + 2.2 * pad, stars(G.loc[(label, TRIAL_SETS[0][0])].q_adj))
        panel(ax, "CDE"[k], x=-0.10)
    # F: unadjusted and adjusted Cliff's delta
    ax = fig.add_axes([0.33, 0.085, 0.47, 0.30])
    y, ticks, labels = 0, [], []
    for mi, (_, label) in enumerate(GAIT_MEASURES):
        if mi:
            y -= 0.6
        for tname, _ in TRIAL_SETS:
            r = G.loc[(label, tname)]
            c = ORANGE if r.q_adj < 0.05 else MUTED
            ax.plot([r.delta_adj_lo, r.delta_adj_hi], [y, y], color=c, lw=1.5, solid_capstyle="round", zorder=3)
            ax.scatter([r.delta], [y], s=20, facecolors="white", edgecolors="black", linewidths=0.8, zorder=4)
            ax.scatter([r.delta_adj], [y], s=24, color=c, edgecolors="white", linewidths=0.6, zorder=5)
            ax.text(1.02, y, f"{signed(r.delta_adj)} {stars(r.q_adj)}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=7)
            ticks.append(y)
            labels.append(f"{TITLE[label].split(' (')[0]} · {TITLE[tname]}")
            y -= 1
    ax.axvline(0, color="black", lw=0.7, ls=(0, (3, 3)), zorder=1)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    G_ = G.reset_index()
    ax.set_xlim(*span(np.r_[G_.delta_adj_lo, G_.delta_adj_hi, G_.delta], -0.1, 0.7, 0.05))
    ax.set_ylim(y + 0.4, 0.6)
    ax.set_xlabel("Cliff's δ, Abnormal Function vs Healthy Control")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=5, color=ORANGE),
               plt.Line2D([], [], ls="", marker="o", ms=5, markerfacecolor="white", markeredgecolor="black")]
    ax.legend(handles, ["Age- and Sex-Adjusted (95% CI)", "Unadjusted"], loc="upper center",
              bbox_to_anchor=(0.5, -0.17), ncol=2, handletextpad=0.3, columnspacing=2.0)
    panel(ax, "F", x=-0.52)
    save(fig, "figure2_gait_measures")


# ---------------------------------------------------------------- figure 3
def figure3():
    """Signal-feature differences (head window)."""
    F = pd.read_csv(cfg.STATS_DIR / "signal_features_adjusted.csv")
    H = F[F.window == "head"].copy()
    H["sig"], H["d"] = H.A_q_adj < 0.05, H.A_delta_adj
    H["amp"] = [d in AMPLITUDE[dom] for d, dom in zip(H["dim"], H.domain)]
    groups = [("time", "time_stats", "Statistics"), ("time", "hjorth", "Hjorth"),
              ("time", "entropy_complexity", "Entropy"), ("time", "catch22", "catch22"),
              ("spectral", "fft_bandpower", "Band Power"), ("spectral", "welch_spectral", "Welch"),
              ("spectral", "stft_stats", "STFT"), ("spectral", "mfcc", "MFCC")]
    gstat = [dict(dom=dom, name=name, n=len(d), k=int(d.sig.sum()), nf=d["dim"].nunique())
             for dom, feat, name in groups for d in [H[(H.domain == dom) & (H.feature == feat)]]]
    fig = plt.figure(figsize=(WIDTH, 7.2))

    # A: features per signal by domain and extractor group
    ax = fig.add_axes([0.075, 0.665, 0.32, 0.30])
    n_time = sum(g["nf"] for g in gstat if g["dom"] == "time")
    n_freq = sum(g["nf"] for g in gstat if g["dom"] == "spectral")
    shades = ["#1d5ba8", "#3f86dc", "#86b4ea", "#c6dcf6", "#c9501c", "#ee7a45", "#f5a581", "#fad3c1"]
    ax.pie([n_time, n_freq], radius=0.60, colors=[BLUE, ORANGE], startangle=90, counterclock=False,
           wedgeprops=dict(width=0.20, edgecolor="white", linewidth=1.2))
    wedges, _ = ax.pie([g["nf"] for g in gstat], radius=0.98, colors=shades, startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.33, edgecolor="white", linewidth=1.2))
    for w, g, c in zip(wedges, gstat, shades):
        angle = np.deg2rad((w.theta1 + w.theta2) / 2)
        dark = sum(matplotlib.colors.to_rgb(c)) < 1.9
        ax.text(0.815 * np.cos(angle), 0.815 * np.sin(angle), str(g["nf"]), ha="center", va="center", fontsize=7.5,
                fontweight="bold", color="white" if dark else "black")
    ax.text(0, 0.09, f"{n_time + n_freq}", ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(0, -0.15, "Features", ha="center", va="center", fontsize=7.5)
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal")
    blank = matplotlib.patches.Patch(color="none")
    handles = ([blank] + [matplotlib.patches.Patch(color=c) for c in shades[:4]]
               + [blank] + [matplotlib.patches.Patch(color=c) for c in shades[4:]])
    labels = ["$\\bf{Time}$"] + [g["name"] for g in gstat[:4]] + ["$\\bf{Frequency}$"] + [g["name"] for g in gstat[4:]]
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(0.97, 0.5), fontsize=7.5, handlelength=1.1,
              handletextpad=0.4, labelspacing=0.32, borderaxespad=0)
    panel(ax, "A", x=-0.17)

    # B: share of tests passing FDR per extractor group
    ax = fig.add_axes([0.745, 0.685, 0.235, 0.275])
    ypos = [0, 1, 2, 3, 4.85, 5.85, 6.85, 7.85]
    for y, g in zip(ypos, gstat):
        dark, light = (BLUE, BLUE_L) if g["dom"] == "time" else (ORANGE, ORANGE_L)
        pc = 100 * g["k"] / g["n"]
        ax.barh(y, 100, height=0.62, color=light, zorder=1)
        ax.barh(y, pc, height=0.62, color=dark, zorder=2)
        ax.text(pc + 2, y, f"{pc:.0f}%", va="center", fontsize=7.5, fontweight="bold")
    ax.set_yticks(ypos)
    ax.set_yticklabels([g["name"] for g in gstat], fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(8.35, -1.1)
    ax.spines["left"].set_visible(False)
    for y, text in ((-0.85, "Time"), (3.95, "Frequency")):
        ax.text(-0.04, y, text, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5,
                fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Tests Passing FDR (%)")
    panel(ax, "B", x=-0.50)

    # C: adjusted Cliff's delta by feature type
    ax = fig.add_axes([0.25, 0.37, 0.42, 0.21])
    H["type"] = np.where(H.amp, "Amplitude", np.where(H["dim"].isin(TEMPORAL_VARIABILITY), "Temporal Variability",
                                                      np.where(H.domain == "time", "Other", "Spectral Shape")))
    rows = [("time", "Amplitude", BLUE), ("time", "Other", BLUE), ("spectral", "Amplitude", ORANGE),
            ("spectral", "Temporal Variability", ORANGE), ("spectral", "Spectral Shape", ORANGE)]
    ypos = [0, 1, 2.9, 3.9, 4.9]
    rng = np.random.default_rng(0)
    for y, (dom, typ, c) in zip(ypos, rows):
        b = H[(H.domain == dom) & (H.type == typ)]
        ns, sg = b[~b.sig], b[b.sig]
        ax.scatter(ns.d, y + rng.normal(0, 0.10, len(ns)), s=5, color=GREY, alpha=0.8, linewidths=0, zorder=2)
        ax.scatter(sg.d, y + rng.normal(0, 0.10, len(sg)), s=10, color=c, alpha=0.9, linewidths=0, zorder=3)
    ax.axvline(0, color="black", lw=0.7, ls=(0, (3, 3)), zorder=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[1] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(5.4, -1.0)
    lim = max(0.5, np.ceil(H.d.abs().max() * 10 + 0.5) / 10)
    ax.set_xlim(-lim, lim)
    ax.set_xticks(np.arange(-np.floor(lim * 5) / 5, lim, 0.2).round(1))
    ax.spines["left"].set_visible(False)
    for y, text in ((-0.75, "Time Domain"), (2.05, "Frequency Domain")):
        ax.text(-0.02, y, text, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5,
                fontweight="bold")
    ax.set_xlabel("Cliff's δ")
    panel(ax, "C", x=-0.53)

    # D: amplitude tests passing FDR per movement component (feet channel, waist channel)
    A = H[H.amp]
    order = ["Forward–Backward", "Up–Down", "Forward Rotation", "Side-to-Side", "Sideways Tilt", "Turning",
             "Total Acceleration", "Total Rotation"]
    channel_of = {loc: {name: ch for ch, name in cfg.COMPONENTS[loc].items()} for loc in ("feet", "waist")}
    wrap = lambda name: name.replace("–", "–\n").replace("-to-", "-to-\n").replace(" ", "\n")
    components = [(wrap(name), channel_of["feet"][name], channel_of["waist"][name]) for name in order]
    xs = np.array([0, 1.3, 2.6, 4.1, 5.4, 6.7, 8.2, 9.8])
    ax = fig.add_axes([0.115, 0.07, 0.61, 0.215])
    for x, (_, foot_ch, waist_ch) in zip(xs, components):
        for off, at_waist, ch, c in ((-0.2, False, foot_ch, BLUE), (0.2, True, waist_ch, ORANGE)):
            d = A[(A.channel == ch) & ((A.sensor == "waist") == at_waist)]
            v = 100 * d.sig.mean()
            ax.bar(x + off, v, width=0.38, color=c, zorder=2)
            ax.text(x + off, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([c[0] for c in components], fontsize=7)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, 10.4)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Amplitude Tests\nPassing FDR (%)")
    for x0, x1, text in ((-0.45, 3.05, "Along the Walking Direction"), (3.65, 7.15, "Sideways and Turning"),
                         (7.75, 10.25, "Overall")):
        ax.plot([x0, x1], [104, 104], color="black", lw=0.8)
        ax.text((x0 + x1) / 2 + (0.3 if text.startswith("Along") else 0), 106, text, ha="center", va="bottom",
                fontsize=7, fontweight="bold")
    ax.legend([matplotlib.patches.Patch(color=BLUE), matplotlib.patches.Patch(color=ORANGE)], ["Feet", "Waist"],
              loc="upper center", bbox_to_anchor=(0.53, 0.86), ncol=2, handlelength=1.0, handletextpad=0.4,
              columnspacing=1.2)
    panel(ax, "D", x=-0.14)

    # E: amplitude tests passing FDR by strength of their correlation with walking speed
    T = pd.read_csv(cfg.STATS_DIR / "amplitude_speed_tests.csv")
    bands = [("Very Weak\n(ρ ≤ 0.2)", -1, 0.2), ("Weak\n(0.2–0.4)", 0.2, 0.4), ("Moderate\n(0.4–0.6)", 0.4, 0.6),
             ("Strong\n(ρ > 0.6)", 0.6, 1.0)]
    ax = fig.add_axes([0.85, 0.385, 0.13, 0.165])
    for y, ((_, lo, hi), c) in enumerate(zip(bands, ["#cfcfcf", "#a6a6a6", "#6e6e6e", "#2b2b2b"])):
        d = T[(T.rho_speed > lo) & (T.rho_speed <= hi)]
        k, n = int(d.group_sig.sum()), len(d)
        ax.barh(y, 100 * k / n, height=0.62, color=c, zorder=2)
        ax.text(100 * k / n + 3, y, f"{k}/{n}", va="center", fontsize=6.5)
    ax.set_yticks(range(len(bands)))
    ax.set_yticklabels([b[0] for b in bands], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(bands) - 0.5, -0.6)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Tests Passing\nFDR (%)")
    heading(ax, "Link with Walking Speed", f"{len(T)} Amplitude Tests")
    panel(ax, "E", x=-0.82, dy=11)

    # F: fall/injury history within the abnormal-function group
    G = gait_stats("B")
    categories = [("Gait\nMeasures", G.p_adj.to_numpy(), "#8a8a8a"),
                  ("Time\nDomain", H[H.domain == "time"].B_p_adj.to_numpy(), BLUE),
                  ("Frequency\nDomain", H[H.domain == "spectral"].B_p_adj.to_numpy(), ORANGE)]
    ax = fig.add_axes([0.85, 0.085, 0.13, 0.17])
    for y, (_, p, c) in enumerate(categories):
        pc = 100 * (p < 0.05).mean()
        ax.barh(y, pc, height=0.6, color=c, zorder=2)
        ax.text(max(pc, 5) + 0.5, y, f"{int((p < 0.05).sum())}/{len(p):,}", va="center", fontsize=6.5)
    ax.axvline(5, color="black", lw=0.8, ls=(0, (3, 2)), zorder=3)
    ax.text(5.3, -0.62, "Chance", ha="left", va="center", fontsize=6.5)
    ax.set_yticks(range(3))
    ax.set_yticklabels([c[0] for c in categories], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(2.5, -0.9)
    ax.spines["left"].set_visible(False)
    largest = max(100 * (p < 0.05).mean() for _, p, _ in categories)
    top = 16 if largest + 4 <= 16 else 5 * np.ceil((largest + 4) / 5)
    ax.set_xlim(0, top)
    ax.set_xticks(np.arange(0, top, 5 if top <= 20 else 10))
    ax.set_xlabel("Tests with\np < 0.05 (%)")
    n_fdr = int((G.q_adj < 0.05).sum() + (H.B_q_adj < 0.05).sum())
    heading(ax, "Fall/Injury History", "No Test Passed FDR" if n_fdr == 0 else f"{n_fdr} Tests Passed FDR")
    panel(ax, "F", x=-0.82, dy=11)
    save(fig, "figure3_signal_features")


# ---------------------------------------------------------------- figure 4
def results_frame(prefix):
    rows = []
    for r in clf.load_results(prefix):
        y = np.array([p["y"] for p in r["predictions"]])
        fpr, tpr, _ = roc_curve(y, np.array([p["score"] for p in r["predictions"]]))
        rows.append({k: v for k, v in r.items() if k not in ("predictions", "folds")} | {"fpr": fpr, "tpr": tpr})
    return pd.DataFrame(rows)


def figure4():
    """Classification."""
    R = results_frame("primary_")
    best = R.sort_values(["acc", "auc"], ascending=False).iloc[0]
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(WIDTH, 5.0))

    # A: accuracy by classifier
    ax = fig.add_axes([0.09, 0.585, 0.24, 0.37])
    for k, (model, name) in enumerate((("rf", "RF"), ("svm_rbf", "SVM"), ("lgbm", "LightGBM"))):
        v = R[R.model == model].acc.to_numpy()
        ax.scatter(k + rng.normal(0, 0.08, len(v)), v, s=8, color=BLUE, alpha=0.55, linewidths=0, zorder=2)
        ax.plot([k - 0.3, k + 0.3], [v.mean()] * 2, color="black", lw=1.5, zorder=3)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["RF", "SVM", "LightGBM"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 2.5)
    lo, hi = span(R.acc, 0.64, 0.79, 0.01)
    ax.set_ylim(lo, hi)
    ax.set_yticks(np.arange(np.ceil(lo * 20) / 20, hi, 0.05).round(2))
    ax.set_ylabel("Accuracy")
    panel(ax, "A", x=-0.22)

    # B: adding the waist sensor to both foot sensors
    ax = fig.add_axes([0.45, 0.585, 0.18, 0.37])
    key = ["model", "bank", "condition"]
    pair = R[R.sensor == "rl"].set_index(key)[["auc"]].join(R[R.sensor == "wrl"].set_index(key)[["auc"]], rsuffix="_w")
    higher = pair.auc_w > pair.auc
    for (_, r), up in zip(pair.iterrows(), higher):
        c = ORANGE if up else "#bdbdbd"
        ax.plot([0, 1], [r.auc, r.auc_w], color=c, lw=0.8, alpha=0.8, zorder=2)
        ax.scatter([0, 1], [r.auc, r.auc_w], s=5, color=c, linewidths=0, zorder=3)
    ax.plot([0, 1], [pair.auc.mean(), pair.auc_w.mean()], color="black", lw=2, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Both\nFeet", "Waist +\nBoth Feet"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.4, 1.4)
    values = np.r_[pair.auc, pair.auc_w]
    lo, hi = min(0.615, values.min() - 0.01), max(0.738, values.max() + 0.02)
    ax.set_ylim(lo, hi)
    ax.set_yticks(np.arange(np.ceil(lo * 50) / 50, hi - 0.03, 0.04).round(2))
    ax.set_ylabel("ROC-AUC")
    ax.text(0.5, hi - 0.003, f"Mean {pair.auc.mean():.3f} → {pair.auc_w.mean():.3f}\n"
                        f"Higher in {int(higher.sum())} of {len(higher)}", ha="center", va="top", fontsize=7)
    panel(ax, "B", x=-0.42)

    # C: channels of the selected waist features
    S = pd.read_csv(cfg.CLF_DIR / "selected_features_wrl.csv")
    W = S[S.sensor == "waist"]
    share = W.channel.value_counts(normalize=True) * 100
    waist = {name: ch for ch, name in cfg.COMPONENTS["waist"].items()}
    channels = [("Acceleration", None)] + [(n, waist[n]) for n in ("Forward–Backward", "Up–Down", "Side-to-Side")] \
        + [("Total", "acc_norm"), ("Rotation", None)] \
        + [(n, waist[n]) for n in ("Forward Rotation", "Sideways Tilt", "Turning")] + [("Total", "gyro_norm")]
    ax = fig.add_axes([0.84, 0.585, 0.14, 0.37])
    for k, (name, ch) in enumerate(channels):
        y = len(channels) - 1 - k
        if ch is None:
            ax.text(-0.04, y - 0.05, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7,
                    fontweight="bold")
            continue
        v = float(share.get(ch, 0.0))
        ax.barh(y, v, height=0.62, color=ORANGE if v == share.max() else ORANGE_L, zorder=2)
        ax.text(v + 2, y, f"{v:.0f}%" if v >= 1 else "<1%", va="center", fontsize=6.8)
        ax.text(-0.04, y, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7)
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(channels) - 0.4)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, max(85, share.max() + 15))
    ax.set_xticks([0, 40, 80])
    ax.set_xlabel("Selected Waist\nFeatures (%)")
    panel(ax, "C", x=-0.92)

    # D: frequencies of the selected waist CWT-map features
    ax = fig.add_axes([0.11, 0.10, 0.38, 0.30])
    freq = 0.5 + 0.5 * (W[W.family == "cwt_map"]["dim"] // 24)
    grid = np.arange(0.5, 12.01, 0.5)
    pc = freq.value_counts(normalize=True).reindex(grid, fill_value=0) * 100
    ax.bar(grid, pc.values, width=0.4, color=[ORANGE if 4 <= f <= 5 else ORANGE_L for f in grid], zorder=2)
    ax.text(4.5, pc.max() + 1.0, f"4–5 Hz: {pc.loc[4.0:5.0].sum():.0f}%", ha="center", va="bottom", fontsize=7,
            fontweight="bold")
    ax.set_xlim(0, 12.5)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylim(0, pc.max() * 1.2)
    ax.set_ylabel("Selected Waist\nTime–Frequency Features (%)")
    panel(ax, "D", x=-0.21)

    # E: ROC curve of the configuration with the highest accuracy
    ax = fig.add_axes([0.64, 0.10, 0.30, 0.30])
    ax.plot([0, 1], [0, 1], color="black", lw=0.7, ls=(0, (3, 3)))
    ax.step(best.fpr, best.tpr, where="post", color=BLUE, lw=1.5)
    ax.text(0.95, 0.06, f"ROC-AUC {best.auc:.3f}", ha="right", va="bottom", fontsize=7.5)
    ax.set_xlabel("1 − Specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_aspect("equal")
    ax.set_anchor("N")
    panel(ax, "E", x=-0.32)
    save(fig, "figure4_classification")


# ---------------------------------------------------------------- supplementary figure S1
def figureS1():
    """Accuracy of the feature-based RF and the models trained on the signals."""
    rows = [("RF (Nested)", results_frame("primary_rf_")), ("MiniRocket", results_frame("rocket_")),
            ("CNN", results_frame("deep_cnn_")), ("BiLSTM", results_frame("deep_bilstm_"))]
    rows = [(name, d) for name, d in rows if len(d)]
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(3.5, 2.2))
    ax = fig.add_axes([0.24, 0.19, 0.52, 0.78])
    for i, (name, d) in enumerate(rows):
        y = len(rows) - 1 - i
        v = d.acc.to_numpy()
        ax.scatter(v, y + rng.normal(0, 0.1, len(v)) * (len(v) > 1), s=9, color=BLUE, alpha=0.55, linewidths=0,
                   zorder=2)
        k = int(np.argmax(v))
        ax.text(1.02, y, f"{v[k]:.3f} ({d.auc.to_numpy()[k]:.3f})", va="center", ha="left", fontsize=6.2,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=6.6)
    ax.tick_params(axis="y", length=0)
    lo, hi = span(np.concatenate([d.acc.to_numpy() for _, d in rows if len(d)]), 0.60, 0.80, 0.01)
    ax.set_xlim(lo, hi)
    ax.set_xticks(np.arange(np.ceil(lo * 20) / 20, hi + 1e-9, 0.05).round(2))
    ax.set_xlabel("Accuracy")
    save(fig, "figureS1_other_models")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["figure2", "figure3", "figure4", "figureS1"]:
        globals()[name]()
