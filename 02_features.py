"""Extract the signal features of every window.

Each extractor is applied to every participant, trial, sensor and channel. The full window is
cut to its real length first and only receives the length-invariant extractors.

Writes outputs/features/X_{window}_{extractor}.npy, shape (participants, 4 trials, 3 sensors,
8 channels, D).

    python 02_features.py [--windows head,mid,tail,full] [--jobs 24]
"""
import argparse
import os
import time
from functools import partial
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import antropy
import nolds
import numpy as np
import pycatch22
import pywt
from joblib import Parallel, delayed
from PyEMD import EMD
from scipy import signal as ss
from scipy.fft import dct
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parent
OUT_DIR = Path(os.environ.get("GAIT_OUT_DIR", ROOT / "outputs"))
WINDOW_DIR = OUT_DIR / "windows"
FEATURE_DIR = OUT_DIR / "features"
WINDOWS = ["head", "mid", "tail", "full"]                    # head is the primary window

FS = 500.0
PERIOD_BAND = (0.3, 1.6)                 # s, search band of the gait period
WIN, HOP = 500, 250                      # sliding windows: 1 s, 0.5-s step


def _centre(sig):
    sig = np.asarray(sig, float)
    return sig - sig.mean()


def _autocorr(x):
    x = _centre(x)
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    return ac / (ac[0] + 1e-12)


# ---------------------------------------------------------------- time domain
def time_stats(sig):
    x = _centre(sig)
    zero_cross = np.mean(np.abs(np.diff(np.sign(x)))) / 2
    return np.array([x.std(), np.mean(np.abs(x)), float(skew(x)), float(kurtosis(x)),
                     zero_cross, np.percentile(np.abs(x), 90)])


def hjorth(sig):
    x = _centre(sig)
    dx = np.diff(x)
    ddx = np.diff(dx)
    v0, v1, v2 = np.var(x) + 1e-12, np.var(dx) + 1e-12, np.var(ddx) + 1e-12
    mobility = np.sqrt(v1 / v0)
    complexity = np.sqrt(v2 / v1) / (mobility + 1e-12)
    return np.array([np.log(v0), mobility, complexity])


def catch22(sig):
    values = pycatch22.catch22_all(list(np.asarray(sig, float)), catch24=False)["values"]
    return np.nan_to_num(np.array(values, float), nan=0.0, posinf=0.0, neginf=0.0)


def _dfa(xs):
    """DFA exponent. nolds fits the exponent with RANSAC, which draws from NumPy's global random
    generator; the generator is seeded so that the value is reproducible, then restored."""
    state = np.random.get_state()
    np.random.seed(0)
    try:
        return nolds.dfa(xs)
    finally:
        np.random.set_state(state)


def entropy_complexity(sig):
    x = _centre(sig)
    xs = x / (x.std() + 1e-9)
    return np.array([
        antropy.spectral_entropy(x, sf=FS, method="welch", normalize=True),
        antropy.sample_entropy(xs),
        antropy.perm_entropy(xs, normalize=True),
        antropy.svd_entropy(xs, normalize=True),
        antropy.higuchi_fd(xs),
        antropy.petrosian_fd(xs),
        _dfa(xs) if len(xs) > 100 else 0.0,
    ])


# ---------------------------------------------------------------- autocorrelation and gait
def autocorr_gait(sig):
    ac = _autocorr(sig)
    lo, hi = int(PERIOD_BAND[0] * FS), int(PERIOD_BAND[1] * FS)
    band = ac[lo:hi]
    k = int(np.argmax(band))
    period = lo + k
    half = ac[max(1, period // 2)]
    second = ac[min(len(ac) - 1, 2 * period)]
    decay = ac[lo:hi:5]
    return np.concatenate([[band[k], period / FS, 1.0 / (period / FS), half, second], decay[:8]])


def gait_domain(sig):
    x = _centre(sig)
    ac = _autocorr(x)
    lo, hi = int(PERIOD_BAND[0] * FS), int(PERIOD_BAND[1] * FS)
    hi = min(hi, len(ac) - 1)
    period = lo + int(np.argmax(ac[lo:hi]))
    cadence = FS / period
    regularity = ac[min(len(ac) - 1, period)]
    symmetry = ac[max(1, period // 2)]

    spectrum = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), 1 / FS)
    band = (freqs >= FS / hi) & (freqs <= FS / lo)          # 0.625-3.33 Hz
    f0 = float(freqs[band][np.argmax(spectrum[band])]) if band.any() else cadence
    harmonics = [spectrum[np.argmin(np.abs(freqs - n * f0))] for n in range(1, 9)]
    harmonic_ratio = (sum(harmonics[0::2]) + 1e-9) / (sum(harmonics[1::2]) + 1e-9)

    rms = np.sqrt(np.mean(x ** 2))
    jerk = np.sqrt(np.mean(np.diff(x) ** 2)) * FS
    mean_abs = np.mean(np.abs(x))
    return np.array([cadence, regularity, symmetry, harmonic_ratio, rms, jerk, mean_abs,
                     np.log(spectrum.max() + 1e-12), f0])


# ---------------------------------------------------------------- frequency domain
def fft_bandpower(sig, bands=((0.5, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 15))):
    x = _centre(sig)
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / FS)
    return np.array([np.log(power[(freqs >= lo) & (freqs < hi)].sum() + 1e-8) for lo, hi in bands])


def welch_spectral(sig):
    x = _centre(sig)
    f, P = ss.welch(x, fs=FS, nperseg=256)
    keep = f <= 20
    f, P = f[keep], P[keep] + 1e-12
    p = P / P.sum()
    centroid = np.sum(f * p)
    spread = np.sqrt(np.sum(((f - centroid) ** 2) * p))
    entropy = -np.sum(p * np.log(p))
    flatness = np.exp(np.mean(np.log(P))) / np.mean(P)
    rolloff = f[np.searchsorted(np.cumsum(p), 0.85)]
    spectral_skew = np.sum(((f - centroid) ** 3) * p) / (spread ** 3 + 1e-9)
    return np.array([centroid, spread, entropy, flatness, rolloff, spectral_skew, f[np.argmax(P)],
                     np.log(P.max())])


def stft_stats(sig):
    x = _centre(sig)
    f, _, Z = ss.stft(x, fs=FS, nperseg=500, noverlap=250)
    P = (np.abs(Z) ** 2)[f <= 15]
    band = P.mean(axis=1)
    band = band / (band.sum() + 1e-12)
    over_time = P.sum(axis=0)
    return np.concatenate([np.log(band + 1e-8), [over_time.std() / (over_time.mean() + 1e-9)]])


def mfcc(sig, n_mel=16, n_coef=10):
    x = _centre(sig)
    f, _, Z = ss.stft(x, fs=FS, nperseg=128, noverlap=96)
    P = np.abs(Z) ** 2
    low = 2595 * np.log10(1 + 0.5 / 700)
    high = 2595 * np.log10(1 + (FS / 2) / 700)
    mel = np.linspace(low, high, n_mel + 2)
    bins = np.searchsorted(f, 700 * (10 ** (mel / 2595) - 1))
    bank = np.zeros((n_mel, len(f)))
    for i in range(1, n_mel + 1):
        a, b, c = bins[i - 1], bins[i], bins[i + 1]
        if b > a:
            bank[i - 1, a:b] = np.linspace(0, 1, b - a)
        if c > b:
            bank[i - 1, b:c] = np.linspace(1, 0, c - b)
    coef = dct(np.log(bank @ P + 1e-8), axis=0, norm="ortho")[:n_coef]
    return np.concatenate([coef.mean(axis=1), coef.std(axis=1)])


# ---------------------------------------------------------------- wavelet
def dwt_stats(sig, wavelet="db4", level=5):
    features = []
    for c in pywt.wavedec(_centre(sig), wavelet, level=level):
        c = np.asarray(c)
        features += [np.log(np.sum(c ** 2) + 1e-8), c.std(), np.mean(np.abs(c)),
                     float(skew(c)) if c.size > 2 else 0.0, float(kurtosis(c)) if c.size > 2 else 0.0]
    return np.array(features)


def swt_stats(sig, wavelet="db4", level=5):
    x = _centre(sig)
    pad = (-len(x)) % (1 << level)
    if pad:
        x = np.pad(x, (0, pad), mode="reflect")
    features = []
    for c in pywt.swt(x, wavelet, level=level, trim_approx=True):
        c = np.asarray(c)
        features += [np.log(np.sum(c ** 2) + 1e-8), c.std(), np.mean(np.abs(c))]
    return np.array(features)


def wpt_energy(sig, wavelet="db4", level=4):
    packet = pywt.WaveletPacket(_centre(sig), wavelet, maxlevel=level)
    nodes = [n.path for n in packet.get_level(level, "freq")]
    return np.log(np.array([np.sum(packet[p].data ** 2) for p in nodes]) + 1e-8)


def wavelet_entropy(sig, wavelet="db4", level=5):
    energy = np.array([np.sum(np.asarray(c) ** 2) for c in pywt.wavedec(_centre(sig), wavelet, level=level)])
    p = energy / (energy.sum() + 1e-12)
    return np.concatenate([p, [-np.sum(p * np.log(p + 1e-12))]])


def cwt_power(sig, wavelet="morl", nfreq=24):
    freqs = np.linspace(0.5, 12, nfreq)
    coef, _ = pywt.cwt(_centre(sig), pywt.frequency2scale(wavelet, freqs / FS), wavelet, sampling_period=1 / FS)
    return np.log((np.abs(coef) ** 2).mean(axis=1) + 1e-8)


# ---------------------------------------------------------------- EMD and down-sampling
def emd_energy(sig, n_imf=5):
    x = _centre(sig)
    try:
        imfs = EMD(max_imf=n_imf).emd(x, max_imf=n_imf)
    except Exception:
        imfs = np.zeros((n_imf, len(x)))
    total = np.sum(x ** 2) + 1e-9
    features = []
    for i in range(n_imf):
        c = imfs[i] if i < len(imfs) else np.zeros_like(x)
        features += [np.log(np.sum(c ** 2) + 1e-8), np.sum(c ** 2) / total]
    return np.array(features)


def raw_downsample(sig, k=40):
    x = _centre(sig)
    return x[::len(x) // k][:k]


# ---------------------------------------------------------------- time-frequency maps
def stft_map(sig, nperseg=256, noverlap=128, fmax=15.0):
    f, _, Z = ss.stft(_centre(sig), fs=FS, nperseg=nperseg, noverlap=noverlap)
    return np.log(np.abs(Z) ** 2 + 1e-8)[f <= fmax].ravel()


def cwt_map(sig, nfreq=24, tbins=24, fmax=12.0):
    freqs = np.linspace(0.5, fmax, nfreq)
    coef, _ = pywt.cwt(_centre(sig), pywt.frequency2scale("morl", freqs / FS), "morl", sampling_period=1 / FS)
    P = np.log(np.abs(coef) ** 2 + 1e-8)
    edges = np.linspace(0, P.shape[1], tbins + 1).astype(int)
    return np.stack([P[:, edges[i]:edges[i + 1]].mean(1) for i in range(tbins)], axis=1).ravel()


# ---------------------------------------------------------------- sliding-window statistics
def windowed(sig, fn):
    """Concatenate statistics from 1-s windows spaced 0.5 s apart."""
    sig = np.asarray(sig, float)
    values = []
    for start in range(0, len(sig) - WIN + 1, HOP):
        values.append(np.asarray(fn(sig[start:start + WIN]), float))
    return np.concatenate(values)


def _fft_bandpower_short(sig):
    """FFT band power without the 0.5-1 Hz band, which a 1-s window cannot resolve."""
    return fft_bandpower(sig, bands=((1, 2), (2, 3), (3, 5), (5, 8), (8, 15)))


EXTRACTORS = {
    "time_stats": time_stats, "hjorth": hjorth, "catch22": catch22, "entropy_complexity": entropy_complexity,
    "autocorr_gait": autocorr_gait, "gait_domain": gait_domain,
    "fft_bandpower": fft_bandpower, "welch_spectral": welch_spectral, "stft_stats": stft_stats, "mfcc": mfcc,
    "dwt_stats": dwt_stats, "swt_stats": swt_stats, "wpt_energy": wpt_energy, "wavelet_entropy": wavelet_entropy,
    "cwt_power": cwt_power, "emd_energy": emd_energy, "raw_downsample": raw_downsample,
    "cwt_map": cwt_map, "stft_map": stft_map,
    "time_stats_win": partial(windowed, fn=time_stats),
    "hjorth_win": partial(windowed, fn=hjorth),
    "welch_win": partial(windowed, fn=welch_spectral),
    "fft_win": partial(windowed, fn=_fft_bandpower_short),
    "dwt_stats_win": partial(windowed, fn=dwt_stats),
}

# extractors whose output length does not depend on the signal length; only these are applied
# to the full walking interval
LENGTH_INVARIANT = sorted(set(EXTRACTORS) - {"stft_map", "time_stats_win", "hjorth_win", "welch_win",
                                             "fft_win", "dwt_stats_win"})


def extractors_for(window):
    return sorted(EXTRACTORS) if window != "full" else list(LENGTH_INVARIANT)


def participant_features(window, row, name, dim):
    bank = np.load(WINDOW_DIR / f"bank_{window}.npy", mmap_mode="r")
    valid = np.load(WINDOW_DIR / "valid_len_full.npy") if window == "full" else None
    out = np.empty((4, 3, 8, dim), dtype=np.float32)
    for trial in range(4):
        stop = int(valid[row, trial]) if valid is not None else bank.shape[-1]
        for sensor in range(3):
            for channel in range(8):
                sig = np.asarray(bank[row, sensor, trial, channel, :stop], dtype=np.float64)
                out[trial, sensor, channel] = np.nan_to_num(EXTRACTORS[name](sig), nan=0.0, posinf=0.0, neginf=0.0)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", default=",".join(WINDOWS))
    parser.add_argument("--jobs", type=int, default=24)
    args = parser.parse_args()

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    for window in args.windows.split(","):
        bank = np.load(WINDOW_DIR / f"bank_{window}.npy", mmap_mode="r")
        stop = int(np.load(WINDOW_DIR / "valid_len_full.npy")[0, 0]) if window == "full" else bank.shape[-1]
        probe = np.asarray(bank[0, 0, 0, 0, :stop], dtype=np.float64)
        for name in extractors_for(window):
            path = FEATURE_DIR / f"X_{window}_{name}.npy"
            if path.exists():
                continue
            start = time.time()
            dim = len(EXTRACTORS[name](probe))
            rows = Parallel(n_jobs=args.jobs)(delayed(participant_features)(window, r, name, dim)
                                              for r in range(bank.shape[0]))
            np.save(path, np.stack(rows))
            print(f"  {window:4s} {name:20s} D={dim:4d}  {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
