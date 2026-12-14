"""The 24 signal-feature extractors (table 2 of the paper).

Each extractor maps one 1-D signal (one participant, trial, sensor and channel) to a feature
vector. All extractors except catch22 remove the signal mean first; no other normalisation is
applied.
"""
import numpy as np
import pywt
from scipy import signal as ss
from scipy.fft import dct
from scipy.stats import kurtosis, skew

import antropy
import nolds
import pycatch22
from PyEMD import EMD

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
    hz2mel = lambda h: 2595 * np.log10(1 + h / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    bins = np.searchsorted(f, mel2hz(np.linspace(hz2mel(0.5), hz2mel(FS / 2), n_mel + 2)))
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
def windowed(fn, win=WIN, hop=HOP):
    """Apply `fn` to 1-s windows with a 0.5-s step and concatenate the results."""
    def wrapped(sig):
        sig = np.asarray(sig, float)
        return np.concatenate([np.asarray(fn(sig[s:s + win]), float)
                               for s in range(0, len(sig) - win + 1, hop)])
    return wrapped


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
    "time_stats_win": windowed(time_stats), "hjorth_win": windowed(hjorth), "welch_win": windowed(welch_spectral),
    "fft_win": windowed(_fft_bandpower_short), "dwt_stats_win": windowed(dwt_stats),
}

# extractors whose output length does not depend on the signal length; only these are applied
# to the full walking interval
LENGTH_INVARIANT = sorted(set(EXTRACTORS) - {"stft_map", "time_stats_win", "hjorth_win", "welch_win",
                                             "fft_win", "dwt_stats_win"})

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

# amplitude features (size of the signal)
AMPLITUDE = {"time": {"std", "mean_abs", "p90_abs", "log_var"},
             "spectral": {"b0.5-1Hz", "b1-2Hz", "b2-3Hz", "b3-5Hz", "b5-8Hz", "b8-15Hz", "log_Pmax", "cep0_mean"}}
