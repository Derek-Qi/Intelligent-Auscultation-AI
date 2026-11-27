"""The audio frontend shared by training, evaluation and inference."""

from math import gcd

import numpy as np
from scipy.fft import dct, rfft
from scipy.signal import resample_poly

TARGET_SR = 4_000
MAX_SECONDS = 6
MIN_SAMPLES = 2
N_FFT = 256
WIN_LENGTH = 160
HOP_LENGTH = 80
N_MELS = 40
FMIN = 30
N_MFCC = 20
MAX_FRAMES = MAX_SECONDS * TARGET_SR // HOP_LENGTH + 1
WINDOW = np.hanning(WIN_LENGTH + 1)[:-1].astype(np.float32)


def _mel_bank() -> tuple[np.ndarray, np.ndarray]:
    frequencies = np.fft.rfftfreq(N_FFT, d=1 / TARGET_SR)
    lo, hi = 2595 * np.log10(1 + np.array([FMIN, TARGET_SR / 2]) / 700)
    edges = 700 * (10 ** (np.linspace(lo, hi, N_MELS + 2) / 2595) - 1)
    left = (frequencies - edges[:-2, None]) / np.diff(edges)[:-1, None]
    right = (edges[2:, None] - frequencies) / np.diff(edges)[1:, None]
    triangles = np.maximum(np.minimum(left, right), 0)
    areas = (edges[2:] - edges[:-2]) / 2
    return (triangles / areas[:, None]).astype(np.float32), edges[1:-1]


MEL_BANK, MEL_CENTERS_HZ = _mel_bank()


def resample_audio(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim != 1 or x.size < MIN_SAMPLES or not np.isfinite(x).all():
        raise ValueError("音频须为非空、有限值的单声道波形。")
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("采样率须为正整数。")
    if sample_rate == TARGET_SR:
        return x
    divisor = gcd(sample_rate, TARGET_SR)
    return resample_poly(x, TARGET_SR // divisor, sample_rate // divisor)


def prepare_audio(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    x = resample_audio(samples, sample_rate)
    max_samples = MAX_SECONDS * TARGET_SR
    if x.size > max_samples:
        start = (x.size - max_samples) // 2
        x = x[start : start + max_samples]
    return x - x.mean()


def logmel_db(x: np.ndarray) -> np.ndarray:
    """Unpadded log-Mel energy in dB relative to a unit-RMS clip."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1 or not x.size:
        raise ValueError("计算声谱图需要单声道音频。")
    x = x - x.mean()
    rms = np.sqrt(np.mean(x * x))
    x = x / max(rms, np.float32(1e-8))
    padded = np.pad(x, (WIN_LENGTH // 2, WIN_LENGTH // 2), mode="edge")
    frames = np.lib.stride_tricks.sliding_window_view(padded, WIN_LENGTH)[::HOP_LENGTH]
    spectrum = np.abs(rfft(frames * WINDOW, n=N_FFT, axis=1)) ** 2
    energy = (spectrum / np.sum(WINDOW**2)) @ MEL_BANK.T
    return (10 * np.log10(np.maximum(energy, 1e-8))).T


def mfcc_features(logmel: np.ndarray) -> np.ndarray:
    # Statistics over real frames exclude model padding.
    mfcc = dct(logmel, type=2, axis=0, norm="ortho")[:N_MFCC]
    delta = np.diff(mfcc, axis=1, prepend=mfcc[:, :1])
    return np.concatenate([mfcc.mean(1), mfcc.std(1), delta.mean(1), delta.std(1)])


def cnn_features(logmel: np.ndarray) -> np.ndarray:
    # Fixed dB reference and bounds use no dataset-level fit. The floor is also padding.
    bounded = np.clip((logmel + 70) / 90, 0, 1)
    return np.pad(bounded, ((0, 0), (0, MAX_FRAMES - bounded.shape[1])))


def extract_features(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logmel = logmel_db(x)
    return mfcc_features(logmel), cnn_features(logmel)


def add_white_noise(x: np.ndarray, snr_db: float, seed: int, index: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    noise = rng.standard_normal(x.shape, dtype=np.float32)
    noise -= noise.mean()
    noise_rms = np.sqrt(np.mean(noise * noise))
    signal_rms = np.sqrt(np.mean(x * x))
    if noise_rms == 0 or signal_rms == 0:
        raise ValueError("SNR 需要具有非零功率的信号和噪声。")
    # Float mixing avoids hard clipping and keeps the requested additive SNR.
    return x + noise * (signal_rms * 10 ** (-snr_db / 20) / noise_rms)


PREPROCESSING = {
    "sample_rate_hz": TARGET_SR,
    "max_seconds": MAX_SECONDS,
    "long_cycle_policy": "center crop",
    "short_cycle_policy": "right-pad CNN log-Mel features only",
    "amplitude": "remove DC, per-segment unit RMS before FFT",
    "fft_points": N_FFT,
    "window": "periodic Hann",
    "window_samples": WIN_LENGTH,
    "hop_samples": HOP_LENGTH,
    "mel_bands": N_MELS,
    "mel_range_hz": [FMIN, TARGET_SR // 2],
    "mfcc_coefficients": N_MFCC,
    "mfcc_pooling": "mean and std of MFCC and first temporal differences over real frames",
    "cnn_scaling": "map fixed dB range [-70,20] to [0,1] and clip",
    "cnn_frames": MAX_FRAMES,
}
