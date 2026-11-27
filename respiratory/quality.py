"""A conservative input screen for the web application and programmatic analysis."""

import numpy as np
from scipy.signal import welch

from respiratory.features import MAX_SECONDS, TARGET_SR

MIN_SEGMENT_SECONDS = 0.20
MIN_RMS_DBFS = -90.0
MAX_CLIPPED_FRACTION = 0.05
WHITE_FLATNESS = 0.85


def model_interval(count: int, rate: int, start: float) -> tuple[float, float]:
    resampled_count = (count * TARGET_SR + rate - 1) // rate
    used_count = min(resampled_count, MAX_SECONDS * TARGET_SR)
    offset = (resampled_count - used_count) // 2 / TARGET_SR
    end = min(count / rate, offset + used_count / TARGET_SR)
    return start + offset, start + end


def screen_input(raw, prepared, sample_rate):
    rms = float(np.sqrt(np.mean(np.square(prepared, dtype=np.float64))))
    level = 20 * np.log10(max(rms, 1e-12))
    start, end = model_interval(len(raw), sample_rate, 0)
    region = raw[round(start * sample_rate):round(end * sample_rate)]
    clipping = float(np.mean(np.abs(region) >= 0.999))
    result = {"state": "valid", "reason": None, "rms_dbfs": float(level),
              "near_clip_fraction": clipping, "spectral_flatness": None}
    if len(raw) / sample_rate < MIN_SEGMENT_SECONDS:
        return {**result, "state": "invalid", "reason": "too_short"}
    if level <= MIN_RMS_DBFS:
        return {**result, "state": "invalid", "reason": "signal_too_low"}
    if clipping >= MAX_CLIPPED_FRACTION:
        return {**result, "state": "review", "reason": "possibly_clipped"}
    frequencies, power = welch(prepared, TARGET_SR, nperseg=min(256, len(prepared)))
    band = (frequencies >= 100) & (frequencies <= 1500)
    values = np.maximum(power[band], 1e-24)
    flatness = float(np.exp(np.log(values).mean()) / values.mean())
    result["spectral_flatness"] = flatness
    if flatness >= WHITE_FLATNESS:
        return {**result, "state": "review", "reason": "broadband_noise"}
    return result
