from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

FS = 360


@dataclass(frozen=True)
class WaveletConfig:
    wavelet: str = "sym8"
    level: int = 6
    threshold_rule: str = "universal"
    threshold_mode: str = "soft"


@dataclass(frozen=True)
class BandpassConfig:
    low_hz: float = 0.5
    high_hz: float = 40.0
    order: int = 4


def _check_signal(signal: np.ndarray) -> np.ndarray:
    values = np.asarray(signal, dtype=np.float64).reshape(-1)
    if values.size != 3600 or not np.isfinite(values).all():
        raise ValueError("reference methods require a finite 3,600-sample 1-D signal")
    return values


def wavelet_denoise(signal: np.ndarray, config: WaveletConfig) -> np.ndarray:
    values = _check_signal(signal)
    coefficients = pywt.wavedec(values, config.wavelet, mode="symmetric",
                                level=config.level)
    finest = coefficients[-1]
    median = float(np.median(finest))
    sigma = float(np.median(np.abs(finest - median)) / 0.6744897501960817)
    if not np.isfinite(sigma) or sigma <= 1e-12:
        return values.astype(np.float32)
    filtered = [coefficients[0]]
    for detail in coefficients[1:]:
        if config.threshold_rule == "universal":
            threshold = sigma * float(np.sqrt(2.0 * np.log(values.size)))
        elif config.threshold_rule == "bayes":
            signal_variance = max(float(np.var(detail)) - sigma * sigma, 0.0)
            threshold = (float(np.max(np.abs(detail))) if signal_variance <= 1e-20
                         else sigma * sigma / np.sqrt(signal_variance))
        else:
            raise ValueError(f"unknown wavelet thresholding rule: {config.threshold_rule}")
        filtered.append(pywt.threshold(detail, threshold, mode=config.threshold_mode))
    result = pywt.waverec(filtered, config.wavelet, mode="symmetric")
    if result.size != values.size:
        raise RuntimeError(f"unexpected wavelet reconstruction length: {result.size} != {values.size}")
    result = np.asarray(result, dtype=np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("wavelet reconstruction produced NaN/Inf")
    return result


def bandpass_denoise(signal: np.ndarray, config: BandpassConfig) -> np.ndarray:
    values = _check_signal(signal)
    if not 0 < config.low_hz < config.high_hz < FS / 2:
        raise ValueError("band-pass edges must satisfy 0 < low < high < Nyquist")
    sos = butter(config.order, [config.low_hz, config.high_hz], btype="bandpass",
                 fs=FS, output="sos")
    result = sosfiltfilt(sos, values).astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("band-pass filtering produced NaN/Inf")
    return result


def notch_denoise(signal: np.ndarray, fundamental_hz: float, quality_factor: float = 30.0,
                  harmonics: tuple[int, ...] = (1, 2, 3)) -> np.ndarray:
    values = _check_signal(signal)
    result = values.copy()
    if fundamental_hz not in (50.0, 60.0):
        raise ValueError("the line frequency must be 50 or 60 Hz")
    if quality_factor <= 0:
        raise ValueError("the quality factor must be positive")
    for harmonic in harmonics:
        frequency = fundamental_hz * harmonic
        if frequency >= FS / 2:
            continue
        numerator, denominator = iirnotch(frequency, quality_factor, fs=FS)
        result = filtfilt(numerator, denominator, result)
    output = np.asarray(result, dtype=np.float32)
    if not np.isfinite(output).all():
        raise FloatingPointError("notch filtering produced NaN/Inf")
    return output
