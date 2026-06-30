"""Signal cleaning and heart-rate estimation utilities."""

from __future__ import annotations

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, detrend, filtfilt


def estimate_sampling_rate(timestamps: np.ndarray, default_fps: float = 30.0) -> float:
    """Estimate the effective frame rate from the buffered timestamps."""

    # A single timestamp cannot define a sampling interval, so we fall back to the nominal FPS.
    if timestamps.size < 2:
        return default_fps

    # Consecutive timestamp differences represent the real frame intervals.
    deltas = np.diff(timestamps)
    # We ignore non-positive intervals to protect the estimate from clock glitches.
    deltas = deltas[deltas > 0]

    # If all deltas were invalid, the safest fallback is the expected webcam FPS.
    if deltas.size == 0:
        return default_fps

    # The reciprocal of the average frame interval gives samples per second.
    return float(1.0 / np.mean(deltas))


def bandpass_filter(
    signal: np.ndarray,
    sampling_rate: float,
    low_hz: float = 0.75,
    high_hz: float = 3.0,
    order: int = 3,
) -> np.ndarray:
    """Keep only the plausible pulse band and suppress slower/faster changes."""

    # Very low effective FPS makes pulse filtering impossible, so we fail clearly.
    if sampling_rate <= high_hz * 2:
        raise ValueError("Sampling rate is too low for the requested bandpass filter.")

    # Nyquist is the highest representable frequency for the current sample rate.
    nyquist = 0.5 * sampling_rate
    # Normalized cutoffs are what scipy.signal.butter expects.
    normalized_low = low_hz / nyquist
    normalized_high = high_hz / nyquist
    # butter returns filter coefficients for the requested bandpass response.
    b_coefficients, a_coefficients = butter(order, [normalized_low, normalized_high], btype="bandpass")
    # filtfilt applies the filter forward and backward to avoid phase distortion.
    return filtfilt(b_coefficients, a_coefficients, signal)


def clean_rppg_signal(
    raw_signal: np.ndarray,
    sampling_rate: float,
    low_hz: float = 0.75,
    high_hz: float = 3.0,
) -> np.ndarray:
    """Detrend and bandpass-filter a raw green-channel signal."""

    # filtfilt needs a modest number of samples to pad the signal safely.
    if raw_signal.size < 21:
        raise ValueError("Not enough samples to clean the signal safely.")

    # Detrending removes slow brightness drift from posture and lighting changes.
    detrended = detrend(raw_signal)
    # The bandpass stage isolates the frequency band where heartbeats usually live.
    return bandpass_filter(detrended, sampling_rate=sampling_rate, low_hz=low_hz, high_hz=high_hz)


def estimate_bpm_from_fft(
    cleaned_signal: np.ndarray,
    sampling_rate: float,
    low_hz: float = 0.75,
    high_hz: float = 3.0,
) -> tuple[float | None, np.ndarray, np.ndarray]:
    """Estimate BPM by locating the strongest FFT peak in the pulse band."""

    # We need at least a few samples before the FFT becomes meaningful.
    if cleaned_signal.size < 2:
        return None, np.asarray([]), np.asarray([])

    # rfft is enough because our signal is real-valued.
    fft_values = np.abs(rfft(cleaned_signal))
    # rfftfreq maps FFT bins back to physical frequencies in Hertz.
    frequencies = rfftfreq(cleaned_signal.size, d=1.0 / sampling_rate)

    # Restrict the search to the physiological pulse band.
    valid_band = (frequencies >= low_hz) & (frequencies <= high_hz)

    # If the band is empty, we cannot form a pulse estimate.
    if not np.any(valid_band):
        return None, frequencies, fft_values

    # Select only the frequencies that could plausibly represent a heartbeat.
    band_frequencies = frequencies[valid_band]
    # Match the amplitude spectrum to the same restricted band.
    band_magnitudes = fft_values[valid_band]

    # The dominant spectral peak is our best heart-rate candidate.
    dominant_index = int(np.argmax(band_magnitudes))
    dominant_frequency_hz = float(band_frequencies[dominant_index])
    bpm = dominant_frequency_hz * 60.0

    return bpm, frequencies, fft_values
