"""High-level rPPG estimator that wraps buffering and signal processing."""

from __future__ import annotations

# Dataclass keeps the estimator output explicit and beginner-friendly.
from dataclasses import dataclass

import numpy as np

from .preprocessing import RollingSignalBuffer
from .signal_extraction import clean_rppg_signal, estimate_bpm_from_fft, estimate_sampling_rate


@dataclass
class PulseEstimate:
    """Structured result returned by the estimator after each update."""

    # BPM is None until enough clean signal is available.
    bpm: float | None
    # The raw signal is useful for debugging and live plotting.
    raw_signal: np.ndarray
    # The cleaned signal is what we feed into the FFT.
    filtered_signal: np.ndarray
    # Frequencies and magnitudes help visualize the spectrum when needed.
    frequencies: np.ndarray
    fft_magnitudes: np.ndarray
    # The actual FPS estimate helps diagnose webcam timing issues.
    sampling_rate: float


class MathematicalPulseEstimator:
    """Estimate pulse from a rolling sequence of green-channel ROI samples."""

    def __init__(
        self,
        window_seconds: int = 10,
        expected_fps: int = 30,
        low_hz: float = 0.75,
        high_hz: float = 3.0,
    ) -> None:
        # The sample capacity is the time window multiplied by the target frame rate.
        self.max_samples = window_seconds * expected_fps
        # We use one rolling buffer for all streaming measurements.
        self.buffer = RollingSignalBuffer(maxlen=self.max_samples)
        # These bounds define the pulse frequencies we will keep.
        self.low_hz = low_hz
        self.high_hz = high_hz
        # The expected FPS is only a fallback; real FPS is estimated from timestamps.
        self.expected_fps = float(expected_fps)

    def update(self, green_value: float, timestamp: float) -> PulseEstimate | None:
        """Push one new sample and return a pulse estimate when the buffer is full."""

        # Streaming webcam data arrives one scalar sample at a time.
        self.buffer.append(green_value, timestamp)

        # We wait for a full window so the FFT has enough frequency resolution.
        if not self.buffer.is_full():
            return None

        # Convert the rolling buffers to arrays for numerical processing.
        raw_signal, timestamps = self.buffer.to_numpy()
        # Estimate the real sample rate from the capture timestamps.
        sampling_rate = estimate_sampling_rate(timestamps, default_fps=self.expected_fps)
        try:
            # Clean the raw signal before the FFT step.
            filtered_signal = clean_rppg_signal(
                raw_signal,
                sampling_rate=sampling_rate,
                low_hz=self.low_hz,
                high_hz=self.high_hz,
            )
        except ValueError:
            # If the signal is not yet numerically safe to filter, return diagnostics without BPM.
            return PulseEstimate(
                bpm=None,
                raw_signal=raw_signal,
                filtered_signal=np.asarray([]),
                frequencies=np.asarray([]),
                fft_magnitudes=np.asarray([]),
                sampling_rate=sampling_rate,
            )
        # Extract the strongest heartbeat-like frequency from the spectrum.
        bpm, frequencies, fft_magnitudes = estimate_bpm_from_fft(
            filtered_signal,
            sampling_rate=sampling_rate,
            low_hz=self.low_hz,
            high_hz=self.high_hz,
        )

        return PulseEstimate(
            bpm=bpm,
            raw_signal=raw_signal,
            filtered_signal=filtered_signal,
            frequencies=frequencies,
            fft_magnitudes=fft_magnitudes,
            sampling_rate=sampling_rate,
        )
