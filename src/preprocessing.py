"""Helpers for ROI masking and rolling signal storage."""

from __future__ import annotations

# We use deque because it behaves like a fixed-length ring buffer once maxlen is set.
from collections import deque
# Dataclass keeps this small state container readable and easy to inspect.
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class RollingSignalBuffer:
    """Store the recent green-channel samples and their timestamps."""

    # The maximum number of samples matches the desired fixed time window.
    maxlen: int
    # Each new value is appended while old values fall off automatically.
    values: deque[float] = field(init=False)
    # We keep timestamps so we can estimate the real sampling rate from the webcam loop.
    timestamps: deque[float] = field(init=False)

    def __post_init__(self) -> None:
        # A bounded deque gives us O(1) append/pop behavior for streaming data.
        self.values = deque(maxlen=self.maxlen)
        # The timestamp buffer must stay aligned with the value buffer.
        self.timestamps = deque(maxlen=self.maxlen)

    def append(self, value: float, timestamp: float) -> None:
        """Add one sample to the rolling window."""

        # Cast to float so downstream NumPy code receives a consistent numeric type.
        self.values.append(float(value))
        # Store the capture time for later FPS estimation.
        self.timestamps.append(float(timestamp))

    def is_full(self) -> bool:
        """Return True once the window contains the target number of samples."""

        # The buffer is "ready" only when it spans the complete requested window.
        return len(self.values) == self.maxlen

    def to_numpy(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the buffered values and timestamps as NumPy arrays."""

        # NumPy arrays are easier to process with SciPy than Python deques.
        values = np.asarray(self.values, dtype=np.float64)
        # Timestamps are converted separately so time and signal remain aligned.
        timestamps = np.asarray(self.timestamps, dtype=np.float64)
        return values, timestamps


def polygon_to_mask(frame_shape: tuple[int, int, int], polygon: np.ndarray) -> np.ndarray:
    """Convert a polygon into a binary mask covering the ROI."""

    # The mask only needs image height and width, not the color channels.
    height, width = frame_shape[:2]
    # A zero-filled image means every pixel starts as "outside the ROI".
    mask = np.zeros((height, width), dtype=np.uint8)
    # fillConvexPoly is fast and reliable for the small face-region polygon we use here.
    cv2.fillConvexPoly(mask, polygon.astype(np.int32), 255)
    return mask


def mean_green_from_mask(frame_bgr: np.ndarray, mask: np.ndarray) -> float | None:
    """Measure the average green-channel intensity inside the ROI mask."""

    # OpenCV stores frames in BGR order, so channel index 1 is green.
    green_channel = frame_bgr[:, :, 1]
    # Boolean indexing lets us ignore every pixel outside the ROI.
    roi_pixels = green_channel[mask > 0]

    # If the ROI is empty, we avoid a NaN-producing mean call.
    if roi_pixels.size == 0:
        return None

    # The mean is the raw rPPG sample for this frame.
    return float(np.mean(roi_pixels))
