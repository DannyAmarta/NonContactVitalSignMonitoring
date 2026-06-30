"""Face landmark tracking and ROI polygon extraction."""

from __future__ import annotations

# Dataclass groups the tracking outputs into one clean return object.
from dataclasses import dataclass
# Path lets us search a few likely model locations in a platform-safe way.
from pathlib import Path
import sys

import cv2
import mediapipe as mp
import numpy as np

# MediaPipe's published wheels currently target Python 3.9 through 3.12, so we fail early on unsupported versions.
if sys.version_info < (3, 9) or sys.version_info >= (3, 13):
    raise RuntimeError(
        "MediaPipe Face Landmarker is supported here only on Python 3.9-3.12. "
        f"You are using Python {sys.version_info.major}.{sys.version_info.minor}. "
        "Please create a Python 3.10, 3.11, or 3.12 virtual environment and reinstall the requirements."
    )

# These landmark indices span a simple skin polygon across the forehead and upper cheeks.
# The exact choice is not sacred; it is a practical baseline that stays on exposed skin.
ROI_LANDMARKS = [109, 10, 338, 337, 299, 333, 298, 301, 368, 264, 447, 352, 280, 411, 425, 266, 329, 355, 277, 343, 116, 123, 147, 187, 207, 206, 205, 50, 101]

# The newer MediaPipe Tasks API needs a downloaded `.task` model bundle.
DEFAULT_MODEL_CANDIDATES = (
    Path("outputs/models/face_landmarker.task"),
    Path("models/face_landmarker.task"),
    Path("face_landmarker.task"),
)

# This official guide explains that you must download a compatible Face Landmarker model and pass its path in BaseOptions.
MODEL_GUIDE_URL = "https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python"


@dataclass
class FaceTrackingResult:
    """Container for the tracked face polygon and landmark points."""

    # Pixel-space landmark coordinates for the full face mesh.
    landmark_points: np.ndarray
    # The ROI polygon used for signal extraction.
    roi_polygon: np.ndarray


def resolve_face_model_path(model_path: str | None = None) -> Path:
    """Find the local Face Landmarker model bundle used by the MediaPipe Tasks API."""

    # If the caller passed a model path explicitly, we trust that choice first.
    if model_path is not None:
        candidate = Path(model_path).expanduser().resolve()
        if candidate.exists():
            return candidate
        raise FileNotFoundError(
            f"Face Landmarker model not found at '{candidate}'. "
            f"Download a `.task` model bundle from the official guide and place it there: {MODEL_GUIDE_URL}"
        )

    # Otherwise, we search a few predictable locations inside the project.
    for candidate in DEFAULT_MODEL_CANDIDATES:
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved

    # A focused error message is much more helpful than letting MediaPipe fail deep inside C bindings.
    raise FileNotFoundError(
        "No Face Landmarker model file was found. "
        "Download `face_landmarker.task` from the official MediaPipe Face Landmarker guide and place it at "
        "`outputs/models/face_landmarker.task`, or pass `--face-model-path` explicitly. "
        f"Guide: {MODEL_GUIDE_URL}"
    )


class FaceTracker:
    """Wrap MediaPipe Face Landmarker so the live loop stays easy to read."""

    def __init__(
        self,
        model_path: str | None = None,
        max_num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        # BaseOptions tells MediaPipe where the downloaded `.task` model bundle lives.
        base_options = mp.tasks.BaseOptions(model_asset_path=str(resolve_face_model_path(model_path)))
        # VIDEO mode is the right fit for sequential webcam frames with increasing timestamps.
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        # The Tasks API creates a reusable detector instance from those options.
        self._face_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceTrackingResult | None:
        """Return the full landmark array and the ROI polygon for the first detected face."""

        # MediaPipe expects SRGB input, while OpenCV captures BGR frames.
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # ascontiguousarray guarantees a memory layout the MediaPipe image wrapper can consume safely.
        frame_rgb = np.ascontiguousarray(frame_rgb)
        # The Tasks API works on MediaPipe Image objects rather than raw NumPy arrays.
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        # VIDEO mode requires a monotonically increasing timestamp in milliseconds.
        results = self._face_landmarker.detect_for_video(mp_image, timestamp_ms)

        # If no face is visible, the caller should skip this frame.
        if not results.face_landmarks:
            return None

        # We only track one face in this baseline project.
        face_landmarks = results.face_landmarks[0]
        # Convert normalized coordinates into integer pixel positions.
        landmark_points = self._normalized_to_pixel_points(frame_bgr.shape, face_landmarks)
        # Select the subset of landmark points that roughly cover forehead and upper cheeks.
        roi_points = landmark_points[ROI_LANDMARKS]
        # A convex hull gives us a stable, non-self-intersecting polygon for masking.
        roi_polygon = cv2.convexHull(roi_points).reshape(-1, 2)

        return FaceTrackingResult(landmark_points=landmark_points, roi_polygon=roi_polygon)

    def close(self) -> None:
        """Release MediaPipe resources when the app exits."""

        self._face_landmarker.close()

    @staticmethod
    def _normalized_to_pixel_points(
        frame_shape: tuple[int, int, int],
        landmarks: list,
    ) -> np.ndarray:
        """Convert MediaPipe's normalized coordinates into pixel-space points."""

        # Frame size is needed to scale the 0-to-1 landmark coordinates.
        height, width = frame_shape[:2]
        # We collect points in a Python list first because it is simple and clear.
        pixel_points: list[list[int]] = []

        for landmark in landmarks:
            # Multiply by width and height to project the normalized point onto the frame.
            x = max(0, min(int(landmark.x * width), width - 1))
            # Clamp to valid image bounds so drawing and masking remain safe.
            y = max(0, min(int(landmark.y * height), height - 1))
            pixel_points.append([x, y])

        # A NumPy array is the format OpenCV expects for drawing polygons.
        return np.asarray(pixel_points, dtype=np.int32)


def draw_tracking_overlay(frame_bgr: np.ndarray, tracking_result: FaceTrackingResult) -> np.ndarray:
    """Draw the ROI polygon on top of the webcam frame."""

    # Copy the frame so the caller can still keep the unmodified source if needed.
    annotated = frame_bgr.copy()
    # polylines expects the polygon wrapped in an extra list because it can draw multiple shapes.
    cv2.polylines(annotated, [tracking_result.roi_polygon], isClosed=True, color=(0, 255, 0), thickness=2)
    return annotated
