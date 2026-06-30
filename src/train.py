"""Live webcam entry point for the Mathematical Pulse baseline."""

from __future__ import annotations

# argparse makes the script easy to extend without editing code every time.
import argparse
# time.perf_counter gives stable timestamps for frame-interval measurement.
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .face_tracking import FaceTracker, draw_tracking_overlay
from .model import MathematicalPulseEstimator, PulseEstimate
from .preprocessing import mean_green_from_mask, polygon_to_mask


class LiveSignalPlot:
    """A small matplotlib helper for visualizing the rolling raw and filtered signals."""

    def __init__(self, max_samples: int, update_interval: int = 5) -> None:
        # Interactive mode lets matplotlib update without blocking the webcam loop.
        plt.ion()
        # We keep both traces on one figure so it is easy to compare noisy vs cleaned data.
        self.figure, self.axis = plt.subplots(figsize=(10, 4))
        # Throttling plot redraws keeps the GUI responsive during the real-time loop.
        self.update_interval = max(1, update_interval)
        # This counter lets us skip some redraws while still updating the data.
        self._update_counter = 0
        self.axis.set_title("Mathematical Pulse Signal")
        self.axis.set_xlabel("Sample Index")
        self.axis.set_ylabel("Amplitude")
        self.axis.set_xlim(0, max_samples)
        self.axis.grid(True, alpha=0.3)
        # One line represents the raw green signal.
        self.raw_line, = self.axis.plot([], [], label="Raw Green Signal", color="tab:green")
        # The second line shows the cleaned signal after detrending and filtering.
        self.filtered_line, = self.axis.plot([], [], label="Filtered Signal", color="tab:red")
        self.axis.legend(loc="upper right")
        self.figure.tight_layout()

    def update(self, estimate: PulseEstimate) -> None:
        """Refresh the plot with the newest rolling signals."""

        # We redraw only every few estimator updates so plotting does not dominate the loop.
        self._update_counter += 1
        if self._update_counter % self.update_interval != 0:
            return

        # The x-axis is just the sample index within the rolling window.
        x_raw = np.arange(estimate.raw_signal.size)
        x_filtered = np.arange(estimate.filtered_signal.size)
        self.raw_line.set_data(x_raw, estimate.raw_signal)
        self.filtered_line.set_data(x_filtered, estimate.filtered_signal)

        # relim and autoscale_view recompute the visible y-range as the signal changes.
        self.axis.relim()
        self.axis.autoscale_view(scaley=True)
        # draw_idle asks matplotlib to schedule a redraw rather than blocking immediately.
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()
        # A tiny pause gives the GUI backend time to process paint events.
        plt.pause(0.001)

    def close(self) -> None:
        """Close the matplotlib window cleanly."""

        plt.close(self.figure)


# optional argument biasanya sih jadi bisa langsung karena udah default value bawa dari sini python -m src.train
def parse_args() -> argparse.Namespace:
    """Read the CLI options for the webcam demo."""

    # A tiny CLI makes the project easier to experiment with as you tune parameters.
    parser = argparse.ArgumentParser(description="Estimate heart rate from a webcam using classical rPPG.")
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index to use.")
    parser.add_argument("--window-seconds", type=int, default=10, help="Rolling signal window length in seconds.")
    parser.add_argument("--expected-fps", type=int, default=30, help="Expected webcam frame rate.")
    parser.add_argument("--face-model-path", type=str, default=None, help="Path to a MediaPipe Face Landmarker `.task` model file.")
    parser.add_argument("--plot-interval", type=int, default=5, help="Redraw the matplotlib plot every N estimator updates.")
    parser.add_argument("--no-plot", action="store_true", help="Disable the live matplotlib signal plot.")
    return parser.parse_args()


def draw_status_text(frame_bgr: np.ndarray, bpm: float | None, sampling_rate: float | None) -> None:
    """Overlay the current estimator status on the video frame."""

    # Show a helpful status before the buffer is full enough to estimate BPM.
    bpm_text = "BPM: collecting..." if bpm is None else f"BPM: {bpm:.1f}"
    # The sampling-rate readout helps you see whether the webcam is near 30 FPS.
    fps_text = "FPS: estimating..." if sampling_rate is None else f"FPS: {sampling_rate:.1f}"
    cv2.putText(frame_bgr, bpm_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(frame_bgr, fps_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame_bgr, "Press q to quit", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def main() -> None:
    """Run the complete real-time webcam pipeline."""

    # Parse CLI arguments before we allocate camera or plotting resources.
    args = parse_args()
    # The estimator owns the rolling buffer and the signal-processing pipeline.
    estimator = MathematicalPulseEstimator(
        window_seconds=args.window_seconds,
        expected_fps=args.expected_fps,
    )
    # FaceTracker handles MediaPipe initialization and ROI extraction.
    tracker = FaceTracker(model_path=args.face_model_path)
    # The plot is optional because some environments do not support GUI plotting well.
    live_plot = None if args.no_plot else LiveSignalPlot(max_samples=estimator.max_samples, update_interval=args.plot_interval)
    # OpenCV VideoCapture(0) opens the default webcam.
    capture = cv2.VideoCapture(args.camera_index)

    # If the camera cannot open, fail early with a clear error message.
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open webcam at index {args.camera_index}.")

    # These start as None until the estimator has enough samples.
    latest_bpm: float | None = None
    latest_sampling_rate: float | None = None

    try:
        while True:
            # Read one frame from the webcam.
            success, frame_bgr = capture.read()

            # If the camera read fails, skip the rest of the iteration.
            if not success:
                continue

            # Capture one shared timestamp so tracking and signal buffering refer to the same frame moment.
            frame_timestamp_seconds = time.perf_counter()
            # The MediaPipe video API expects integer milliseconds.
            frame_timestamp_ms = int(frame_timestamp_seconds * 1000)
            # Track the face and recover the ROI polygon for this frame.
            tracking_result = tracker.process(frame_bgr, timestamp_ms=frame_timestamp_ms)

            if tracking_result is not None:
                # Build a mask from the polygon so we can measure only the skin pixels.
                roi_mask = polygon_to_mask(frame_bgr.shape, tracking_result.roi_polygon)
                # Convert the masked ROI into one scalar green-channel sample.
                green_value = mean_green_from_mask(frame_bgr, roi_mask)

                if green_value is not None:
                    # Feed the newest sample into the rolling estimator.
                    estimate = estimator.update(green_value=green_value, timestamp=frame_timestamp_seconds)

                    if estimate is not None:
                        # Save the latest numbers for the video overlay.
                        latest_bpm = estimate.bpm
                        latest_sampling_rate = estimate.sampling_rate

                        if live_plot is not None:
                            try:
                                live_plot.update(estimate)
                            except Exception as plot_error:
                                # Plotting is optional, so we keep the webcam estimator alive if the GUI backend misbehaves.
                                print(f"Disabling live plot because matplotlib raised: {plot_error}")
                                live_plot.close()
                                live_plot = None

                # Draw the ROI polygon after processing so the user can see what is tracked.
                frame_bgr = draw_tracking_overlay(frame_bgr, tracking_result)

            # Add textual status to the displayed webcam frame.
            draw_status_text(frame_bgr, latest_bpm, latest_sampling_rate)
            cv2.imshow("Mathematical Pulse", frame_bgr)

            # Wait for one keypress millisecond and quit when the user presses q.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Release the webcam no matter how the loop exits.
        capture.release()
        # Close the OpenCV windows so the app does not leave GUI resources behind.
        cv2.destroyAllWindows()
        # Close MediaPipe resources explicitly.
        tracker.close()

        if live_plot is not None:
            live_plot.close()


if __name__ == "__main__":
    # The module can be run directly or through `python -m src.train`.
    main()
