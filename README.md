# Mathematical Pulse

This project is a local Python baseline for remote photoplethysmography (rPPG): estimating heart rate from subtle color changes in facial skin captured by a webcam.

The pipeline follows four stages:

1. Spatial isolation: detect a face with MediaPipe Face Landmarker and track a skin-only region of interest (ROI).
2. Raw signal harvesting: measure the average green-channel intensity inside that ROI for each frame.
3. Signal cleaning: detrend the raw sequence and apply a Butterworth bandpass filter in the normal pulse range.
4. Frequency extraction: run an FFT and convert the dominant frequency peak into BPM.

## Project structure

```text
NonContactVitalSignMonitoring/
|-- notebooks/
|   |-- rppg_baseline.ipynb
|-- data/
|   |-- raw/
|   `-- processed/
|-- src/
|   |-- __init__.py
|   |-- preprocessing.py
|   |-- face_tracking.py
|   |-- signal_extraction.py
|   |-- model.py
|   `-- train.py
|-- outputs/
|   |-- plots/
|   `-- models/
|-- requirements.txt
`-- README.md
```

## Why the green channel?

Hemoglobin absorbs green light more strongly than red or blue light. That means pulse-driven changes in blood volume show up more clearly in the green channel, so this baseline intentionally focuses on green to reduce noise.

## Why MediaPipe Face Landmarker?

A plain face detector usually returns a large rectangle, which can include hair, background, and shadows when the head moves. Face Landmarker gives us dense landmarks, so we can define a smaller polygon over the forehead and upper cheeks and keep the ROI attached to the skin itself.

## Best learning path

If your goal is understanding and recreating the project, start with:

- `notebooks/rppg_baseline.ipynb`

That notebook contains the full pipeline in one place, in build order, with teaching-oriented comments.

Use the `src/` version when you want the same idea split into reusable modules.

## Setup

1. Install Python `3.10`, `3.11`, or `3.12`.
2. Create and activate a virtual environment.
   On Windows PowerShell, a good example is:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If you do not have the `py` launcher, you can use the full path to a Python 3.11 or 3.12 interpreter instead.

3. Install the dependencies:

```bash
pip install -r requirements.txt
```

4. Download a MediaPipe Face Landmarker `.task` model bundle from the official Face Landmarker guide and place it at:

```text
outputs/models/face_landmarker.task
```

The current MediaPipe package on your machine uses the newer Tasks API, which needs this model file on disk.

5. Run the live webcam estimator:

```bash
python -m src.train
```

If you store the model somewhere else, pass it explicitly:

```bash
python -m src.train --face-model-path "C:\full\path\to\face_landmarker.task"
```

## Controls

- Press `q` in the webcam window to quit.
- The top-left overlay shows the current BPM estimate once the rolling signal buffer has enough samples.

## Troubleshooting

- If you are using Python `3.13+`, MediaPipe may install but still fail at runtime. This project expects Python `3.9-3.12`, with `3.11` recommended.
- If you see a runtime error mentioning unsupported Python for MediaPipe, switch to a Python `3.10`, `3.11`, or `3.12` virtual environment and reinstall the requirements there.
- If you see a runtime error saying no Face Landmarker model file was found, download `face_landmarker.task` from the official MediaPipe Face Landmarker guide and put it in `outputs/models/face_landmarker.task`.
- If you are already on a supported Python version and MediaPipe still imports incorrectly, reinstalling the official wheel is the safest next step:

```bash
pip uninstall mediapipe
pip install mediapipe
```

## Implementation notes

- The default rolling window is 10 seconds.
- The default expected frame rate is 30 FPS.
- The bandpass filter keeps frequencies between `0.75 Hz` and `3.0 Hz`, which maps to `45 BPM` to `180 BPM`.
- The FFT step looks for the strongest frequency component inside that physiological range.

## How the code maps to the math pipeline

- `src/face_tracking.py`
  Takes MediaPipe landmarks and turns them into a skin-only ROI polygon. We do this because pulse estimation only works if we measure skin pixels consistently across frames.
- `src/preprocessing.py`
  Converts the polygon into a binary mask and stores the rolling stream of green-channel samples. We do this because each frame must become one clean scalar number before signal processing starts.
- `src/signal_extraction.py`
  Handles detrending, Butterworth bandpass filtering, and FFT-based BPM estimation. This is the math core of the project.
- `src/model.py`
  Wraps the full estimator into one reusable class. We do this so the webcam loop stays simple and the signal logic stays testable.
- `src/train.py`
  Runs the live webcam loop, updates the estimator, draws the ROI overlay, and shows the current BPM.

## Why these choices?

- MediaPipe Face Mesh instead of a face box:
  Landmarks move with the skin better than a rectangle, so the ROI is less likely to include background pixels.
- Green-channel mean instead of full RGB:
  This is the simplest classical baseline because the pulse signal is usually strongest in green.
- Detrend plus Butterworth filter:
  Detrending removes slow lighting drift, while the bandpass filter keeps only pulse-like frequencies.
- FFT instead of time-domain peak counting:
  FFT is a strong beginner baseline because it turns the problem into "find the tallest peak in the pulse band."

## Alternatives to try later

- Replace the convex-hull ROI with two smaller ROIs, such as forehead-only and cheek-only, then compare which one is more stable.
- Replace `matplotlib` with `pyqtgraph` if you want faster live plotting.
- Replace the simple green-channel method with POS or CHROM algorithms after the baseline works.
- Replace FFT BPM estimation with peak detection on the filtered time-domain signal if you want to practice derivative-based reasoning.

## Files to study first

- `src/face_tracking.py`: how landmark points become a moving skin polygon
- `src/preprocessing.py`: how the ROI mask and rolling signal buffer work
- `src/signal_extraction.py`: how detrending, filtering, and FFT estimation are implemented
- `src/model.py`: how the full estimator is packaged into one reusable class
- `src/train.py`: how the live webcam loop ties everything together
