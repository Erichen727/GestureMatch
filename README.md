# Face Matcher

A webcam-to-MuJoCo demo. A single window shows the mirrored webcam beside a simulated face. Green dots mark selected eyes, brows, nose, and mouth landmarks. MediaPipe's **VIDEO** mode processes the unmirrored webcam frames and produces expression scores; seven MuJoCo position actuators move eyelids, brows, the lower lip, and mouth corners. The face is intentionally stylized and does not reconstruct identity or head pose.

## Setup

Use Python 3.11 or 3.12 and a working webcam. From this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

If `python3.12` is unavailable, use an installed Python 3.11/3.12 executable. Allow camera access when macOS prompts; if access was previously denied, enable it for your terminal application in System Settings → Privacy & Security → Camera. Open `Final.ipynb`, run its code cells, and use `main(camera=1)` in the last cell for another webcam. The MediaPipe model bundle is included in this folder. No video is saved or uploaded by the demo.

## Demo controls

- Face the camera in good lighting. Relax and press **C** to calibrate the neutral expression, then blink, raise brows, open your mouth, and smile.
- Press **Q** or **Esc** in the comparison window to quit. You can close the window as well.
- If the face disappears, the avatar holds briefly and eases back to neutral.

The `MAPPING` table in `Final.ipynb` provides the score name and approximate full-expression score for each actuator; tune those values if expressions are too weak or too sensitive. MuJoCo joint travel and appearance live in `face.xml`. Left/right refers to the subject; inference uses the unmirrored image, while the displayed preview is mirrored.

Video mode processes frames synchronously using increasing timestamps, so speed depends on the machine. Its blendshapes are estimates, not direct landmark positions; the green landmark overlay is for inspection. Simulation and inference are kept in one process, with time-based target smoothing.

References: [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) and [MuJoCo Python bindings](https://mujoco.readthedocs.io/en/stable/python.html).
