# BuildHAT Face Tracker

BuildHAT Face Tracker pairs real-time face recognition with a LEGO Build HAT pan–tilt rig. A multithreaded capture/recognition loop locks on to known faces, hands tracking over to a CSRT tracker, and keeps the camera centered by commanding Build HAT motors.

![Build HAT pan-tilt rig](IMG_3024.jpeg)

## Highlights
- Encodes arbitrary face libraries and stores them as a compressed NumPy database.
- Multithreaded pipeline (capture, recognition, tracking/motor control) for low-latency operation.
- Uses OpenCV CSRT tracking with LEGO Build HAT pan/tilt corrections to keep subjects centered.
- Toggleable mirror compensation plus tunable PID-like gains for different rigs.

## Hardware & Software
- LEGO Build HAT with one motor on port A (pan) and a MotorPair on ports C/D (tilt).
- Raspberry Pi OS (Bullseye or newer) with camera/webcam access.
- Python 3.10+ with `pip`.
- A USB or Pi camera capable of 640×480 @ ≥30 FPS.

## Project Layout
```
buildhat_face_tracker/
├── encode_known_faces.py               # One-off encoder for face gallery
├── rt_face_recognition_and_tracking.py # Real-time tracker + Build HAT control
├── encodings_database.npz              # Generated face embeddings
└── known_faces/                        # Drop JPEG/PNG headshots here
```

## Virtual Environment Setup
Create an isolated environment so system packages stay untouched:
```bash
python -m venv .venv
source .venv/bin/activate          # On Windows use: .venv\Scripts\activate
pip install --upgrade pip wheel
pip install -r requirements.txt
```
Deactivate with `deactivate` when you are done.

## Initial Setup
1. **Clone**
   ```bash
   git clone <repository-url> buildhat_face_tracker
   cd buildhat_face_tracker
   ```
2. **Prepare known faces**
   - Drop frontal, well-lit JPEG/PNG images into `known_faces/`.
   - Filename (without extension) becomes the display label.
3. **Generate embeddings**
   ```bash
   python encode_known_faces.py
   ```
   Rerun whenever you change `known_faces/`.

## Running the Tracker
```bash
python rt_face_recognition_and_tracking.py
```
Press `q` to exit. The script automatically switches between recognition (HOG) and grayscale CSRT tracking, keeping the Build HAT pointed at the target.

### Useful Knobs
- `MIRRORED_VIEW`: flip motor directions when the camera faces the subject.
- `FRAME_CENTER_TOL`, `Kp_pan`, `Kp_tilt`, `MAX_DELTA`: tune responsiveness for your rig.
- `RECOGNITION_INTERVAL` / `TRACKER_LOST_LIMIT`: balance CPU load vs responsiveness.

## Tips
- Ensure good lighting and uncluttered backgrounds for more stable encodings.
- Install `opencv-contrib-python` so `TrackerCSRT_create` is available.
- PanTiltController centers the rig on shutdown, but you can call `center()` manually while tuning.

## License
MIT
