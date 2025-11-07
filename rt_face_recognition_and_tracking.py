import cv2, face_recognition, numpy as np, os, time, threading
from buildhat import Motor, MotorPair

# ─────────────── LEGO Pan–Tilt Controller ───────────────
class PanTiltController:
    def __init__(self):
        self.pan_motor  = Motor("A")
        self.tilt_motor = MotorPair("C", "D")
        self.pan_angle  = 0
        self.tilt_angle = 0

    def move_relative(self, pan_delta=0, tilt_delta=0):
        self.pan_angle  = np.clip(self.pan_angle  + pan_delta, -90,  90)
        self.tilt_angle = np.clip(self.tilt_angle + tilt_delta, -45,  45)
        self.pan_motor.run_to_position(self.pan_angle, speed=5, direction="shortest")
        self.tilt_motor.run_to_position(self.tilt_angle, -self.tilt_angle, speed=5)

    def center(self):
        self.pan_motor.run_to_position(0, speed=5, direction="shortest")
        self.tilt_motor.run_to_position(0, 0, speed=5)
        self.pan_angle = self.tilt_angle = 0

# ─────────────── Config & Encodings ───────────────
ENC_FILE = "encodings_database.npz"
if not os.path.exists(ENC_FILE):
    raise FileNotFoundError(f"{ENC_FILE} not found — run encode_known_faces.py first.")
data = np.load(ENC_FILE, allow_pickle=True)
KNOWN_ENC, KNOWN_NAMES = data["encodings"], data["names"]
print(f"✅ Loaded {len(KNOWN_NAMES)} known faces.")

# Tracking/motor tuning
FRAME_CENTER_TOL = 25
Kp_pan, Kp_tilt = 0.03, 0.028
MAX_DELTA = 3.0
alpha = 0.30                      # smoothing
MIRRORED_VIEW = True              # camera faces the user → invert pan & tilt
RECOGNITION_INTERVAL = 0.75       # seconds between recognition attempts
TRACKER_LOST_LIMIT = 10           # consecutive failed updates before reset

# ─────────────── Shared State ───────────────
class Shared:
    def __init__(self):
        self.frame = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.proposed_bbox = None    # (l,t,r,b)
        self.proposed_name = None
        self.want_recognition = True
        self.last_recognition_ts = 0.0

shared = Shared()

# ─────────────── Capture Thread ───────────────
def capture_thread(dev_index=0, width=640, height=480):
    cap = cv2.VideoCapture(dev_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError("❌ Camera not available.")
    print("📷 Capture thread started.")
    try:
        while not shared.stop.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            with shared.lock:
                shared.frame = frame
            # small sleep to keep CPU in check
            time.sleep(0.001)
    finally:
        cap.release()
        print("📷 Capture thread stopped.")

# ─────────────── Recognition Thread (only when no tracker) ───────────────
def recognition_thread():
    print("🧠 Recognition thread started.")
    while not shared.stop.is_set():
        # throttle recognition attempts
        now = time.time()
        if not shared.want_recognition or (now - shared.last_recognition_ts) < RECOGNITION_INTERVAL:
            time.sleep(0.02)
            continue

        # get a snapshot
        with shared.lock:
            frame = None if shared.frame is None else shared.frame.copy()

        if frame is None:
            time.sleep(0.02)
            continue

        # downscale & convert to RGB
        rgb_small = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_small = cv2.resize(rgb_small, (0, 0), fx=0.25, fy=0.25)

        # HOG for speed; switch to model="cnn" if you need range (slower)
        face_locations = face_recognition.face_locations(rgb_small, model="hog")
        if not face_locations:
            shared.last_recognition_ts = now
            time.sleep(0.01)
            continue

        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        best_candidate = None
        for (t, r, b, l), enc in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(KNOWN_ENC, enc)
            if any(matches):
                dists = face_recognition.face_distance(KNOWN_ENC, enc)
                idx = int(np.argmin(dists))
                name = KNOWN_NAMES[idx]
                # upscale bbox back to full-res
                l, t, r, b = [int(v * 4) for v in (l, t, r, b)]
                best_candidate = ((l, t, r, b), name)
                break

        if best_candidate:
            shared.proposed_bbox, shared.proposed_name = best_candidate
            shared.want_recognition = False  # pause recognition until tracker is lost
            print(f"🎯 Recognized and proposed lock on {shared.proposed_name}")

        shared.last_recognition_ts = now
        time.sleep(0.01)

# ─────────────── Main (tracking + motors + UI) ───────────────
def main():
    pantilt = PanTiltController()
    tracker = None
    tracked_name = None
    lost_counter = 0
    avg_off_x = avg_off_y = 0.0

    print("🎥 Multithreaded hybrid: recognize once → grayscale CSRT tracking.")
    try:
        while not shared.stop.is_set():
            # get latest frame
            with shared.lock:
                frame = None if shared.frame is None else shared.frame.copy()
                proposal = shared.proposed_bbox
                proposal_name = shared.proposed_name

            if frame is None:
                time.sleep(0.01)
                continue

            h, w = frame.shape[:2]
            cx, cy = w // 2, h // 2
            target_box = None

            # initialize tracker from recognition proposal
            if tracker is None and proposal is not None:
                l, t, r, b = proposal
                # ensure bbox is within image
                l = max(0, min(l, w-1)); r = max(1, min(r, w))
                t = max(0, min(t, h-1)); b = max(1, min(b, h))
                if r > l and b > t:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    try:
                        tracker = cv2.TrackerCSRT_create()  # requires opencv-contrib-python
                    except AttributeError:
                        raise RuntimeError("OpenCV contrib is required: pip install opencv-contrib-python")
                    tracker.init(gray, (l, t, r - l, b - t))
                    tracked_name = proposal_name
                    # clear proposal
                    with shared.lock:
                        shared.proposed_bbox = None
                        shared.proposed_name = None
                    print(f"🔒 Tracker initialized on {tracked_name}")

            # update tracker if active
            if tracker is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                ok, box = tracker.update(gray)
                if ok:
                    x, y, ww, hh = [int(v) for v in box]
                    target_box = (x, y, x + ww, y + hh)
                    lost_counter = 0
                else:
                    lost_counter += 1
                    if lost_counter > TRACKER_LOST_LIMIT:
                        print("❌ Lost tracking — re-enabling recognition.")
                        tracker = None
                        tracked_name = None
                        lost_counter = 0
                        pantilt.center()
                        with shared.lock:
                            shared.want_recognition = True  # allow recognition again

            # draw + motor control
            if target_box:
                l, t, r, b = target_box
                cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
                if tracked_name:
                    cv2.putText(frame, tracked_name, (l + 6, b - 6),
                                cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

                fx, fy = (l + r) // 2, (t + b) // 2
                off_x = (1 - alpha) * avg_off_x + alpha * (cx - fx)
                off_y = (1 - alpha) * avg_off_y + alpha * (cy - fy)
                avg_off_x, avg_off_y = off_x, off_y

                # invert axes for front-facing (mirrored) camera
                pan_delta  = (-Kp_pan if MIRRORED_VIEW else Kp_pan) * off_x
                tilt_delta = ( Kp_tilt if MIRRORED_VIEW else -Kp_tilt) * off_y
                pan_delta  = float(np.clip(pan_delta,  -MAX_DELTA, MAX_DELTA))
                tilt_delta = float(np.clip(tilt_delta, -MAX_DELTA, MAX_DELTA))

                if abs(off_x) > FRAME_CENTER_TOL:
                    pantilt.move_relative(pan_delta, 0)
                if abs(off_y) > FRAME_CENTER_TOL:
                    pantilt.move_relative(0, tilt_delta)

            cv2.imshow("Face Tracker (MT: capture+recognition)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                shared.stop.set()
                break

            # modest loop delay to keep CPU sane
            time.sleep(0.01)

    finally:
        pantilt.center()
        cv2.destroyAllWindows()
        shared.stop.set()
        print("👋 Exited cleanly.")

# ─────────────── Entry ───────────────
if __name__ == "__main__":
    # spawn threads
    t_cap = threading.Thread(target=capture_thread, daemon=True)
    t_rec = threading.Thread(target=recognition_thread, daemon=True)
    t_cap.start()
    t_rec.start()
    # run main in foreground
    try:
        main()
    finally:
        shared.stop.set()
        t_cap.join(timeout=1.0)
        t_rec.join(timeout=1.0)