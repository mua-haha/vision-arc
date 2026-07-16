import os, cv2, time, threading, numpy as np
from flask import Flask, render_template, Response
from flask_socketio import SocketIO

from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image as MpImage
from mediapipe import ImageFormat

app = Flask(__name__)
app.config["SECRET_KEY"] = "fruit-ninja"
socketio = SocketIO(app, cors_allowed_origins="*")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "static", "hand_landmarker.task")
frame_buffer = None
frame_lock = threading.Lock()
fingertip = {"x": 0.5, "y": 0.5}
fingertip_lock = threading.Lock()
hand_visible = False
running = True

def camera_worker():
    global frame_buffer, fingertip, hand_visible, running
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera")
        running = False
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionTaskRunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = HandLandmarker.create_from_options(options)

    while running:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = MpImage(ImageFormat.SRGB, rgb)

        try:
            result = detector.detect(mp_img)
            h, w, _ = frame.shape
            if result.hand_landmarks and len(result.hand_landmarks) > 0:
                lm = result.hand_landmarks[0]
                idx = lm[8]
                cx, cy = int(idx.x * w), int(idx.y * h)
                cv2.circle(frame, (cx, cy), 10, (0, 255, 255), -1)
                cv2.circle(frame, (cx, cy), 14, (0, 255, 255), 2)
                data = {"x": idx.x, "y": idx.y}
                with fingertip_lock:
                    fingertip = data
                hand_visible = True
                socketio.emit('fingertip', data)
            else:
                hand_visible = False
                socketio.emit('fingertip', None)
        except Exception:
            hand_visible = False

        with frame_lock:
            frame_buffer = frame

    cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    def generate():
        while running:
            with frame_lock:
                f = frame_buffer
            if f is not None:
                ret, jpeg = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ret:
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
            time.sleep(0.033)
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        print("Copy hand_landmarker.task from gesture_control/static/")
        exit(1)

    t = threading.Thread(target=camera_worker, daemon=True)
    t.start()
    time.sleep(1.5)

    socketio.run(app, host='0.0.0.0', port=5001, debug=False, allow_unsafe_werkzeug=True)
