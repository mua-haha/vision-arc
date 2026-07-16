import os, cv2, time, threading, random
from flask import Flask, render_template, Response
from flask_socketio import SocketIO

from mediapipe.tasks.python.vision import GestureRecognizer, GestureRecognizerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image as MpImage
from mediapipe import ImageFormat

app = Flask(__name__)
app.config["SECRET_KEY"] = "rps-cheat"
socketio = SocketIO(app, cors_allowed_origins="*")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "static", "gesture_recognizer.task")
frame_buffer = None
frame_lock = threading.Lock()
last_gesture = "none"
gesture_lock = threading.Lock()

GESTURE_NAMES = {"rock": "✊", "paper": "✋", "scissors": "✌️"}

COUNTER_MSG = [
    "🤖 电脑看穿了你的手势！",
    "🤖 电脑反应太快啦！",
    "🤖 你永远赢不了的～",
    "🤖 是不是很绝望？",
    "🤖 认输吧，人类！",
    "🤖 再来一次也一样！",
]

FINGERS = [(8,6), (12,10), (16,14), (20,18)]

RPS_GESTURE_MAP = {
    "Closed_Fist": "rock",
    "Open_Palm": "paper",
    "Victory": "scissors",
    "Pointing_Up": "scissors",
}

def classify_gesture(lm):
    ext = 0
    for tip, pip in FINGERS:
        if lm[tip].y < lm[pip].y:
            ext += 1
    if ext <= 0:
        return "rock"
    if ext == 2:
        return "scissors"
    if ext >= 3:
        return "paper"
    return "none"

def counter_gesture(g):
    return {"rock": "paper", "paper": "scissors", "scissors": "rock"}.get(g, "none")

def camera_worker():
    global frame_buffer, last_gesture
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera", flush=True)
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    options = GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionTaskRunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    detector = GestureRecognizer.create_from_options(options)

    HAND_CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = MpImage(ImageFormat.SRGB, rgb)
        h, w, _ = frame.shape

        try:
            result = detector.recognize(mp_img)
            if result.hand_landmarks and len(result.hand_landmarks) > 0:
                lm = result.hand_landmarks[0]

                g = "none"
                if result.gestures and len(result.gestures) > 0 and len(result.gestures[0]) > 0:
                    cat = result.gestures[0][0].category_name
                    if cat and cat != "None":
                        g = RPS_GESTURE_MAP.get(cat, "none")
                if g == "none":
                    g = classify_gesture(lm)

                with gesture_lock:
                    last_gesture = g

                print(f"[RPS] gesture={g}", flush=True)

                for conn in HAND_CONNECTIONS:
                    x1, y1 = int(lm[conn[0]].x*w), int(lm[conn[0]].y*h)
                    x2, y2 = int(lm[conn[1]].x*w), int(lm[conn[1]].y*h)
                    cv2.line(frame, (x1,y1), (x2,y2), (0,200,100), 2)
                for pt in lm:
                    cx, cy = int(pt.x*w), int(pt.y*h)
                    cv2.circle(frame, (cx,cy), 4, (74,108,247), -1)

                emoji = GESTURE_NAMES.get(g, "")
                label = {"rock": "石头", "paper": "布", "scissors": "剪刀"}.get(g, "")
                cv2.putText(frame, f"{emoji} {label}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
            else:
                with gesture_lock:
                    last_gesture = "none"
        except Exception as e:
            print(f"[RPS ERR] {e}", flush=True)
            with gesture_lock:
                last_gesture = "none"

        with frame_lock:
            frame_buffer = frame

    cap.release()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video")
def video():
    def generate():
        while True:
            with frame_lock:
                f = frame_buffer
            if f is not None:
                ret, jpeg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 65])
                if ret:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
            time.sleep(0.033)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

@socketio.on("get_gesture")
def handle_get_gesture():
    with gesture_lock:
        g = last_gesture
    socketio.emit("gesture", {"gesture": g})

@socketio.on("play")
def handle_play():
    with gesture_lock:
        g = last_gesture
    if g == "none":
        socketio.emit("round_result", {"valid": False})
        return
    cg = counter_gesture(g)
    msg = random.choice(COUNTER_MSG)
    socketio.emit("round_result", {
        "valid": True,
        "player": g,
        "playerEmoji": GESTURE_NAMES[g],
        "computer": cg,
        "computerEmoji": GESTURE_NAMES[cg],
        "message": msg,
    })

@socketio.on("realtime_gesture")
def handle_realtime_gesture():
    with gesture_lock:
        g = last_gesture
    if g == "none":
        socketio.emit("realtime_result", {"valid": False})
        return
    cg = counter_gesture(g)
    socketio.emit("realtime_result", {
        "valid": True,
        "player": g,
        "playerEmoji": GESTURE_NAMES[g],
        "computer": cg,
        "computerEmoji": GESTURE_NAMES[cg],
    })

if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        exit(1)
    t = threading.Thread(target=camera_worker, daemon=True)
    t.start()
    time.sleep(1.5)
    socketio.run(app, host="0.0.0.0", port=5005, debug=False, allow_unsafe_werkzeug=True)
