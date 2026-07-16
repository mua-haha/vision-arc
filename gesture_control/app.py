import os, json, cv2, time, threading, numpy as np
from flask import Flask, render_template, Response, jsonify
from flask_socketio import SocketIO, emit

from mediapipe.tasks.python.vision import (GestureRecognizer, GestureRecognizerOptions,
    HandLandmarker, HandLandmarkerOptions)
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image as MpImage
from mediapipe import ImageFormat

import pyautogui

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)
]

app = Flask(__name__)
app.config["SECRET_KEY"] = "opencode-gesture"
socketio = SocketIO(app, cors_allowed_origins="*")

LOCK = threading.Lock()

GESTURE_KEYS = {
    "thumb_up":      ["win", "d"],
    "thumb_down":    ["alt", "f4"],
    "peace":         ["ctrl", "c"],
    "ok_sign":       ["enter"],
    "fist":          ["win", "l"],
    "point_up":      ["escape"],
    "iloveyou":      ["win", "tab"],
    "rock":          ["ctrl", "z"],
    "call_me":       ["ctrl", "v"],
    "five":          ["win", "m"],
}

SWIPE_KEYS_DEFAULT = {
    "swipe_left":    ["left"],
    "swipe_right":   ["right"],
    "swipe_up":      ["up"],
    "swipe_down":    ["down"],
}
SWIPE_KEYS = dict(SWIPE_KEYS_DEFAULT)

MODEL_PATH = "D:/data/yolo/gesture_control/static/hand_landmarker.task"
hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionTaskRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.5,
)
detector = HandLandmarker.create_from_options(hand_options)

GESTURE_MODEL_PATH = os.path.join(os.path.dirname(__file__), "static", "gesture_recognizer.task")
gesture_options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=GESTURE_MODEL_PATH),
    running_mode=VisionTaskRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
gesture_recognizer = GestureRecognizer.create_from_options(gesture_options)

cap = None
camera_lock = threading.Lock()
gesture_history = []
palm_history = []
last_gesture = None
last_trigger_time = 0
mouse_pinch_state = None  # "left" / "right" / "drag" / None
last_mouse_send = 0
last_click_time = 0
current_mode = "gesture"
mode_enabled = {"gesture": False, "mouse": False, "swipe": False}
cooldown_ms = 600
mouse_sensitivity = 1.0
_latest_frame = None
_latest_gesture = "—"

def dist2(p1, p2):
    return np.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)

def palm_center(lm):
    return type("p", (), {
        "x": (lm[0].x + lm[5].x + lm[9].x + lm[13].x + lm[17].x) / 5,
        "y": (lm[0].y + lm[5].y + lm[9].y + lm[13].y + lm[17].y) / 5
    })()

GESTURE_NAMES = {
    "thumb_up":"👍竖大拇指","thumb_down":"👎倒拇指","peace":"✌️比耶",
    "ok_sign":"👌OK","fist":"✊握拳","point_up":"☝️手指上指",
    "iloveyou":"🤟我爱你","rock":"🤘摇滚","call_me":"🤙打电话",
    "five":"✋五指张开","pinch":"🤏捏合","four":"✋四指",
    "swipe_left":"👈左滑","swipe_right":"👉右滑",
    "swipe_up":"👆上滑","swipe_down":"👇下滑",
    "unknown":"❓未知","mouse_wait":"🖱️等待点击",
    "left_click":"🖱️左键","right_click":"🖱️右键","drag":"🖱️拖拽","double_click":"🖱️双击",
}

BUILTIN_GESTURE_MAP = {
    "Closed_Fist": "fist",
    "Open_Palm": "five",
    "Pointing_Up": "point_up",
    "Thumb_Down": "thumb_down",
    "Thumb_Up": "thumb_up",
    "Victory": "peace",
    "ILoveYou": "iloveyou",
}

def classify_gesture(lm):
    pc = palm_center(lm)
    def ext(tip, mcp):
        return dist2(lm[tip], pc) > dist2(lm[mcp], pc) * 1.15
    thumb = ext(4,2); index = ext(8,5); middle = ext(12,9)
    ring = ext(16,13); pinky = ext(20,17)
    thumb_down = lm[4].y > lm[3].y + 0.02
    pinch_d = dist2(lm[4], lm[8])
    pinch_m = dist2(lm[4], lm[12])

    if not thumb and not index and not middle and not ring and not pinky: return "fist"
    if thumb and index and middle and ring and pinky: return "five"
    if thumb and not index and not middle and not ring and not pinky: return "thumb_down" if thumb_down else "thumb_up"
    if not thumb and index and middle and not ring and not pinky: return "peace"
    if not thumb and index and not middle and not ring and not pinky: return "point_up"
    if thumb and not index and not middle and not ring and pinky: return "call_me"
    if not thumb and index and not middle and not ring and pinky: return "rock"
    if thumb and index and not middle and not ring and pinky: return "iloveyou"
    if not thumb and index and middle and ring and not pinky: return "four"
    if pinch_d < 0.04 and not middle and not ring and not pinky: return "pinch"
    if pinch_d < 0.05 and middle and ring and pinky: return "ok_sign"
    return "unknown"

def detect_swipe(pc):
    global palm_history
    palm_history.append({"x":pc.x,"y":pc.y,"t":time.time()})
    if len(palm_history) > 8: palm_history.pop(0)
    if len(palm_history) < 5: return None
    f,l = palm_history[0], palm_history[-1]
    dt = l["t"] - f["t"]
    if dt < 0.05 or dt > 0.5: return None
    dx,dy = l["x"]-f["x"], l["y"]-f["y"]
    speed = np.sqrt(dx*dx+dy*dy)/dt
    if speed < 0.6: return None
    if abs(dx) > abs(dy)*1.2: return "swipe_right" if dx>0 else "swipe_left"
    if abs(dy) > abs(dx)*1.2: return "swipe_down" if dy>0 else "swipe_up"
    return None

def stabilize(new_g):
    global gesture_history
    gesture_history.append(new_g)
    if len(gesture_history) > 5: gesture_history.pop(0)
    counts = {}
    for g in gesture_history: counts[g] = counts.get(g,0)+1
    best,best_n=None,0
    for g,n in counts.items():
        if n>best_n: best_n=n; best=g
    return best if best_n>=3 else None

def trigger(gesture):
    global last_gesture, last_trigger_time
    if not mode_enabled.get(current_mode, False):
        return
    now = time.time()*1000
    if gesture == last_gesture and now-last_trigger_time < cooldown_ms:
        return
    last_gesture = gesture
    last_trigger_time = now
    with LOCK:
        keys = (SWIPE_KEYS if gesture.startswith("swipe_") else GESTURE_KEYS).get(gesture)
    if keys:
        try:
            pyautogui.hotkey(*keys)
            socketio.emit("gesture_executed", {"gesture":gesture, "keys":keys, "success":True})
        except Exception as e:
            socketio.emit("gesture_executed", {"gesture":gesture, "keys":keys, "success":False, "error":str(e)})

def camera_loop():
    global cap, last_mouse_send, mouse_pinch_state, gesture_history, palm_history, _latest_frame, _latest_gesture, last_click_time
    while True:
        with camera_lock:
            if cap is None or not cap.isOpened():
                time.sleep(0.5); continue
            ret, frame = cap.read()
            if not ret: continue
            frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = MpImage(ImageFormat.SRGB, rgb)
        result = gesture_recognizer.recognize(mp_img)

        gesture_display = "—"
        if result.hand_landmarks and len(result.hand_landmarks) > 0:
            for norm_lm in result.hand_landmarks[:1]:
                lm = norm_lm
                h,w,_ = frame.shape
                for conn in HAND_CONNECTIONS:
                    x1,y1 = int(lm[conn[0]].x*w), int(lm[conn[0]].y*h)
                    x2,y2 = int(lm[conn[1]].x*w), int(lm[conn[1]].y*h)
                    cv2.line(frame, (x1,y1), (x2,y2), (0,200,100), 2)
                for pt in lm:
                    cx,cy = int(pt.x*w), int(pt.y*h)
                    cv2.circle(frame, (cx,cy), 4, (74,108,247), -1)

                pc = palm_center(lm)

                if current_mode == "gesture":
                    gesture = "unknown"
                    if result.gestures and len(result.gestures) > 0 and len(result.gestures[0]) > 0:
                        cat_name = result.gestures[0][0].category_name
                        if cat_name and cat_name != "None":
                            gesture = BUILTIN_GESTURE_MAP.get(cat_name, "unknown")
                    if gesture == "unknown":
                        gesture = classify_gesture(lm)
                    swipe = detect_swipe(pc)
                    final = swipe or gesture
                    gesture_display = GESTURE_NAMES.get(final, final)
                    stable = stabilize(final)
                    if not swipe and stable and stable != "unknown": trigger(stable)
                    if swipe: trigger(swipe)

                elif current_mode == "swipe":
                    gesture = "unknown"
                    if result.gestures and len(result.gestures) > 0 and len(result.gestures[0]) > 0:
                        cat_name = result.gestures[0][0].category_name
                        if cat_name and cat_name != "None":
                            gesture = BUILTIN_GESTURE_MAP.get(cat_name, "unknown")
                    if gesture == "unknown":
                        gesture = classify_gesture(lm)
                    swipe = detect_swipe(pc)
                    if swipe:
                        trigger(swipe)
                        gesture_display = GESTURE_NAMES.get(swipe, swipe)
                    else:
                        gesture_display = GESTURE_NAMES.get(gesture, gesture)

                elif current_mode == "mouse":
                    if not mode_enabled.get("mouse", False):
                        gesture_display = "🖱️已关闭"
                        if mouse_pinch_state:
                            pyautogui.mouseUp(button="left")
                            mouse_pinch_state = None
                    else:
                        idx_tip = lm[8]
                        mid_tip = lm[12]
                        sw, sh = pyautogui.size()
                        sens = mouse_sensitivity
                        mx = int(idx_tip.x * sw * (0.8 + 0.4 * sens) - sw * 0.1)
                        my = int(idx_tip.y * sh * (0.8 + 0.4 * sens) - sh * 0.1)
                        mx = max(0, min(sw, mx))
                        my = max(0, min(sh, my))
                        now_ms = time.time()*1000
                        if now_ms - last_mouse_send > 40:
                            pyautogui.moveTo(mx, my)
                            last_mouse_send = now_ms

                        pinch_i = dist2(lm[4], lm[8])
                        pinch_m = dist2(lm[4], lm[12])
                        held = mouse_pinch_state is not None

                        if pinch_i < 0.03:
                            if not held:
                                mouse_pinch_state = "left"
                                pyautogui.mouseDown(button="left")
                                gesture_display = "🖱️按住左键"
                                socketio.emit("mouse_event", {"action":"左键按下","keys":["mouse_down","left"]})
                            else:
                                gesture_display = "🖱️拖拽中"
                                socketio.emit("mouse_event", {"action":"拖拽中"})
                        elif pinch_m < 0.04 and not held:
                            pyautogui.click(button="right")
                            mouse_pinch_state = None
                            gesture_display = "🖱️右键"
                            socketio.emit("mouse_event", {"action":"右键点击","keys":["right_click"]})
                        else:
                            if held:
                                pyautogui.mouseUp(button="left")
                                mouse_pinch_state = None
                                now_ms = time.time() * 1000
                                if now_ms - last_click_time < 400:
                                    pyautogui.doubleClick()
                                    gesture_display = "🖱️双击"
                                    socketio.emit("mouse_event", {"action":"双击","keys":["double_click"]})
                                else:
                                    gesture_display = "🖱️点击"
                                    socketio.emit("mouse_event", {"action":"左键释放","keys":["mouse_up","left"]})
                                last_click_time = now_ms
                            else:
                                gesture_display = "🖱️移动中"

        else:
            gesture_history = []
            palm_history = []
            if mouse_pinch_state:
                pyautogui.mouseUp(button="left")
                mouse_pinch_state = None

        ret2, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ret2:
            with camera_lock:
                _latest_frame = jpeg.tobytes()
                _latest_gesture = gesture_display
        time.sleep(0.03)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/stream")
def stream():
    def gen():
        while True:
            with camera_lock:
                frame = _latest_frame
            if frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+frame+b"\r\n")
            time.sleep(0.03)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/gesture")
def gesture():
    with camera_lock:
        return jsonify({"gesture": _latest_gesture, "mode_enabled": dict(mode_enabled), "current_mode": current_mode})

@socketio.on("set_mode")
def handle_set_mode(data):
    global current_mode, gesture_history, palm_history, mouse_pinch_state
    current_mode = data.get("mode", "gesture")
    gesture_history = []
    palm_history = []
    if mouse_pinch_state:
        pyautogui.mouseUp(button="left")
        mouse_pinch_state = None

@socketio.on("update_config")
def handle_update_config(data):
    gesture = data.get("gesture")
    keys = data.get("keys")
    with LOCK:
        if gesture and keys is not None:
            if gesture.startswith("swipe_"):
                SWIPE_KEYS[gesture] = keys
            else:
                GESTURE_KEYS[gesture] = keys

@socketio.on("get_config")
def handle_get_config():
    with LOCK:
        emit("config", {**GESTURE_KEYS, **SWIPE_KEYS})
    socketio.emit("execution_state", {"mode_enabled": dict(mode_enabled)})

@socketio.on("toggle_execution")
def handle_toggle(data):
    mode = data.get("mode")
    enabled = data.get("enabled", False)
    if mode in mode_enabled:
        mode_enabled[mode] = enabled
        socketio.emit("execution_state", {"mode_enabled": dict(mode_enabled)})

@socketio.on("set_sensitivity")
def handle_sensitivity(data):
    global mouse_sensitivity
    mouse_sensitivity = max(0.5, min(3.0, data.get("sensitivity", 1.0)))

if __name__ == "__main__":
    with camera_lock:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    t = threading.Thread(target=camera_loop, daemon=True)
    t.start()
    socketio.run(app, host="0.0.0.0", port=5000, debug=False, allow_unsafe_werkzeug=True)
    with camera_lock:
        if cap: cap.release()
