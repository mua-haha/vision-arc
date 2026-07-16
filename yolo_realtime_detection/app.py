import os
import sys
import time
import cv2
import threading
import hashlib
import atexit
from pathlib import Path
from flask import Flask, render_template, Response, jsonify

os.environ["YOLO_VERBOSE"] = "False"
from ultralytics import YOLO

# ═══════════════════════════════════════════
#  配置 — 命令行切模式: python flask_app.py segment
# ═══════════════════════════════════════════
MODE = sys.argv[1] if len(sys.argv) > 1 else "detect"
DEVICE = "Intel GPU (OpenVINO)"  # 或 "CPU"
CAMERA_ID = 0
CONF = 0.25
IOU = 0.45
SKIP_FRAMES = 2
TEXT_PROMPTS = ["pen", "pencil", "cell phone", "remote", "book", "person", "sticky note", "post-it note"]

MODEL_DIR = Path(r"D:\models\yolo")
OPENVINO_DIR = MODEL_DIR / "openvino"
OPENVINO_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILES = {
    "detect":   "yolov8x.pt",
    "segment":  "yolo11m-seg.pt",
    "pose":     "yolo11m-pose.pt",
    "classify": "yolo11m-cls.pt",
    "obb":      "yolo11m-obb.pt",
    "semantic": "yolo26m-sem.pt",
    "world":    "yolov8x-worldv2.pt",
    "track":    "yolov8x.pt",
}

TASK_LABELS = {
    "detect": "检测", "segment": "分割", "pose": "姿态",
    "classify": "分类", "obb": "旋转框", "semantic": "语义分割",
    "world": "零样本", "track": "追踪",
}

TASK_SUFFIX_MAP = {
    "-seg": "segment", "-pose": "pose", "-cls": "classify",
    "-obb": "obb", "-sem": "semantic",
}

MODEL_DOWNLOADS = {
    "yolov8x.pt":        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8x.pt",
    "yolov8x-worldv2.pt":"https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8x-worldv2.pt",
    "yolo11x.pt":        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11x.pt",
    "yolo11m.pt":        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m.pt",
    "yolo11m-seg.pt":    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m-seg.pt",
    "yolo11m-pose.pt":   "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m-pose.pt",
    "yolo11m-cls.pt":    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m-cls.pt",
    "yolo11m-obb.pt":    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m-obb.pt",
    "yolo26m-sem.pt":    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m-sem.pt",
    "yolo11x-seg.pt":    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11x-seg.pt",
    "yolo11x-pose.pt":   "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11x-pose.pt",
    "yolo11x-cls.pt":    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11x-cls.pt",
    "yolo11x-obb.pt":    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11x-obb.pt",
    "yolo11x-sem.pt":    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11x-sem.pt",
}

device_str = "intel:gpu" if DEVICE == "Intel GPU (OpenVINO)" else "cpu"
device_name = "Intel Arc GPU" if DEVICE == "Intel GPU (OpenVINO)" else "CPU"

# ─── 运行时可变状态 ───
current_mode = MODE
model = None
model_lock = threading.Lock()
cap = None
cap_lock = threading.Lock()
fps_stats = {"fps": 0, "count": 0, "start": time.time()}


def guess_task(stem):
    for suffix, task in TASK_SUFFIX_MAP.items():
        if stem.endswith(suffix):
            return task
    return "detect"


def load_model_for_mode(mode):
    model_name = MODEL_FILES[mode]
    model_path = MODEL_DIR / model_name
    if not model_path.exists():
        return None, model_name
    stem = model_path.stem
    task = guess_task(stem)
    if DEVICE == "Intel GPU (OpenVINO)":
        prompt_hash = hashlib.md5("".join(TEXT_PROMPTS).encode()).hexdigest()[:8] if mode == "world" else ""
        ov_dir = OPENVINO_DIR / f"{stem}_openvino_model"
        if mode == "world":
            ov_dir = OPENVINO_DIR / f"{stem}_world_{prompt_hash}_openvino_model"
        if not ov_dir.exists():
            print(f"导出 OpenVINO ({stem})...")
            m = YOLO(str(model_path))
            if mode == "world":
                print(f"  固化提示词: {', '.join(TEXT_PROMPTS)}")
                m.set_classes(TEXT_PROMPTS)
            try:
                m.export(format="openvino")
                src = model_path.parent / f"{stem}_openvino_model"
                if src.exists():
                    import shutil
                    shutil.move(str(src), str(ov_dir))
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"OpenVINO 导出失败 ({e})，改用 PyTorch CPU")
                return YOLO(str(model_path)), model_name
        try:
            model = YOLO(str(ov_dir), task=task)
        except Exception as e:
            print(f"加载 OpenVINO 模型失败 ({e})，改用 PyTorch CPU")
            return YOLO(str(model_path)), model_name
        return model, model_name
    return YOLO(str(model_path)), model_name


def init_model(mode):
    global model
    m, name = load_model_for_mode(mode)
    if m is None:
        url = MODEL_DOWNLOADS.get(name, "")
        print(f"\n⚠ 模型不存在: {name}")
        print(f"   下载: {url}")
        print(f"   放到: {MODEL_DIR}\n")
        return False
    model = m
    return True


if not init_model(MODE):
    exit(1)
print(f"模式: {TASK_LABELS.get(MODE, MODE)} | 模型: {MODEL_FILES[MODE]} | 设备: {device_name}")


def get_camera():
    global cap
    with cap_lock:
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(CAMERA_ID)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap


def release_camera():
    global cap, gen_id
    with cap_lock:
        if cap is not None:
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1)
                cap.release()
            except:
                pass
            cap = None
            import gc
            gc.collect()
    with gen_lock:
        gen_id += 1

atexit.register(release_camera)

gen_id = 0
gen_lock = threading.Lock()


def classify_pose(kpts):
    labels = []
    for person in kpts:
        k = person.tolist()
        label = ""
        nose, lsh, rsh = k[0], k[5], k[6]
        lwr, rwr = k[9], k[10]
        lhi, rhi = k[11], k[12]
        lkn, rkn = k[13], k[14]

        sh_y = (lsh[1] + rsh[1]) / 2 if lsh[2] > 0.3 and rsh[2] > 0.3 else None
        hi_y = (lhi[1] + rhi[1]) / 2 if lhi[2] > 0.3 and rhi[2] > 0.3 else None
        kn_y = (lkn[1] + rkn[1]) / 2 if lkn[2] > 0.3 and rkn[2] > 0.3 else None

        lw_y = lwr[1] if lwr[2] > 0.3 else None
        rw_y = rwr[1] if rwr[2] > 0.3 else None
        sh_y_top = min(lsh[1] if lsh[2] > 0.3 else 9999, rsh[1] if rsh[2] > 0.3 else 9999)

        if lw_y is not None and lsh[2] > 0.3 and lw_y < lsh[1]:
            label = "举手"
        elif rw_y is not None and rsh[2] > 0.3 and rw_y < rsh[1]:
            label = "举手"
        elif sh_y is not None and hi_y is not None and kn_y is not None:
            torso_dy = hi_y - sh_y
            if torso_dy < 80:
                label = "弯腰"
            elif hi_y > kn_y - 15 and hi_y < kn_y + 15:
                label = "坐"
            elif hi_y < kn_y:
                label = "站"
            else:
                label = "站"
        elif sh_y is not None and hi_y is not None:
            label = "弯腰" if (hi_y - sh_y) < 80 else "站"
        elif nose[2] > 0.3:
            label = "有人"
        else:
            label = ""
        labels.append(label)
    return labels

def gen_frames():
    global gen_id
    with gen_lock:
        gen_id += 1
        my_id = gen_id
    frame_count = 0
    while True:
        with gen_lock:
            if my_id != gen_id:
                break
        cam = get_camera()
        ret, frame = cam.read()
        if not ret:
            time.sleep(0.1)
            continue

        frame_count += 1
        if frame_count % SKIP_FRAMES != 0:
            ret, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ret:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
            continue

        with model_lock:
            cur = current_mode
            m = model
        is_world = cur == "world"
        is_track = cur == "track"

        kwargs = {"conf": CONF, "iou": IOU, "device": device_str, "verbose": False}
        try:
            if is_track:
                results = m.track(frame, persist=True, **kwargs)
            else:
                results = m(frame, **kwargs)
            annotated = results[0].plot()
            if cur == "pose" and results[0].keypoints is not None:
                kpts = results[0].keypoints.data
                if kpts is not None and len(kpts) > 0:
                    boxes = results[0].boxes
                    pose_labels = classify_pose(kpts)
                    for i, label in enumerate(pose_labels):
                        if not label:
                            continue
                        if boxes is not None and i < len(boxes):
                            x1, y1 = int(boxes.xyxy[i][0]), int(boxes.xyxy[i][1])
                        else:
                            x1, y1 = 10, 30 + i * 30
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                        cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 6, y1 + 4), (0, 0, 0), -1)
                        cv2.putText(annotated, label, (x1 + 3, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        except Exception:
            annotated = frame

        current_fps_stats(fps_stats)
        ret, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ret:
            continue

        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")


def current_fps_stats(stats):
    stats["count"] += 1
    elapsed = time.time() - stats["start"]
    if elapsed >= 1.0:
        stats["fps"] = round(stats["count"] / elapsed, 1)
        stats["count"] = 0
        stats["start"] = time.time()


# ─── Flask ───
app = Flask(__name__)


@app.route("/")
def index():
    with model_lock:
        cur = current_mode
    world_prompts = ", ".join(TEXT_PROMPTS) if cur == "world" else ""
    return render_template("index.html",
        current_mode=cur,
        modes=list(MODEL_FILES.keys()),
        labels=TASK_LABELS,
        fps=fps_stats["fps"],
        device_name=device_name,
        model_name=MODEL_FILES.get(cur, ""),
        world_prompts=world_prompts,
    )


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stats")
def stats():
    with model_lock:
        cur = current_mode
    return jsonify({
        "fps": fps_stats["fps"],
        "device": device_name,
        "mode": cur,
        "label": TASK_LABELS.get(cur, cur),
        "model": MODEL_FILES.get(cur, ""),
    })


@app.route("/set_mode/<mode>")
def set_mode(mode):
    global current_mode, model
    if mode not in MODEL_FILES:
        return jsonify({"error": "未知模式"}), 400
    with model_lock:
        if current_mode == mode:
            return jsonify({"mode": mode, "label": TASK_LABELS.get(mode, mode)})
    try:
        m, name = load_model_for_mode(mode)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"加载模型失败: {e}"}), 500
    if m is None:
        url = MODEL_DOWNLOADS.get(name, "")
        return jsonify({"error": f"模型 {name} 不存在", "url": url}), 404
    with model_lock:
        current_mode = mode
        model = m
    print(f"切换模式: {TASK_LABELS.get(mode, mode)} | 模型: {name}")
    return jsonify({"mode": mode, "label": TASK_LABELS.get(mode, mode)})


@app.route("/stop")
def stop():
    release_camera()
    return "摄像头已释放", 200


if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
    finally:
        release_camera()
