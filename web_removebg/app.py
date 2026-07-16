import os, io
import json
import uuid
import numpy as np

os.environ["REMBG_PROVIDER"] = "OpenVINOExecutionProvider"
os.environ["U2NET_HOME"] = "D:/models/yolo"

import rembg
from PIL import Image, ImageDraw
from scipy import ndimage
from flask import Flask, request, send_file, render_template, jsonify

app = Flask(__name__)
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

MODEL_PATH = "D:/models/yolo/u2net.onnx"
model_ready = os.path.isfile(MODEL_PATH)

if model_ready:
    session = rembg.new_session("u2net")
else:
    session = None

def filter_mask(mask, labels, keep_comp):
    h, w = mask.shape
    result_mask = np.zeros((h, w), dtype=np.uint8)
    for comp_id in keep_comp:
        result_mask |= (labels == comp_id).astype(np.uint8)
    return result_mask

def extract_objects(img, keep_mask):
    w, h = img.size
    arr = np.array(img.convert("RGBA"))
    result = np.zeros((h, w, 4), dtype=np.uint8)
    result[:, :, :3] = arr[:, :, :3]
    result[:, :, 3] = keep_mask
    return Image.fromarray(result)

@app.route("/")
def index():
    return render_template("index.html", model_ready=model_ready,
                           model_path=MODEL_PATH)

@app.route("/status")
def status():
    return jsonify({"model_ready": model_ready, "model_path": MODEL_PATH})

@app.route("/upload", methods=["POST"])
def upload():
    if not model_ready:
        return {"error": "模型文件未下载"}, 400
    file = request.files.get("image")
    if not file:
        return {"error": "No file"}, 400
    data = file.read()
    result = rembg.remove(data, session=session)
    name = f"{uuid.uuid4().hex}.png"
    path = os.path.join(UPLOAD_DIR, name)
    with open(path, "wb") as f:
        f.write(result)
    return send_file(path, mimetype="image/png")

@app.route("/extract", methods=["POST"])
def extract():
    if not model_ready:
        return {"error": "模型文件未下载"}, 400
    file = request.files.get("image")
    if not file:
        return {"error": "No file"}, 400

    img = Image.open(file.stream).convert("RGBA")
    w, h = img.size

    mask_img = rembg.remove(img, session=session, only_mask=True)
    mask = np.array(mask_img.convert("L")) > 128

    labels, num = ndimage.label(mask)

    x = request.form.get("x", type=int)
    y = request.form.get("y", type=int)
    if x is None or y is None:
        return {"error": "Missing coordinates"}, 400
    region_mask = np.zeros((h, w), dtype=bool)
    region_mask[y, x] = True

    keep_comp = set()
    for i in range(1, num + 1):
        if np.any((labels == i) & region_mask):
            keep_comp.add(i)

    if not keep_comp:
        return jsonify({"error": "点击位置没有检测到物体"}), 400

    final_mask = np.zeros((h, w), dtype=np.uint8)
    for i in keep_comp:
        final_mask |= (labels == i).astype(np.uint8)
    final_mask = final_mask * 255

    arr = np.array(img)
    result = np.zeros((h, w, 4), dtype=np.uint8)
    result[:, :, :3] = arr[:, :, :3]
    result[:, :, 3] = final_mask

    out = Image.fromarray(result)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    buf.seek(0)
    name = f"{uuid.uuid4().hex}.png"
    path = os.path.join(UPLOAD_DIR, name)
    with open(path, "wb") as f:
        f.write(buf.getvalue())
    return send_file(path, mimetype="image/png")

@app.route("/crop-remove", methods=["POST"])
def crop_remove():
    if not model_ready:
        return {"error": "模型文件未下载"}, 400
    file = request.files.get("image")
    if not file:
        return {"error": "No file"}, 400
    points_str = request.form.get("points")
    if not points_str:
        return {"error": "Missing points"}, 400

    pts = json.loads(points_str)
    img = Image.open(file.stream).convert("RGB")
    w, h = img.size

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1 = max(0, min(xs) - 20)
    y1 = max(0, min(ys) - 20)
    x2 = min(w, max(xs) + 20)
    y2 = min(h, max(ys) + 20)

    cropped = img.crop((x1, y1, x2, y2))
    result_cropped = rembg.remove(cropped, session=session)

    full = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    full.paste(result_cropped, (x1, y1))

    buf = io.BytesIO()
    full.save(buf, format="PNG")
    buf.seek(0)
    name = f"{uuid.uuid4().hex}.png"
    path = os.path.join(UPLOAD_DIR, name)
    with open(path, "wb") as f:
        f.write(buf.getvalue())
    return send_file(path, mimetype="image/png")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
