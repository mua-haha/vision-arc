import streamlit as st
import cv2
import numpy as np
import time
import hashlib
from pathlib import Path
from ultralytics import YOLO

st.set_page_config(page_title="YOLO 探索工具", layout="wide")

MODEL_DIR = Path(r"D:\models\yolo")
OPENVINO_DIR = MODEL_DIR / "openvino"
OPENVINO_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FAMILIES = {
    "YOLO11": ("yolo11", ["n", "s", "m", "l", "x"]),
    "YOLO26": ("yolo26", ["n", "s", "m", "l", "x"]),
}

TASK_LABELS = {
    "": "检测", "-seg": "分割", "-pose": "姿态",
    "-cls": "分类", "-obb": "旋转框", "-sem": "语义分割",
    "world": "零样本",
}

def fmt_local_model(name):
    stem = Path(name).stem
    for suffix, task in TASK_LABELS.items():
        if suffix and stem.endswith(suffix):
            return f"{name} · {task}"
    if "world" in stem.lower():
        return f"{name} · 零样本"
    return f"{name} · 检测"

TASKS = {
    "检测 Detection": "",
    "分割 Segmentation": "-seg",
    "姿态 Pose": "-pose",
    "分类 Classification": "-cls",
    "旋转框 OBB": "-obb",
    "语义分割 Semantic": "-sem",
    "零样本 YOLO-World": "",
}

def scan_local_models():
    if not MODEL_DIR.exists():
        return []
    return sorted([f.name for f in MODEL_DIR.glob("*.pt") if f.is_file()])

if "model" not in st.session_state:
    st.session_state.model = None
if "model_key" not in st.session_state:
    st.session_state.model_key = None

st.title("YOLO 全功能探索工具")

with st.sidebar:
    st.header("设置")

    source = st.radio("模型来源", ["本地模型", "自动下载"], horizontal=True)

    pt_path = None
    model_stem = None
    is_world = False

    if source == "本地模型":
        local_models = scan_local_models()
        if not local_models:
            st.warning(f"{MODEL_DIR} 中没有 .pt 文件，请切换为 [自动下载]")
            st.stop()
        local_labels = {fmt_local_model(m): m for m in local_models}
        selected_label = st.selectbox("选择模型", list(local_labels.keys()))
        selected = local_labels[selected_label]
        pt_path = str(MODEL_DIR / selected)
        model_stem = Path(selected).stem
        is_world = "world" in model_stem.lower()
    else:
        family = st.selectbox("模型系列", list(MODEL_FAMILIES.keys()))
        prefix, sizes = MODEL_FAMILIES[family]
        task_label = st.selectbox("任务类型", list(TASKS.keys()))
        task_suffix = TASKS[task_label]
        size = st.selectbox("模型大小", sizes, index=2)
        model_stem = f"{prefix}{size}{task_suffix}"
        if task_suffix == "-sem" and family != "YOLO26":
            st.warning("语义分割仅 YOLO26 支持，已自动切换到 YOLO26")
            family = "YOLO26"
            prefix = "yolo26"
            model_stem = f"yolo26{size}-sem"
        pt_path = str(MODEL_DIR / f"{model_stem}.pt")
        is_world = task_label.startswith("零样本")

    device = st.selectbox("推理设备", ["Intel GPU (OpenVINO)", "CPU"])
    conf = st.slider("置信度阈值", 0.0, 1.0, 0.25, 0.01)
    iou = st.slider("IoU 阈值", 0.0, 1.0, 0.45, 0.01)

    if is_world:
        text_prompts = st.text_input("零样本提示词（逗号分隔）", value="pen, pencil, cell phone, remote, book, person")

    input_type = st.radio("输入来源", ["上传图片", "摄像头拍照"])
    uploaded_file = st.file_uploader("选择图片", type=["jpg", "jpeg", "png", "bmp", "webp"]) if input_type == "上传图片" else None
    cam_image = st.camera_input("拍照") if input_type == "摄像头拍照" else None

    run_btn = st.button("开始推理", type="primary")


def load_model(pt_path, model_stem, device, is_world=False, text_prompts=""):
    if is_world:
        prompt_hash = hashlib.md5(text_prompts.encode()).hexdigest()[:8]
        key = (pt_path, device, prompt_hash)
    else:
        key = (pt_path, device)
    if st.session_state.model is not None and st.session_state.model_key == key:
        return st.session_state.model

    if not Path(pt_path).exists():
        with st.spinner(f"正在下载模型 {Path(pt_path).name} ..."):
            YOLO(pt_path)

    if device == "Intel GPU (OpenVINO)":
        ov_stem = f"{model_stem}_world_{prompt_hash}" if is_world else model_stem
        ov_dir = OPENVINO_DIR / f"{ov_stem}_openvino_model"
        if not ov_dir.exists():
            with st.spinner(f"正在导出 OpenVINO ({model_stem})..."):
                m = YOLO(pt_path)
                if is_world:
                    prompts = [p.strip() for p in text_prompts.split(",") if p.strip()]
                    m.set_classes(prompts)
                m.export(format="openvino")
                src = Path(pt_path).parent / f"{model_stem}_openvino_model"
                if src.exists():
                    import shutil
                    shutil.move(str(src), str(ov_dir))
            st.success("OpenVINO 导出完成")
        model = YOLO(str(ov_dir))
    else:
        model = YOLO(pt_path)

    st.session_state.model = model
    st.session_state.model_key = key
    return model


if run_btn:
    img = None
    if input_type == "上传图片" and uploaded_file is not None:
        img = cv2.imdecode(np.frombuffer(uploaded_file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    elif input_type == "摄像头拍照" and cam_image is not None:
        img = cv2.imdecode(np.frombuffer(cam_image.getvalue(), np.uint8), cv2.IMREAD_COLOR)

    if img is None:
        st.warning("请先上传图片或拍照")
    else:
        model = load_model(pt_path, model_stem, device, is_world, text_prompts if is_world else "")

        device_str = "intel:gpu" if device == "Intel GPU (OpenVINO)" else "cpu"

        with st.spinner("推理中..."):
            start = time.time()
            kwargs = {"conf": conf, "iou": iou, "device": device_str, "verbose": False}
            results = model(img, **kwargs)
            elapsed = time.time() - start

        r = results[0]

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("原图")
            st.image(r.orig_img, channels="BGR", use_container_width=True)

        with col2:
            st.subheader("检测结果")
            if r.probs is not None:
                top5_indices = r.probs.top5
                top5_names = [r.names[i] for i in top5_indices]
                top5_confs = [float(r.probs.top5conf[i]) for i in range(5)]
                chart_data = {"类别": top5_names, "置信度": top5_confs}
                st.bar_chart(chart_data, x="类别", y="置信度", horizontal=True)
                for name, c in zip(top5_names, top5_confs):
                    st.write(f"- {name}: {c:.4f}")
            else:
                st.image(r.plot(), channels="BGR", use_container_width=True)

        st.divider()
        st.subheader("推理统计")

        c1, c2, c3 = st.columns(3)
        c1.metric("推理耗时", f"{elapsed*1000:.1f} ms")
        c2.metric("设备", device)
        c3.metric("模型", Path(pt_path).name)

        if r.boxes is not None:
            cls_counts = {}
            for cls_id in r.boxes.cls:
                name = r.names[int(cls_id)]
                cls_counts[name] = cls_counts.get(name, 0) + 1
            with st.expander("类别分布详情"):
                for name, count in sorted(cls_counts.items(), key=lambda x: -x[1]):
                    st.write(f"- **{name}**: {count}")

        if r.masks is not None:
            st.metric("掩膜数", len(r.masks))

        if r.keypoints is not None:
            st.metric("关键点组", len(r.keypoints))

        if r.obb is not None:
            st.metric("旋转框数", len(r.obb))
