# YOLO Project

多任务 YOLO 探索工具包 + 人脸特效/手势控制/背景去除/水果忍者/石头剪刀布应用，基于 Intel Arc GPU (OpenVINO)。

## 环境

| 项目 | 内容 |
|------|------|
| OS | Windows 11 |
| Python | 3.12.13 |
| GPU | Intel(R) Arc(TM) 130T GPU (16GB) |
| 驱动 | 32.0.101.7026 |
| Conda 环境 | `yolo-arc` |
| 模型目录 | `D:\models\yolo\` |
| 测试图片 | `D:\data\yolo\test_images\` |

## 子项目

### 1. yolo_realtime_detection — YOLO 实时摄像头检测

Flask + MJPEG 实时视频流，支持 8 种检测模式：

- detect / segment / pose / classify / obb / semantic / world / track
- 浏览器端下拉切换模式，无需重启
- 所有推理通过 OpenVINO 运行
- YOLO-World 支持自定义文本提示，通过 `set_classes()` 烘焙到 OpenVINO 模型

**启动：**
```powershell
conda activate yolo-arc
cd yolo_realtime_detection
python app.py
# http://localhost:5000
```

**依赖：** ultralytics, flask, opencv-python, openvino

---

### 2. yolo_image_explorer — YOLO 图片探索

Streamlit 单页应用，上传或选择图片进行检测，支持 6 种任务 + YOLO-World。

- 本地模型下拉（含中文标签）
- 自动下载 medium 默认模型
- 支持 PyTorch XPU 和 OpenVINO 双后端

**启动：**
```powershell
conda activate yolo-arc
cd yolo_image_explorer
python -m streamlit run app.py
# http://localhost:8501
```

**依赖：** ultralytics, streamlit, pillow, openvino

---

### 3. face_effects — 实时人脸特效

基于 MediaPipe Face Landmarker 的浏览器端实时面部特效，所有计算在浏览器中通过 WebGL 完成（不占用 GPU 显存）。

**特效：**

| 类别 | 变体 |
|------|------|
| 胡子 | 经典胡 / 铅笔胡 / 八字胡 / 海象胡 / 山羊胡 / 络腮胡 |
| 眼镜 | 普通眼镜 / 太阳镜 / 爱心眼镜 / 圆框眼镜 |
| 头饰 | 皇冠 / 猫耳 / 猫头 / 兔耳 / 恶魔角 / 天使光环 / 巫师帽 / 牛仔帽 / 面具 |
| 面部 | 小丑鼻 / 腮红 / 猫须 / 星星眼 |

- 双下拉菜单（类别 → 款式）
- 支持最多 5 张人脸同时上特效
- 使用 Twemoji / FontAwesome / MaterialDesign 高质量 SVG 图标
- 所有静态文件本地部署（WASM + 模型），无需外网 CDN

**启动：**
```powershell
conda activate yolo-arc
cd face_effects
python app.py
# http://localhost:5000
```

**依赖：** flask

---

### 4. gesture_control — 浏览器手势控制电脑

MediaPipe GestureRecognizer 实时手势识别 + WebSocket + Python 后端模拟键盘/鼠标。

**三种模式：**

| 模式 | 说明 |
|------|------|
| 手势命令 | 7 种内建手势（握拳/竖拇指/倒拇指/比耶/上指/我爱你/五指张开）+ 自定义手势 → 快捷键 |
| 空中鼠标 | 食指指尖控制鼠标，拇指+食指捏合 = 点击，无名指+拇指 = 右键 |
| 快捷滑动 | 快速滑动 → 前后翻页/切换窗口 |

- 使用 MediaPipe GestureRecognizer 内置手势分类器，识别准确率高
- 未覆盖的自定义手势（OK/摇滚/打电话/四指/捏合）降级为传统 HandLandmarker 坐标分类
- 手势→快捷键映射可**自由配置**，每个手势可绑定任意组合键
- 所有模型本地部署，无需外网 CDN

**启动：**
```powershell
conda activate yolo-arc
cd gesture_control
python app.py
# http://localhost:5000
```

**依赖：** flask, flask-socketio, pyautogui, mediapipe

---

### 5. web_removebg — 在线背景去除

Flask + rembg + OpenVINO 的在线背景去除工具。

**三种模式：**

| 模式 | 说明 |
|------|------|
| 自动去除 | 上传即去背景，自动下载 PNG |
| 框选去除 | 矩形/多边形框选目标区域，裁剪后去背景再贴回原位 |
| 点选去除 | 点击物体上的点，自动分割并只保留该物体 |

- rembg 使用 OpenVINO Execution Provider 在 Intel Arc GPU 上运行
- U²-Net 模型 `u2net.onnx` 位于 `D:\models\yolo\u2net.onnx`
- 支持 JPG/PNG/WebP 上传

**启动：**
```powershell
conda activate yolo-arc
cd web_removebg
python app.py
# http://localhost:5000
```

**依赖：** flask, rembg, opencv-python, numpy, pillow

---

### 6. fruit_ninja — 水果忍者体感版

Flask + MediaPipe Hand Landmarker + SocketIO 的水果忍者体感游戏。

- 食指指尖 = 忍者刀，实时追踪切割水果
- 水果弹跳物理 + 炸弹惩罚（-30 分）
- 2 分钟计时制，自动重新开局
- 三栏界面：游戏画面 / 操作指南 / 摄像头画中画

**启动：**
```powershell
conda activate yolo-arc
cd fruit_ninja
python app.py
# http://localhost:5001
```

**依赖：** flask, flask-socketio, mediapipe, opencv-python

---

### 7. rps_game — 石头剪刀布 · 作弊版

永不输的石头剪刀布——系统会在倒计时期间识别玩家手势，然后出克制的那个。

**规则：**

| 项目 | 内容 |
|------|------|
| 启动 | 按 Space 或 Enter 开始一轮 |
| 倒计时 | 3 → 2 → 1 → Go!（2 秒） |
| 作弊逻辑 | 倒计时期间实时检测手势，电脑永远出克制你的 |
| 判定 | 所有结果都是「你输了」😈 |
| 计分 | 只记电脑连胜数 |

- 使用 MediaPipe GestureRecognizer 内置分类器（Closed_Fist→石头, Open_Palm→布, Victory→剪刀）
- 自定义 `classify_gesture` 降级回退（基于指尖 y 坐标比较）
- 分屏界面：左 = 电脑手势 SVG，右 = 玩家摄像头
- Twemoji SVG 手势图标本地部署
- 两种模式：回合模式（3-2-1-Go 倒计时对决）和实时模式（直播跟随）

**启动：**
```powershell
conda activate yolo-arc
cd rps_game
python app.py
# http://localhost:5005
```

**依赖：** flask, flask-socketio, mediapipe, opencv-python

---

## 快速启动

使用 `start.bat` 一键启动所有 7 个项目：

```powershell
.\start.bat
```

各项目端口：

| 项目 | 端口 |
|------|------|
| yolo_realtime_detection | 5000 |
| yolo_image_explorer | 8501 |
| face_effects | 5000 |
| gesture_control | 5000 |
| web_removebg | 5000 |
| fruit_ninja | 5001 |
| rps_game | 5005 |

> 注意：部分项目共用 5000 端口，`start.bat` 已设置为依次启动避免端口冲突。

## 模型目录

所有模型位于 `D:\models\yolo\`。OpenVINO 缓存位于 `D:\models\yolo\openvino\`。

| 模型 | 路径 |
|------|------|
| YOLO 模型 (detect/segment/pose 等) | `D:\models\yolo\` |
| rembg U²-Net | `D:\models\yolo\u2net.onnx` |
| MediaPipe Face Landmarker | `face_effects\static\face_landmarker.task` |
| MediaPipe GestureRecognizer | `gesture_control\static\`, `rps_game\static\` |
| MediaPipe Hand Landmarker | `gesture_control\static\`, `fruit_ninja\static\`, `rps_game\static\` |

## 注意事项

- Intel Arc GPU 使用 OpenVINO 推理，非 CUDA
- YOLO-World 的 OpenVINO 导出会嵌入文本提示，缓存目录包含提示的 MD5 哈希以自动失效
- MediaPipe Python Windows 构建未启用 GPU 委托（`GPU processing is disabled in build flags`），所有 MediaPipe 模型在 CPU 上运行
- 摄像头在 Windows 下停止后指示灯不会熄灭（OpenCV MSMF 限制），Python 进程退出后恢复正常
- GitHub 模型下载在国内可能较慢，部分模型已手动下载至本地
