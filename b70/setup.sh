#!/usr/bin/env bash
# One-time install: Python environment, packages, face/YOLO models.   bash b70/setup.sh
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$MVP"

[ -f "$VENV/bin/activate" ] || python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install -U pip
# torch + torchvision from the same index. CPU is enough for VAD and YOLO at 1 fps. A torchvision pulled in later
# from PyPI does not match ("operator torchvision::nms does not exist"), so they are reinstalled at the end.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r b70/requirements.txt
pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cpu
# ultralytics also installs opencv-python next to opencv-python-headless; two cv2 builds overwrite each other and
# the survivor could not open videos on the B70. Keep exactly one.
pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless
pip install "opencv-python-headless>=4.8,<5"

mkdir -p "$MODELS"
[ -f "$MODELS/yunet.onnx" ] || curl -L -o "$MODELS/yunet.onnx" \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
[ -f "$MODELS/sface.onnx" ] || curl -L -o "$MODELS/sface.onnx" \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
[ -f "$MODELS/yolo11n.pt" ] || (cd "$MODELS" && python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')")

echo
echo "安裝完成。下一步：source b70/env.sh，然後 bash b70/vlm.sh start，再 bash b70/check.sh"
