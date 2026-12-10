#!/usr/bin/env bash
# Is everything in place?   bash b70/check.sh   (each MISS line says how to fix it)
set -uo pipefail
source "$(dirname "$0")/config.sh"
cd "$MVP"
ok=1
miss() { echo "MISS $*"; ok=0; }

[ -n "${VIRTUAL_ENV:-}" ] && echo "ok   Python 環境 $(python --version 2>&1)" || miss "Python 環境 → bash b70/setup.sh"
for b in ffmpeg ffprobe; do
  command -v $b >/dev/null && echo "ok   $b" || miss "$b → sudo apt install -y ffmpeg，或見 b70/使用說明.md「ffmpeg」"
done
for f in yunet.onnx sface.onnx yolo11n.pt; do
  [ -f "$MODELS/$f" ] && echo "ok   模型 $f" || miss "模型 $MODELS/$f → bash b70/setup.sh"
done
python -c "import torch, torchvision; from torchvision.ops import nms; print('ok   torch', torch.__version__, '/ torchvision', torchvision.__version__)" 2>/dev/null \
  || miss "torch/torchvision 版本不配套 → pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cpu"
n_cv=$(pip list 2>/dev/null | grep -ci '^opencv')
python - "$WORK" <<'EOF' 2>/dev/null || miss "OpenCV 讀不了影片 → pip uninstall -y opencv-python opencv-python-headless && pip install 'opencv-python-headless>=4.8,<5'"
import cv2, glob, sys
f = sorted(glob.glob(sys.argv[1] + "/runs*/*/clip.mp4")) or sorted(glob.glob(sys.argv[1] + "/*.mp4"))
if f and not cv2.VideoCapture(f[0]).isOpened():
    sys.exit(1)
print("ok   OpenCV", cv2.__version__, "讀得了影片" if f else "（還沒有影片可以試）")
EOF
[ "$n_cv" -le 1 ] || miss "裝了 $n_cv 個 OpenCV，只能留一個 → pip uninstall -y opencv-python && pip install --force-reinstall 'opencv-python-headless>=4.8,<5'"
python -c "import edge_tts" 2>/dev/null && echo "ok   edge-tts（口述語音，需要網路）" || miss "edge-tts → pip install edge-tts"
if vlm_ready; then
  ans=$(python -c "import sys; sys.path.insert(0,'pipeline'); import backends; print(backends.vlm('x', 'Reply with the single word: ready', max_tokens=5, timeout=60))" 2>&1 | tail -1)
  echo "ok   模型服務 ${STORYBRIDGE_VLM_MODEL:-?} 回答：$ans"
else
  miss "模型服務沒有回應 → bash b70/vlm.sh start"
fi
[ $ok = 1 ] && echo "全部就緒" || { echo "先處理上面的 MISS"; exit 1; }
