#!/usr/bin/env bash
# The Intel GPU for the small models, the voiceprint model and the Chinese converter. Run once (~10 min):
#   bash b70/gpu_setup.sh                 # everything
#   SKIP_WHISPER=1 bash b70/gpu_setup.sh  # without the Whisper export (only the Prepared pipeline uses Whisper)
# Then: bash b70/vlm.sh stop && bash b70/vlm.sh start   (vLLM now leaves ~6 GB of the 32 GB for these models)
#       bash b70/gpu_check.sh [video]                    (what runs where, and how fast)
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$MVP"
mkdir -p "$MODELS"

# keep the CPU build of torch that setup.sh installed: a GPU package must not pull another torch from PyPI
CON=$(mktemp); python -c "import torch; print('torch==' + torch.__version__.split('+')[0])" > "$CON"
echo "== OpenVINO (Intel's runtime for the GPU), its Whisper pipeline, the model exporter, OpenCC (繁體)"
pip install -q -c "$CON" "optimum-intel[openvino]" openvino-genai opencc-python-reimplemented
rm -f "$CON"

echo "== voiceprint model: WeSpeaker ResNet34-LM (VoxCeleb, Apache-2.0), 26 MB"
[ -s "$MODELS/voice.onnx" ] || curl -fL --retry 3 -o "$MODELS/voice.onnx" \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"

echo "== YOLO11n -> OpenVINO (made once, next to yolo11n.pt)"
python -c "import sys; sys.path.insert(0, 'pipeline'); import backends; backends.yolo('$MODELS/yolo11n.pt')"

if [ -z "${SKIP_WHISPER:-}" ] && [ ! -f "$MODELS/distil-large-v3-ov/openvino_encoder_model.xml" ]; then
  echo "== Whisper distil-large-v3 -> OpenVINO fp16 (downloads ~1.5 GB)"
  optimum-cli export openvino --model distil-whisper/distil-large-v3 --weight-format fp16 "$MODELS/distil-large-v3-ov"
fi

echo; bash "$B70_DIR/gpu_check.sh" "$@"
