# Shared settings for the b70/ scripts (sourced, not run). Override any of these before calling a script.
B70_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MVP=$(cd "$B70_DIR/.." && pwd)                 # StoryBridge_MVP/
WORK=${WORK:-$(cd "$MVP/.." && pwd)}          # ~/StoryBridge/
VENV=${VENV:-$HOME/sb}                         # Python environment
MODELS=${MODELS:-$WORK/work/models}            # yunet.onnx, sface.onnx, yolo11n.pt (+ *_openvino_model, *-ov from gpu_setup.sh)
RUNS_VIDEO=${RUNS_VIDEO:-$WORK/runs_video}     # single-video results
VLM_ENV=${VLM_ENV:-$HOME/.storybridge/vlm.env} # written by vlm.sh start, read by env.sh
VLM_MODEL=${VLM_MODEL:-Qwen/Qwen3-VL-8B-Instruct}
VLM_PORT=${VLM_PORT:-8000}
# share of the B70's 32 GB that vLLM takes; the rest (~6 GB) is for YOLO, faces and Whisper on the GPU
VLM_GPU_UTIL=${VLM_GPU_UTIL:-0.80}
export STORYBRIDGE_MODELS=$MODELS STORYBRIDGE_ACCEL=${STORYBRIDGE_ACCEL:-auto}

export PATH="$HOME/bin:$HOME/.deno/bin:$PATH"  # ffmpeg static build / deno, if installed there
# The B70 VM reports 344 CPUs; libraries that start one thread per CPU spend their time contending. 16 is plenty.
THREADS=${THREADS:-16}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS NUMEXPR_MAX_THREADS=$THREADS
export OPENCV_FOR_THREADS_NUM=$THREADS CT2_NUM_THREADS=$THREADS
if [ -f "$VLM_ENV" ]; then source "$VLM_ENV"; fi
if [ -f "$VENV/bin/activate" ] && [ "${VIRTUAL_ENV:-}" != "$VENV" ]; then source "$VENV/bin/activate"; fi

vlm_ready() {   # is the model server answering where StoryBridge will look?
  curl -sf "${STORYBRIDGE_VLM_URL:-http://127.0.0.1:$VLM_PORT/v1}/models" >/dev/null 2>&1
}

need_vlm() {
  if [ "${STORYBRIDGE_VLM_API:-}" != openai ] || ! vlm_ready; then
    echo "模型服務沒有回應（${STORYBRIDGE_VLM_URL:-未設定}）。先執行：bash b70/vlm.sh start" >&2
    exit 1
  fi
}
