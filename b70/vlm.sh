#!/usr/bin/env bash
# Vision-language model server on the B70: vLLM in Intel's XPU image, OpenAI-compatible API.
#   bash b70/vlm.sh start     # start (first time downloads ~17 GB and builds GPU kernels: 10–20 min)
#   bash b70/vlm.sh status    # running and answering?
#   bash b70/vlm.sh logs      # follow the server log (Ctrl+C to leave)
#   bash b70/vlm.sh stop      # stop and free the GPU
#   bash b70/vlm.sh stop; VLM_MODEL=Qwen/Qwen3.5-9B bash b70/vlm.sh start   # another model
#   VLM_MODEL=Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 VLM_DTYPE=float16 VLM_GPU_UTIL=0.85 bash b70/vlm.sh start   # bigger, int4 (not validated on one B70)
# Launch flags from intel/intel-xpu-ai-demos demo 10, which serves Qwen3-VL-8B on one B60/B70 (~22 GB).
# "start" saves the settings to ~/.storybridge/vlm.env; b70/env.sh and every b70 script load them.
set -euo pipefail
source "$(dirname "$0")/config.sh"
IMAGE=${IMAGE:-vllm/vllm-openai-xpu:v0.26.0}
NAME=${NAME:-storybridge-vlm}
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}

case "${1:-}" in
start)
  if docker ps -q -f name="^$NAME$" | grep -q . && vlm_ready; then echo "已經在執行（$STORYBRIDGE_VLM_MODEL）"; exit 0; fi
  mkdir -p "$HF_CACHE" "$(dirname "$VLM_ENV")"
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  # VLM_DTYPE: a GPTQ / AWQ int4 checkpoint may need float16; VLM_TP: cards to split the model over (one B70: 1);
  # VLM_EXTRA: any other vLLM flags; VLM_IMAGES: pictures per question (a look sees 4 frames of its shot: live_server
  # MULTI_FRAME)
  SERVE="python -m vllm.entrypoints.openai.api_server --model $VLM_MODEL --dtype=${VLM_DTYPE:-bfloat16} --host ${VLM_HOST:-127.0.0.1} \
    --port $VLM_PORT --gpu-memory-utilization $VLM_GPU_UTIL --max-model-len 8192 --block-size 64 --trust-remote-code \
    --tensor-parallel-size ${VLM_TP:-1} --enforce-eager --async-scheduling --limit-mm-per-prompt '{\"image\": ${VLM_IMAGES:-4}}' \
    --scheduling-policy ${VLM_SCHED:-fcfs} ${VLM_EXTRA:-}"
  docker run -d --name "$NAME" --net=host --ipc=host --shm-size=16g --privileged \
    --device /dev/dri:/dev/dri -v /dev/dri/by-path:/dev/dri/by-path -v "$HF_CACHE:/root/.cache/huggingface" \
    ${HF_TOKEN:+-e HF_TOKEN=$HF_TOKEN} --entrypoint bash "$IMAGE" -c \
    "source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1 || source /root/.bashrc 2>/dev/null; exec $SERVE" >/dev/null
  # the model and how it was started, so that "bash b70/start.sh" can start the same again after a reboot
  printf 'export STORYBRIDGE_VLM_API=openai\nexport STORYBRIDGE_VLM_URL=http://127.0.0.1:%s/v1\nexport STORYBRIDGE_VLM_MODEL=%s\n' \
    "$VLM_PORT" "$VLM_MODEL" > "$VLM_ENV"
  printf 'SB_VLM_TP=%q\nSB_VLM_DTYPE=%q\nSB_VLM_UTIL=%q\nSB_VLM_EXTRA=%q\nSB_VLM_IMAGES=%q\nSB_VLM_SCHED=%q\n' \
    "${VLM_TP:-1}" "${VLM_DTYPE:-bfloat16}" "$VLM_GPU_UTIL" "${VLM_EXTRA:-}" "${VLM_IMAGES:-4}" "${VLM_SCHED:-fcfs}" >> "$VLM_ENV"
  # priority scheduling: the pipeline then sends each request's priority (backends.py); never to a fcfs server,
  # which refuses a request that has one
  [ "${VLM_SCHED:-fcfs}" = priority ] && echo 'export STORYBRIDGE_VLM_PRIORITY=1' >> "$VLM_ENV"
  source "$VLM_ENV"
  echo "啟動 $VLM_MODEL 中（第一次要下載模型並編譯，畫面可能好幾分鐘沒有變化；另開終端機可看進度：bash b70/vlm.sh logs）"
  for i in $(seq 1 120); do
    if vlm_ready; then echo "ready：$STORYBRIDGE_VLM_URL（設定已存好，之後登入執行 source b70/env.sh 即可）"; exit 0; fi
    docker ps -q -f name="^$NAME$" | grep -q . || { echo "容器停止了，最後的錯誤："; docker logs --tail 40 "$NAME"; exit 1; }
    sleep 10
  done
  echo "20 分鐘後仍未就緒，請看：bash b70/vlm.sh logs"; exit 1
  ;;
status)
  docker ps -f name="^$NAME$" --format '容器 {{.Names}}：{{.Status}}' | grep . || echo "容器沒有在執行"
  vlm_ready && echo "模型服務 ok：${STORYBRIDGE_VLM_MODEL:-?} @ $STORYBRIDGE_VLM_URL" || echo "模型服務沒有回應"
  ;;
logs) docker logs -f --tail 50 "$NAME" ;;
stop) docker rm -f "$NAME" >/dev/null 2>&1 && echo "已停止" || echo "原本就沒有在執行" ;;
*) sed -n '2,9p' "$0"; exit 1 ;;
esac
