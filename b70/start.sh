#!/usr/bin/env bash
# StoryBridge 一鍵啟動（YouTube 擴充功能用）。在 JupyterLab 的終端機執行：
#   bash ~/StoryBridge/StoryBridge_MVP/b70/start.sh          啟動（用上次的模型；第一次用 27b）
#   bash ~/StoryBridge/StoryBridge_MVP/b70/start.sh 35b      換模型再啟動：8b | 9b | 27b | 35b
#   bash ~/StoryBridge/StoryBridge_MVP/b70/start.sh status   看現在什麼在跑
#   bash ~/StoryBridge/StoryBridge_MVP/b70/start.sh log      看伺服器的輸出（Ctrl+C 離開，伺服器不會停）
#   bash ~/StoryBridge/StoryBridge_MVP/b70/start.sh stop     停掉伺服器（模型留著）
#   bash ~/StoryBridge/StoryBridge_MVP/b70/start.sh stopall  伺服器和模型都停掉，釋放 GPU
# 伺服器在背景執行：關掉終端機也不會停。模型（Docker）也是；B70 重開機後再執行一次 start.sh 即可。
set -uo pipefail
B70=$(cd "$(dirname "$0")" && pwd)
source "$B70/config.sh"
cd "$MVP"
LOG=$WORK/ext.log
PORT=${EXT_PORT:-8801}
SCHED=priority   # vLLM 依優先順序排隊：劇情整理、補講審查、翻譯（純文字）插隊，先於看畫面；用別的設定啟動的會重開
IMAGES=4     # 每次問模型最多幾張圖（描述一次看同一個鏡頭的 4 張連續畫面）；模型用別的數字啟動的會重開

preset() {   # 模型的名字 → 啟動設定（兩張 B70：27b、35b 各用兩張卡）
  case "$1" in
    8b)  M=Qwen/Qwen3-VL-8B-Instruct; TP=1; EXTRA="" ;;
    9b)  M=Qwen/Qwen3.5-9B; TP=1; EXTRA="" ;;
    27b) M=Qwen/Qwen3.5-27B-FP8; TP=2; EXTRA="--mm-encoder-tp-mode data" ;;
    35b) M=Qwen/Qwen3.5-35B-A3B-FP8; TP=2; EXTRA="--mm-encoder-tp-mode data" ;;
  esac
  UTIL=0.80   # 每張卡給模型 80%，其餘給人臉、YOLO、Whisper
  case "$1" in 8b|9b|27b|35b) ;;
    *) return 1 ;;
  esac
}

server_up() { [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/" 2>/dev/null)" != "000" ]; }

status() {
  if vlm_ready; then echo "模型：在跑（${STORYBRIDGE_VLM_MODEL:-?}）"; else echo "模型：沒有在跑"; fi
  if pgrep -f ext_server.py >/dev/null && server_up; then echo "伺服器：在跑（port $PORT，輸出在 $LOG）"
  else echo "伺服器：沒有在跑"; fi
}

case "${1:-}" in
  status) status; exit 0 ;;
  log) exec tail -n 40 -f "$LOG" ;;
  stop) pkill -f ext_server.py && echo "伺服器已停止" || echo "伺服器原本就沒有在跑"; exit 0 ;;
  stopall) pkill -f ext_server.py; bash "$B70/vlm.sh" stop; exit 0 ;;
esac

# 1. 模型
want=""
if [ -n "${1:-}" ]; then
  preset "$1" || { echo "不認得「$1」。可以用：8b、9b、27b、35b"; exit 1; }
  want=$M
elif ! vlm_ready || [ "${SB_VLM_IMAGES:-1}" != "$IMAGES" ] || [ "${SB_VLM_SCHED:-fcfs}" != "$SCHED" ]; then
  if [ -n "${STORYBRIDGE_VLM_MODEL:-}" ]; then   # 上次用的模型：認得的用它的設定，否則用 vlm.sh 存下的設定
    last=$STORYBRIDGE_VLM_MODEL; known=""
    for p in 8b 9b 27b 35b; do preset $p; [ "$M" = "$last" ] && { known=$p; break; }; done
    if [ -n "$known" ]; then preset "$known"
    else M=$last; TP=${SB_VLM_TP:-1}; EXTRA=${SB_VLM_EXTRA:-}; UTIL=${SB_VLM_UTIL:-0.80}; fi
    want=$M
  else
    preset 27b; want=$M
  fi
fi
if [ -n "$want" ] && ! { vlm_ready && [ "${STORYBRIDGE_VLM_MODEL:-}" = "$want" ] && [ "${SB_VLM_IMAGES:-1}" = "$IMAGES" ] \
                          && [ "${SB_VLM_SCHED:-fcfs}" = "$SCHED" ]; }; then
  echo "== 1/2 啟動模型 $want（第一次要下載和編譯，可能 10–30 分鐘；之後幾分鐘）"
  bash "$B70/vlm.sh" stop >/dev/null 2>&1
  VLM_MODEL=$want VLM_TP=$TP VLM_EXTRA=$EXTRA VLM_GPU_UTIL=$UTIL VLM_IMAGES=$IMAGES VLM_SCHED=$SCHED bash "$B70/vlm.sh" start || {
    echo "模型沒有啟動成功。把這個指令的輸出貼給 Claude：docker logs storybridge-vlm 2>&1 | tail -60"; exit 1; }
  source "$VLM_ENV"
else
  echo "== 1/2 模型已經在跑：${STORYBRIDGE_VLM_MODEL:-?}"
fi

# 2. 伺服器（背景）
echo "== 2/2 啟動伺服器"
pkill -f ext_server.py && sleep 2
[ -s "$LOG" ] && mv "$LOG" "$LOG.prev"   # the last run's log is kept: why it stopped
nohup bash "$B70/ext.sh" > "$LOG" 2>&1 &
for i in $(seq 1 60); do
  if server_up; then
    echo
    echo "完成。模型 ${STORYBRIDGE_VLM_MODEL:-?}，伺服器在背景執行（關掉終端機也不會停）。"
    echo "  看輸出：bash $B70/start.sh log"
    echo "  看狀態：bash $B70/start.sh status"
    exit 0
  fi
  pgrep -f ext_server.py >/dev/null || break
  sleep 1
done
echo "伺服器沒有啟動成功，最後的輸出："; tail -n 30 "$LOG"; exit 1
