#!/usr/bin/env bash
# 實機運作畫面（錄影用）：兩張 B70 的工作狀態、模型服務的處理量、StoryBridge 伺服器正在做什麼，每 2 秒更新。
#   bash ~/StoryBridge/StoryBridge_MVP/b70/show.sh          （Ctrl+C 離開，不影響伺服器）
# 只讀取狀態，不改任何東西；不顯示網址或 token。
B70=$(cd "$(dirname "$0")" && pwd)
source "$B70/config.sh" >/dev/null 2>&1
LOG=$WORK/ext.log
VPORT=${VLM_PORT:-8000}
metric() { awk -v k="$1" '$1 ~ "^"k"({|$)" {s += $NF} END {printf "%.0f", s}' <<<"$M"; }
metricf() { awk -v k="$1" '$1 ~ "^"k"({|$)" {s += $NF} END {printf "%.2f", s}' <<<"$M"; }
p_gen=""; p_pr=""; p_t=""
while true; do
  M=$(curl -s --max-time 2 "http://127.0.0.1:$VPORT/metrics" 2>/dev/null)
  now=$(date +%s.%N)
  out="StoryBridge on Intel Arc Pro B70 · $(date '+%Y-%m-%d %H:%M:%S')\n"
  out+="────────────────────────────────────────────────────────────\n"
  # the cards: name and current clock (an idle card drops its clock)
  i=0
  for dev in /sys/class/drm/card*/device; do
    [ "$(cat "$dev/vendor" 2>/dev/null)" = "0x8086" ] || continue
    case "$(cat "$dev/class" 2>/dev/null)" in 0x03*) ;; *) continue ;; esac
    f=$(cat "$dev"/tile0/gt0/freq0/act_freq "$dev"/tile*/gt*/freq0/act_freq "$dev"/../gt_act_freq_mhz 2>/dev/null | sort -n | tail -1)
    mx=$(cat "$dev"/tile0/gt0/freq0/max_freq 2>/dev/null)
    out+="GPU $i  Arc Pro B70 ($(basename "$(readlink -f "$dev")"))  clock ${f:-?} MHz${mx:+ / $mx}\n"
    i=$((i + 1))
  done
  [ $i = 0 ] && out+="GPU    （讀不到顯示卡狀態）\n"
  if [ -n "$M" ]; then
    run=$(metric "vllm:num_requests_running"); wait=$(metric "vllm:num_requests_waiting")
    kv=$(metricf "vllm:(gpu|kv)_cache_usage_perc")
    gen=$(metric "vllm:generation_tokens_total"); pr=$(metric "vllm:prompt_tokens_total")
    rate=""
    if [ -n "$p_t" ]; then
      rate=$(awk -v g="$gen" -v pg="$p_gen" -v r="$pr" -v pr="$p_pr" -v t="$now" -v pt="$p_t" \
        'BEGIN {d = t - pt; if (d > 0) printf "  ·  %.0f tokens/s out, %.0f tokens/s in", (g - pg) / d, (r - pr) / d}')
    fi
    p_gen=$gen; p_pr=$pr; p_t=$now
    out+="Model  ${STORYBRIDGE_VLM_MODEL:-Qwen3.5-27B-FP8} (vLLM, 2 cards)\n"
    out+="       requests running $run, waiting $wait  ·  KV cache $(awk -v k="$kv" 'BEGIN {printf "%.0f", k * 100}') %$rate\n"
  else
    out+="Model  （模型服務沒有回應）\n"
  fi
  if pgrep -f ext_server.py >/dev/null; then out+="Server StoryBridge running\n"; else out+="Server （沒有在跑）\n"; fi
  out+="────────────────────────────────────────────────────────────\n"
  out+="$(tail -n 12 "$LOG" 2>/dev/null | sed -E 's#https?://[^ ]+#<url>#g; s#token=[^ &]+#token=<hidden>#g' | cut -c1-150)\n"
  printf "\033[H\033[2J%b" "$out"
  sleep 2
done
