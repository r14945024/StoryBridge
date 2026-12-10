#!/usr/bin/env bash
# Server for the StoryBridge YouTube extension (extension/ in this folder; install it in Chrome on your own computer).
#   bash b70/ext.sh
# Then in the extension's settings, server address = your Jupyter address with /lab... replaced by /proxy/8801/
# (if the extension cannot get through the Jupyter login: add ?token=<a JupyterHub API token> at the end).
# Stop with Ctrl+C. Analysed videos are cached in ~/StoryBridge/ext_cache/<video id>.json.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$MVP"
need_vlm
export STORYBRIDGE_YOLO=${STORYBRIDGE_YOLO:-$MODELS/yolo11n.pt} STORYBRIDGE_MODELS=$MODELS
echo "擴充功能的伺服器位址：<你的 Jupyter 網址，把 /lab 之後換成> /proxy/${EXT_PORT:-8801}/"
exec python pipeline/ext_server.py --port "${EXT_PORT:-8801}" --model "${STORYBRIDGE_VLM_MODEL:-$VLM_MODEL}"
