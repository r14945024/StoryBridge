#!/usr/bin/env bash
# What runs on the Intel GPU and how much faster it is than the CPU (a minute or two):
#   bash b70/gpu_check.sh [video.mp4]
# Without a video it uses a test film from runs_video/ if there is one, else random pictures.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$MVP"
V=${1:-$(ls "$RUNS_VIDEO"/*/clip.mp4 2>/dev/null | head -1 || true)}
python pipeline/accel_check.py ${V:+"$V"}
echo
echo "If OpenVINO lists no GPU: the GPU's user-space runtime (Intel compute runtime / Level Zero) is missing on this"
echo "machine (the vLLM container has its own). Everything keeps working on the CPU meanwhile."
