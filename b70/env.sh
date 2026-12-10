# Run once per login:   source ~/StoryBridge/StoryBridge_MVP/b70/env.sh
# Activates the Python environment, adds ~/bin (ffmpeg) and ~/.deno/bin to PATH, loads the model-server
# settings saved by "vlm.sh start", moves into StoryBridge_MVP/ and shows what is ready.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  echo "用 source 執行，設定才會留在目前的終端機：source ${BASH_SOURCE[0]}"; exit 1
fi
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$MVP"
echo "StoryBridge @ $MVP"
[ -n "${VIRTUAL_ENV:-}" ] && echo "  Python 環境  ok ($VIRTUAL_ENV)" || echo "  Python 環境  尚未建立 → bash b70/setup.sh"
command -v ffmpeg >/dev/null && echo "  ffmpeg      ok" || echo "  ffmpeg      缺少 → 見 b70/使用說明.md「ffmpeg」"
if vlm_ready; then echo "  模型服務     ok ($STORYBRIDGE_VLM_MODEL)"; else echo "  模型服務     未啟動 → bash b70/vlm.sh start"; fi
