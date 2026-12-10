# StoryBridge

AI audio description for YouTube films: spoken descriptions of what is on screen, placed in the gaps between the
dialogue, in English or Chinese (Taiwan). An AI first draft that a describer can correct line by line.

StoryBridge 為 YouTube 影片產生口述影像：在對白空檔用語音描述畫面，中文或英文。AI 先寫初稿，口述影像員可以逐句修改。

## Parts
| Folder | What it is |
|---|---|
| `extension/` | Chrome extension (Manifest V3). Prepares the film from the viewer's own player (nothing is downloaded), speaks the lines, line editor. |
| `pipeline/` | The server (`ext_server.py`): pictures and sound → descriptions, character names, placement in the gaps, Chinese translation, cache. |
| `phone/` | Pages for hearing the descriptions on a phone paired with the computer. |
| `b70/` | Set-up and start scripts for a server with Intel Arc Pro B70 GPUs (vLLM, Qwen3.5). |

## Server (Intel Arc Pro B70)
```bash
bash b70/setup.sh                       # once: Python environment, packages, models
bash b70/start.sh 27b                   # model server + StoryBridge server (8b | 9b | 27b | 35b)
bash b70/start.sh status                # what is running
```

## Extension
1. `chrome://extensions` → Developer mode → Load unpacked → the `extension` folder.
2. StoryBridge icon → Server address → Save and test the server.
3. On a YouTube video: **Start audio description**. Allow sharing this tab when Chrome asks: preparing then goes
   on while the tab is in the background.

See `extension/README.md` for details (中文).
