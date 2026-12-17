# StoryBridge

AI audio description for YouTube films: spoken descriptions of what is on screen, placed in the gaps between the
dialogue, in English or Chinese (Taiwan). An AI first draft that a describer can correct line by line; the corrected
version is kept on the server (an AD wiki) for every later viewer.

StoryBridge 為 YouTube 影片產生**口述影像**：在對白空檔用語音描述畫面，中文（台灣）或英文。
它是**口述影像員的 AI 初稿助手**：AI 先寫好對準時間的初稿，口述影像員逐句修改；改好的版本存在伺服器上（口述影像 wiki），之後的觀眾都能直接使用。

**完整的架構與技術細節：[ARCHITECTURE.md](ARCHITECTURE.md)**（處理流程、查核規則、排程、硬體整合、安全設計）。

---

## 硬體整合：兩張 Intel Arc Pro B70

| 工作 | 模型 | 執行位置 |
|---|---|---|
| 看畫面寫句子、查核、劇情、人名、翻譯、問答 | Qwen3.5-27B-FP8 | vLLM（Intel XPU 映像 `vllm/vllm-openai-xpu`），**兩張 B70 tensor parallel**（`--tensor-parallel-size 2`） |
| 物件查核 | YOLO11n | OpenVINO，B70：每張 20.7 → 3.9 ms（**快 5.3 倍**） |
| 判斷聲音裡有沒有真的字 | distil-whisper large-v3 | OpenVINO GenAI，B70 |
| 聲紋（誰在說話） | WeSpeaker ResNet34-LM | OpenVINO，B70：每句 5.0 → 2.2 ms（**快 2.3 倍**），結果和 CPU 相同 |
| 臉部偵測與辨識 | YuNet + SFace | OpenCV DNN，CPU（B70 的 Xe2 不支援 OpenCV OpenCL DNN 需要的 subgroup 8） |
| 語音偵測 | silero VAD | CPU（32 ms 的小片段逐段處理，搬到 GPU 反而更慢） |

小模型的數字是 `bash b70/gpu_check.sh` 的實測：同一份輸入在 CPU 和 B70 各跑一次，比較速度和結果。

模型可以換：`bash b70/start.sh 8b | 9b | 27b | 35b`。27B 和 35B-A3B 用兩張卡，9B 和 8B 用一張卡。

實測：一部 27 分鐘、184 個鏡頭的劇情短片，在兩張 B70 上約 **55 分鐘**完成初稿，共 186 句口述，其中 77 句排進對白空檔。準備好的影片會存起來，之後的觀眾不需要再用到 GPU。

---

## 專案結構

| 資料夾 | 內容 |
|---|---|
| `extension/` | Chrome 擴充功能（Manifest V3）：從觀眾自己的播放器擷取畫面與聲音（不下載影片）、播放口述、編輯介面、問答 |
| `pipeline/` | 伺服器（`ext_server.py`）：畫面與聲音 → 描述、查核、人名、排進空檔、中文翻譯、快取、口述影像 wiki |
| `phone/` | 配對手機的頁面：片子的聲音留在電腦，口述從手機耳機播出 |
| `b70/` | Intel Arc Pro B70 伺服器的安裝、啟動、檢查腳本 |

---

## 伺服器安裝（Linux，兩張 Intel Arc Pro B70）

**需要**：Intel GPU 驅動、Docker（vLLM 跑在容器裡）、Python 3.11、ffmpeg、網路（第一次下載模型；語音用 edge-tts）。

```bash
bash b70/setup.sh          # 一次：Python 環境、套件、臉部與 YOLO 模型
bash b70/gpu_setup.sh      # 一次（約 10 分鐘）：YOLO、Whisper 匯出成 OpenVINO，下載聲紋模型
bash b70/check.sh          # 檢查是否都裝好（缺什麼會寫出怎麼補）
bash b70/start.sh 27b      # 啟動模型伺服器 + StoryBridge 伺服器（第一次要下載模型並編譯，10–20 分鐘）
```

### 檢查硬體與運作狀態

```bash
bash b70/start.sh status   # 哪些服務在跑
bash b70/gpu_check.sh      # 每個小模型在 B70 上和 CPU 上各跑一次：跑在哪裡、快多少、結果是否相同
bash b70/show.sh           # 即時檢視：兩張卡的使用狀況、模型伺服器的請求與 token 速度、StoryBridge 的處理紀錄
bash b70/vlm.sh logs       # 模型伺服器的紀錄
```

### ffmpeg

```bash
sudo apt install -y ffmpeg
```

沒有 sudo 權限時，裝到 `~/bin`（`b70/env.sh` 會自動加進路徑）：

```bash
mkdir -p ~/bin && curl -L https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz | tar xJ -C /tmp && cp /tmp/ffmpeg-*-static/ff{mpeg,probe} ~/bin/
```

---

## 擴充功能

1. 在 Chrome 打開 `chrome://extensions`，開啟「開發人員模式」，點「載入未封裝項目」，選 `extension` 資料夾。
2. 點 StoryBridge 圖示，在 Server address 填伺服器位址：Jupyter 網址把 `/lab` 之後的部分換成 `/proxy/8801/`。按 **Save and test the server**，看到 `Connected` 就完成了。
3. 在 YouTube 影片下方的 StoryBridge 面板按 **Start audio description**。Chrome 詢問時，允許分享這個分頁，準備工作就能在背景進行。

更多操作說明（快捷鍵、手機配對、語音）見 [`extension/README.md`](extension/README.md)。

---

## 安全

- 所有服務（`ext_server.py`、`live_server.py`、vLLM）**只在本機 `127.0.0.1` 監聽**，外部只能透過需要平台登入的 Jupyter proxy 連進來。伺服器本身沒有密碼：**不要直接開放連接埠，也不要用公開的 tunnel**。
- 不下載影片檔；畫面與聲音只在伺服器上分析。
- 細節見 [ARCHITECTURE.md 第 9 節](ARCHITECTURE.md#9-安全與隱私)。
