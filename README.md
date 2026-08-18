# 急診主訴整理系統

本系統用於將急診問診音訊整理成結構化主訴。使用者可以在網頁中即時收音或上傳音檔，系統會自動產生逐字稿、說話者分離結果、中文主訴，並可選擇是否產生英文翻譯。

## 使用 Docker Compose 啟動

Docker 版本會啟動兩個服務：FastAPI／Whisper／pyannote 應用程式，以及
官方 CUDA 版 llama.cpp server。主機需先安裝 Docker、Compose、NVIDIA
driver 與 NVIDIA Container Toolkit，且 `nvidia-smi` 和容器 GPU 存取需正常。

先建立 Docker 專用設定：

```bash
cp docker.env.example .env
```

編輯 `.env`，將以下兩項改成主機上的「絕對路徑」：

```dotenv
WHISPER_MODEL_PATH=/absolute/path/to/ggml-run9-medium-f16.bin
MODEL_PATH=/absolute/path/to/model-q4_k_m.gguf
```

pyannote 第一次下載模型時，可能需要先在 Hugging Face 接受模型條款並設定
`HF_TOKEN`。模型快取、上傳內容與處理結果都存在 Docker volume，不會包入
image，也不會在重建容器時消失。

建置並啟動：

```bash
docker compose up --build -d
docker compose logs -f
```

服務啟動後開啟 `http://localhost:8000`，或確認健康狀態：

```bash
curl http://localhost:8000/api/health
```

停止服務：

```bash
docker compose down
```

若要連資料 volume 一併刪除（會刪除上傳、結果與 Hugging Face 快取），才使用：

```bash
docker compose down -v
```

## 系統流程

```text
即時收音 / 音檔上傳
  -> ffmpeg 轉成 16 kHz mono wav
  -> whisper.cpp 產生中文逐字稿
  -> pyannote 進行說話者分離
  -> 合併成對話格式
  -> llama.cpp server 生成中文急診主訴
  -> 可選：生成英文主訴翻譯
```

## 系統架構圖

```mermaid
flowchart TD
    A[使用者瀏覽器] --> B[網頁介面<br/>HTML / CSS / JavaScript]

    B --> C1[即時收音<br/>MediaRecorder / getUserMedia]
    B --> C2[音檔上傳<br/>wav / mp3 / m4a / flac / webm / ogg]

    C1 --> D[FastAPI 後端<br/>app.py]
    C2 --> D

    D --> E[儲存原始音檔<br/>data/uploads/job_id/]

    D --> F[音訊前處理<br/>ffmpeg]
    F --> G[16 kHz mono wav]

    G --> H[Whisper ASR<br/>whisper.cpp / whisper-cli]
    H --> I[微調後 Whisper ggml 模型<br/>ggml-run9-medium-f16.bin]
    H --> J[逐字稿 JSON]

    G --> K[說話者分離<br/>pyannote.audio]
    K --> L[diarization JSON]

    J --> M[合併逐字稿與說話者<br/>audio_pipeline.py]
    L --> M

    M --> N[對話文字<br/>dialogue.txt / merged.json]

    N --> O[主訴生成 API<br/>FastAPI 呼叫 llama.cpp server]

    O --> P[llama.cpp server<br/>llama-server]
    P --> Q[量化 GGUF LLM<br/>Q4_K_M gguf]

    P --> R[中文急診主訴]

    R --> S{是否開啟<br/>Generate English Translation}
    S -->|否| T[回傳中文主訴]
    S -->|是| U[英文翻譯生成<br/>llama.cpp server]
    U --> V[英文主訴]

    T --> W[網頁顯示結果]
    V --> W

    M --> X[儲存處理結果<br/>data/results/job_id/]
    R --> X
    V --> X
```

## 主要功能

- 即時收音：在瀏覽器按 `Start Recording` 開始錄音，按 `Stop and Process` 後自動處理。
- 音檔上傳：支援 `.wav`、`.mp3`、`.m4a`、`.flac`、`.webm`、`.ogg`。
- 進度顯示：顯示收音中、音檔送出中、逐字稿與說話者辨識中、主訴生成中、完成。
- 中文主訴生成：輸出一行精簡急診主訴。
- 英文翻譯開關：`Generate English Translation` 預設關閉；開啟後才會多呼叫一次模型產生英文翻譯。
- API 支援：可直接用 API 送入逐字稿或音檔。

## 專案結構

```text
er_cc_system/
├── app.py                  # FastAPI 後端與 API
├── audio_pipeline.py       # 音訊前處理、whisper.cpp、pyannote 流程
├── static/
│   ├── index.html          # 網頁介面
│   ├── app.js              # 前端錄音、上傳、進度條邏輯
│   └── styles.css          # 網頁樣式
├── start_app.sh            # 啟動 FastAPI 網頁系統
├── start_llama_server.sh   # 啟動 llama.cpp 模型服務
├── requirements.txt        # API 基本依賴
├── requirements-asr.txt    # ASR / diarization 依賴
└── config.example.env      # 環境變數範例
```

## 使用套件與工具

### Python 套件

| 套件 | 用途 | 安裝來源 |
| --- | --- | --- |
| `fastapi` | 建立後端 API 與網頁服務 | `requirements.txt` |
| `uvicorn[standard]` | 啟動 ASGI server | `requirements.txt` |
| `httpx` | 後端呼叫 llama.cpp server | `requirements.txt` |
| `pydantic` | API request / response 資料驗證 | `requirements.txt` |
| `torch` | pyannote 說話者分離需要的深度學習框架 | `requirements-asr.txt` |
| `pyannote.audio` | 說話者分離 diarization | `requirements-asr.txt` |

### 外部工具與模型

| 工具 / 模型 | 用途 | 專案設定 |
| --- | --- | --- |
| `ffmpeg` | 將上傳或錄音音檔轉成 `16 kHz mono wav` | 系統套件 |
| `whisper.cpp` / `whisper-cli` | 中文語音辨識，產生逐字稿 | `WHISPER_CPP_BIN` |
| Whisper ggml 模型 | whisper.cpp 使用的 ASR 模型 | `WHISPER_MODEL_PATH` |
| `pyannote/speaker-diarization-community-1` | 說話者分離模型 | `PYANNOTE_MODEL` |
| `llama.cpp server` / `llama-server` | 載入 GGUF LLM 並提供 `/completion` API | `start_llama_server.sh` |
| GGUF LLM 模型 | 產生中文主訴與可選英文翻譯 | `MODEL_PATH` |

### 前端使用的瀏覽器功能

| 技術 | 用途 |
| --- | --- |
| HTML / CSS / JavaScript | 網頁介面、進度條與互動控制 |
| `MediaRecorder` | 瀏覽器即時錄音 |
| `getUserMedia` | 取得麥克風權限與音訊串流 |
| `fetch` | 將音檔送到 FastAPI API |

## 建置與安裝

### 1. 安裝系統工具

建議先安裝基本建置工具與 `ffmpeg`：

```bash
sudo apt update
sudo apt install -y build-essential cmake git ffmpeg
```

如果要用 CUDA 加速 llama.cpp，還需要安裝 NVIDIA driver 與 CUDA，並確認：

```bash
nvidia-smi
```

### 2. 建立 Python 環境

```bash
cd /home/ct/碩論/er_cc_system
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 3. 安裝音訊處理依賴

如果要使用即時收音或音檔上傳，需要安裝 ASR / diarization 依賴：

```bash
.venv/bin/python -m pip install -r requirements-asr.txt
```

### 4. 建置 whisper.cpp

目前專案已經有建好的執行檔：

```text
/home/ct/碩論/er_cc_system/whisper.cpp-src/build/bin/whisper-cli
```

如果需要重新建置，可使用：

```bash
cd /home/ct/碩論/er_cc_system
cmake -S whisper.cpp-src -B whisper.cpp-src/build -DCMAKE_BUILD_TYPE=Release
cmake --build whisper.cpp-src/build -j --config Release
```

建置完成後確認：

```bash
./whisper.cpp-src/build/bin/whisper-cli -h
```

### 5. 建置 llama.cpp server

目前專案已經有建好的 CUDA 版 `llama-server`：

```text
/home/ct/碩論/er_cc_system/llama.cpp-cuda-build/bin/llama-server
```

目前這個 build 目錄的來源是：

```text
/home/ct/.unsloth/llama.cpp
```

目前 build 設定重點：

```text
CMAKE_BUILD_TYPE=Release
GGML_CUDA=ON
CMAKE_CUDA_ARCHITECTURES=89
LLAMA_BUILD_SERVER=ON
```

如果需要重新建置，可使用：

```bash
cd /home/ct/碩論/er_cc_system
cmake -S /home/ct/.unsloth/llama.cpp \
  -B llama.cpp-cuda-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DLLAMA_BUILD_SERVER=ON
cmake --build llama.cpp-cuda-build -j --config Release
```

建置完成後確認：

```bash
./llama.cpp-cuda-build/bin/llama-server --help
```

若沒有 CUDA 或只想用 CPU 測試，可以改用：

```bash
cmake -S /home/ct/.unsloth/llama.cpp \
  -B llama.cpp-cpu-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF \
  -DLLAMA_BUILD_SERVER=ON
cmake --build llama.cpp-cpu-build -j --config Release
```

CPU build 完成後，需把 `start_llama_server.sh` 或 `.env` 中的 `LLAMA_CPP_DIR` 指到 CPU build 的 `bin` 目錄。

### 6. 準備模型檔

本系統需要兩個模型：

1. Whisper ggml 模型：供 `whisper-cli` 做語音辨識。
2. GGUF LLM 模型：供 `llama-server` 做主訴生成與英文翻譯。

目前 README 範例使用：

```text
WHISPER_MODEL_PATH=/home/ct/碩論/Whisper/run9_ggml/ggml-run9-medium-f16.bin
MODEL_PATH=/home/ct/碩論/Pt2/gemma4_e2b_trained_stage2_gguf_notebook/gemma4-stage2-notebook-q4_k_m.gguf
```

請確認這兩個檔案實際存在。

### 7. 設定 `.env`

第一次使用可以從範例檔複製：

```bash
cp config.example.env .env
```

重要設定如下：

```text
LLAMA_SERVER_URL=http://127.0.0.1:8081
APP_HOST=127.0.0.1
APP_PORT=8000

WHISPER_CPP_BIN=/path/to/whisper-cli
WHISPER_MODEL_PATH=/home/ct/碩論/Whisper/run9_ggml/ggml-run9-medium-f16.bin
PYANNOTE_MODEL=pyannote/speaker-diarization-community-1

TEMPERATURE=0
TOP_P=0.9
REPEAT_PENALTY=1.1
MAX_TOKENS=120
```

如果 whisper.cpp 的執行檔是舊版 `main`，請把 `WHISPER_CPP_BIN` 改成該執行檔完整路徑。

`pyannote/speaker-diarization-community-1` 可能需要 Hugging Face 權限。若遇到下載或授權錯誤，先執行：

```bash
huggingface-cli login
```

## 啟動系統

系統需要開兩個終端機。

### 終端機 1：啟動 LLM 模型服務

```bash
cd /home/ct/碩論/er_cc_system
bash start_llama_server.sh
```

預設模型路徑：

```text
/home/ct/碩論/Pt2/gemma4_e2b_trained_stage2_gguf_notebook/gemma4-stage2-notebook-q4_k_m.gguf
```

若要改模型，可在 `.env` 或執行前設定 `MODEL_PATH`。

### 終端機 2：啟動網頁與 API

```bash
cd /home/ct/碩論/er_cc_system
bash start_app.sh
```

開啟瀏覽器：

```text
http://127.0.0.1:8000
```

## 網頁使用方式

### 即時收音

1. 按 `Start Recording`。
2. 允許瀏覽器使用麥克風。
3. 講完後按 `Stop and Process`。
4. 等待進度條跑完。
5. 右側會顯示中文主訴、英文翻譯欄位、逐字稿與 raw output。

### 上傳音檔

1. 在 `Audio File` 選擇音檔。
2. 視需要調整 `temperature`、`top_p`、`repeat_penalty`、`max_tokens`。
3. 按 `Generate Chief Complaint from Audio`。
4. 等待系統完成處理。

### 英文翻譯

`Generate English Translation` 預設關閉。關閉時會跳過英文翻譯，可縮短處理時間；開啟時會在中文主訴完成後再產生英文翻譯。

## API 使用

### 健康檢查

```bash
curl http://127.0.0.1:8000/api/health
```

回傳會包含 FastAPI 狀態、llama.cpp server URL、llama.cpp server 狀態碼。

### 逐字稿產生主訴

```bash
curl -X POST http://127.0.0.1:8000/api/chief-complaint \
  -H 'Content-Type: application/json' \
  -d '{
    "dialogue": "醫師：今天哪裡不舒服？\n病人：我肚子痛三天，今天更痛。",
    "temperature": 0,
    "top_p": 0.9,
    "repeat_penalty": 1.1,
    "max_tokens": 120,
    "generate_translation": false
  }'
```

若需要英文翻譯，將 `generate_translation` 改成 `true`。

### 音檔產生逐字稿與主訴

```bash
curl -X POST 'http://127.0.0.1:8000/api/process-audio?generate_translation=false' \
  -H 'Content-Type: audio/wav' \
  -H 'X-Filename: audio.wav' \
  --data-binary '@/path/to/audio.wav'
```

可調整參數：

```bash
curl -X POST 'http://127.0.0.1:8000/api/process-audio?temperature=0&top_p=0.9&repeat_penalty=1.1&max_tokens=120&generate_translation=true' \
  -H 'Content-Type: audio/wav' \
  -H 'X-Filename: audio.wav' \
  --data-binary '@/path/to/audio.wav'
```

## 輸出結果

音檔流程會將結果存到：

```text
data/results/<job_id>/
```

包含：

- `*_whisper.json`：whisper.cpp 逐字稿 segments。
- `*_diarization.json`：pyannote 說話者分離結果。
- `*_merged.json`：逐字稿與說話者合併結果。
- `*_dialogue.txt`：合併後的對話文字。
- `_prepared_audio/`：轉換後的 16 kHz mono wav。

上傳原始音檔會存到：

```text
data/uploads/<job_id>/
```

## 參數說明

| 參數 | 預設值 | 說明 |
| --- | --- | --- |
| `temperature` | `0` | 生成隨機度。主訴整理建議保持低值。 |
| `top_p` | `0.9` | nucleus sampling 參數。 |
| `repeat_penalty` | `1.1` | 降低重複輸出的機率。 |
| `max_tokens` | `120` | 主訴生成最大 token 數。若想加速可降到 `60`。 |
| `generate_translation` | `false` | 是否產生英文翻譯。 |

## 常見問題

### 網頁顯示 Model service offline

請確認終端機 1 的 llama.cpp server 已啟動：

```bash
bash start_llama_server.sh
```

也可以檢查：

```bash
curl http://127.0.0.1:8081/health
```

### 顯示 No usable GPU detected

`start_llama_server.sh` 預設要求 GPU。請先確認 NVIDIA 驅動或 CUDA：

```bash
nvidia-smi
```

若只是要測試 CPU，可暫時設定：

```bash
REQUIRE_GPU=0 GPU_LAYERS=0 bash start_llama_server.sh
```

### 麥克風不能使用

請確認使用的是支援錄音的瀏覽器，並允許網站使用麥克風。建議使用 Chrome 或 Edge。若瀏覽器快取舊版前端，可按 `Ctrl + F5` 強制重新整理。

### 音檔處理失敗

請確認：

- `ffmpeg` 已安裝。
- `WHISPER_CPP_BIN` 指向正確的 `whisper-cli` 或 `main`。
- `WHISPER_MODEL_PATH` 指向存在的 ggml Whisper 模型。
- 已安裝 `requirements-asr.txt`。
- pyannote 模型已授權並完成 Hugging Face 登入。

## 效能建議

- 不需要英文時，保持 `Generate English Translation` 關閉，可少一次 LLM 呼叫。
- 縮短錄音長度可明顯降低 Whisper 與 pyannote 時間。
- 若要更快，可考慮使用較小或量化的 Whisper 模型。
- 若主訴通常很短，可把 `MAX_TOKENS` 從 `120` 降到 `60`。
