<div align="center">

# 🎓 LectureLens

**把英文課堂錄影直接變成能拿來複習的逐頁 Obsidian 筆記：投影片原圖、老師紅筆批註、看圖重打 LaTeX、中文原話與影片時間戳一次到位。**  
*另附 100% 本機執行的即時雙語字幕（EN → 繁體中文）——不只學生上課，任何人開視訊會議（Zoom/Meet/Teams）、看發表會、追直播或日常看外語影片都能用，單張 8 GB 顯卡就能跑。*

[**English**](README.md) · [**繁體中文**](README.zh-TW.md) · [**一學期實測數據**](docs/RESULTS.md) · [**LLM 後端**](docs/LLM_BACKENDS.md) · [**系統架構**](docs/ARCHITECTURE.md)

[![Tests](https://img.shields.io/github/actions/workflow/status/wajason/lecture-lens/ci.yml?style=for-the-badge&label=CI)](https://github.com/wajason/lecture-lens/actions)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Local GPU](https://img.shields.io/badge/Local%20GPU-8GB%20VRAM-10b981?style=for-the-badge)](docs/RESULTS.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

<br />

<img src="docs/demo-real.png" alt="真實輸出：終端機紀錄與產生的筆記（一頁）" width="100%" />

<sub>真實、未修改的輸出，跑在一堂合成的示範課上（投影片與語音旁白由 <a href="demo/make_demo_lecture.py">demo/make_demo_lecture.py</a> 產生，所以不會露出任何真實課程）。左：兩個指令的終端機輸出；右：產生的筆記第 7 頁，用 KaTeX 渲染（<a href="demo/render_screenshot.py">demo/render_screenshot.py</a>）。Claude Sonnet，2 次呼叫、$0.23、2.1 分鐘。</sub>

</div>

---

## ⚡ 為什麼不直接用「Whisper ＋ ChatGPT 摘要」？

市面上的課堂工具多半只把語音轉成逐字稿丟去摘要，徹底丟掉了課堂骨架——**投影片**。LectureLens 以每一頁 PDF 為核心錨點：

| 痛點 | 一般逐字稿摘要工具 | 🔥 LectureLens |
| :--- | :--- | :--- |
| **投影片對齊** | 靠文字猜主題，順序常錯亂 | **ORB + RANSAC 視覺對齊**精準配對錄影與 PDF 頁碼（自動群組動畫頁、偵測回頭講上週講義） |
| **老師紅筆畫重點** | 純音訊完全看不到板書 | 自動偵測**紅筆手繪批註畫面**（`*_ink.jpg`），直接嵌在對應頁碼下 |
| **數學公式與推導** | 語音辨識聽不懂公式，符號全毀 | Vision LLM **直接看投影片圖重打 LaTeX** ＋ 自動合約檢查器驗證 `$` 平衡與無漏頁 |
| **台灣課堂中英夾雜** | 老師切中文講難點時被硬翻爛英文 | **28 秒語種機率偵測**自動切中文辨識，轉台灣繁體並**保留原話引用** |
| **下課關電腦無人值守** | 撞額度或斷線直接失敗重來 | 內容雜湊快取、等 YouTube 處理完再寫、重開機自動續寫、每講預算上限與額度恢復續跑 |

---

## 🧩 處理流程一覽

```mermaid
flowchart LR
    A["🎥 課堂錄影 ＋ 📄 投影片 PDF"] --> B["⚡ Whisper large-v3<br/>(中英夾雜自動偵測)"]
    A --> C["👁️ ORB + RANSAC<br/>投影片與紅筆批註偵測"]
    B --> D["🤖 任選 Vision LLM<br/>(Claude / GPT / Gemini / Ollama)"]
    C --> D
    D --> E["✅ 合約自動檢查<br/>(無漏頁 · LaTeX · 繁中)"]
    E --> F["📓 逐頁對齊<br/>Obsidian 筆記"]
```

---

## 🚀 快速開始（Windows 10/11 · Python 3.10+）

```bash
git clone https://github.com/wajason/lecture-lens.git && cd lecture-lens
pip install -r requirements.txt
copy profiles.example.json profiles.json   # 設定課程、投影片資料夾與上課時段
ollama pull qwen3.5:4b                     # 即時翻譯用的本機輕量模型
```

- **上課開即時雙語字幕** *(關閉視窗後自動在背景寫筆記)*：
  ```bash
  python live_caption.py --slides "Lecture 3 - Optimization.pdf"
  ```
- **下課用錄影＋PDF 產出逐頁筆記**：
  ```bash
  python lecture_video.py --date 2026-12-01 --slides "Lecture 3.pdf" --url https://youtube.com/watch?v=...
  python course_notes.py  --date 2026-12-01 --slides "Lecture 3.pdf" --auto
  ```
  <sub>預設使用 `claude-cli`（直接吃 Claude Pro/Max 訂閱額度免 API 帳單），亦支援 `--provider ollama`（\$0 全離線）、`--provider gemini`（已實際對 Google AI Studio 完成文字與投影片看圖實測），以及 `--provider chatgpt`（共用已驗證的 OpenAI 相容路徑，尚未實際打過 OpenAI 伺服器，詳見 [LLM 後端](docs/LLM_BACKENDS.md)）。將 `faster-whisper-large-v3` 與 `large-v3-turbo` 放進 `models/`（未放會自動降級 `small`）。</sub>

**用自己錄的影片**（不是 YouTube）：`python lecture_video.py --date 2026-12-01 --slides "Lecture 3.pdf" --file lecture3.mp4`

**自己重現上面那張截圖**（Windows；先產生合成示範課，再用真實流程跑）：

```bash
python demo/make_demo_lecture.py
python lecture_video.py --date 2026-12-01 --slides "demo/out/Lecture 3 - Gradient Descent.pdf" --file demo/out/demo_lecture.mp4
python course_notes.py  --date 2026-12-01 --slides "demo/out/Lecture 3 - Gradient Descent.pdf" --auto
```

---

## 📊 一學期 13 週實戰數據

> **9.4 倍即時速**（2 小時 56 分課 18.8 分精轉完） · **\$2.46／堂**（Claude Sonnet，Ollama **\$0**） · 兩堂真實課堂重放，清理＋該課錯字表後 **已知錯字 0 殘留** · 字幕斷句截斷率 **17% → 1.4%**。

<details>
<summary><b>📈 展開完整實測數據與三模型比較（Opus / Sonnet / Haiku）</b></summary>

| 項目（8 GB 筆電顯卡） | 實測數據 |
| :--- | :--- |
| 離線精轉速度（`Whisper large-v3`） | **7.8×～13.6× 即時速**（2h 56m 錄影 18.8 分鐘 = 9.4×） |
| 視覺投影片對齊（`ORB + RANSAC`） | 每講 **47%～78%** 畫面直接命中，其餘繼承前頁 |
| 每講產出規模（3 小時課） | **68～128 頁全附圖** · **117～263 個獨立公式** · 14～33 萬字 |
| 每講成本（定價折合） | Opus `$6.8–7.8` · **Sonnet `$2.46`（預設）** · 本機 Ollama **`$0`** |

**相同 10 頁高密度數學投影片之三模型表現**（完整報告見 [docs/RESULTS.md](docs/RESULTS.md)）：

| 模型 | 總字元數 | 獨立公式數 | 補充推導／範例 | 成本 |
| :--- | :---: | :---: | :---: | :---: |
| Claude Opus (high) | 15,485 | 13 | 20 | `$0.50` |
| Claude Sonnet (high) | 9,560 | 11 | 14 | `$0.10` |
| Claude Haiku (high) | 9,288 | 8 | 18 | `$0.02` |

</details>

<details>
<summary><b>🤖 支援的 LLM 後端與「不只上課」多情境範本</b></summary>

- **支援後端**（詳見 [docs/LLM_BACKENDS.md](docs/LLM_BACKENDS.md)）：`claude-cli`（訂閱制）、`anthropic`、`chatgpt`、`gemini`、`openrouter`、`groq`、`deepseek`、`ollama`、`lmstudio`。
- **多情境範本（`profiles.json`）**：內建 **發表會**（NVIDIA GTC / Apple）、**新聞記者會**、**大學課程**、**直播與 Podcast** 四種專屬術語與翻譯語氣。

</details>

<details>
<summary><b>🔒 隱私設計與目前限制</b></summary>

- **本機優先**：錄音、逐字稿、截圖與筆記全留在本機硬碟；前景切到聊天／郵件視窗會自動跳過截圖；使用 `ollama`／`lmstudio` 時完全不上網。
- **目前限制**：即時字幕採 Windows WASAPI loopback＋Tk（離線寫筆記流程為純 Python）；字幕預設翻成繁體中文；對頁需錄影中能看見投影片。

</details>

---

## 🗺️ Roadmap 與參與貢獻

- [ ] **無 PDF 關鍵影格模式（Keyframe-as-Slide）** *(針對沒有公開投影片的 YouTube 演講、發表會自動抽關鍵畫面當投影片)*
- [ ] **macOS / Linux 即時系統音訊擷取**
- [ ] **更多即時字幕目標語系** *(日文／韓文等)*

歡迎發 Issue 與 PR！送 PR 前請先執行 `python tests/test_public.py`。

## 📈 Star History

<a href="https://star-history.com/#wajason/lecture-lens&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=wajason/lecture-lens&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=wajason/lecture-lens&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=wajason/lecture-lens&type=Date" />
 </picture>
</a>

## 📄 授權條款

[MIT License](LICENSE) · Whisper、Ollama 與第三方雲端模型仍依各自條款授權。
