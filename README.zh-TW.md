# LectureLens

**把一堂英文課變成真的能拿來讀的筆記：每一頁投影片、老師對那一頁講了什麼、數學照投影片重打成 LaTeX，還有跳回錄影那一刻的時間連結。**
另外附即時雙語字幕（英文 → 繁體中文），全部在自己的顯卡上跑。

[English](README.md) · [實測數據](docs/RESULTS.md) · [選擇 LLM](docs/LLM_BACKENDS.md) · [架構](docs/ARCHITECTURE.md)

一整個學期實際使用驗證：英文授課的研究所工程課，13 週、每週約 3 小時（2026 年 9 月到 12 月），一台 8 GB 顯卡的筆電。

## 功能

| | |
|---|---|
| **即時字幕** | 錄電腦正在播的聲音（YouTube、Zoom/Meet/Teams、直播），顯示英文＋繁中字幕。Whisper large-v3-turbo＋本機 LLM，不上雲、不限時數。存下有時間戳的逐字稿與換頁截圖。 |
| **課堂錄影 → 讀書筆記** | 下課後用 Whisper large-v3 重新精轉錄影，把每一張錄影畫面對到正在播的那一頁 PDF，再交給 LLM 逐頁寫筆記：每頁的投影片圖、每個式子、老師對那一頁實際講的話。 |
| **任何 LLM** | Claude 訂閱（Claude Code CLI）、Claude API、ChatGPT／OpenAI API、Google Gemini、OpenRouter、LM Studio，或完全本機的 Ollama。 |

## 不只上課

每種內容有自己的術語、翻譯語氣與筆記範本（`profiles.json` 的「情境」）：

| 情境 | 例如 | 差別 |
|---|---|---|
| 發表會 | NVIDIA GTC、Apple 發表會、Computex | 產品名、型號、規格數字保留原文；筆記列出產品、規格、價格、上市時間 |
| 新聞／官方談話 | 記者會、央行說明會、政治人物演說 | 正式新聞用語；人名、機構、數字精確；筆記列出重點發言、數字、引述 |
| 課程／研討會演講 | 大學課、有公開投影片的演講 | 逐頁對齊的完整筆記（見下） |
| 典禮、直播、一般影片 | 頒獎典禮、Twitch／YouTube 直播、Podcast | 自然或口語 |

即時字幕與依情境整理的摘要，現在每一種都能用。逐頁對齊的完整筆記需要投影片 PDF；用影片自己的關鍵畫面當「投影片」的模式（給沒有 PDF 的發表會與演講）是下一個要做的功能。

## 跟其他工具不一樣的地方

一般的課堂工具是「轉文字再摘要」，丟掉了一堂課真正的骨架：投影片。LectureLens 以投影片為中心：

1. **用畫面對投影片，不是猜文字。** 錄影每一格用 ORB 特徵＋RANSAC 對到 PDF 的頁，老師的話就落在他講的那一頁下面。也處理三種容易出錯的情況：
   - **動畫頁**（演算法一步一步出現的 20 頁幾乎一樣的投影片）分成一組；
   - **老師回頭講上週的投影片**：對不到今天 PDF 的畫面拿同資料夾其他講的 PDF 比對，另開一節「回顧 Lecture K」並在那講的筆記加回連結；
   - **老師用紅筆畫重點**的畫面會被抓出來，放在那一頁下面。
2. **中英夾雜。** 台灣很多老師用英文上課、講到難的地方換中文。每段先判斷中／英，中文就用中文辨識（不會被硬轉成英文）、轉台灣繁體，在筆記裡保留原話。
3. **寫作規範＋自動檢查。** 每頁一定有圖、式子照投影片圖重打（語音辨識聽不出數學）、推導一步一步並標示是補充、老師口述與投影片內容分開標示。檢查不過（缺頁、`$` 不成對、出現簡體、標題格式錯）就重寫或由程式補上。
4. **為「下課就關電腦」設計。** 關掉字幕視窗筆記就在背景寫；等 YouTube 把錄影處理完才寫（不會寫兩次）；重開機也會接著寫；每節依內容雜湊快取；每講有預算上限；撞到每週額度就先交出寫好的部分，重置後自動續寫。
5. **有實測數據**，包括每種 LLM 一講要花多少，見 [docs/RESULTS.md](docs/RESULTS.md)。
6. **本機優先。** 字幕、轉錄、對齊、備案筆記都離線；只有「寫筆記」這一步會用雲端 LLM，而且是你選的。

## 一學期的實測

| | |
|---|---|
| 錄影離線精轉速度（large-v3，8 GB 筆電顯卡） | 7.8～9.4 倍速（2 小時 56 分的課 18.8 分鐘） |
| 錄影畫面對到投影片 | 每講 47%～78% |
| 即時字幕譯文以「……」結尾 | 17% → 1.4% |
| 已知固定錯字（431 句、477 句真實課堂重放） | 剩 0 |
| 每講筆記 | 68～128 頁全附圖、117～263 個獨立公式、14～33 萬字 |
| 每講花費（Claude Code 訂閱，定價折合） | Opus $6.8～7.8 · **Sonnet（預設）$2.46** · 本機 Ollama $0 |

## 快速開始

Windows 10/11、Python 3.10+、NVIDIA 顯卡 8 GB 就夠（沒有顯卡也能跑，比較慢）。

```bash
git clone https://github.com/wajason/lecture-lens && cd lecture-lens
pip install -r requirements.txt
copy profiles.example.json profiles.json        # 改成你的課、投影片資料夾、上課時段
ollama pull qwen3.5:4b                          # 即時翻譯用的本機模型
python live_caption.py                          # 即時字幕；關窗就會產生筆記
python lecture_video.py --date 2026-12-01 --slides "Lecture 3 - xxx.pdf" --url https://www.youtube.com/watch?v=...
python course_notes.py  --date 2026-12-01 --slides "Lecture 3 - xxx.pdf" --auto                 # 預設 Claude Sonnet
python course_notes.py  --date 2026-12-01 --slides "Lecture 3 - xxx.pdf" --auto --provider gemini
python course_notes.py  --stop                  # 停掉背景筆記程式
```

Whisper 模型放在 `models/`（`faster-whisper-large-v3`、`faster-whisper-large-v3-turbo`），沒有就自動用 `small`。

## 隱私

- 錄音、逐字稿、截圖、筆記都只在你的硬碟；`profiles.json`、`transcripts/`、`models/` 不會進 git。
- 前景是聊天、郵件、通訊軟體視窗時不截圖。
- 用雲端 LLM 時，每一節的投影片圖與逐字稿會送到那家服務；用 `ollama`／`lmstudio` 則完全不離開電腦。

## 限制

- 即時字幕目前只支援 Windows（WASAPI loopback、Tk 視窗）；離線流程是一般 Python，但還沒在 macOS／Linux 測過。
- 字幕目標語言是繁體中文；其他語言要改提示詞。
- 錄影裡要看得到投影片才能對頁；只有老師鏡頭的影片會改用文字比對。
- 2～4B 的本機模型適合翻譯與短段落，寫不出完整嚴謹的筆記。

## 授權

MIT。Whisper 模型、Ollama 模型與雲端 LLM 依各自的授權與條款。
