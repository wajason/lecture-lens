<div align="center">

# 🎓 LectureLens

**Turn English lectures into slide-by-slide Obsidian study notes — with instructor explanations, red-ink annotations, re-typed LaTeX, and video timestamps.**  
*Plus 100% local real-time bilingual captions (EN → 繁體中文) for classes, remote meetings (Zoom/Meet/Teams), keynotes, livestreams, and everyday foreign-language videos — on one 8 GB GPU.*

[**English**](README.md) · [**繁體中文**](README.zh-TW.md) · [**Field Results**](docs/RESULTS.md) · [**LLM Backends**](docs/LLM_BACKENDS.md) · [**Architecture**](docs/ARCHITECTURE.md)

[![Tests](https://img.shields.io/github/actions/workflow/status/wajason/lecture-lens/ci.yml?style=for-the-badge&label=CI)](https://github.com/wajason/lecture-lens/actions)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Local GPU](https://img.shields.io/badge/Local%20GPU-8GB%20VRAM-10b981?style=for-the-badge)](docs/RESULTS.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

<br />

<img src="docs/demo-real.png" alt="Real output: console log and the generated note for one slide" width="100%" />

<sub>Real, unedited output on a synthetic demo lecture (slides + TTS narration made by <a href="demo/make_demo_lecture.py">demo/make_demo_lecture.py</a>, so no real course is shown). Left: console output of the two commands. Right: page 7 of the generated note, rendered with KaTeX (<a href="demo/render_screenshot.py">demo/render_screenshot.py</a>). The notes are written in Traditional Chinese, the tool's target language. Claude Sonnet, 2 calls, $0.23, 2.1 min.</sub>

</div>

---

## ⚡ Why Not Just "Whisper + ChatGPT"?

Most lecture tools dump a transcript into an LLM and lose the skeleton of the class: **the slides**. LectureLens is anchored to every PDF page.

| Pain Point | Naive Transcript Summarizer | 🔥 LectureLens |
| :--- | :--- | :--- |
| **Slide Alignment** | Guesses topics from text; drifts out of order | **ORB + RANSAC homography** matches video frames to exact PDF pages (handles animation builds & cross-week revisits) |
| **Instructor Pen Marks** | Invisible to audio-only pipelines | Automatically detects **red-ink pen annotation frames** (`*_ink.jpg`) and embeds them under the exact slide |
| **Math & Formulas** | ASR garbles equations (*"theta t plus one"*) | Vision LLM **re-types formulas directly from slide images** + automated contract checker verifies balanced LaTeX |
| **Code-Switching (EN/ZH)** | ASR forces Mandarin into broken English | **28 s window language detection** keeps Mandarin verbatim in Taiwan Traditional Chinese |
| **Unattended Reliability** | Crashes on rate limits or re-writes duplicates | Content-hash section cache, YouTube processing wait, reboot resume, budget cap & quota auto-resume |

---

## 🧩 Pipeline at a Glance

```mermaid
flowchart LR
    A["🎥 Lecture Video + 📄 Slide PDF"] --> B["⚡ Whisper large-v3<br/>(EN/ZH Code-Switch)"]
    A --> C["👁️ ORB + RANSAC<br/>Slide & Red-Ink Matcher"]
    B --> D["🤖 Any Vision LLM<br/>(Claude / GPT / Gemini / Ollama)"]
    C --> D
    D --> E["✅ Contract Verifier<br/>(Missing Slides · LaTeX · TW-ZH)"]
    E --> F["📓 Slide-by-Slide<br/>Obsidian Notes"]
```

---

## 🚀 Quick Start (Windows 10/11 · Python 3.10+)

```bash
git clone https://github.com/wajason/lecture-lens.git && cd lecture-lens
pip install -r requirements.txt
copy profiles.example.json profiles.json   # set course, slide folder & schedule
ollama pull qwen3.5:4b                     # local model for real-time captions
```

- **Live bilingual captions** *(closing the window auto-generates notes)*:
  ```bash
  python live_caption.py --slides "Lecture 3 - Optimization.pdf"
  ```
- **Slide-by-slide study notes from a recording** *(YouTube URL + Slide PDF)*:
  ```bash
  python lecture_video.py --date 2026-12-01 --slides "Lecture 3.pdf" --url https://youtube.com/watch?v=...
  python course_notes.py  --date 2026-12-01 --slides "Lecture 3.pdf" --auto
  ```
  <sub>Works with `claude-cli` (default, uses Claude subscription with no API bill), `--provider ollama` ($0 fully offline), `--provider gemini` (live-tested against Google AI Studio for text & slide images), or `--provider chatgpt` (shares the verified OpenAI-compatible path; not yet run against OpenAI's hosted server, see [LLM Backends](docs/LLM_BACKENDS.md)). Place `faster-whisper-large-v3` & `large-v3-turbo` in `models/` (falls back to `small` automatically).</sub>

**Your own recording** instead of YouTube: `python lecture_video.py --date 2026-12-01 --slides "Lecture 3.pdf" --file lecture3.mp4`

**Reproduce the screenshot above** (Windows; builds the synthetic lecture, then runs the real pipeline on it):

```bash
python demo/make_demo_lecture.py
python lecture_video.py --date 2026-12-01 --slides "demo/out/Lecture 3 - Gradient Descent.pdf" --file demo/out/demo_lecture.mp4
python course_notes.py  --date 2026-12-01 --slides "demo/out/Lecture 3 - Gradient Descent.pdf" --auto
```

---

## 📊 13-Week Field Benchmarks & Details

> **9.4× real-time** Whisper speed (2h 56m lecture in 18.8 min) · **$2.46 / 3h lecture** on Claude Sonnet (**$0** on Ollama) · **0** recurring ASR errors left after clean-up + the course's fix list (2 real-lecture replays) · **17% → 1.4%** mid-sentence caption truncation.

<details>
<summary><b>📈 Full 1-Semester Benchmarks & Model Comparison (Opus vs Sonnet vs Haiku)</b></summary>

| Metric (8 GB Laptop GPU) | Measured Result |
| :--- | :--- |
| Offline transcription (`Whisper large-v3`) | **7.8× – 13.6× real-time** (2h 56m in 18.8 min = 9.4×) |
| Visual slide alignment (`ORB + RANSAC`) | **47% – 78%** frames directly matched; unmatched inherit previous slide |
| Output per 3h lecture | **68–128 slides** embedded · **117–263 display equations** · 140k–330k chars |
| Cost per 3h lecture (list-price equiv.) | Opus `$6.8–7.8` · **Sonnet `$2.46` (default)** · Local Ollama **`$0`** |

**Identical 10 math-heavy slides across 3 models** (full breakdown in [docs/RESULTS.md](docs/RESULTS.md)):

| Model | Characters | Display Equations | Derivations / Examples | Cost |
| :--- | :---: | :---: | :---: | :---: |
| Claude Opus (high) | 15,485 | 13 | 20 | `$0.50` |
| Claude Sonnet (high) | 9,560 | 11 | 14 | `$0.10` |
| Claude Haiku (high) | 9,288 | 8 | 18 | `$0.02` |

</details>

<details>
<summary><b>🤖 Supported LLM Backends & Beyond-Lecture Contexts</b></summary>

- **Supported LLMs** ([docs/LLM_BACKENDS.md](docs/LLM_BACKENDS.md)): `claude-cli` (Claude Pro/Max subscription), `anthropic`, `chatgpt` (OpenAI), `gemini` (Google AI Studio), `openrouter`, `groq`, `deepseek`, `ollama`, `lmstudio`.
- **Multi-Context Profiles (`profiles.json`)**: Pre-tuned vocabulary, translation tone, and note templates for **Keynotes** (NVIDIA GTC / Apple), **Press Briefings / News**, **University Lectures**, and **Livestreams / Podcasts**.

</details>

<details>
<summary><b>🔒 Privacy & Current Limitations</b></summary>

- **Local-First Privacy**: Audio, transcripts, screen captures, and notes stay on disk (`profiles.json`, `transcripts/`, `models/` are git-ignored). Screen capture auto-pauses when chat/email windows are focused. With `ollama`/`lmstudio`, nothing leaves your machine.
- **Limitations**: Live captions currently use Windows WASAPI loopback + Tk (offline note pipeline is plain Python). Target caption language defaults to Traditional Chinese (`zh-TW`). Slide alignment requires visible slides in the recording.

</details>

---

## 🗺️ Roadmap & Contributing

- [ ] **PDF-Free Keyframe-as-Slide Mode** *(auto-extract keyframes as slides for YouTube tech talks & keynotes without PDFs)*
- [ ] **macOS / Linux Live Audio Capture**
- [ ] **Additional Caption Target Languages** *(JA / KO / ES / EN-only polish)*

PRs and benchmark reports are very welcome! Run `python tests/test_public.py` before opening a PR.

## 📈 Star History

<a href="https://star-history.com/#wajason/lecture-lens&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=wajason/lecture-lens&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=wajason/lecture-lens&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=wajason/lecture-lens&type=Date" />
 </picture>
</a>

## 📄 License

[MIT License](LICENSE) · Whisper, Ollama, and third-party LLM providers remain subject to their respective licenses.
