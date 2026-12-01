# LectureLens

**Turn an English lecture into notes you can actually study from: every slide, the instructor's spoken explanation under it, the math re-typed in LaTeX, and a timestamp link back to the recording.**
Plus real-time bilingual captions (English to Traditional Chinese) that run 100% on your own GPU.

[繁體中文說明](README.zh-TW.md) · [Field results](docs/RESULTS.md) · [Choose your LLM](docs/LLM_BACKENDS.md) · [How it works](docs/ARCHITECTURE.md)

![license](https://img.shields.io/badge/license-MIT-blue) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![platform](https://img.shields.io/badge/platform-Windows%2010%2F11-lightgrey) [![tests](https://github.com/wajason/lecture-lens/actions/workflows/ci.yml/badge.svg)](https://github.com/wajason/lecture-lens/actions)

Built for and tested on a full semester of real lectures: 13 weekly sessions of about 3 hours each in an English-taught graduate engineering course, Sept to Dec 2026, on one 8 GB laptop GPU.

---

## What it does

| | |
|---|---|
| **Live captions** | Captures whatever your computer is playing (YouTube, Zoom/Meet/Teams, a livestream) and shows English + Traditional Chinese subtitles. Whisper large-v3-turbo plus a local LLM, no cloud, no time limit. Saves a timestamped transcript and screen captures of slide changes. |
| **Lecture to study notes** | After class, it re-transcribes the recording with Whisper large-v3, matches every video frame to the slide PDF page being shown, and has an LLM write the notes slide by slide, with every slide image, every formula, and what the instructor actually said about that slide. |
| **Any LLM** | Your Claude subscription (Claude Code CLI), the Claude API, ChatGPT / OpenAI API, Google Gemini, OpenRouter, LM Studio, or a fully local Ollama model. |

A note page looks like this (one slide, illustrative):

```markdown
### p12 Gradient descent
![[slides/Lecture3/p12.png|480]]
![[slides/Lecture3/p12_ink.jpg|480]]      <- the frame where the instructor drew on this slide
▶ Recording [0:41:05](https://youtube.com/watch?v=...&t=2465s)–0:44:30

**On the slide**: $$\theta_{t+1}=\theta_t-\eta\,\nabla_\theta L(\theta_t)$$ ... every symbol defined
**Instructor said**: the step size matters more than people think; "if η is too big you bounce out of the valley"
**Instructor (in Mandarin, verbatim)**: 「這裡學習率太大就會震盪，不會收斂」
**[Derivation]**: first-order Taylor expansion of L around θt, choose the step that decreases it most ...
**[Worked example]**: L(θ) = θ², η = 0.1 → θ shrinks by 0.8x per step; η = 1.1 → it grows by 1.2x and diverges
```

## Not just lectures

Each kind of content gets its own vocabulary, translation style and note template (a "context" in `profiles.json`):

| Context | For example | What changes |
|---|---|---|
| Keynote / product launch | NVIDIA GTC, Apple events, Computex | product names, model numbers and specs kept verbatim; notes list products, specs, prices, dates |
| News / official remarks | press conferences, central-bank briefings, political speeches | formal register; names, institutions and figures exact; notes list key statements, numbers, quotes |
| Lecture / conference talk | university courses, seminar talks with published slides | full slide-by-slide notes (below) |
| Ceremony, livestream, general | award shows, Twitch / YouTube Live, podcasts | natural or casual register |

Live captions and the per-context summary work for all of them today. The slide-by-slide notes need the slide PDF; a mode that uses the video's own keyframes as the "slides" (for keynotes and talks without a PDF) is next on the roadmap.

## What is different about it

Most lecture tools transcribe audio and summarize the transcript. That loses the thing a lecture is organized around: the slides. LectureLens is built around the slide deck.

1. **Visual slide alignment, not text guessing.** Each recording frame is matched to a PDF page with ORB features + RANSAC homography, so the instructor's words land under the slide they were said about. It handles the cases that break naive matching:
   - **animation builds** (20 near-identical pages of an algorithm stepping forward) are grouped, and the explanation is spread across the steps;
   - **the instructor going back to last week's deck** is detected by matching unmatched frames against the other PDFs in the course folder, and written up as its own "revisited" section with a back-link;
   - **pen annotations**: frames where the instructor drew on a slide in red ink are detected and embedded under that slide.
2. **Code-switching speech.** Many instructors in Taiwan teach in English and switch to Mandarin to explain the hard part. Each ~28 s window is classified English vs Mandarin from Whisper's language probabilities, Mandarin is transcribed as Mandarin (not "translated" into English by the ASR), converted to Taiwan Traditional Chinese, and quoted verbatim in the notes. Those are usually the most valuable sentences.
3. **A writing contract with automatic checks.** Every slide must appear with its image; every formula is re-typed from the slide image (ASR cannot hear math); derivations are written step by step and marked as added material; spoken content is marked separately from slide content. A section that fails the checks (missing slide, unbalanced `$`, simplified characters, wrong heading) is rewritten or patched by code.
4. **Built to run unattended on a subscription.** Close the caption window and the notes are written in the background. It waits for the recording to finish processing on YouTube instead of writing twice, survives a reboot (a one-shot scheduled resume), caches each section by content hash, stops at a per-lecture budget, and when a weekly usage limit hits, it publishes the finished sections and resumes after the reset.
5. **Measured, not assumed.** Every fix in this repo came from a failure in a real class, and the [results page](docs/RESULTS.md) has the numbers, including what each LLM costs per lecture.
6. **Local first.** Captions, transcription, alignment and the fallback notes run offline. Only the note-writing step talks to a cloud LLM, and only if you choose one.

## Field results (one semester)

| | |
|---|---|
| Offline transcription speed (Whisper large-v3, 8 GB laptop GPU) | 7.8x to 9.4x real time (a 2 h 56 min lecture in 18.8 min) |
| Slide alignment from recording frames | 47% to 78% of frames matched per lecture; unmatched frames inherit the previous page |
| Live captions: translations ending mid-sentence ("……") | 17% before the sentence assembler, 1.4% after |
| Known ASR errors left after the clean-up + per-course fix list (431- and 477-sentence replays) | 0 |
| Notes per 3 h lecture | 90 to 128 slides, all embedded; 117 to 263 display equations; 140k to 330k characters |
| Cost per 3 h lecture (Claude Code subscription, list-price equivalent) | Opus: $6.8 to $7.8 · **Sonnet (default): $2.46** · local Ollama: $0 |

The same 10 math-heavy slides written by three models (identical input):

| Model | Characters | Display equations | Added derivations / examples | Cost |
|---|---|---|---|---|
| Claude Opus (high effort) | 15,485 | 13 | 20 | $0.50 |
| Claude Sonnet (high effort) | 9,560 | 11 | 14 | $0.10 |
| Claude Haiku (high effort) | 9,288 | 8 | 18 | $0.02 |

All three captured everything the instructor said. Opus added deeper checks, such as pointing out where a model's assumptions stop holding for the numbers in the example. Details in [docs/RESULTS.md](docs/RESULTS.md).

## Quick start

Windows 10/11, Python 3.10+, an NVIDIA GPU with 8 GB is enough (CPU works, slower).

```bash
git clone https://github.com/wajason/lecture-lens && cd lecture-lens
pip install -r requirements.txt
copy profiles.example.json profiles.json        # then edit: your course, slide folder, schedule
```

Whisper models: put `faster-whisper-large-v3` and `faster-whisper-large-v3-turbo` under `models/` (from Hugging Face `Systran/faster-whisper-large-v3` and `mobiuslabsgmbh/faster-whisper-large-v3-turbo`); without them it falls back to `small`.
Local LLM for live translation: install [Ollama](https://ollama.com) and `ollama pull qwen3.5:4b`.

**Live captions**

```bash
python live_caption.py                     # pick a context in the dialog; closing the window writes the notes
python live_caption.py --slides "Lecture 3 - Optimization.pdf"     # use the slides for terms and alignment
python live_caption.py --llm-provider gemini                         # translate with Gemini instead of Ollama
```

**Notes from a recorded lecture** (YouTube link + the slide PDF)

```bash
python lecture_video.py --date 2026-12-01 --slides "Lecture 3 - Optimization.pdf" --url https://www.youtube.com/watch?v=...
python course_notes.py  --date 2026-12-01 --slides "Lecture 3 - Optimization.pdf" --auto
python course_notes.py  --date 2026-12-01 --slides "Lecture 3 - Optimization.pdf" --auto --provider ollama --llm-model qwen3-vl:4b-instruct
python course_notes.py  --stop             # stop any background note job
```

Set `video_playlist` in your profile and step one happens automatically after class.

## Choose your LLM

| Provider | What you need | Notes |
|---|---|---|
| `claude-cli` | Claude Pro/Max subscription + Claude Code | Default. Uses your plan's usage, no API bill. Per-lecture budget cap. |
| `anthropic` | `ANTHROPIC_API_KEY` | Official SDK (`pip install anthropic`), streaming, prompt-cache aware cost tracking. |
| `chatgpt` | `OPENAI_API_KEY` | Any OpenAI chat model with vision. |
| `gemini` | `GEMINI_API_KEY` (Google AI Studio) | Through Google's OpenAI-compatible endpoint. Good fit if you use Google tools such as Antigravity. |
| `openrouter`, `groq`, `deepseek` | their API key | `deepseek` is text-only: slides go as text. |
| `lmstudio`, `ollama` | a local server | Free and offline. A 4B vision model reads slide formulas correctly; long, rigorous sections need a bigger model. |

Tested end to end: `claude-cli` (whole semester), `ollama` native and the OpenAI-compatible code path (against Ollama's `/v1`), both with slide images. The hosted OpenAI-compatible providers share that code path but have not been run against their own servers yet; reports welcome. See [docs/LLM_BACKENDS.md](docs/LLM_BACKENDS.md).

## Privacy

- Audio, transcripts, screen captures and notes stay on your disk. `profiles.json`, `transcripts/` and `models/` are git-ignored.
- Screen capture skips frames while a chat, mail or messaging window is in front.
- With a cloud LLM, the slide images and transcript of each section are sent to that provider. With `ollama` / `lmstudio` nothing leaves your machine.

## Limitations

- Windows only for live captions (WASAPI loopback, Tk window). The offline pipeline is plain Python but untested on macOS/Linux.
- Captions are English to Traditional Chinese; other target languages need new prompts.
- Slide alignment needs the slides to be visible in the recording; a talking-head-only video falls back to text matching.
- Local 2 to 4B models are fine for translation and short sections but not for the full rigorous notes.

## Contributing

Issues and PRs are welcome, especially: macOS/Linux audio capture, other target languages, and cost or quality reports from the hosted providers. Run `python tests/test_public.py` before sending a PR.

## License

MIT. Whisper models, Ollama models and hosted LLMs keep their own licenses and terms.
