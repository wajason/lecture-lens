# How it works

## Live captions (`live_caption.py`)

```mermaid
graph LR
    A[System audio<br/>WASAPI loopback] --> B[RMS VAD<br/>0.7 s pause / 15 s max]
    B --> C[Whisper large-v3-turbo<br/>per-segment en/zh choice]
    C --> D[clean-up<br/>loops, echoed prompt, stock phrases]
    D --> E[SentenceAssembler<br/>hold half sentences]
    E --> F[Translator thread<br/>llm.chat: Ollama / any provider]
    E --> G[Caption window]
    F --> G
    S[Screen capture<br/>on slide change] --> J[(transcript JSON<br/>+ frames)]
    E --> J
    J -->|window closed| K[course_notes.py --auto<br/>in the background]
```

- Audio capture follows the system default output device, restarts the stream after 45 s of silence, scans other devices for sound, and warns after 90 s.
- English transcription and Chinese translation run in separate threads, so a busy LLM never stops the English captions.
- Slides (PDF) give the context: technical terms go to Whisper as hotwords and to the translator as a glossary.

## Lecture notes (`lecture_video.py` + `course_notes.py` + `note_writer.py`)

```mermaid
graph TD
    R[YouTube recording] --> V{ready?<br/>length and size check}
    V -->|not yet| W[wait, retry every 3 h<br/>up to 48 h]
    V -->|yes| X[Silero VAD windows <= 28 s<br/>Whisper large-v3, en/zh per window]
    R --> KF[keyframes ~6 s<br/>+ red-ink measure]
    X --> AL
    KF --> AL[ORB + RANSAC frame -> PDF page<br/>animation groups, other decks]
    P[Slide PDF] --> AL
    AL --> CH[sections of <= 10 slides]
    CH --> NW[note_writer: one LLM call per section<br/>slide images + text + transcript]
    NW --> CK{checks: every slide image,<br/>LaTeX balanced, Traditional only}
    CK -->|fail| NW
    CK --> FR[summary, map, glossary,<br/>self-test from a digest]
    FR --> DEC[add recording links<br/>and ink frames per slide]
    DEC --> OUT[(Markdown note<br/>Obsidian-ready)]
```

Guards that matter when nobody is watching:

| Guard | Where |
|---|---|
| per-lecture budget and call cap | `note_writer._check_budget` |
| weekly / 5-hour usage limits: wait, or publish finished sections and schedule a resume | `note_writer._call_with_quota_wait`, `course_notes.schedule_resume` |
| one-shot resume task while a job runs (survives a reboot) | `course_notes.auto_note`, `WATCHDOG_HOURS` |
| section cache keyed by everything sent | `note_writer.write_note_sections` |
| half-processed recordings rejected | `lecture_video.check_ready`, `course_notes.video_session_ok` |
| `--stop` kills background jobs and cancels scheduled resumes | `course_notes.stop_jobs` |

## Files

| File | Role |
|---|---|
| `live_caption.py` | capture, ASR, assembler, translation, caption window, session files |
| `asr.py` | Whisper calls, language choice, clean-up, Traditional Chinese conversion |
| `lecture_video.py` | download, offline ASR and keyframes for a recorded lecture |
| `slides.py` | PDF text, terms, outline, page images, PPTX speaker notes |
| `course_notes.py` | alignment, planning, assembly, scheduling, CLI |
| `note_writer.py` | prompts, per-section calls, checks, budget, cache |
| `llm.py` | every LLM backend behind two functions |
