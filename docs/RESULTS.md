# Field results

Everything here was measured while using the tool for its real job: one semester (Sept to Dec 2026) of an English-taught graduate engineering course, 13 weekly lectures of about 3 hours, some given partly in Mandarin. Hardware: one gaming laptop with an 8 GB NVIDIA GPU, Windows 11. The course, school and instructor are deliberately not named, and no note content is published.

## 1. Transcription

| Measurement | Result |
|---|---|
| Offline re-transcription of the recording (Whisper large-v3, beam 5, word timestamps) | 80 min of audio in 354 s; 122 min in 936 s; 176 min in 1,126 s (7.8x to 13.6x real time) |
| Live captions model | large-v3-turbo was *faster* than `small` on this GPU: 0.82 s vs 0.98 s per 15 s of audio, and fits next to a 4 to 9B translation model in 8 GB |
| Mandarin segments detected and kept verbatim | 2 to 60 per lecture (instructor switching to Mandarin to re-explain) |
| Replay of a real 431-sentence lecture through the clean-up + per-course fix list | known recurring ASR errors left: 0, sentences ending in "...": 0 |
| Replay of a real 477-sentence lecture with hallucinations (repeated "Bye. Bye. Bye.", echoed hotwords, echoed prompt, simplified characters) | 0 left |

What caused the hallucinations, found by replaying real recordings:

1. **The speaker's name in the hotwords.** Slide title pages carry the instructor's name; it went into Whisper's hotword list, and during unclear audio Whisper kept emitting the name and even turned "theta" into a name-like token. Fix: terms that appear only on title pages are excluded; hotwords keep only short technical terms, current-lecture terms first, 260-character budget.
2. **Silence.** Classic Whisper fillers ("Thank you for your attention.", "Bye." loops) during breaks. Fix: stock phrases are kept only with high speech confidence; repetition loops collapse; compression-ratio and log-probability gates.
3. **Mandarin decoded as English.** With `language="en"` fixed, Mandarin explanations came out as unrelated English. Fix: per-window language choice between `en` and `zh` only (Mandarin needs p >= 0.45 and 1.3x English; under 2 s it needs 0.8), Mandarin decoded as Mandarin and converted with OpenCC `s2twp` plus a 只/隻 correction.

## 2. Live caption sentence assembly

Whisper is cut every 15 s at most, and it adds "..." at the cut. Translating each piece separately produced Chinese lines ending in "……" 17% of the time. The `SentenceAssembler` holds a piece open while it is not a finished sentence (no end punctuation, ends on a dangling word such as "the"/"and"/"of", ends on an abbreviation like "No."), joins it with the next piece, de-duplicates the overlap, and only then translates. Result on a real 3 h lecture: 6 of 431 lines (1.4%), and those were the instructor really changing sentences midway.

## 3. Slide alignment

| Source | Frames matched to a slide page |
|---|---|
| Screen captures during live viewing | 42% to 77% per lecture |
| Recording keyframes (one lecture each) | 309 / 662 (47%), 277 / 400 (69%), 228 / 294 (78%) |

Unmatched frames are mostly the instructor's camera filling the screen, embedded videos, and slides being drawn on. They inherit the previous page, and isolated jumps (one frame far away from its neighbours) are smoothed out.

Cases the matcher handles explicitly:

- **Animation builds.** Consecutive pages that differ by under 2% of pixels form a group (one lecture had a 20-page algorithm walk-through); a frame only has to beat pages from *other* groups, and the spoken explanation is distributed across the steps by the LLM.
- **Going back to another deck.** Frames that match nothing in today's PDF are matched against the other PDFs in the course folder (one LSH index over all pages' ORB descriptors, top 4 verified with RANSAC). Runs of at least 2 frames and 1 minute become a "revisited lecture K" section inserted at the right time, with a back-link added to lecture K's notes. In this semester it caught the instructor finishing the previous lecture's last 30 slides at the start of a class.
- **Pen annotations.** Red ink is measured per frame (after warping the slide onto the frame and subtracting the slide's own red pixels); the frame with the most ink per page is embedded under that slide and described.

## 4. Notes

| Per 3 h lecture | Range over the semester |
|---|---|
| Slides | 68 to 128, every one embedded as an image |
| Display equations | 117 to 263 |
| Length | 140k to 330k characters |
| Slides with the instructor's explanation attached | 40 to 105 (the rest were skipped in class and are marked as slide-only) |
| Automatic check failures left in the final note | 0 |

## 5. Cost

List-price equivalents reported by Claude Code (on a subscription this is usage of the plan, not a bill).

| Configuration | Calls | Cost per lecture | Time |
|---|---|---|---|
| Claude Opus, high effort (first half of the semester) | 12 to 15 | $6.8 to $7.8 | 15 to 26 min |
| **Claude Sonnet, high effort (current default)** | 13 | **$2.46** | 23 min |
| Local Ollama | - | $0 | longer; quality depends on the model |

About 80% of the cost is output tokens: the notes are long. The section prompts (slide images + transcript) are comparatively cheap. Savings that did not cost quality:

- a model that occasionally printed a line of its own reasoning before the section heading used to trigger a full rewrite (about 10% extra); now the stray preamble is cut;
- the summary/glossary/self-test call used to receive the whole note again; it now gets a digest (headings, first paragraph per slide, display equations), 330k characters down to at most 60k;
- the job waits for YouTube to finish processing the recording instead of writing once from the live transcript and again from the recording.

Model comparison on the same 10 math-heavy slides (identical input, one call each):

| Model, effort | Characters | Display equations | Added derivations / examples | Cost |
|---|---|---|---|---|
| Opus, high | 15,485 | 13 | 20 | $0.50 |
| Sonnet, high | 9,560 | 11 | 14 | $0.10 |
| Sonnet, medium | 6,240 | 6 | 6 | $0.12 |
| Haiku, high | 9,288 | 8 | 18 | $0.02 |
| Haiku, medium | 7,761 | 8 | 10 | $0.01 |

All five covered everything the instructor said. The differences are in the material the model adds: Opus added a check of where the model in the example stops being valid, and caught a mismatch between a news screenshot on a slide and the incident the instructor described. One section is a small sample; Haiku in particular needs testing on the heaviest derivations before it becomes a default.

## 6. Failures in real use and what changed

| What happened | Root cause | Change |
|---|---|---|
| A week with only a placeholder note | the weekly usage-limit message ("hit your weekly limit · resets Oct 21, 6pm") was not recognised, so it was retried as a normal error and the job failed | limit messages and reset dates parsed; finished sections published, a one-shot scheduled task resumes after the reset |
| A 106-page lecture lost 10 slides and repeated another section | `chunks[-2] += chunks.pop()` evaluates `pop()` before the index | explicit `tail = chunks.pop(); chunks[-1] += tail` + regression test |
| A note with the instructor's words on 1 of 104 slides | right after class, YouTube was still processing; a 49 KB audio file was downloaded and the "recording beats live transcript" rule used it | download size is checked against the video length; a recording session needs >= 100 sentences and speech >= 25% of its length; otherwise wait and retry every 3 h for up to 48 h |
| A lecture never got its notes | the laptop was restarted while the background job was aligning slides | a one-shot "resume in 2 h" task (runs at next boot if missed) is registered when a job starts and removed when it finishes |
| Screen captures contained a private chat window | capture grabbed the whole screen | frames are skipped while a chat/mail/messaging app is in front; with a recording, frames come from the video instead |
