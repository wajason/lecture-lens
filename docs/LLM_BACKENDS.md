# Choosing an LLM

LectureLens uses an LLM in two places:

| Job | Default | Setting |
|---|---|---|
| Live translation and short summaries | local Ollama (`qwen3.5:4b`) | `"translator"` in `profiles.json` or `--llm-provider` / `--model` on `live_caption.py` |
| Full lecture notes (slide images + transcript, long output) | Claude via your subscription (`claude-cli`, Sonnet) | `"note_writer"` in a lecture profile or `--provider` / `--llm-model` on `course_notes.py` |

All backends live in [`llm.py`](../llm.py) (about 300 lines, no framework).

## Providers

| `provider` | Needs | Default model | Images | Tested |
|---|---|---|---|---|
| `claude-cli` | Claude Code installed and logged in (Pro / Max plan) | `sonnet` | yes | a full semester |
| `anthropic` | `pip install anthropic`, `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` | yes | unit tests only |
| `chatgpt` | `OPENAI_API_KEY` | `gpt-5-mini` | yes | shares the OpenAI-compatible path |
| `gemini` | `GEMINI_API_KEY` from Google AI Studio | `gemini-3.5-flash-lite` | yes, live-tested against Google AI Studio (text translation & slide images) |
| `openrouter` | `OPENROUTER_API_KEY` | set `model` | depends on model | shares the OpenAI-compatible path |
| `groq`, `deepseek` | their key | `deepseek-chat` | deepseek: no | shares the OpenAI-compatible path |
| `lmstudio` | LM Studio server on `127.0.0.1:1234` | set `model` | vision models | yes, path verified against Ollama's `/v1` |
| `ollama` | Ollama on `127.0.0.1:11434` | set `model` | vision models | yes, translation and slide images |

Default model names change often; set `model` explicitly when you can. Any other OpenAI-compatible server works with `"provider": "lmstudio", "base_url": "http://host:port/v1"`.

## Examples

```jsonc
// profiles.json, inside a lecture profile (use gemini-3.5-flash-lite for fast 1s live captions, or gemini-3.5-flash / gemini-3.8-flash for deeper notes)
"note_writer": {"provider": "gemini", "model": "gemini-3.5-flash", "budget_usd": 2.0}

"note_writer": {"provider": "ollama", "model": "qwen3-vl:8b", "num_ctx": 32768}

"note_writer": {"provider": "claude-cli", "model": "sonnet", "effort": "high", "frame_model": "sonnet",
                "budget_usd": 3.0, "max_calls": 20}

// top level: live translation through ChatGPT instead of a local model
"translator": {"provider": "chatgpt", "model": "gpt-5-mini"}
```

```bash
python course_notes.py --date 2026-12-01 --slides L3.pdf --auto --provider chatgpt --llm-model gpt-5
python live_caption.py --llm-provider gemini
```

## Budget and cost

- `budget_usd` / `max_calls` stop a lecture's note job when reached (finished sections are kept, the rest are marked and can be completed with `--budget 0`).
- Cost is what the backend reports (`claude-cli`) or tokens x price. Built-in prices cover current Claude models; for other hosted models set `price_in` / `price_out` (USD per million tokens) or the budget only counts calls. Local models count as free.
- Section results are cached by a hash of everything sent, so re-running costs nothing unless the slides, transcript, prompt or model changed.

## Quality notes

- The note prompt asks for a lot: every slide, LaTeX re-typed from the image, step-by-step derivations, worked examples. Frontier models (Claude Sonnet/Opus, GPT-5 class, Gemini Pro class) do this well. Small local models read formulas from slide images correctly (a 4B vision model did in testing) but write thin sections; use them for translation or as an offline fallback.
- With a text-only model the slide images are replaced by the slide text, so formulas come from the PDF text layer, which is often garbled for math.
