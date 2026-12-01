"""One small layer for every LLM this tool talks to.

Two calls:
    complete(blocks, system, cfg) -> (text, info)   # long-form notes; blocks may contain slide images
    chat(messages, cfg)            -> text           # short calls: live translation, summaries

cfg["provider"] picks the backend:
    claude-cli   Claude Code CLI with your Claude subscription (handled in note_writer.claude_call)
    anthropic    Claude API with an API key (official `anthropic` SDK, optional dependency)
    openai       any OpenAI-compatible endpoint; presets below fill in base_url / key env:
                 chatgpt (OpenAI), gemini (Google AI Studio key), openrouter, lmstudio, deepseek, groq
    ollama       local Ollama (native API: keeps `think: false`, num_ctx, keep_alive)

Blocks use one neutral shape (the same one note_writer already builds):
    {"type": "text", "text": "..."}
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "<b64>"}}
Each backend converts them. Backends without vision (cfg["vision"] = False) get the slide text only.
"""
import json
import os
import time
import urllib.error
import urllib.request

PRESETS = {
    "chatgpt": {"base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY", "model": "gpt-5-mini"},
    "openai": {"base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY", "model": "gpt-5-mini"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "key_env": "GEMINI_API_KEY",
               "model": "gemini-3.5-flash-lite"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY", "model": ""},
    "lmstudio": {"base_url": "http://127.0.0.1:1234/v1", "key_env": "", "model": ""},
    "deepseek": {"base_url": "https://api.deepseek.com/v1", "key_env": "DEEPSEEK_API_KEY", "model": "deepseek-chat",
                 "vision": False},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY", "model": ""},
}
OPENAI_LIKE = set(PRESETS)

# USD per million tokens (input, output) for the budget cap. Unknown models count as 0 unless cfg sets
# price_in / price_out. Local models are free.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50),
}
ANTHROPIC_ALIASES = {"opus": "claude-opus-5-5", "sonnet": "claude-sonnet-5-5", "haiku": "claude-haiku-5-5"}

OLLAMA_HOST = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")


class LLMError(Exception):
    """quota=True: rate limit / usage limit (callers wait and retry); retry_at: epoch seconds if known."""
    def __init__(self, msg, quota=False, retry_at=None):
        super().__init__(msg)
        self.quota, self.retry_at = quota, retry_at


def provider_of(cfg):
    p = (cfg.get("provider") or "").lower()
    if not p:      # older configs: engine claude / local
        p = "claude-cli" if cfg.get("engine", "claude") == "claude" else "ollama"
    return p


def describe(cfg):
    p = provider_of(cfg)
    return f"{p}:{model_of(cfg)}"


def model_of(cfg):
    p = provider_of(cfg)
    m = cfg.get("model") or ""
    if p == "anthropic":
        return ANTHROPIC_ALIASES.get(m, m or "claude-sonnet-5-5")
    if p in OPENAI_LIKE and not m:
        return PRESETS[p]["model"]
    return m


def is_free(cfg):
    p = provider_of(cfg)
    return p == "ollama" or (p in OPENAI_LIKE and PRESETS[p]["base_url"].startswith("http://127."))


def available(cfg):
    """(ok, reason). Cheap check before a long job: key present, local server reachable."""
    p = provider_of(cfg)
    if p == "anthropic":
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False, "pip install anthropic"
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            return False, "ANTHROPIC_API_KEY is not set"
        return True, ""
    if p in OPENAI_LIKE:
        env = cfg.get("api_key_env") or PRESETS[p]["key_env"]
        if env and not os.environ.get(env):
            return False, f"{env} is not set"
        if not model_of(cfg):
            return False, f"set note_writer.model for provider {p}"
        return True, ""
    if p == "ollama":
        try:
            urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=3).read()
            return True, ""
        except Exception as e:
            return False, f"Ollama not reachable at {OLLAMA_HOST} ({type(e).__name__})"
    return False, f"unknown provider {p}"


def _cost(model, usage_in, usage_out, cfg):
    pin, pout = cfg.get("price_in"), cfg.get("price_out")
    if pin is None or pout is None:
        pin, pout = PRICES.get(model, (0.0, 0.0))
    return (usage_in * pin + usage_out * pout) / 1e6


def _text_only(blocks):
    return "\n\n".join(b["text"] if b["type"] == "text" else "（投影片圖略：這個模型不收圖，請依投影片文字整理）"
                       for b in blocks)


def _post_json(url, body, headers, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        retry = e.headers.get("retry-after")
        raise LLMError(f"HTTP {e.code}: {detail}", quota=e.code in (429, 503, 529),
                       retry_at=time.time() + float(retry) if retry and retry.isdigit() else None)
    except (urllib.error.URLError, TimeoutError) as e:
        raise LLMError(f"{type(e).__name__}: {e}")


# ----------------------------- OpenAI-compatible -----------------------------

def _openai_cfg(cfg):
    p = provider_of(cfg)
    pre = PRESETS[p]
    base = (cfg.get("base_url") or pre["base_url"]).rstrip("/")
    env = cfg.get("api_key_env") or pre["key_env"]
    key = os.environ.get(env, "") if env else (cfg.get("api_key") or "local")
    vision = cfg.get("vision", pre.get("vision", True))
    return base, key, vision


def _openai_content(blocks, vision):
    if not vision:
        return _text_only(blocks)
    out = []
    for b in blocks:
        if b["type"] == "text":
            out.append({"type": "text", "text": b["text"]})
        else:
            s = b["source"]
            out.append({"type": "image_url", "image_url": {"url": f"data:{s['media_type']};base64,{s['data']}"}})
    return out


def _openai_call(messages, cfg, timeout, max_tokens=None, temperature=None):
    base, key, _ = _openai_cfg(cfg)
    body = {"model": model_of(cfg), "messages": messages}
    if max_tokens:
        body["max_tokens"] = max_tokens
    if temperature is not None:
        body["temperature"] = temperature
    if cfg.get("reasoning_effort"):
        body["reasoning_effort"] = cfg["reasoning_effort"]
    t0 = time.time()
    data = _post_json(f"{base}/chat/completions", body, {"Authorization": f"Bearer {key}"}, timeout)
    ch = (data.get("choices") or [{}])[0]
    text = ((ch.get("message") or {}).get("content") or "").strip()
    u = data.get("usage") or {}
    pin, pout = u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0
    info = {"model": data.get("model") or model_of(cfg), "stop_reason": ch.get("finish_reason"),
            "cost_usd": _cost(model_of(cfg), pin, pout, cfg), "secs": round(time.time() - t0),
            "usage": {"input_tokens": pin, "output_tokens": pout}}
    if ch.get("finish_reason") == "length":
        raise LLMError("output truncated (max_tokens); make sections smaller")
    return text, info


# ----------------------------- Ollama (native) -----------------------------

def _ollama_call(messages, cfg, timeout, temperature=0.2, num_ctx=None):
    body = {"model": cfg.get("model"), "messages": messages, "stream": False,
            "keep_alive": cfg.get("keep_alive", "10m"), "think": False,
            "options": {"num_ctx": num_ctx or cfg.get("num_ctx", 32768), "temperature": temperature}}
    t0 = time.time()
    data = _post_json(f"{OLLAMA_HOST}/api/chat", body, {}, timeout)
    msg = data.get("message") or {}
    text = (msg.get("content") or "").strip()
    info = {"model": cfg.get("model"), "stop_reason": data.get("done_reason"), "cost_usd": 0.0,
            "secs": round(time.time() - t0),
            "usage": {"input_tokens": data.get("prompt_eval_count"), "output_tokens": data.get("eval_count")}}
    return text, info


def _ollama_messages(blocks, system, vision):
    text = "\n\n".join(b["text"] for b in blocks if b["type"] == "text")
    user = {"role": "user", "content": text if vision else _text_only(blocks)}
    if vision:
        user["images"] = [b["source"]["data"] for b in blocks if b["type"] == "image"]
    return [{"role": "system", "content": system}, user]


# ----------------------------- Anthropic API -----------------------------

def _anthropic_call(blocks, system, cfg, timeout):
    import anthropic
    client = anthropic.Anthropic(timeout=timeout)
    model = model_of(cfg)
    kwargs = {"model": model, "max_tokens": int(cfg.get("max_tokens", 64000)), "system": system,
              "messages": [{"role": "user", "content": blocks}]}
    if cfg.get("effort"):
        kwargs["output_config"] = {"effort": cfg["effort"]}
    t0 = time.time()
    try:
        with client.messages.stream(**kwargs) as stream:
            msg = stream.get_final_message()
    except anthropic.RateLimitError as e:
        retry = e.response.headers.get("retry-after")
        raise LLMError(f"rate limited: {e.message}", quota=True,
                       retry_at=time.time() + float(retry) if retry and retry.isdigit() else None)
    except anthropic.APIStatusError as e:
        raise LLMError(f"Claude API {e.status_code}: {e.message}", quota=e.status_code == 529)
    except anthropic.APIConnectionError as e:
        raise LLMError(f"network error: {e}")
    if msg.stop_reason == "refusal":
        raise LLMError("the model declined this section (stop_reason=refusal)")
    if msg.stop_reason == "max_tokens":
        raise LLMError("output truncated (max_tokens); make sections smaller")
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    u = msg.usage
    cost = _cost(model, (u.input_tokens or 0) + (u.cache_creation_input_tokens or 0) * 1.25
                 + (u.cache_read_input_tokens or 0) * 0.1, u.output_tokens or 0, cfg)
    return text, {"model": msg.model, "stop_reason": msg.stop_reason, "cost_usd": cost,
                  "secs": round(time.time() - t0),
                  "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}}


# ----------------------------- public -----------------------------

def complete(blocks, system, cfg, timeout=45 * 60):
    """Long-form call (one note section). Not for claude-cli (note_writer handles that one)."""
    p = provider_of(cfg)
    if p == "anthropic":
        return _anthropic_call(blocks, system, cfg, timeout)
    if p in OPENAI_LIKE:
        _, _, vision = _openai_cfg(cfg)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": _openai_content(blocks, vision)}]
        return _openai_call(msgs, cfg, timeout, max_tokens=cfg.get("max_tokens"))
    if p == "ollama":
        return _ollama_call(_ollama_messages(blocks, system, cfg.get("vision", True)), cfg, timeout,
                            temperature=cfg.get("temperature", 0.3))
    raise LLMError(f"provider {p} cannot write notes through llm.complete")


def chat(messages, cfg, temperature=0.2, timeout=60.0, num_ctx=None):
    """Short text-only call. Returns "" on failure (callers already treat empty as 'try later')."""
    p = provider_of(cfg)
    try:
        if p == "ollama":
            return _ollama_call(messages, cfg, timeout, temperature=temperature, num_ctx=num_ctx)[0]
        if p in OPENAI_LIKE:
            return _openai_call(messages, cfg, timeout, temperature=temperature)[0]
        if p == "anthropic":
            system = "\n".join(m["content"] for m in messages if m["role"] == "system")
            rest = [m for m in messages if m["role"] != "system"]
            blocks = [{"type": "text", "text": "\n\n".join(m["content"] for m in rest)}]
            return _anthropic_call(blocks, system, dict(cfg, max_tokens=4096), timeout)[0]
    except LLMError:
        return ""
    return ""
