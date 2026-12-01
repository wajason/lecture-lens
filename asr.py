# -*- coding: utf-8 -*-
"""語音辨識共用層：即時字幕（live_caption.py）與課後離線精轉（lecture_video.py）都用這裡。

10/27 新增（根據 10/27 Lecture 8 實錄，那天的逐字稿特別亂）：
  - **中英夾雜**：老師約一兩成時間講中文（10/27 講 camera–LiDAR 校正時講了好幾段）。舊版 Whisper
    寫死 language="en"，中文段會被「翻成英文」（"Okay, let me stop here for a moment. Let me tell you
    about the previous lecture again…"）、聽成無關的英文（"Laser Scanners' graph is different from the
    Tamil graph"），偶爾直接吐簡體中文。現在每段先看 Whisper 的語言機率、只在英文／中文之間選：
    中文段用中文辨識＋繁體中文提示詞，再轉台灣繁體，標 lang="zh"，不送翻譯。
  - **幻覺**三個來源：
    (1) hotwords 混進講者名字（投影片標題頁的人名）→ 聽不清時一直吐那個名字、把 theta/yaw
        聽成「YiDAR／YiRT」（10/27 才發生：那份投影片術語少，名字擠進了 hotwords 預算）→ slides.extract_terms
        排除只出現在標題頁的詞（講者、單位）；這裡再把「一串 hotwords」原樣吐出來的片段刪掉。
    (2) 靜音／雜音段吐「Thank you for your attention.」「Bye. Bye. Bye. Bye.」（10/27 共 11 句）→
        整段只有這種客套話、而且 Whisper 自己的「沒有人聲」機率不低，就丟掉；同一個詞連續重複 ≥3 次收成一次。
    (3) 每個片段的信心：平均對數機率太低、沒有人聲機率太高、壓縮率太高（重複迴圈）都丟掉。
"""
import re

import numpy as np

SAMPLE_RATE = 16000

# ---- 語言（只在英文／中文之間選；這門課九成是英文，有疑慮時偏英文） ----
ZH_MIN_PROB = 0.45          # 中文機率至少這樣
ZH_OVER_EN = 1.3            # 而且要比英文高這麼多倍
SHORT_SECONDS = 2.0         # 太短的片段（"Okay."）語言判斷不穩
ZH_MIN_PROB_SHORT = 0.8
ZH_MIN_CJK_RATIO = 0.25     # 用中文辨識後，漢字佔比太低（其實是英文夾幾個中文語助詞）→ 當英文處理

# ---- 片段信心 ----
LOGPROB_MIN = -1.0
NO_SPEECH_MAX = 0.6
COMPRESSION_MAX = 2.4       # 重複迴圈（"Bye. Bye. Bye."、"T-1-1-1-1-1"）的壓縮率會很高
STOCK_NO_SPEECH_MAX = 0.12  # 整段只有客套話時，「沒有人聲」機率要很低才信
STOCK_LOGPROB_MIN = -0.45

ZH_PROMPT = "以下是大學課堂的繁體中文講解，會夾雜英文術語。"

# 整段只有這些 → 多半是靜音／雜音段的幻覺（真的有講時 Whisper 的信心會很高，那種會留下）
_STOCK = re.compile(
    r"^(?:thank you(?: (?:very|so) much)?(?: (?:for|all) (?:your attention|listening|watching|for watching))?"
    r"|thanks(?: (?:for watching|a lot))?|bye(?:[ ,.!]+bye)*|you|okay,? bye|see you(?: next time| later)?"
    r"|(?:please )?(?:like and )?subscribe.*|謝謝(?:大家|觀看|收看|聆聽)?|感謝(?:觀看|收看|聆聽)|再見)$", re.I)
# 出現就整段不要（YouTube 字幕訓練資料殘留；中文常見的幾種）
_HARD = ("thank you for watching", "thanks for watching", "please subscribe", "subscribe to my channel",
         "like and subscribe", "subtitles by", "amara.org", "www.", ".com", "see you next time",
         "點贊", "點讚", "訂閱", "轉發", "打賞", "明鏡", "字幕由", "字幕提供", "獨播", "請不吝")

_UNDERSCORES = re.compile(r"_{3,}")
_ELLIPSIS_RUN = re.compile(r"(?:\s*(?:\.\.\.|…)){2,}")
_REPEAT = re.compile(r"\b([A-Za-z][\w']*(?:[ \-][\w']+){0,3})(?:[\s,.;!?-]+\1\b){2,}", re.I)   # 純數字不收（"0, 0, 0" 是座標）
_REPEAT_DIGIT = re.compile(r"(-\d+)(?:\1){2,}")                                                  # "T-1-1-1-1-1" → "T-1"
_CJK = re.compile(r"[㐀-鿿豈-﫿]")
_ZHI = re.compile(r"(?<![一二兩三四五六七八九十百千幾每這那哪單半整好多數0-9])隻")

_opencc = None


def has_cjk(text):
    return bool(_CJK.search(text or ""))


def cjk_ratio(text):
    t = re.sub(r"\s+", "", text or "")
    letters = sum(1 for c in t if c.isalpha())
    return len(_CJK.findall(t)) / letters if letters else 0.0


def to_traditional(text):
    """簡體 → 台灣繁體（含用語：数据→資料）。Whisper 的中文輸出幾乎都是簡體。"""
    global _opencc
    if not text or not has_cjk(text):
        return text
    if _opencc is None:
        try:
            from opencc import OpenCC
            _opencc = OpenCC("s2twp")
        except Exception:
            _opencc = False
    return fix_zhi(_opencc.convert(text) if _opencc else text)


def fix_zhi(t):
    """OpenCC 會把「只」轉成「隻」（10/27 L8：「不是只有 camera」→「不是隻有」）；上課幾乎都是「只有／只是」，
    量詞「隻」前面一定是數字或這／那／每…，其他位置改回「只」。另外 OpenCC s2twp 會把「参数」轉成軟體詞
    「引數」，在數學／機器學習／控制課程應維持「參數」。"""
    return _ZHI.sub("只", t or "").replace("引數", "參數")


def _zh_punct(t):
    """中文句子裡的半形標點改全形（英文術語之間的不動）。"""
    t = re.sub(r"(?<=[㐀-鿿])\s*,\s*", "，", t)
    t = re.sub(r"(?<=[㐀-鿿])\s*\?", "？", t)
    t = re.sub(r"(?<=[㐀-鿿])\s*!", "！", t)
    t = re.sub(r"(?<=[㐀-鿿])\s*;\s*", "；", t)
    t = re.sub(r"(?<=[㐀-鿿])\s*:\s*", "：", t)
    t = re.sub(r"(?<=[㐀-鿿])\.(?=\s|$)", "。", t)
    return t


def pick_language(all_probs, seconds):
    """Whisper 的語言機率（[(lang, p)…]）→ "en" 或 "zh"。粵語(yue)也算中文。"""
    d = dict(all_probs or [])
    pz = d.get("zh", 0.0) + d.get("yue", 0.0)
    pe = d.get("en", 0.0)
    need = ZH_MIN_PROB_SHORT if seconds < SHORT_SECONDS else ZH_MIN_PROB
    return ("zh" if pz >= need and pz > ZH_OVER_EN * pe else "en"), pz


def hot_terms_of(hotwords):
    return [t.strip() for t in (hotwords or "").split(",") if len(t.strip()) >= 2]


def strip_prompt_echo(text, hot_terms=(), prompt=None):
    """聽不清時 Whisper 會把提示詞原樣吐出來：整句提示、或一串用逗號隔開的 hotwords（≥3 個）。"""
    t = text
    if prompt and len(prompt) > 12:
        t = re.sub(re.escape(prompt.strip().rstrip(".")) + r"\.?", " ", t, flags=re.I)
    terms = sorted({x for x in hot_terms if len(x) >= 2}, key=len, reverse=True)
    if len(terms) >= 3:
        alt = "|".join(re.escape(x) for x in terms)
        t = re.sub(rf"(?:\b(?:{alt})\b\s*,\s*){{2,}}\b(?:{alt})\b,?", " ", t, flags=re.I)
    return t


def clean_text(text, lang="en", hot_terms=(), prompt=None):
    t = _UNDERSCORES.sub(" ", text or "")          # 聽不清時吐「__________」（10/13 L6 出現 18 次）
    t = strip_prompt_echo(t, hot_terms, prompt)
    t = _ELLIPSIS_RUN.sub(" ...", t)                 # "point cloud's ... ... ... ..."
    t = _REPEAT_DIGIT.sub(r"\1", _REPEAT.sub(r"\1", t))   # "Bye. Bye. Bye. Bye." / "T-1-1-1-1"
    if lang == "zh":
        t = _zh_punct(to_traditional(t))
    elif has_cjk(t):
        t = to_traditional(t)
    t = re.sub(r"\s{2,}", " ", t).strip(" ,")
    return t


def is_stock_phrase(text):
    core = re.sub(r"[\s\W_]+$", "", re.sub(r"^[\s\W_]+", "", text or "")).strip()
    core = re.sub(r"[.!?。！？，,]+", " ", core).strip()
    return bool(_STOCK.match(re.sub(r"\s{2,}", " ", core)))


def is_hard_hallucination(text):
    low = (text or "").lower()
    return len(low) < 80 and any(p in low for p in _HARD)


def _keep_segment(s):
    return not ((getattr(s, "avg_logprob", 0.0) or 0.0) < LOGPROB_MIN
                or (getattr(s, "no_speech_prob", 0.0) or 0.0) > NO_SPEECH_MAX
                or (getattr(s, "compression_ratio", 0.0) or 0.0) > COMPRESSION_MAX)


def join_texts(parts, lang="en"):
    """把幾段辨識結果接起來：英文用空白；中文前一段沒有標點時補「，」。"""
    if lang != "zh":
        return re.sub(r"\s{2,}", " ", " ".join(p for p in parts if p)).strip()
    out = ""
    for p in (x.strip() for x in parts if x and x.strip()):
        if out and not re.search(r"[。？！，、；：,.?!]$", out):
            out += "，"
        out += p
    return out


def _doubtful(s):
    """客套話片段要 Whisper 很確定「有人聲」才留（真的有講時信心會很高）。"""
    return ((getattr(s, "no_speech_prob", 0.0) or 0.0) > STOCK_NO_SPEECH_MAX
            or (getattr(s, "avg_logprob", 0.0) or 0.0) < STOCK_LOGPROB_MIN)


def _usable(text):
    return bool(text) and bool(re.search(r"[A-Za-z0-9㐀-鿿]", text)) and not is_hard_hallucination(text)


def zh_prompt_for(hot_terms=(), base=ZH_PROMPT):
    """中文段的提示詞：繁體中文句子（讓 Whisper 傾向輸出繁體、加標點）＋本講幾個英文術語。"""
    few = [t for t in hot_terms if len(t) <= 24][:10]
    return base + ("術語：" + "、".join(few) + "。" if few else "")


def transcribe_window(model, audio, hotwords=None, prompt=None, zh_prompt=None, allow_zh=True, beam_size=5,
                      vad=True, **extra):
    """一段音訊（16 kHz float32，≤30 秒）→ (語言 "en"/"zh", [{start, end, text}…])，片段已過濾、清理。
    先用自動語言偵測跑一次（偵測不受提示詞影響）：判定英文、而 Whisper 也選英文 → 直接用這次結果；
    判定中文 → 用中文＋繁體提示詞重跑（只有中文段多花一次）。extra 原樣傳給 model.transcribe
    （離線精轉用 word_timestamps、hallucination_silence_threshold）。"""
    audio = np.asarray(audio, dtype=np.float32)
    secs = len(audio) / SAMPLE_RATE
    hot_terms = hot_terms_of(hotwords)
    kw = dict(condition_on_previous_text=False, beam_size=beam_size, **extra)
    if vad:
        kw.update(vad_filter=True, vad_parameters={"min_silence_duration_ms": 400})
    lang, segs = "en", None
    if allow_zh:
        it, info = model.transcribe(audio, language=None, hotwords=hotwords or None, initial_prompt=prompt or None, **kw)
        lang, _ = pick_language(getattr(info, "all_language_probs", None), secs)
        if lang == "en" and info.language == "en":
            segs = list(it)
    if segs is None:
        if lang == "zh":
            it, _ = model.transcribe(audio, language="zh", initial_prompt=zh_prompt or zh_prompt_for(hot_terms), **kw)
        else:
            it, _ = model.transcribe(audio, language="en", hotwords=hotwords or None, initial_prompt=prompt or None, **kw)
        segs = list(it)
    out = []
    for s in segs:
        if not _keep_segment(s):
            continue
        text = clean_text(s.text, lang, hot_terms, prompt)
        if not _usable(text) or (is_stock_phrase(text) and _doubtful(s)):
            continue
        out.append({"start": float(s.start), "end": float(s.end), "text": text})
    if lang == "zh" and out and cjk_ratio(" ".join(x["text"] for x in out)) < ZH_MIN_CJK_RATIO:
        lang = "en"                     # 其實是英文（夾了一兩個中文語助詞）：照英文流程斷句、翻譯
    return lang, out


def transcribe_chunk(model, audio, hotwords=None, prompt=None, allow_zh=True, beam_size=5, zh_prompt=None):
    """即時字幕的一段（≤15 秒）→ (文字, 語言 "en"/"zh", ok)。"""
    lang, segs = transcribe_window(model, audio, hotwords=hotwords, prompt=prompt, zh_prompt=zh_prompt,
                                   allow_zh=allow_zh, beam_size=beam_size)
    text = join_texts([x["text"] for x in segs], lang)
    if not _usable(text) or is_stock_phrase(text) and len(segs) > 1:
        return "", lang, False          # 拆成好幾段的客套話（"Thank you." "Bye."）一起丟
    return text, lang, True
