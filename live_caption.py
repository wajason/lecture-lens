# -*- coding: utf-8 -*-
"""
即時中英字幕 (live_caption.py) — v4
=================================
邊看英文課程/直播/發表會/新聞時，即時把電腦播放出來的聲音轉成英文字幕，本機 LLM 翻成
繁體中文；關閉視窗時依「情境」產生對應格式的筆記，存本機並同步進 Obsidian vault。
全部本機跑（faster-whisper + Ollama），不限時數。

v4 改動（2026-09-29，根據 9/22 Lecture 3 實測的失敗）：
  - **錄音自我修復**：9/22 下課休息（14:03）後就一句都沒錄到，但程式照常開著到 18:26、
    沒有任何錯誤——錄音綁死在啟動時的輸出裝置上，休息時裝置切換/串流失效後就一直
    錄到靜音，而且完全不會警告。現在：持續靜音 45 秒就重開錄音串流、若沒指定裝置則
    跟著系統預設輸出走、並掃描其他輸出裝置哪個有聲音就切過去；靜音超過 90 秒在視窗
    上顯示紅色警告（只響一聲）。筆記裡也會老實標出哪段時間沒錄到。
  - **情境(profile)**：課程/發表會/新聞/典禮/直播/一般影片各自不同的專有名詞、翻譯風格、
    摘要模板、存放位置（profiles.json）。在課表時段開啟會自動選那門課，
    並自動找到當週那一講的 PDF 簡報。
  - **簡報預載**：從當週 PDF 抽出專有名詞 → 給 Whisper 當 hotwords（只用在準確版轉錄，
    不拖慢即時預覽）+ 給翻譯當術語表；大綱給摘要當骨架，筆記依投影片順序整理。
  - **畫面擷取**：偵測畫面換頁（穩定 2 秒才拍，影片播放中不會狂拍），存成 JPG 並記下
    時間，之後可以跟 PDF 投影片頁對應，解決「只看逐字稿不知道老師在指哪張圖」。
  - **斷句合併**：沒講完的片段（沒句點、或下一段小寫開頭接著講）會併回同一句再翻譯，
    不再出現「to focus on.」→「專注於此」這種單獨殘句。
  - **翻譯帶上下文**：附前兩句當語境 + 本場術語表 + 「語音辨識可能有同音錯字」提示，
    9/22 那種 fiscal world→「財政領域」、fatality→「致命性」的錯譯會少很多。
  - **課程筆記直接進 <vault>/<notes_dir>/<prefix>_LectureN_xxx.md**，同一天同一門課
    中途重開程式的多段錄音會自動合併成一份筆記，不會散成好幾份。
  - 每場另存 JSON（逐句時間戳/畫面/靜音區段），給事後重新整理筆記用（course_notes.py）。

10/12 改動（根據 Lecture 5 實測，見 HANDOVER.md）：
  - **斷句重寫（SentenceAssembler）**：中文譯文結尾出現「……」的根因是 Whisper 在 15 秒硬切處
    自己補「...」、舊版把它當句點送翻 → 現在沒講完的半句只先顯示英文（灰字提示），等下一段
    接上才翻；停在 the/a/and/or/of… 上的「句點」也視為沒講完。10/12 實錄 361 段重播：0 句以
    「...」或懸空字結尾。
  - 回放舊課：講次以 PDF 檔名為準（不再用日期推算），不在上課時段開課程情境會提示選對那講的 PDF。
  - 沒有簡報時筆記檔名不再留「_Lecture」尾巴。
沿用：loopback 錄音 + RMS VAD 分段、faster-whisper small + vad_filter、即時預覽(interim)
與準確版分兩條線、英文辨識與中文翻譯分兩條執行緒（本機 LLM 被別的程式佔用時英文照常）、
Ollama HTTP 直連 127.0.0.1 + think=false、每 2 秒 atomic 落地、收尾補翻譯、長稿分段摘要。

用法：雙擊桌面「即時字幕」→ 出現情境選單（8 秒自動開始）。
    python live_caption.py --profile lecture --no-dialog
    python live_caption.py --slides "某份簡報.pdf"
    python live_caption.py --devices
"""

import argparse
import collections
import json
import os
import queue
import re
import sys
import threading
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # Avast TLS 攔截 HF 驗證；small 模型已在本機快取
warnings.filterwarnings("ignore", message=".*data discontinuity.*")
warnings.filterwarnings("ignore", message=".*fitz.*deprecated.*")
try:
    from soundcard.mediafoundation import SoundcardRuntimeWarning
    warnings.filterwarnings("ignore", category=SoundcardRuntimeWarning)
except Exception:
    pass
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).parent))
import asr  # noqa: E402
import llm  # noqa: E402
import slides  # noqa: E402

# ========================= 設定 =========================

BASE_DIR = Path(__file__).parent
PROFILES_PATH_DEFAULT = BASE_DIR / "profiles.json"
DEFAULT_LLM_MODEL = "qwen3.5:4b"      # 翻譯／摘要的預設本機模型（ollama pull qwen3.5:4b）


def _setting(key, default=None):
    """profiles.json 最上層的設定（vault 路徑、預設情境…）；檔案不存在就用預設值。"""
    try:
        return json.loads(Path(os.environ.get("LIVECAPTION_PROFILES") or PROFILES_PATH_DEFAULT)
                          .read_text(encoding="utf-8")).get(key, default)
    except Exception:
        return default


def default_course_profile():
    return _setting("default_course_profile") or "lecture"
PROFILES_PATH = Path(os.environ.get("LIVECAPTION_PROFILES") or (PROFILES_PATH_DEFAULT if PROFILES_PATH_DEFAULT.exists() else BASE_DIR / "profiles.example.json"))
OUT_DIR = Path(os.environ.get("LIVECAPTION_OUT_DIR") or (BASE_DIR / "transcripts"))   # 測試會導到 tests/_out
VAULT = Path(os.environ.get("LIVECAPTION_VAULT") or _setting("vault") or (BASE_DIR / "notes"))

SAMPLE_RATE = 16000
POLL = 0.25

VAD_RMS_THRESHOLD = 0.0015
VAD_PAUSE_SECONDS = 0.7
VAD_MIN_SEGMENT_SECONDS = 1.0
VAD_MAX_SEGMENT_SECONDS = 15.0
VAD_PREROLL_POLLS = 2

INTERIM_INTERVAL = 0.6
INTERIM_WINDOW_MAX = 2.5

# 錄音自我修復
DEVICE_CHECK_INTERVAL = 5.0     # 每 5 秒看一次系統預設輸出有沒有換
SILENCE_REOPEN_SECONDS = 45.0   # 連續靜音這麼久：掃其他裝置有沒有聲音，沒有就重開串流
SILENCE_WARN_SECONDS = 90.0     # 連續靜音這麼久：視窗上紅字警告
GAP_RECORD_SECONDS = 120.0      # 超過這麼久沒內容，記成「沒錄到的時段」寫進筆記

# 斷句（2026-10-12 重寫）：以「完整句子」為單位顯示與翻譯。
# 舊版把 Whisper 在切斷處自己補的「...」當成句點 → 半句話直接送翻譯 → 譯文變「……」
# （10/12 Lecture 5 實測 361 句裡 62 句，17%）。現在：沒講完的句子先顯示英文、
# 等下一段把它補完才翻；被 15 秒上限硬切的那段一定等下一段。
ENTRY_MAX_WORDS = 60            # 一筆字幕最多幾個字（只在句子邊界切，不會切在句子中間）
OPEN_MAX_WORDS = 110            # 一句話一直沒講完、長到這樣就先翻出來，避免無限等
OPEN_WAIT_FORCED = 25.0         # 被硬切的半句：最多等 25 秒（下一段最長 15 秒 + 辨識時間）
OPEN_WAIT_PAUSE = 5.0           # 停頓切的半句（句尾是懸空字＋句點）：最多等 5 秒
OPEN_WAIT_NOPUNCT = 9.0         # 停頓切、Whisper 連句點都沒補（"The distance is"）：老師多半在寫板書/指投影片，多等一下
                                # 10/13 L6：6 句「……」裡 2 句是停 5~9 秒後才接下去講完的半句

NOTE_PENDING_MARK = "完整筆記正在背景產生"   # 關窗時寫的佔位筆記；背景程式寫完完整版後會把佔位那份清掉

# 畫面擷取
CAPTURE_INTERVAL = 1.0
CAPTURE_STABLE_SECONDS = 2.0
CAPTURE_MIN_GAP = 6.0
CAPTURE_CHANGE_FRAC = 0.10
CAPTURE_MAX_FRAMES = 600
CAPTURE_SAVE_WIDTH = 1600

MAX_AUDIO_QUEUE = 10
MAX_TRANSLATE_QUEUE = 6

WHISPER_MODEL_SIZE = "small"   # CPU 外溢（GPU 被佔滿）與找不到大模型時用
# 10/27：GPU 改用 large-v3-turbo。實測 RTX 4060 Laptop：每 15 秒音訊 0.82 秒（small 0.98 秒，含中英判斷），
# 顯存 +1.2GB；跟 9B 翻譯模型同時載入共 7.7/8.2GB，翻譯仍 100% GPU、約 1 秒一句。
# 模型放專案裡的 models\（HF 快取在這台 Windows 建不了 symlink，snapshot_download 用 local_dir）。
WHISPER_GPU_MODEL = BASE_DIR / "models" / "faster-whisper-large-v3-turbo"
WHISPER_DEVICE = "auto"
# 10/27：420 → 260 字。提示越長，聽不清時越容易把提示原樣吐出來；投影片標題長片語（"What Happens When
# Calibration"）擠掉真正的術語。片段信心門檻、幻覺過濾、中英判斷都搬到 asr.py（離線精轉共用）。
HOTWORDS_MAX_CHARS = 260

OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_KEEP_ALIVE = "10m"
TRANSLATE_NUM_CTX = 4096
SUMMARY_NUM_CTX = 16384
SUMMARY_DIRECT_CHAR_LIMIT = 9000
SUMMARY_CHUNK_CHARS = 7000

_ELLIPSIS_END = re.compile(r"(?:\.\.\.|…)+[\"”']?\s*$")
_ELLIPSIS_START = re.compile(r"^\s*(?:\.\.\.|…)+\s*")
_SENT_SPLIT = re.compile(r"(?<=[.!?])[\"”']?\s+(?=[\"“'(]?[A-Z0-9])")
# 被切開的下一段，Whisper 一律把開頭大寫（"The SLAM theory"）；接回前一句時這些字改回小寫
_CONT_WORDS = {
    "The", "A", "An", "And", "But", "Or", "So", "To", "Of", "In", "On", "At", "For", "With", "That",
    "This", "These", "Those", "It", "Its", "We", "You", "They", "He", "She", "Is", "Are", "Was", "Were",
    "Be", "If", "When", "Then", "Because", "As", "From", "By", "Not", "Which", "What", "How", "Where",
    "Who", "There", "Here", "Can", "Could", "Will", "Would", "Should", "Do", "Does", "Did", "Have", "Has",
    "Had", "My", "Our", "Your", "Their", "His", "Her", "Some", "Any", "All", "Each", "Like", "Just", "Also",
    "Very", "Than", "Into", "About", "Over", "Under", "Between", "Through", "Without", "Within"}


def clean_chunk(text):
    """去掉 Whisper 在切斷處自己補的『...』。回傳 (文字, 結尾是否被切斷)。"""
    t = _ELLIPSIS_START.sub("", (text or "").strip())
    cut = bool(_ELLIPSIS_END.search(t))
    return _ELLIPSIS_END.sub("", t).rstrip(" ,;:-–"), cut


# 老師句中停頓想下一個字時（"…or the" 停兩秒），Whisper 常自己補句點 → 停在這些字上的「句點」不算句子結束
_DANGLING = {"the", "a", "an", "and", "or", "but", "of", "with", "from", "into", "than", "because",
             "whether", "my", "your", "our", "their", "its"}
# 縮寫的句點不是句尾：10/13 L6「Camera Frame No. 2 and … Frame No.」被切在 No. → 譯文「第 2 號與第...」
_ABBREV = {"no.", "nos.", "fig.", "figs.", "eq.", "eqs.", "dr.", "prof.", "mr.", "mrs.", "ms.", "vs.", "e.g.",
           "i.e.", "al.", "approx.", "sec.", "ch.", "vol.", "pp.", "st.", "jr.", "sr."}
_UNDERSCORES = re.compile(r"_{3,}")   # Whisper 聽不清時會吐「__________」（10/13 L6 出現 18 次，連翻譯都照抄）


def _norm_word(w):
    return re.sub(r"[^\w']", "", w).lower()


def _ends_with_abbrev(text):
    words = (text or "").rstrip().split()
    return bool(words) and words[-1].lower() in _ABBREV


def sentence_complete(text):
    t = (text or "").rstrip()
    if not t or not t.endswith((".", "?", "!", "\"", "”", "。", "？", "！")) or _ELLIPSIS_END.search(t):
        return False
    return _norm_word(t.split()[-1]) not in _DANGLING and not _ends_with_abbrev(t)


def _match_case(new, old):
    return new[:1].upper() + new[1:] if old[:1].isupper() else new


def fix_asr_text(text, fixes=None, corpus=""):
    """Whisper 的固定錯誤修正。fixes 來自 profile 的 asr_fixes：[{when, pattern, replace}]，
    只在投影片文字（corpus，小寫）有出現 when 那個詞時才套用——例如投影片有 depth，才把
    death/data estimation 改回 depth estimation（10/13 L6 錯了 17 次），別的課不受影響。"""
    t = re.sub(r"\s{2,}", " ", _UNDERSCORES.sub(" ", text or "")).strip()
    if asr.has_cjk(t):
        t = asr.to_traditional(t)
    for fx in fixes or []:
        when = (fx.get("when") or "").lower()
        if when and when not in (corpus or ""):
            continue
        try:
            t = re.sub(fx["pattern"], lambda m: _match_case(m.expand(fx["replace"]), m.group(0)), t, flags=re.I)
        except (re.error, KeyError, IndexError):
            continue
    return t if re.search(r"[A-Za-z0-9㐀-鿿]", t) else ""   # 10/27 起有中文段（lang="zh"），不能當空字串丟掉


def join_continuation(prev, nxt):
    if not prev:
        return nxt
    # 切點附近的字常被兩段都聽到（"…or the" + "The SLAM…"）→ 去掉重複的那 1~4 個字
    pw, nw = prev.split(), nxt.split()
    for k in range(min(4, len(pw), len(nw)), 0, -1):
        if [_norm_word(w) for w in pw[-k:]] == [_norm_word(w) for w in nw[:k]]:
            nxt = " ".join(nw[k:])
            break
    if not nxt:
        return prev
    if not sentence_complete(prev):
        prev = prev.rstrip()
        if prev.endswith(".") and not prev.endswith("..") and not _ends_with_abbrev(prev):
            prev = prev[:-1]   # "…or the." 是 Whisper 在停頓處補的句點，接回去要拿掉（"No." 這種縮寫的不算）
        head, _, rest = nxt.partition(" ")
        if head in _CONT_WORDS:
            nxt = head.lower() + (" " + rest if rest else "")
    return prev.rstrip() + " " + nxt.lstrip()


def pack_sentences(text, max_words=ENTRY_MAX_WORDS):
    """切成完整句子，再把短句裝箱成每筆 ≤ max_words 字（只在句子邊界切；縮寫的句點不算邊界）。"""
    sents = []
    for s in (x.strip() for x in _SENT_SPLIT.split(text) if x.strip()):
        if sents and _ends_with_abbrev(sents[-1]):
            sents[-1] += " " + s
        else:
            sents.append(s)
    groups, cur = [], ""
    for s in sents:
        if cur and len((cur + " " + s).split()) > max_words:
            groups.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        groups.append(cur)
    return groups


class SentenceAssembler:
    """把一段段辨識結果組成完整句子。feed() 回傳動作 (kind, key, text, is_open, t)：
    kind="new" 新增一筆 / "update" 改寫還沒講完的那筆；is_open=True 代表句子未完、先別翻。"""

    def __init__(self):
        self.open = None
        self._k = 0

    def feed(self, raw, t, forced, now):
        text, cut = clean_chunk(raw)
        if not text:
            return []
        first_key, first_t = None, t
        if self.open:
            base = self.open["text"]
            # 被硬切那段 Whisper 有時還是補了句點；下一段小寫開頭代表其實是同一句
            if self.open["forced"] and base.endswith(".") and text[:1].islower() and not _ends_with_abbrev(base):
                base = base[:-1]
            text, first_key, first_t = join_continuation(base, text), self.open["key"], self.open["t"]
            self.open = None
        groups = pack_sentences(text)
        tail_open = cut or forced or not sentence_complete(groups[-1])
        acts = []
        for k, g in enumerate(groups):
            keep = k == len(groups) - 1 and tail_open and len(g.split()) < OPEN_MAX_WORDS
            if k == 0 and first_key is not None:
                kind, key = "update", first_key
            else:
                self._k += 1
                kind, key = "new", self._k
            tt = first_t if k == 0 else t
            acts.append((kind, key, g, keep, tt))
            if keep:
                no_punct = not g.rstrip().endswith((".", "?", "!", "\"", "”"))
                wait = OPEN_WAIT_FORCED if forced else (OPEN_WAIT_NOPUNCT if no_punct else OPEN_WAIT_PAUSE)
                self.open = {"key": key, "text": g, "t": tt, "forced": forced, "deadline": now + wait}
        return acts

    def expire(self, now, force=False):
        """等不到下一段（講者停了）→ 回傳要照現有內容送翻的那筆 key。"""
        if self.open and (force or now >= self.open["deadline"]):
            key, self.open = self.open["key"], None
            return key
        return None

    def deadline(self):
        return self.open["deadline"] if self.open else None


def log(msg: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ========================= 情境 (profile) =========================

def load_profiles():
    try:
        return json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        log(f"[情境] profiles.json 讀取失敗，只用一般模式：{e}")
        return {"default": "general", "profiles": {"general": {
            "label": "一般影片", "kind": "general", "notes_dir": "字幕筆記"}}}


def autodetect_profile_key(cfg, now):
    hm = now.strftime("%H:%M")
    for key, p in cfg["profiles"].items():
        s = p.get("schedule")
        if s and now.weekday() in s.get("weekdays", []) and s.get("start", "00:00") <= hm <= s.get("end", "23:59"):
            return key
    return cfg.get("default", "general")


def auto_slides_for(profile, today):
    if profile.get("slides_dir") and profile.get("first_session"):
        n = slides.lecture_no_for_date(profile["first_session"], today)
        return slides.find_lecture_pdf(profile["slides_dir"], n), n
    return None, None


def lecture_no_from_name(path):
    m = re.search(r"lecture\s*0?(\d+)", Path(path).name, re.I) if path else None
    return int(m.group(1)) if m else None


def choose_session(cfg, args):
    """開頭的情境選單。回傳 dict 或 None（使用者取消）。8 秒沒動就用預設值開始。"""
    now = datetime.now()
    keys = list(cfg["profiles"].keys())
    default_key = args.profile if args.profile in cfg["profiles"] else autodetect_profile_key(cfg, now)

    def defaults_for(key):
        p = cfg["profiles"][key]
        pdf, n = auto_slides_for(p, now.date())
        if args.slides:
            pdf, n = args.slides, lecture_no_from_name(args.slides)
        cap = p.get("capture_screen", False) and not args.no_capture
        return pdf, n, cap

    if args.no_dialog:
        pdf, n, cap = defaults_for(default_key)
        return {"key": default_key, "slides": pdf, "lecture_no": n, "capture": cap}

    import tkinter as tk
    from tkinter import filedialog, ttk

    root = tk.Tk()
    root.title("即時字幕 — 選擇情境")
    root.attributes("-topmost", True)
    root.configure(bg="#161616", padx=16, pady=14)
    fg, bg = "#eeeeee", "#161616"
    font = ("Microsoft JhengHei", 11)
    result = {"ok": False}

    tk.Label(root, text="這次要聽什麼？", fg=fg, bg=bg, font=("Microsoft JhengHei", 13, "bold")).grid(
        row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
    labels = [cfg["profiles"][k]["label"] for k in keys]
    combo = ttk.Combobox(root, values=labels, state="readonly", width=46, font=font)
    combo.current(keys.index(default_key))
    combo.grid(row=1, column=0, columnspan=3, sticky="we")

    pdf_hint_text = "簡報 PDF（可省略；有的話辨識/翻譯/筆記都會更準）"
    replay_hint_text = "簡報 PDF：現在不是上課時段——如果是回放以前的課，請按「選擇…」挑那一講的 PDF（講次跟著 PDF 檔名走）"
    pdf_hint = tk.Label(root, text=pdf_hint_text, fg="#aaaaaa", bg=bg, font=("Microsoft JhengHei", 9),
                        justify="left", wraplength=440)
    pdf_hint.grid(row=2, column=0, columnspan=3, sticky="w", pady=(12, 2))
    slides_var = tk.StringVar()
    entry = tk.Entry(root, textvariable=slides_var, width=46, font=("Segoe UI", 9))
    entry.grid(row=3, column=0, columnspan=2, sticky="we")
    cap_var = tk.BooleanVar()
    state = {"n": None}

    def apply_defaults(key):
        pdf, n, cap = defaults_for(key)
        slides_var.set(pdf or "")
        state["n"] = n
        cap_var.set(bool(cap))
        replay = cfg["profiles"][key].get("kind") == "lecture" and autodetect_profile_key(cfg, now) != key
        pdf_hint.config(text=replay_hint_text if replay else pdf_hint_text, fg="#ffcc66" if replay else "#aaaaaa")

    def pick_pdf():
        stop_countdown()
        f = filedialog.askopenfilename(title="選擇簡報 PDF", filetypes=[("PDF", "*.pdf")],
                                       initialdir=os.path.dirname(slides_var.get()) or None)
        if f:
            slides_var.set(f)
            state["n"] = lecture_no_from_name(f)

    tk.Button(root, text="選擇…", command=pick_pdf).grid(row=3, column=2, padx=(6, 0))
    tk.Checkbutton(root, text="擷取畫面換頁（事後對應投影片 / 畫面）", variable=cap_var, fg=fg, bg=bg,
                   command=lambda: stop_countdown(),
                   selectcolor="#333333", activebackground=bg, activeforeground=fg,
                   font=("Microsoft JhengHei", 10)).grid(row=4, column=0, columnspan=3, sticky="w", pady=(10, 0))
    cd = tk.Label(root, text="", fg="#66c2ff", bg=bg, font=("Microsoft JhengHei", 9))
    cd.grid(row=5, column=0, columnspan=2, sticky="w", pady=(10, 0))

    countdown = {"n": 8, "on": True}

    def stop_countdown(*_):
        countdown["on"] = False
        cd.config(text="")

    def start(*_):
        key = keys[combo.current()]
        pdf = slides_var.get().strip() or None
        if pdf and not os.path.exists(pdf):
            pdf = None
        # 講次以 PDF 檔名為準：回放舊課（例如週三補錄 Lecture 3）時，日期推算的講次是錯的
        result.update(ok=True, key=key, slides=pdf,
                      lecture_no=lecture_no_from_name(pdf) or state["n"], capture=bool(cap_var.get()))
        root.destroy()

    def cancel(*_):
        result["ok"] = False
        root.destroy()

    tk.Button(root, text="開始", width=10, command=start).grid(row=5, column=2, pady=(10, 0), sticky="e")
    combo.bind("<<ComboboxSelected>>", lambda e: (stop_countdown(), apply_defaults(keys[combo.current()])))
    for w in (combo, entry):
        w.bind("<Button-1>", stop_countdown, add="+")
    root.bind("<Return>", start)
    root.bind("<Escape>", cancel)
    root.protocol("WM_DELETE_WINDOW", cancel)
    apply_defaults(default_key)

    def tick():
        if not countdown["on"]:
            return
        if countdown["n"] <= 0:
            start()
            return
        cd.config(text=f"{countdown['n']} 秒後自動開始（點選任何欄位可取消倒數）")
        countdown["n"] -= 1
        root.after(1000, tick)

    root.after(0, tick)
    root.mainloop()
    return result if result.get("ok") else None


def prepare_material(profile, slides_pdf):
    """簡報 → 專有名詞 / 大綱 / 標題 / 全文（小寫，給 asr_fixes 判斷要不要套用）。沒有簡報就只用 profile 的 base_terms。"""
    base = list(profile.get("base_terms") or [])
    mat = {"terms": base, "outline": "", "title": "", "pages": 0, "corpus": ""}
    if slides_pdf:
        try:
            pages = slides.extract_pages(slides_pdf)
            mat.update(terms=slides.lecture_terms(pages, lecture_no_from_name(slides_pdf), base_terms=base,
                                                  domain_terms=profile.get("domain_terms") or ()),
                       outline=slides.build_outline(pages), title=slides.lecture_title(slides_pdf), pages=len(pages),
                       corpus="\n".join(pages).lower())
        except Exception as e:
            log(f"[簡報] 讀取失敗（不影響字幕）：{e}")
    mat["hotwords"] = hotwords_from_terms(mat["terms"], exclude=profile.get("hotword_exclude"))
    mat["zh_prompt"] = asr.zh_prompt_for(asr.hot_terms_of(mat["hotwords"]))
    return mat


def hotwords_from_terms(terms, max_chars=HOTWORDS_MAX_CHARS, exclude=()):
    """術語 → Whisper hotwords。只放 1~3 個字的術語：投影片標題式的長片語（"Configuration Space of
    Omni-Directional"）不是會被念出來的詞，只會佔預算、增加 Whisper 把提示原樣吐出來的機會。
    exclude：profile 的 hotword_exclude（講者名字等，聽不清時最容易被硬塞進逐字稿）。"""
    ex = {x.lower() for x in exclude or ()}
    hot, used = [], 0
    for t in terms or []:
        if len(t.split()) > 3 or t.lower() in ex or used + len(t) + 2 > max_chars:
            continue
        hot.append(t)
        used += len(t) + 2
    return ", ".join(hot) or None


# ========================= Ollama =========================

# 翻譯／摘要用的模型：預設本機 Ollama（免費、離線）。profiles.json 的 "translator" 或命令列 --llm-provider
# 可以換成 chatgpt／gemini／openrouter／lmstudio／anthropic（見 llm.py）。
TRANSLATOR = {"provider": "ollama", "keep_alive": OLLAMA_KEEP_ALIVE}


def ollama_chat(messages, model, num_ctx=TRANSLATE_NUM_CTX, temperature=0.2, timeout=60.0):
    cfg = dict(TRANSLATOR)
    if cfg.get("provider", "ollama") == "ollama":
        cfg["model"] = model         # 其他後端沒指定模型就用 llm.PRESETS 的預設
    out = llm.chat(messages, cfg, temperature=temperature, timeout=timeout, num_ctx=num_ctx)
    if not out:
        log(f"[LLM失敗] {llm.describe(cfg)} 沒有回應")
    return out


_STYLE = {
    "lecture": "這是大學課堂講課，用清楚的學術口語。技術術語保留英文或用正確的學術中文譯名。",
    "launch_event": "這是產品發表會，產品名、型號、規格數字保持原文，語氣精準。",
    "news": "這是新聞/官方談話，用正式新聞用語，數字、單位、人名、機構名要精確。",
    "ceremony": "這是典禮/活動，語氣自然流暢。",
    "livestream": "這是直播閒聊，保持口語、輕鬆，網路用語可以直接用台灣常見說法。",
    "general": "語氣自然口語。",
}
_ASR_HINT = {}      # kind → 「這類內容常見的同音錯字」提示；profiles.json 的 asr_hint 會填進來


def translate_to_zh(en, model, kind="general", terms=None, context=None, timeout=60.0):
    sys_msg = ("你是即時字幕翻譯員。把英文字幕翻成道地、通順的繁體中文（台灣用語），維持原意與語氣。"
               "只輸出翻譯本身，不要加註解、不要加引號、不要重複原文、不要加拼音。\n"
               + _STYLE.get(kind, _STYLE["general"]) + "\n"
               "英文是語音辨識的結果，可能有同音錯字，請依上下文與專有名詞判斷原意後再翻"
               + _ASR_HINT.get(kind, "") + "。")
    if terms:
        sys_msg += "\n本場專有名詞（出現時照這個拼法理解，不要音譯或亂翻）：" + ", ".join(terms[:40])
    user = (f"前文（只供理解語境，不要翻譯）：\n{context}\n\n" if context else "") + f"請翻譯：\n{en}"
    zh = ollama_chat([{"role": "system", "content": sys_msg}, {"role": "user", "content": user}],
                     model=model, num_ctx=TRANSLATE_NUM_CTX, temperature=0.2, timeout=timeout)
    return zh or "（翻譯逾時，本機LLM可能忙線中）"


def is_untranslated(zh) -> bool:
    return (not zh) or zh.startswith("(") or zh.startswith("（")


# ========================= 摘要（依情境） =========================

_TEMPLATES = {
    "lecture": (
        "你是認真的研究生助教，要把一堂英文課整理成能直接拿來複習的中文課堂筆記。\n"
        "你會拿到：(1) 本講投影片大綱（p頁碼: 標題 — 內容）(2) 老師上課的即時轉錄逐字稿或分段重點"
        "（語音辨識有錯字，請依投影片的正確術語修正理解；逐字稿可能只涵蓋部分時段）。\n"
        "寫法：以投影片的順序與結構為骨架，把老師口頭補充的解釋、舉例、強調的話填進對應段落；"
        "逐字稿沒涵蓋到的投影片段落，照投影片內容整理並在小標題後標註〔僅投影片，無錄音〕。\n\n"
        "輸出格式（Markdown）：\n"
        "## 一句話總結\n\n## 重點摘要\n（5~8條）\n\n"
        "## 詳細筆記\n（用 ### 小標題依投影片順序分節，每節標註對應頁碼如（p12-15），"
        "內容寫：這幾頁在講什麼、老師怎麼解釋、舉了什麼例子）\n\n"
        "## 專有名詞表\n（表格：英文 | 中文 | 一句話解釋，只列本講真的出現的）\n\n"
        "## 老師特別強調 / 可能考點\n\n## 延伸思考\n（2~3個值得想的問題）\n\n"
        "只根據提供的內容整理，不要編造老師沒講、投影片沒有的東西。"),
    "launch_event": (
        "你是科技媒體編輯，把這場發表會整理成中文重點。\n輸出格式：\n"
        "## 一句話總結\n## 發表了什麼\n（產品/功能，逐項）\n## 規格與數字\n（型號、規格、價格、上市時間）\n"
        "## 亮點與爭議\n## 對市場/使用者的意義\n\n只根據逐字稿整理，不確定的數字要標註「逐字稿不清楚」。"),
    "news": (
        "你是財經/國際新聞編輯，把這段新聞或官方談話整理成中文重點。\n輸出格式：\n"
        "## 一句話總結\n## 事件與人物\n（誰、何時、何地、宣布了什麼）\n## 關鍵發言與數字\n（盡量保留原話意思）\n"
        "## 可能影響\n（市場/政策/產業）\n## 後續觀察點\n\n只根據逐字稿整理，不要加入逐字稿沒有的推測。"),
    "ceremony": (
        "把這場典禮/活動整理成中文紀錄。\n輸出格式：\n## 一句話總結\n## 流程與重要時刻\n"
        "## 得獎者 / 致詞重點\n## 值得記住的片段\n\n只根據逐字稿整理。"),
    "livestream": (
        "把這段直播整理成輕鬆但有重點的中文紀錄，不用硬擠結論。\n輸出格式：\n## 一句話總結\n"
        "## 聊了哪些話題\n## 有趣片段 / 梗\n## 重要公告（如果有）\n\n只根據逐字稿整理。"),
    "general": (
        "你是專業筆記整理助理。先判斷這段內容的性質（學術/財經會議/新聞/官方談話/直播/典禮/發表會…），"
        "再用最適合的角度整理。\n輸出格式：\n## 內容類型\n（一行）\n## 重點摘要\n（3~6條）\n"
        "## 詳細筆記\n（知識密度高就寫詳細，閒聊類簡短即可）\n## 值得記住的細節\n\n只根據逐字稿整理。"),
}


def _entries_text(entries):
    rows = []
    for r in entries:
        zh = r.get("zh")
        if r.get("lang") == "zh":
            rows.append(f"[{r['ts']}] （講者講中文）{r['en']}")
            continue
        rows.append(f"[{r['ts']}] {r['en']}" + (f"\n（中譯：{zh}）" if zh and not is_untranslated(zh) else ""))
    return rows


def _split_chunks(rows, max_chars):
    chunks, cur, n = [], [], 0
    for r in rows:
        if cur and n + len(r) > max_chars:
            chunks.append("\n".join(cur))
            cur, n = [], 0
        cur.append(r)
        n += len(r)
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def summarize(entries, model, kind, outline="", title="", progress=None):
    if not entries:
        return "（本場沒有擷取到有效內容，無法產生摘要）"
    rows = _entries_text(entries)
    full = "\n".join(rows)
    if len(full) <= SUMMARY_DIRECT_CHAR_LIMIT:
        body, note = full, "以下是逐字稿。"
    else:
        chunks = _split_chunks(rows, SUMMARY_CHUNK_CHARS)
        parts = []
        for i, ch in enumerate(chunks, 1):
            if progress:
                progress(f"內容較長，正在分段整理重點…（{i}/{len(chunks)}）")
            hint = f"（本場主題：{title}）" if title else ""
            s = ollama_chat([
                {"role": "system", "content":
                    f"這是一段較長逐字稿依時間切成 {len(chunks)} 段中的第 {i} 段{hint}。用繁體中文條列這段講了什麼："
                    "保留具體例子、數字、人名、專有名詞與老師/講者強調的話，不要下總結語，不要編造。"
                    "語音辨識可能有同音錯字，請依上下文判斷原意。"},
                {"role": "user", "content": ch}], model=model, num_ctx=SUMMARY_NUM_CTX, timeout=240.0)
            parts.append(f"【第{i}/{len(chunks)}段（{ch[1:9]}起）】\n{s}")
        body, note = "\n\n".join(parts), f"內容較長，以下是依時間切成 {len(chunks)} 段各自濃縮的重點（不是原文）。"
    if progress:
        progress("正在彙整成最終筆記…")
    user = ""
    if outline:
        user += f"=== 本講投影片大綱（{title}）===\n{outline}\n\n"
    user += f"=== 錄音內容（{note}）===\n{body}"
    out = ollama_chat([{"role": "system", "content": _TEMPLATES.get(kind, _TEMPLATES["general"])},
                       {"role": "user", "content": user}], model=model, num_ctx=SUMMARY_NUM_CTX, timeout=420.0)
    return out or "（摘要產生失敗：本機LLM逾時，逐字稿已完整保存，可稍後用 course_notes.py 重新整理）"


def coverage_lines(entries, gaps):
    """老實寫出這份筆記的錄音涵蓋範圍，避免讀的人以為整堂課都在裡面。"""
    if not entries:
        return ["（沒有錄到內容）"]
    t0, t1 = entries[0]["t"], entries[-1]["t"]
    fmt = lambda t: datetime.fromtimestamp(t).strftime("%H:%M")  # noqa: E731
    out = [f"- 有錄到內容：{fmt(t0)} – {fmt(t1)}（共 {len(entries)} 句）"]
    holes = []
    for a, b in zip(entries, entries[1:]):
        if b["t"] - a["t"] >= GAP_RECORD_SECONDS:
            holes.append((a["t"], b["t"]))
    for g in gaps or []:
        if g.get("to") and g["to"] - g["from"] >= GAP_RECORD_SECONDS and not any(h[0] <= g["from"] <= h[1] for h in holes):
            holes.append((g["from"], g["to"]))
    for a, b in sorted(holes):
        out.append(f"- ⚠️ {fmt(a)} – {fmt(b)} 沒有內容（{int((b - a) // 60)} 分鐘；可能是下課休息、影片暫停，或錄音裝置切換）")
    return out


# ========================= Whisper =========================

def pick_device(pref):
    if pref != "auto":
        return pref
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def transcribe_segment(model, audio, hotwords=None, prompt=None, zh_prompt=None, allow_zh=True, beam_size=5):
    """一段音訊 → (文字, 語言 "en"/"zh", ok)。中英判斷、繁體轉換、幻覺過濾都在 asr.transcribe_chunk。"""
    return asr.transcribe_chunk(model, audio, hotwords=hotwords, prompt=prompt, zh_prompt=zh_prompt,
                                allow_zh=allow_zh, beam_size=beam_size)


def load_whisper():
    from faster_whisper import WhisperModel
    device = pick_device(WHISPER_DEVICE)
    ct = "int8_float16" if device == "cuda" else "int8"
    name = str(WHISPER_GPU_MODEL) if device == "cuda" and (WHISPER_GPU_MODEL / "model.bin").exists() else WHISPER_MODEL_SIZE
    try:
        model = WhisperModel(name, device=device, compute_type=ct)
    except Exception as e:
        log(f"[初始化] ⚠️ {device} 啟動失敗（{str(e)[:120]}），退回 CPU")
        device, name = "cpu", WHISPER_MODEL_SIZE
        model = WhisperModel(name, device="cpu", compute_type="int8")
    log(f"[初始化] Whisper {Path(name).name} on {device}")
    try:  # 暖機：第一次呼叫的 kernel 編譯成本別落在使用者第一句話上
        transcribe_segment(model, np.zeros(SAMPLE_RATE, dtype=np.float32))
    except Exception:
        pass
    return model, device


# ========================= 錄音（會自我修復） =========================

def poll_rms(data):
    try:
        return float(np.sqrt(np.mean(np.asarray(data, dtype=np.float64) ** 2)))
    except Exception:
        return 0.0


def tail_pieces(pieces, max_seconds, poll):
    return pieces[-max(1, int(round(max_seconds / poll))):]


class Recorder(threading.Thread):
    """錄系統輸出（loopback）+ 停頓分段 + 即時預覽。
    9/22 教訓：錄音綁死在啟動時的裝置，休息時裝置一換/串流失效就永遠錄到靜音，而且不會報錯。
    所以這裡：沒指定裝置就跟著系統預設輸出走；連續靜音就掃其他輸出裝置、找有聲音的切過去，
    都沒聲音就重開串流（睡眠/鎖定後的失效串流重開就好）；例外不讓執行緒死掉，重開再錄。"""

    def __init__(self, device_name, pinned, audio_queue, interim_queue, stop_flag, state):
        super().__init__(daemon=True)
        self.pinned = pinned
        self.device_name = device_name
        self.override = None
        self._last_default = None
        self.audio_queue = audio_queue
        self.interim_queue = interim_queue
        self.stop_flag = stop_flag
        self.state = state

    def _resolve_target(self, sc):
        if self.pinned:
            return self.device_name
        default = sc.default_speaker().name
        if default != self._last_default:
            if self._last_default is not None:
                log(f"[錄音] 系統預設輸出換成「{default}」，跟著切過去")
            self._last_default = default
            self.override = None
        return self.override or default

    def _probe(self, sc, current):
        best = None
        for spk in sc.all_speakers():
            if spk.name == current:
                continue
            try:
                mic = sc.get_microphone(spk.name, include_loopback=True)
                with mic.recorder(samplerate=SAMPLE_RATE, blocksize=int(SAMPLE_RATE * 0.25)) as r:
                    data = r.record(numframes=int(SAMPLE_RATE * 0.6))
                rms = poll_rms(data.mean(axis=1) if data.ndim > 1 else data)
                if rms >= VAD_RMS_THRESHOLD and (best is None or rms > best[1]):
                    best = (spk.name, rms)
            except Exception:
                continue
        return best

    def run(self):
        import soundcard as sc
        while not self.stop_flag.is_set():
            try:
                name = self._resolve_target(sc)
                dev = sc.get_microphone(name, include_loopback=True)
            except Exception as e:
                self.state["error"] = f"找不到輸出裝置：{e}"
                log(f"[錄音] 找不到裝置：{e}（3 秒後重試）")
                time.sleep(3)
                continue
            self.state.update(device=name, error=None)
            try:
                reason = self._record(sc, dev, name)
            except Exception as e:
                reason = "error"
                self.state["error"] = f"錄音中斷：{e}"
                log(f"[錄音] 串流中斷：{e}（2 秒後重開）")
                time.sleep(2)
            if reason == "stop":
                break
            self.state["reopens"] = self.state.get("reopens", 0) + 1
        log("[錄音] 已停止")

    def _record(self, sc, dev, name):
        opened = time.time()
        with dev.recorder(samplerate=SAMPLE_RATE, blocksize=int(SAMPLE_RATE * POLL)) as rec:
            if self.state.get("reopens", 0) == 0:
                log(f"[錄音] 開始聆聽「{name}」")
            speaking, seg, seg_start, silence_run, last_interim = False, [], 0.0, 0.0, 0.0
            preroll = collections.deque(maxlen=VAD_PREROLL_POLLS)
            last_check = time.time()

            def emit_final(pieces, t0, forced=False):
                # forced=True：講話還沒停就被 15 秒上限硬切（句子幾乎一定被切在中間）
                if not pieces:
                    return
                while self.audio_queue.qsize() >= MAX_AUDIO_QUEUE:
                    try:
                        self.audio_queue.get_nowait()
                    except queue.Empty:
                        break
                self.audio_queue.put((np.concatenate(pieces, axis=0), t0, forced))

            while not self.stop_flag.is_set():
                piece = rec.record(numframes=int(SAMPLE_RATE * POLL))
                if piece.ndim > 1:
                    piece = piece.mean(axis=1)
                now = time.time()
                is_speech = poll_rms(piece) >= VAD_RMS_THRESHOLD
                if is_speech:
                    self.state["last_voice"] = now

                if not speaking:
                    preroll.append(piece)
                    if is_speech:
                        speaking, seg, seg_start, silence_run, last_interim = True, list(preroll), now, 0.0, now
                else:
                    seg.append(piece)
                    silence_run = 0.0 if is_speech else silence_run + POLL
                    duration = now - seg_start
                    if is_speech and now - last_interim >= INTERIM_INTERVAL:
                        last_interim = now
                        try:
                            self.interim_queue.put_nowait(np.concatenate(tail_pieces(seg, INTERIM_WINDOW_MAX, POLL)))
                        except queue.Full:
                            pass
                    if silence_run >= VAD_PAUSE_SECONDS or duration >= VAD_MAX_SEGMENT_SECONDS:
                        forced = duration >= VAD_MAX_SEGMENT_SECONDS and is_speech
                        if duration >= VAD_MIN_SEGMENT_SECONDS:
                            emit_final(seg, seg_start, forced)
                        if forced:
                            seg, seg_start, silence_run, last_interim = [], now, 0.0, now
                        else:
                            speaking, seg = False, []
                            preroll.clear()

                if now - last_check >= DEVICE_CHECK_INTERVAL:
                    last_check = now
                    if not self.pinned:
                        try:
                            if self._resolve_target(sc) != name:
                                if speaking:
                                    emit_final(seg, seg_start, True)
                                return "device_changed"
                        except Exception:
                            pass
                    silent_for = now - max(self.state.get("last_voice", 0.0), opened)
                    if not speaking and silent_for >= SILENCE_REOPEN_SECONDS and now - opened >= SILENCE_REOPEN_SECONDS:
                        if not self.pinned:
                            found = self._probe(sc, name)
                            if found:
                                log(f"[錄音] 「{name}」一直沒聲音，但「{found[0]}」有 → 切過去")
                                self.override = found[0]
                                return "switch"
                        return "silence_reopen"   # 重開串流：睡眠/鎖定後失效的串流重開就好

            if speaking and seg:
                emit_final(seg, seg_start)
        return "stop"


# ========================= 畫面擷取（換頁偵測） =========================

class ScreenCapturer(threading.Thread):
    """每秒看一次主螢幕縮圖；畫面有明顯變化、且之後穩定 2 秒（不是影片播放中）才存一張。
    字幕視窗本身的區域會被遮掉不算，否則字幕一更新就會被當成換頁。"""

    def __init__(self, out_dir, stop_flag, mask_state, frames, lock):
        super().__init__(daemon=True)
        self.out_dir, self.stop_flag, self.mask_state = out_dir, stop_flag, mask_state
        self.frames, self.lock = frames, lock

    def _keep_mask(self, size):
        W, H = size
        keep = np.ones((54, 96), bool)
        r, sw = self.mask_state.get("rect"), self.mask_state.get("screen_w")
        if r and sw:
            s = W / float(sw)
            x0, y0, x1, y1 = (int(r[0] * s / W * 96), int(r[1] * s / H * 54),
                              int(r[2] * s / W * 96) + 1, int(r[3] * s / H * 54) + 1)
            keep[max(0, y0):min(54, y1), max(0, x0):min(96, x1)] = False
        return keep

    @staticmethod
    def _frac(a, b, keep):
        return float(((np.abs(a - b) > 18) & keep).sum()) / max(1, int(keep.sum()))

    # 10/27：擷取的是整個螢幕，使用者切去聊天軟體時也會被存下來（10/20 的畫面裡有 Discord），
    # 對投影片又必定失敗。前景視窗是這些程式、或瀏覽器分頁標題是這些網站時就不存。
    _PRIVATE_EXE = {"discord.exe", "line.exe", "telegram.exe", "whatsapp.exe", "messenger.exe", "signal.exe",
                    "slack.exe", "outlook.exe", "olk.exe", "thunderbird.exe", "wechat.exe", "weixin.exe", "kakaotalk.exe"}
    _PRIVATE_TITLE = re.compile(r"discord|gmail|outlook|facebook|messenger|instagram|\bline\b|telegram|whatsapp|"
                                r"收件匣|信箱", re.I)

    @classmethod
    def _private_foreground(cls):
        try:
            import ctypes
            import psutil
            u32 = ctypes.windll.user32
            hwnd = u32.GetForegroundWindow()
            buf = ctypes.create_unicode_buffer(512)
            u32.GetWindowTextW(hwnd, buf, 512)
            pid = ctypes.c_ulong()
            u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            exe = psutil.Process(pid.value).name().lower()
            return exe in cls._PRIVATE_EXE or bool(cls._PRIVATE_TITLE.search(buf.value or ""))
        except Exception:
            return False

    def run(self):
        from PIL import Image, ImageGrab
        self.out_dir.mkdir(parents=True, exist_ok=True)
        prev = saved = None
        changed_at, last_save, warned = None, 0.0, False
        while not self.stop_flag.is_set():
            t0 = time.time()
            try:
                img = ImageGrab.grab()
            except Exception as e:
                if not warned:
                    log(f"[畫面] 擷取失敗（不影響字幕）：{e}")
                    warned = True
                time.sleep(5)
                continue
            small = np.asarray(img.convert("L").resize((96, 54), Image.BILINEAR), dtype=np.float32)
            keep = self._keep_mask(img.size)
            if prev is not None and self._frac(prev, small, keep) > CAPTURE_CHANGE_FRAC:
                changed_at = t0
            prev = small
            stable = changed_at is None or t0 - changed_at >= CAPTURE_STABLE_SECONDS
            new_scene = saved is None or self._frac(saved, small, keep) > CAPTURE_CHANGE_FRAC
            if (stable and new_scene and t0 - last_save >= CAPTURE_MIN_GAP and len(self.frames) < CAPTURE_MAX_FRAMES
                    and not self._private_foreground()):
                ts = datetime.fromtimestamp(t0)
                fname = ts.strftime("%H%M%S") + ".jpg"
                out = img.convert("RGB")
                if out.width > CAPTURE_SAVE_WIDTH:
                    out = out.resize((CAPTURE_SAVE_WIDTH, int(out.height * CAPTURE_SAVE_WIDTH / out.width)), Image.BILINEAR)
                try:
                    out.save(self.out_dir / fname, quality=72)
                    with self.lock:
                        self.frames.append({"t": t0, "ts": ts.strftime("%H:%M:%S"), "file": fname})
                    saved, last_save, changed_at = small, t0, None
                except Exception as e:
                    log(f"[畫面] 存檔失敗：{e}")
            time.sleep(max(0.0, CAPTURE_INTERVAL - (time.time() - t0)))


# ========================= 落地（逐字稿 .md + .json） =========================

def _atomic_write(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_session_files(md_path, meta, entries, frames, gaps, zh_enabled, summary=None):
    data = dict(meta, entries=entries, frames=frames, gaps=gaps, updated=datetime.now().isoformat(timespec="seconds"))
    _atomic_write(md_path.with_suffix(".json"), json.dumps(data, ensure_ascii=False, indent=1))
    lines = ["# 即時字幕逐字稿", "",
             f"情境：{meta.get('profile_label', '')}", f"開始時間：{meta['session_start']}",
             f"最後更新：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", f"擷取句數：{len(entries)}"]
    if meta.get("slides"):
        lines.append(f"簡報：{meta['slides']}")
    if frames:
        lines.append(f"畫面擷取：{len(frames)} 張（{md_path.stem}_frames/）")
    lines += ["", summary if summary is not None else "（摘要將於關閉字幕視窗時自動產生）", "", "---", "", "## 逐字稿", ""]
    for r in entries:
        lines.append(f"**[{r['ts']}]**")
        if r.get("lang") == "zh":      # 老師講中文：原話（已轉繁體），沒有翻譯
            lines += [f"中文原音: {r['en']}", ""]
            continue
        lines.append(f"EN: {r['en']}")
        if zh_enabled:
            zh = r.get("zh")
            lines.append(f"ZH: {zh if zh else '（翻譯中...）'}")
        lines.append("")
    _atomic_write(md_path, "\n".join(lines))


def sibling_sessions(profile_key, day, exclude):
    """同一天、同一情境、之前中途重開程式留下的其他錄音段（要合併進同一份筆記）。"""
    out = []
    for p in sorted(OUT_DIR.glob(f"字幕_{day.strftime('%Y%m%d')}_*.json")):
        if p.with_suffix(".md") == exclude:
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("profile") == profile_key:
            out.append(d)
    return out


# ========================= 寫進 Obsidian =========================

def _safe(s, n=30):
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", s or "").strip()[:n]


def obsidian_note_path(profile, meta, summary):
    notes_dir = VAULT / profile.get("notes_dir", "字幕筆記")
    notes_dir.mkdir(parents=True, exist_ok=True)
    start = datetime.fromisoformat(meta["session_start"])
    if profile.get("kind") == "lecture" and meta.get("lecture_no"):
        slug = slides.slug(meta.get("title") or "")   # 沒簡報時沒有標題，就不要留一個尾巴底線
        name = f"{profile.get('note_prefix', 'Lecture')}{meta['lecture_no']}" + (f"_{slug}" if slug else "")
        path = notes_dir / f"{name}.md"
        if path.exists() and "generated_by: live_caption" not in path.read_text(encoding="utf-8", errors="ignore")[:800]:
            path = notes_dir / f"{name}_自動筆記.md"   # 手寫的筆記絕不覆蓋
        return path
    m = re.search(r"##\s*(?:一句話總結|內容類型)\s*\n+\s*(.+)", summary or "")
    short = re.split(r"[（(，,。:：]", m.group(1))[0] if m else ""
    kind_label = {"launch_event": "發表會", "news": "新聞", "ceremony": "典禮", "livestream": "直播"}.get(profile.get("kind"), "")
    return notes_dir / f"{start.strftime('%Y-%m-%d_%H%M')}_{_safe(kind_label + '_' + short if kind_label else short, 24) or '字幕筆記'}.md"


def save_to_obsidian(profile, meta, summary, entries, gaps, frames_total, local_paths):
    try:
        path = obsidian_note_path(profile, meta, summary)
        start = datetime.fromisoformat(meta["session_start"])
        is_lecture = profile.get("kind") == "lecture"
        prev_link = ""
        if is_lecture and meta.get("lecture_no"):
            prev = sorted(path.parent.glob(f"{profile.get('note_prefix', 'Lecture')}{meta['lecture_no'] - 1}_*.md"))
            if prev:
                prev_link = f"> 上一講：[[{prev[0].stem}]]"
        title = (f"{profile.get('course_name', '')} — Lecture {meta.get('lecture_no')}: {meta.get('title', '')}"
                 if is_lecture else f"字幕筆記 {start.strftime('%Y-%m-%d')} {path.stem}")
        fm = ["---", f'title: "{title}"', f"date: {start.strftime('%Y-%m-%d')}",
              f"category: {'課程筆記' if is_lecture else '字幕筆記'}", f"profile: {meta.get('profile')}",
              "generated_by: live_caption", f"utterances: {len(entries)}"]
        if meta.get("slides"):
            fm.append("slides: '" + str(meta["slides"]).replace("\\", "/") + "'")   # YAML 雙引號裡的反斜線是跳脫字元，會把路徑弄壞
        fm += [f'tags: "{"課程筆記" if is_lecture else "字幕筆記"} 即時字幕"', "---", ""]
        body = [f"# {title}", ""]
        if prev_link:
            body += [prev_link, ""]
        body += ["> **錄音涵蓋範圍**（AI 自動整理，只根據有錄到的內容 + 簡報；沒錄到的段落會標註）"]
        body += ["> " + ln for ln in coverage_lines(entries, gaps)]
        if frames_total:
            body.append(f"> 畫面擷取 {frames_total} 張，可用 `course_notes.py` 對應到投影片頁")
        body.append("> 完整逐字稿：" + "；".join(f"`{p}`" for p in local_paths))
        body += ["", summary]
        path.write_text("\n".join(fm + body), encoding="utf-8")
        return path
    except Exception as e:
        log(f"[Obsidian寫入失敗，不影響本機逐字稿] {type(e).__name__}: {str(e)[:150]}")
        return None


# ========================= 課程：關窗後背景產生完整筆記 =========================

def session_lock_path(profile_key):
    return OUT_DIR / f".live_{profile_key}.lock"


def pid_alive(pid):
    try:
        import psutil
        return psutil.pid_exists(int(pid))
    except Exception:
        return False   # 判斷不了就當作沒在跑（最壞情況：多跑一次背景筆記，結果一樣）


def live_session_running(profile_key):
    """這個情境現在有沒有另一個即時字幕視窗開著（背景筆記程式用：使用者中途重開，就等那段關窗再寫）。"""
    try:
        pid = int(json.loads(session_lock_path(profile_key).read_text(encoding="utf-8")).get("pid"))
    except Exception:
        return False
    return pid != os.getpid() and pid_alive(pid)


def note_writer_enabled(profile, meta):
    nwc = profile.get("note_writer") or {}
    return (profile.get("kind") == "lecture" and bool(meta.get("slides")) and bool(meta.get("lecture_no"))
            and nwc.get("engine") == "claude" and nwc.get("auto", True)
            and not os.environ.get("LIVECAPTION_NO_AUTO_NOTE"))


def pending_note_text(day, lecture_no):
    work = OUT_DIR / "notes_work" / f"Lecture{lecture_no}_{day.strftime('%Y%m%d')}"
    return "\n".join([
        f"> [!info] ⏳ {NOTE_PENDING_MARK}（錄影已上傳的話約 30–60 分鐘）",
        "> 程式會先等課程錄影上傳（YouTube 還在處理就每 3 小時再試，最多等到上課隔天結束；錄影比即時逐字稿準很多），"
        "再把畫面對到投影片、每頁轉圖，交給 Claude 逐節寫出完整筆記（每頁附投影片圖、數學照投影片重打 LaTeX、"
        "老師口述標出處），寫完會自動取代這份。",
        "> - 額度：每講有預算上限（profiles.json 的 note_writer.budget_usd，Claude 回報的定價折合美元），到了就停、不自動續寫。",
        f"> - 想停掉：`python {BASE_DIR / 'course_notes.py'} --stop`",
        f"> - 進度：`{work / 'status.json'}`（`job.log` 有每一步的紀錄）",
        f"> - 一直沒完成的話手動跑：`python {BASE_DIR / 'course_notes.py'} --date {day.isoformat()} --auto`（會從沒寫完的那節接著寫）",
    ])


def spawn_full_note_job(profile_key, day, slides_pdf, wait=None):
    """課程情境關窗後，背景跑 `course_notes.py --auto`（畫面↔投影片比對 → Claude 逐節寫完整筆記），字幕視窗不用等。
    子行程是 DETACHED 的，字幕程式結束它照跑；先等 90 秒，期間使用者若又開了即時字幕（中途重開）就不跑，
    等那段關窗再觸發，免得兩個背景程式搶著寫同一份筆記。"""
    if wait is None:
        wait = int(os.environ.get("LIVECAPTION_AUTO_NOTE_WAIT", "90"))
    exe = Path(sys.executable)
    if exe.name.lower() == "python.exe" and exe.with_name("pythonw.exe").exists():
        exe = exe.with_name("pythonw.exe")   # 不要跳出黑色主控台
    args = [str(exe), str(BASE_DIR / "course_notes.py"), "--date", day.isoformat(), "--profile", profile_key,
            "--auto", "--wait-idle", str(wait)]
    if slides_pdf:
        args += ["--slides", str(slides_pdf)]
    args += os.environ.get("LIVECAPTION_AUTO_NOTE_EXTRA", "").split()   # 測試用：--dry-run（不呼叫 Claude）
    work = OUT_DIR / "notes_work"
    work.mkdir(parents=True, exist_ok=True)
    logf = open(work / "spawn.log", "a", encoding="utf-8")
    logf.write(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] {' '.join(args)}\n")
    logf.flush()
    import subprocess
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    err = None
    for extra in (0x01000000, 0):   # 先試 CREATE_BREAKAWAY_FROM_JOB（父行程若在 job object 裡也不會被一起收掉）
        try:
            subprocess.Popen(args, cwd=str(BASE_DIR), stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                             creationflags=0x00000008 | 0x00000200 | extra, close_fds=True, env=env)
            log(f"[完整筆記] 已在背景開始（{wait} 秒後動工；進度：{work}）")
            return True
        except OSError as e:
            err = e
    log(f"[完整筆記] 背景程式啟動失敗：{err}——之後手動跑 course_notes.py --date {day.isoformat()} --auto")
    return False


def ensure_icon(path):
    if path.exists():
        return
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([8, 8, 248, 248], radius=48, fill=(20, 20, 24, 255))
        d.rounded_rectangle([28, 150, 228, 200], radius=14, fill=(235, 235, 235, 255))
        d.rectangle([28, 150, 128, 200], fill=(90, 200, 255, 255))
        d.text((44, 162), "CC", fill=(20, 20, 24, 255))
        d.ellipse([170, 60, 210, 100], fill=(230, 60, 60, 255))
        img.save(path, sizes=[(16, 16), (32, 32), (48, 48), (128, 128), (256, 256)])
    except Exception:
        pass


# ========================= 主程式 =========================

def list_devices():
    import soundcard as sc
    print(f"\n預設輸出：{sc.default_speaker().name}\n\n所有輸出裝置：")
    for s in sc.all_speakers():
        print(f"  - {s.name}")
    print()


def main():
    ap = argparse.ArgumentParser(description="即時中英字幕")
    ap.add_argument("--device", default=None, help="固定聆聽這個輸出裝置（預設：跟著系統預設輸出走）")
    ap.add_argument("--devices", action="store_true")
    ap.add_argument("--model", default=None, help="翻譯／摘要用的模型名稱（預設 profiles.json 的 translator.model）")
    ap.add_argument("--llm-provider", default=None,
                    help="翻譯／摘要用的後端：ollama（預設）、chatgpt、gemini、openrouter、lmstudio、anthropic")
    ap.add_argument("--profile", default=None, help="情境 key（見 profiles.json）")
    ap.add_argument("--slides", default=None, help="簡報 PDF 路徑")
    ap.add_argument("--no-dialog", action="store_true", help="不跳情境選單，直接用自動偵測/參數")
    ap.add_argument("--no-capture", action="store_true", help="不擷取畫面")
    ap.add_argument("--no-translate", action="store_true")
    ap.add_argument("--x", type=int, default=None)
    ap.add_argument("--y", type=int, default=None)
    args = ap.parse_args()
    if args.devices:
        list_devices()
        return

    cfg = load_profiles()
    choice = choose_session(cfg, args)
    if not choice:
        log("[結束] 使用者取消")
        return
    profile_key = choice["key"]
    profile = cfg["profiles"][profile_key]
    TRANSLATOR.update(cfg.get("translator") or {}, **(profile.get("translator") or {}))
    args.model = args.model or TRANSLATOR.get("model") or DEFAULT_LLM_MODEL
    if profile.get("asr_hint"):
        _ASR_HINT[kind := profile.get("kind", "general")] = profile["asr_hint"]
    if args.llm_provider:
        TRANSLATOR.update(provider=args.llm_provider, model=None if args.llm_provider != "ollama" else args.model)
    kind = profile.get("kind", "general")
    zh_enabled = not args.no_translate
    mat = prepare_material(profile, choice.get("slides"))
    log(f"[情境] {profile['label']}" + (f"｜簡報：{Path(choice['slides']).name}（{mat['pages']}頁，術語{len(mat['terms'])}個）"
                                         if choice.get("slides") else "｜無簡報"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start_dt = datetime.now()
    md_path = OUT_DIR / f"字幕_{start_dt.strftime('%Y%m%d_%H%M%S')}.md"
    meta = {"version": 4, "profile": profile_key, "profile_label": profile["label"], "kind": kind,
            "session_start": start_dt.isoformat(timespec="seconds"), "slides": choice.get("slides"),
            "lecture_no": choice.get("lecture_no"), "title": mat["title"], "terms": mat["terms"]}

    entries, frames, gaps = [], [], []
    lock = threading.Lock()
    dirty = {"v": False}
    if kind == "lecture":   # 讓背景筆記程式知道「這門課還有視窗開著」（中途重開時別搶先寫筆記）
        try:
            session_lock_path(profile_key).write_text(json.dumps({"pid": os.getpid(), "start": meta["session_start"]}),
                                                      encoding="utf-8")
        except OSError:
            pass

    log("[初始化] 載入 Whisper（第一次可能要數十秒）...")
    model, backend = load_whisper()
    wlock = threading.Lock()

    audio_q, interim_q = queue.Queue(), queue.Queue(maxsize=2)
    translate_q, caption_q = queue.Queue(maxsize=MAX_TRANSLATE_QUEUE), queue.Queue()
    stop_flag = threading.Event()
    rec_state = {"last_voice": time.time(), "device": None, "error": None, "reopens": 0}
    mask_state = {}

    import soundcard as sc
    device_name = args.device or sc.default_speaker().name
    recorder = Recorder(device_name, bool(args.device), audio_q, interim_q, stop_flag, rec_state)
    recorder.start()
    frames_dir = OUT_DIR / f"{md_path.stem}_frames"
    if choice.get("capture"):
        ScreenCapturer(frames_dir, stop_flag, mask_state, frames, lock).start()

    def push_translate(item):
        if not zh_enabled:
            return
        while True:
            try:
                translate_q.put_nowait(item)
                return
            except queue.Full:
                try:
                    old = translate_q.get_nowait()
                except queue.Empty:
                    continue
                with lock:
                    if entries[old[0]]["zh"] is None:
                        entries[old[0]]["zh"] = "(略過翻譯，本機LLM忙碌)"
                        dirty["v"] = True

    def context_before(idx):
        with lock:
            return "\n".join(e["en"] for e in entries[max(0, idx - 2):idx])

    def put_entry(idx, text, t, is_open):
        """idx=None → 新增一筆；否則改寫那一筆（只有『還沒講完』的那筆會被改寫）。
        is_open=True：句子沒講完，先只顯示英文、不送翻譯，等下一段補完。"""
        with lock:
            if idx is None:
                idx = len(entries)
                entries.append({"t": t, "ts": datetime.fromtimestamp(t).strftime("%H:%M:%S"),
                                "en": text, "zh": None, "v": 0, "_open": is_open})
                kind_ = "commit"
            else:
                e = entries[idx]
                e.update(en=text, zh=None, v=e.get("v", 0) + 1, _open=is_open)
                kind_ = "amend"
            v = entries[idx]["v"]
            dirty["v"] = True
        caption_q.put((kind_, idx, text, is_open))
        if not is_open:
            push_translate((idx, text, v))
        log(("EN…: " if is_open else "EN: ") + text)
        return idx

    def close_open(idx):
        with lock:
            e = entries[idx]
            e["_open"] = False
            text, v = e["en"], e["v"]
        caption_q.put(("close", idx, text, False))
        push_translate((idx, text, v))

    def interim_loop():
        while not stop_flag.is_set():
            try:
                audio = interim_q.get(timeout=0.3)
            except queue.Empty:
                continue
            while True:
                try:
                    audio = interim_q.get_nowait()
                except queue.Empty:
                    break
            try:
                with wlock:
                    text, _, ok = transcribe_segment(model, audio)   # 預覽不帶 hotwords，求快
                if ok and text:
                    caption_q.put(("interim", -1, text))
            except Exception as e:
                log(f"[預覽失敗] {type(e).__name__}: {str(e)[:100]}")

    # GPU 被別的程式（其他 LLM、生圖、訓練）吃滿時，準確版轉錄自動外溢到 CPU：
    # 實測 GPU 被佔滿時 small 轉 13 秒音訊要 9.7 秒，CPU(int8) 只要 4 秒，反而比較快。
    # 即時預覽仍留在 GPU（短音訊、不帶 hotwords），兩邊各用各的 lock 可以平行跑。
    cpu = {"on": False, "since": 0.0, "model": None, "lock": threading.Lock(), "streak": 0}

    def final_model():
        if not cpu["on"]:
            return model, wlock
        if cpu["model"] is None:
            from faster_whisper import WhisperModel
            cpu["model"] = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
        return cpu["model"], cpu["lock"]

    def note_speed(seconds, audio_len, used_cpu):
        ratio = seconds / max(0.5, audio_len)
        now = time.time()
        if not used_cpu and backend == "cuda":
            cpu["streak"] = cpu["streak"] + 1 if (ratio > 0.7 or audio_q.qsize() >= 3) else 0
            if cpu["streak"] >= 2:
                cpu.update(on=True, since=now, streak=0)
                rec_state["asr"] = "CPU(GPU忙)"
                log(f"[辨識] GPU 被佔用、跟不上即時（{ratio:.1f}x）→ 準確版改用 CPU")
        elif used_cpu and now - cpu["since"] >= 300:
            cpu.update(on=False, streak=0)
            rec_state["asr"] = None
            log("[辨識] 5 分鐘到了，回 GPU 試試")

    def put_zh_entry(text, t, last):
        """老師講中文的那段：直接用原話（asr 已轉台灣繁體），不送翻譯。
        緊接著的中文段（前一筆也是中文、開始時間相差 <20 秒、合起來 ≤150 字）併成同一筆，免得被停頓切成碎句。"""
        with lock:
            if (last is not None and last["idx"] == len(entries) - 1 and t - last["t"] < 20
                    and len(entries[last["idx"]]["en"]) + len(text) <= 150):
                idx = last["idx"]
                e = entries[idx]
                joined = e["en"] + ("" if e["en"].endswith(("。", "？", "！", "，", "、")) else "，") + text
                e.update(en=joined, zh=joined, v=e.get("v", 0) + 1)
                kind_ = "amend"
            else:
                idx = len(entries)
                entries.append({"t": t, "ts": datetime.fromtimestamp(t).strftime("%H:%M:%S"), "en": text,
                                "zh": text, "lang": "zh", "v": 0, "_open": False})
                kind_ = "commit"
            dirty["v"] = True
            now_text = entries[idx]["en"]
        caption_q.put((kind_, idx, now_text, False, "zh"))
        log("中: " + now_text)
        return {"idx": idx, "t": t}

    def transcriber_loop():
        asm, keymap, last_zh = SentenceAssembler(), {}, None
        while not stop_flag.is_set() or not audio_q.empty() or asm.open:
            dl = asm.deadline()
            timeout = 0.3 if dl is None else max(0.05, min(0.3, dl - time.time()))
            try:
                audio, t_cap, forced = audio_q.get(timeout=timeout)
            except queue.Empty:
                key = asm.expire(time.time(), force=stop_flag.is_set() and audio_q.empty())
                if key is not None:
                    close_open(keymap[key])   # 等不到下一段了（講者停了），照現有內容翻
                continue
            try:
                used_cpu = cpu["on"]
                m, lk = final_model()
                t0 = time.time()
                with lk:
                    text, lang, ok = transcribe_segment(m, audio, hotwords=mat["hotwords"],
                                                        prompt=profile.get("whisper_prompt"), zh_prompt=mat["zh_prompt"])
                note_speed(time.time() - t0, len(audio) / SAMPLE_RATE, used_cpu)
            except Exception as e:
                log(f"[辨識失敗] {type(e).__name__}: {str(e)[:150]}")
                continue
            text = fix_asr_text(text, profile.get("asr_fixes"), mat["corpus"]) if ok else ""
            if not text:
                continue
            if lang == "zh":   # 中文段：先把還開著的英文半句照現有內容送翻，中文原話直接顯示
                key = asm.expire(time.time(), force=True)
                if key is not None:
                    close_open(keymap[key])
                caption_q.put(("interim", -1, "", False))
                last_zh = put_zh_entry(text, t_cap, last_zh)
                continue
            last_zh = None
            acts = asm.feed(text, t_cap, forced, time.time())
            if acts:
                caption_q.put(("interim", -1, "", False))
            for kind_, key, g, is_open, tt in acts:
                keymap[key] = put_entry(keymap.get(key) if kind_ == "update" else None, g, tt, is_open)

    def translator_loop():
        if not zh_enabled:
            return
        warned = False
        while not stop_flag.is_set() or not translate_q.empty():
            try:
                idx, en, v = translate_q.get(timeout=0.3)
            except queue.Empty:
                continue
            t0 = time.time()
            zh = translate_to_zh(en, args.model, kind, mat["terms"], context_before(idx))
            if time.time() - t0 > 10 and not warned:
                warned = True
                log("[提示] 本機LLM回應變慢（可能有其他排程在用GPU）；英文字幕不受影響，中文會延遲補上。")
            with lock:
                if entries[idx].get("v", 0) != v:
                    continue   # 這句後來被併了新內容，舊翻譯作廢
                entries[idx]["zh"] = zh
                dirty["v"] = True
            caption_q.put(("zh", idx, zh))

    threading.Thread(target=interim_loop, daemon=True).start()
    transcriber = threading.Thread(target=transcriber_loop, daemon=True)
    translator = threading.Thread(target=translator_loop, daemon=True)
    transcriber.start()
    translator.start()

    # ---------------- GUI ----------------
    import tkinter as tk
    icon = BASE_DIR / "icon.ico"
    ensure_icon(icon)
    root = tk.Tk()
    root.title(f"即時字幕 — {profile['label']}" + ("（不翻譯）" if not zh_enabled else ""))
    root.attributes("-topmost", True)
    try:
        root.attributes("-alpha", 0.96)
        root.iconbitmap(str(icon))
    except Exception:
        pass
    sw = root.winfo_screenwidth()
    ww, wh = 500, 660
    root.geometry(f"{ww}x{wh}+{args.x if args.x is not None else sw - ww - 40}+{args.y if args.y is not None else 60}")
    root.minsize(320, 240)
    root.configure(bg="#101010")

    status = tk.Label(root, anchor="w", justify="left", fg="#888888", bg="#101010", font=("Microsoft JhengHei", 9))
    status.pack(fill="x", padx=10, pady=(8, 2))
    hf = tk.Frame(root, bg="#101010")
    hf.pack(fill="both", expand=True, padx=8, pady=4)
    sb = tk.Scrollbar(hf)
    sb.pack(side="right", fill="y")
    history = tk.Text(hf, wrap="word", bg="#161616", fg="#eeeeee", font=("Microsoft JhengHei", 12),
                      yscrollcommand=sb.set, borderwidth=0, highlightthickness=0, state="disabled", padx=10, pady=8)
    history.pack(side="left", fill="both", expand=True)
    sb.config(command=history.yview)
    history.tag_configure("en", foreground="#9a9a9a", font=("Segoe UI", 11))
    history.tag_configure("zh", foreground="#ffffff", font=("Microsoft JhengHei", 13, "bold"))
    history.tag_configure("zhwait", foreground="#777777", font=("Microsoft JhengHei", 10, "italic"))
    interim_label = tk.Label(root, text="（開始聆聽...）", fg="#66c2ff", bg="#101010",
                             font=("Microsoft JhengHei", 13, "italic"), anchor="w", justify="left", wraplength=ww - 24)
    interim_label.pack(fill="x", padx=12, pady=(0, 4))
    tk.Label(root, anchor="w", fg="#555555", bg="#101010", font=("Microsoft JhengHei", 8),
             text="縮小＝隱藏但持續聆聽；關閉＝結束並產生筆記。靜音太久會自動重連裝置並紅字提醒。").pack(fill="x", padx=10, pady=(0, 6))
    root.bind("<Configure>", lambda e: interim_label.config(wraplength=max(200, root.winfo_width() - 24)))

    def at_bottom():
        return history.yview()[1] >= 0.999

    OPEN_HINT = "（這句還沒講完，等下一段一起翻…）\n\n"

    def zh_placeholder(is_open):
        return (OPEN_HINT if is_open else "翻譯中...\n\n") if zh_enabled else "\n"

    def add_entry(idx, en, is_open=False, lang="en"):
        b = at_bottom()
        history.configure(state="normal")
        if lang == "zh":   # 老師講中文：灰字只標「中文原音」，白字就是原話
            history.insert("end", "（老師講中文）\n", ("zhwait", f"en_{idx}"))
            history.insert("end", f"{en}\n\n", ("zh", f"zh_{idx}"))
        else:
            history.insert("end", f"{en}\n", ("en", f"en_{idx}"))
            history.insert("end", zh_placeholder(is_open), ("zhwait" if is_open else "zh", f"zh_{idx}"))
        history.configure(state="disabled")
        if b:
            history.see("end")

    def replace_tag(tag, text, tags):
        r = history.tag_ranges(tag)
        if not r:
            return
        b = at_bottom()
        history.configure(state="normal")
        history.delete(r[0], r[1])
        history.insert(r[0], text, tags)
        history.configure(state="disabled")
        if b:
            history.see("end")

    finishing = {"done": False}
    warn_state = {"on": False}

    def set_status(text):
        interim_label.config(text=text)
        root.update()

    def refresh_status():
        now = time.time()
        silent = now - rec_state.get("last_voice", now)
        dev = rec_state.get("device") or "—"
        extra = f"｜畫面{len(frames)}張" if choice.get("capture") else ""
        if rec_state.get("error"):
            status.config(fg="#ff6b6b", text=f"⚠️ {rec_state['error']}｜正在自動重試…")
        elif silent >= SILENCE_WARN_SECONDS:
            status.config(fg="#ff6b6b", text=(f"⚠️ 已 {int(silent // 60)} 分 {int(silent % 60)} 秒沒聽到聲音（裝置：{dev}）"
                                               f"——影片暫停了？換了耳機/喇叭？已自動重連 {rec_state.get('reopens', 0)} 次"))
            if not warn_state["on"]:
                warn_state.update(on=True, since=now - silent)
                log(f"[警告] 已 {int(silent)} 秒沒聽到聲音（裝置：{dev}）")
                root.bell()
        else:
            if warn_state["on"]:
                warn_state["on"] = False
                with lock:   # 舊版用「恢復當下」的 silent（≈0）算起點 → from≈to，空白時段從來沒記對（10/13 發現）
                    gaps.append({"from": warn_state.get("since", now - SILENCE_WARN_SECONDS), "to": now})
            status.config(fg="#888888", text=f"🔴 聆聽中｜{dev}｜Whisper:{rec_state.get('asr') or backend.upper()}"
                                              f"{'｜簡報術語' + str(len(mat['terms'])) if choice.get('slides') else ''}{extra}")
        if root.state() == "iconic":
            mask_state["rect"] = None
        else:
            mask_state.update(rect=(root.winfo_rootx(), root.winfo_rooty(),
                                    root.winfo_rootx() + root.winfo_width(), root.winfo_rooty() + root.winfo_height()),
                              screen_w=sw)

    def local_paths():
        return [str(md_path)]

    def finish_and_close():
        if finishing["done"]:
            return
        finishing["done"] = True
        set_status("正在收尾，請稍候...")
        stop_flag.set()
        recorder.join(timeout=5)
        transcriber.join(timeout=45)   # 收尾時把還在排隊的音訊轉完，不要丟
        translator.join(timeout=5)
        with lock:
            snap = [{k: v for k, v in e.items() if not k.startswith("_")} for e in entries]
            fr, gp = list(frames), list(gaps)
        if zh_enabled:
            pend = [i for i, e in enumerate(snap) if e.get("lang") != "zh" and is_untranslated(e.get("zh"))]
            deadline = time.time() + 300
            for n, i in enumerate(pend, 1):
                if time.time() >= deadline:
                    log(f"[補齊翻譯] 超過5分鐘預算，剩 {len(pend) - n + 1} 句先跳過")
                    break
                set_status(f"正在補齊尚未翻譯的句子…（{n}/{len(pend)}）")
                snap[i]["zh"] = translate_to_zh(snap[i]["en"], args.model, kind, mat["terms"],
                                                "\n".join(e["en"] for e in snap[max(0, i - 2):i]), timeout=90.0)
        write_session_files(md_path, meta, snap, fr, gp, zh_enabled)

        all_entries, all_gaps, paths, frames_total = snap, gp, local_paths(), len(fr)
        if kind == "lecture":   # 同一天同一門課中途重開的其他段，一起整理成一份筆記
            sibs = sibling_sessions(profile_key, start_dt.date(), md_path)
            if sibs:
                for d in sibs:
                    all_entries = all_entries + d.get("entries", [])
                    all_gaps = all_gaps + d.get("gaps", [])
                    frames_total += len(d.get("frames", []))
                    paths.append(str(OUT_DIR / f"字幕_{datetime.fromisoformat(d['session_start']).strftime('%Y%m%d_%H%M%S')}.md"))
                all_entries.sort(key=lambda e: e["t"])
                log(f"[合併] 同一天另有 {len(sibs)} 段錄音，一起整理")
        # 課程（有簡報）：完整筆記交給背景程式（Claude 逐節寫），這裡只寫佔位筆記，不再花 8 分鐘跑本機 9B 摘要
        # ——10/13 L6 那份 9B 摘要只有 7.6KB，數學/論證/投影片圖全沒有，等於白等。
        full_note = bool(all_entries) and note_writer_enabled(profile, meta)
        if full_note:
            summary = pending_note_text(start_dt.date(), meta["lecture_no"])
        else:
            summary = summarize(all_entries, args.model, kind, mat["outline"], mat["title"], progress=set_status)
        write_session_files(md_path, meta, snap, fr, gp, zh_enabled, summary=summary)
        note = None
        if all_entries:   # 開錯情境馬上關掉這種 0 句的場次，不要在 vault 留空筆記（10/12 留過一份）
            set_status("正在存進 Obsidian…")
            note = save_to_obsidian(profile, meta, summary, all_entries, all_gaps, frames_total, paths)
        else:
            log("[略過] 這場沒有錄到任何句子，不寫 Obsidian 筆記（本機逐字稿照留）")
        try:
            lk = session_lock_path(profile_key)
            if lk.exists() and json.loads(lk.read_text(encoding="utf-8")).get("pid") == os.getpid():
                lk.unlink()
        except Exception:
            pass
        if full_note:
            spawn_full_note_job(profile_key, start_dt.date(), meta["slides"])
        log(f"[完成] 逐字稿：{md_path}")
        if note:
            log(f"[完成] 筆記：{note}")
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", finish_and_close)

    def poll():
        try:
            while True:
                item = caption_q.get_nowait()
                kind_, idx, text = item[:3]
                is_open = item[3] if len(item) > 3 else False
                lang = item[4] if len(item) > 4 else "en"
                if kind_ == "interim":
                    interim_label.config(text=(f"🎙️ {text}" if text else ""))
                elif kind_ == "commit":
                    add_entry(idx, text, is_open, lang)
                elif kind_ == "amend" and lang == "zh":
                    replace_tag(f"zh_{idx}", f"{text}\n\n", ("zh", f"zh_{idx}"))
                elif kind_ == "amend":
                    replace_tag(f"en_{idx}", f"{text}\n", ("en", f"en_{idx}"))
                    if zh_enabled:
                        replace_tag(f"zh_{idx}", zh_placeholder(is_open), ("zhwait" if is_open else "zh", f"zh_{idx}"))
                elif kind_ == "close" and zh_enabled:
                    replace_tag(f"zh_{idx}", "翻譯中...\n\n", ("zh", f"zh_{idx}"))
                elif kind_ == "zh" and zh_enabled:
                    replace_tag(f"zh_{idx}", f"{text}\n\n", ("zh", f"zh_{idx}"))
        except queue.Empty:
            pass
        if not finishing["done"]:
            root.after(120, poll)

    def tick_status():
        if not finishing["done"]:
            refresh_status()
            root.after(1000, tick_status)

    def flush():
        if dirty["v"]:
            dirty["v"] = False
            with lock:
                snap = [{k: v for k, v in e.items() if not k.startswith("_")} for e in entries]
                fr, gp = list(frames), list(gaps)
            try:
                write_session_files(md_path, meta, snap, fr, gp, zh_enabled)
            except Exception as e:
                log(f"[落地失敗] {type(e).__name__}: {str(e)[:100]}")
        if not finishing["done"]:
            root.after(2000, flush)

    root.after(120, poll)
    root.after(1000, tick_status)
    root.after(2000, flush)
    write_session_files(md_path, meta, [], [], [], zh_enabled)
    log(f"[就緒] 逐字稿：{md_path}")
    try:
        root.mainloop()
    except KeyboardInterrupt:
        finish_and_close()


if __name__ == "__main__":
    main()
