# -*- coding: utf-8 -*-
"""
課程錄影離線精轉（lecture_video.py）：YouTube 上的課程錄影 → 大模型逐字稿（中英分開）＋錄影畫面。

為什麼要有這支（2026-10-27）：
  - 即時字幕為了即時只能邊播邊辨識短片段，10/27 L8 的逐字稿錯很多：中文段被 Whisper「翻成英文」、
    教室雜音被湊成句子、聽不清時吐提示詞（老師名字）。完整筆記的品質直接取決於逐字稿。
  - 這門課的錄影當天就上傳到 YouTube 播放清單（10/27 L8 下課後就在清單上了），而且使用者本來就是
    播放錄影來「錄」字幕的。直接下載錄影的音訊，用 large-v3 離線轉（beam 5、每段先判斷中／英），
    不必再 1.5 倍速重播一次。
  - 畫面也直接從錄影抽：不會拍到使用者切去的其他視窗（10/20 的螢幕擷取裡有 Discord，比對失敗又有隱私
    疑慮），時間戳跟逐字稿同一條時間軸；還順便量每張畫面的「紅色筆跡」，老師在投影片上畫重點的那張
    會附進筆記。

產出：transcripts/影片_YYYYMMDD_LectureN.json（格式同即時字幕的 .json，另有 source="video"、videos）
      ＋ 同名 .md（可讀的逐字稿）＋ 同名 _frames/。course_notes.py --auto 看到它就優先用。
快取：transcripts/video_cache/<影片ID>.audio.* / .video.*（下載）、<影片ID>.asr_<模型>.json（辨識結果）、
      <影片ID>.frames.json（抽好的畫面）——重跑不重做。

用法：
    python lecture_video.py --date 2026-10-27                 # 講次由日期推算（或 --lecture 8），自動找播放清單
    python lecture_video.py --date 2026-10-20 --lecture 7
    python lecture_video.py --date 2026-10-27 --url https://www.youtube.com/watch?v=...   # 可多次（Part 1、Part 2 依序）
    python lecture_video.py --date 2026-10-27 --list          # 只列出播放清單裡找到哪些影片
"""
import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from datetime import date, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import asr  # noqa: E402
import live_caption as lc  # noqa: E402
import slides  # noqa: E402

CACHE = lc.OUT_DIR / "video_cache"
MODEL_DIR = lc.BASE_DIR / "models"
MODELS = ("faster-whisper-large-v3", "faster-whisper-large-v3-turbo")   # 依序試；都沒有才用 small
SR = asr.SAMPLE_RATE
WINDOW_MAX = 28.0          # 每次送 Whisper 的音訊最長幾秒（Whisper 一次看 30 秒）
WINDOW_JOIN_GAP = 2.0      # 兩段語音間隔不到這麼久就放同一個視窗（上下文多一點，斷句比較準）
ENTRY_GAP = 1.5            # 逐字稿：前後兩段間隔不到這麼久、前一段句子沒講完 → 併成同一句
FRAME_MIN_GAP = 6.0        # 錄影的關鍵影格大約每 6 秒一張，就用關鍵影格當候選
FRAME_CHANGE = 0.004       # 跟上一張存下來的畫面相比，變動像素比例超過這樣才存（RRT 動畫每一步只多幾個點）
FRAME_MAX = 900
CREATE_NO_WINDOW = 0x08000000
PARTS_GAP = 600            # 多段錄影（Part 1／Part 2）在時間軸上相隔幾秒（只為了排序、標時間）
MIN_VIDEO_SEC = 20 * 60    # 一段錄影短於這樣：YouTube 還在處理（11/17 L11 下課當下只抓到 2.8 秒）
MIN_AUDIO_BPS = 2000       # 音訊檔每秒至少這麼多 bytes（正常 opus/m4a 約 16000）；不到 = 下載到的是半成品
MIN_VIDEO_BPS = 8000       # 影像檔（720p）每秒至少這麼多 bytes（正常約 100000+）


class VideoNotReady(RuntimeError):
    """錄影還沒上傳完／YouTube 還在處理：不要拿半成品寫筆記，晚點再試。"""


def _drop_cache(vid):
    for p in CACHE.glob(f"{vid}.*"):
        try:
            p.unlink()
        except OSError:
            pass


def check_ready(v, path, kind):
    """下載到的檔案大小跟片長對不上 → 刪掉快取、丟 VideoNotReady（下次重抓）。本機檔不檢查。"""
    if v.get("path"):
        return
    dur = v.get("duration") or 0
    if dur < MIN_VIDEO_SEC:
        _drop_cache(v["id"])
        raise VideoNotReady(f"{v['title']} 片長 {dur / 60:.0f} 分鐘，YouTube 可能還在處理")
    need = (MIN_AUDIO_BPS if kind == "audio" else MIN_VIDEO_BPS) * dur
    size = path.stat().st_size
    if size < need:
        _drop_cache(v["id"])
        raise VideoNotReady(f"{v['title']} 的{'音訊' if kind == 'audio' else '影像'}只有 {size / 1e6:.1f} MB"
                            f"（{dur / 60:.0f} 分鐘的片至少要 {need / 1e6:.0f} MB），像是還沒處理完的半成品")


def _python():
    """背景程式是 pythonw.exe（沒有 stdout），叫 yt-dlp 要用同目錄的 python.exe。"""
    py = Path(sys.executable)
    return str(py.with_name("python.exe")) if py.name.lower() == "pythonw.exe" else str(py)


def ytdlp(*args, timeout=3600):
    # --compat-options no-certifi：Avast 會攔截 TLS、換上自己的憑證；yt-dlp 內建的 certifi 憑證包不認得，
    # Windows 憑證庫認得——改用系統憑證庫驗證（不是關掉驗證）。--js-runtimes node：YouTube 現在要 JS 執行環境
    # 才拿得到完整格式，這台沒有 deno、有 node。
    cmd = [_python(), "-m", "yt_dlp", "--compat-options", "no-certifi", "--js-runtimes", "node", "--no-progress", *args]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                       creationflags=CREATE_NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError(f"yt-dlp 失敗（rc={r.returncode}）：{(r.stderr or r.stdout).strip()[-400:]}")
    return r.stdout


def find_videos(playlist, lecture_no):
    """播放清單裡標題有「Lecture N」的影片，依 Part 排好。"""
    out = ytdlp("--flat-playlist", "--print", "%(id)s\t%(title)s\t%(duration)s", playlist, timeout=300)
    vids = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) < 3 or not re.search(rf"\blecture\s*0?{lecture_no}\b", parts[1], re.I):
            continue
        m = re.search(r"part\s*(\d+)", parts[1], re.I)
        try:
            dur = float(parts[2])
        except ValueError:
            dur = None
        vids.append({"id": parts[0], "title": parts[1], "duration": dur, "part": int(m.group(1)) if m else 0,
                     "url": f"https://www.youtube.com/watch?v={parts[0]}"})
    return sorted(vids, key=lambda v: v["part"])


def video_id(url):
    m = re.search(r"(?:v=|youtu\.be/|/shorts/|/live/)([\w-]{11})", url)
    return m.group(1) if m else None


def fetch(v, kind, say=print):
    """下載音訊（opus/m4a）或影像（720p，不含聲音）到快取；已經有就直接用。本機檔直接用原檔。"""
    if v.get("path"):
        return Path(v["path"])
    CACHE.mkdir(parents=True, exist_ok=True)
    hit = [p for p in sorted(CACHE.glob(f"{v['id']}.{kind}.*")) if p.suffix not in (".part", ".log", ".ytdl", ".json")]
    if hit:
        return hit[0]
    fmt = "251/140/bestaudio" if kind == "audio" else "136/bv*[height<=720][ext=mp4]/bv*[height<=720]"
    say(f"[下載] {v['title']} 的{'音訊' if kind == 'audio' else '影像'}…")
    t0 = time.time()
    ytdlp("-f", fmt, "-o", str(CACHE / f"{v['id']}.{kind}.%(ext)s"), v["url"])
    hit = [p for p in sorted(CACHE.glob(f"{v['id']}.{kind}.*")) if p.suffix not in (".part", ".log", ".ytdl", ".json")]
    if not hit:
        raise RuntimeError(f"下載完找不到檔案：{v['id']} {kind}")
    say(f"[下載] 完成 {hit[0].name}（{hit[0].stat().st_size / 1e6:.0f} MB，{time.time() - t0:.0f} 秒）")
    return hit[0]


# ---------- 語音 ----------

def unload_live_translator(model=None):
    """即時字幕關窗後，它的翻譯模型還會在 Ollama 佔 5.4GB 顯存 10 分鐘；離線精轉要用 GPU，先請它卸載。
    只卸載即時字幕自己的翻譯模型，不動其他程式的。"""
    model = model or (lc.load_profiles().get("translator") or {}).get("model") or lc.DEFAULT_LLM_MODEL
    try:
        body = json.dumps({"model": model, "keep_alive": 0}).encode()
        req = urllib.request.Request(f"{lc.OLLAMA_HOST}/api/generate", data=body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=20).read()
    except Exception:
        pass


def load_model(say=print, device="cuda"):
    from faster_whisper import WhisperModel
    for name in MODELS:
        p = MODEL_DIR / name
        if not (p / "model.bin").exists():
            continue
        try:
            if device == "cuda":
                return WhisperModel(str(p), device="cuda", compute_type="int8_float16"), name
            return WhisperModel(str(p), device="cpu", compute_type="int8"), name + "（CPU）"
        except Exception as e:
            say(f"[辨識] {name} 在 {device} 載入失敗：{str(e)[:150]}")
    if device == "cuda":
        return load_model(say, "cpu")
    return WhisperModel("small", device="cpu", compute_type="int8"), "small（CPU）"


def _quiet_point(audio, a, b):
    """a~b（樣本）之間音量最低的位置：太長的連續語音要切開時切在這裡，不要切在字中間。"""
    hop = SR // 10
    seg = audio[a:b]
    n = len(seg) // hop
    if n < 2:
        return b
    rms = np.sqrt((seg[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    return a + int(np.argmin(rms)) * hop + hop // 2


def speech_windows(audio):
    """Silero VAD 找出有講話的區段 → 併成 ≤28 秒的視窗（樣本範圍）。"""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    regs = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500, speech_pad_ms=200))
    mx, pieces = int(WINDOW_MAX * SR), []
    for r in regs:
        s, e = int(r["start"]), int(r["end"])
        while e - s > mx:
            cut = _quiet_point(audio, s + int(0.6 * mx), s + mx)
            pieces.append((s, cut))
            s = cut
        pieces.append((s, e))
    wins = []
    for s, e in pieces:
        if wins and e - wins[-1][0] <= mx and s - wins[-1][1] <= WINDOW_JOIN_GAP * SR:
            wins[-1] = (wins[-1][0], e)
        else:
            wins.append((s, e))
    return wins


def transcribe_audio(path, hotwords, prompt, zh_prompt, say=print, cache=None, reuse=True):
    """整份錄音 → [{start, end, text, lang}]（秒）。結果存快取，重跑直接讀（hotwords 變了才重轉）。"""
    if reuse and cache and cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        if d.get("hotwords") == hotwords:
            say(f"[辨識] 沿用快取 {cache.name}（{len(d['items'])} 段，{d.get('model')}）")
            return d["items"], d.get("model")
    from faster_whisper import decode_audio
    t0 = time.time()
    audio = decode_audio(str(path), sampling_rate=SR)
    wins = speech_windows(audio)
    speech = sum(e - s for s, e in wins) / SR
    say(f"[辨識] {path.name}：{len(audio) / SR / 60:.0f} 分鐘，有講話 {speech / 60:.0f} 分鐘，{len(wins)} 個視窗（解碼 {time.time() - t0:.0f} 秒）")
    unload_live_translator()
    model, name = load_model(say)
    say(f"[辨識] 模型 {name}")
    items, t0, last_say = [], time.time(), time.time()
    i = 0
    while i < len(wins):
        s, e = wins[i]
        try:
            lang, segs = asr.transcribe_window(model, audio[s:e], hotwords=hotwords, prompt=prompt, zh_prompt=zh_prompt,
                                               beam_size=5, word_timestamps=True, hallucination_silence_threshold=2.0)
        except RuntimeError as ex:      # 顯存不夠（例如別的 LLM 剛好在跑）→ 換 CPU 從這個視窗繼續
            if "out of memory" not in str(ex).lower() or "CPU" in name:
                raise
            say(f"[辨識] GPU 顯存不足，改用 CPU 從第 {i + 1}/{len(wins)} 個視窗繼續（會慢很多）")
            del model
            model, name = load_model(say, "cpu")
            continue
        for x in segs:
            items.append({"start": round(s / SR + x["start"], 2), "end": round(s / SR + x["end"], 2),
                          "text": x["text"], "lang": lang})
        i += 1
        if time.time() - last_say > 60:
            last_say = time.time()
            say(f"[辨識] {i}/{len(wins)} 個視窗（{s / SR / 60:.0f} 分處），已 {time.time() - t0:.0f} 秒")
    zh = sum(1 for x in items if x["lang"] == "zh")
    say(f"[辨識] 完成：{len(items)} 段（中文 {zh} 段），{time.time() - t0:.0f} 秒")
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"model": name, "hotwords": hotwords, "items": items}, ensure_ascii=False), encoding="utf-8")
    return items, name


def _complete(text, lang):
    if lang == "zh":
        return text.rstrip().endswith(("。", "？", "！"))
    return lc.sentence_complete(text)


def assemble(items):
    """Whisper 的片段 → 逐字稿的句子：同語言、間隔很短、前一段句子沒講完就接起來（英文 ≤60 字、中文 ≤150 字）。"""
    out = []
    for it in items:
        if it["lang"] == "zh":
            it = dict(it, text=asr.fix_zhi(it["text"]))     # 舊快取裡的「隻有」
        cur = out[-1] if out else None
        if (cur and cur["lang"] == it["lang"] and it["start"] - cur["end"] < ENTRY_GAP
                and not _complete(cur["text"], cur["lang"])
                and (len(cur["text"]) + len(it["text"]) <= 150 if it["lang"] == "zh"
                     else len((cur["text"] + " " + it["text"]).split()) <= lc.ENTRY_MAX_WORDS)):
            joined = (cur["text"][:-1] if cur["lang"] == "en" and cur["text"].endswith(".")
                      and not lc._ends_with_abbrev(cur["text"]) else cur["text"])
            cur["text"] = asr.join_texts([joined, it["text"]], it["lang"])
            cur["end"] = it["end"]
        else:
            out.append(dict(it))
    return out


# ---------- 畫面 ----------

def _small(img):
    import cv2
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (192, 108), interpolation=cv2.INTER_AREA)
    g[int(108 * 0.74):, int(192 * 0.69):] = 0     # 右下角老師鏡頭（L8 錄影：x 0.70–0.95、y 0.75–1.0）一直在動，不算
    return g


def red_ink(img):
    """老師用紅筆在投影片上畫的筆跡量（紅色像素數，不含右下角鏡頭）。投影片本身的紅字由 course_notes 跟同頁
    其他畫面相減扣掉。"""
    h, w = img.shape[:2]
    b, g, r = (img[..., k].astype(np.int16) for k in range(3))
    m = (r > 170) & (g < 90) & (b < 90)
    m[int(h * 0.74):, int(w * 0.69):] = False
    return int(m.sum())


def extract_frames(video_path, out_dir, prefix, say=print, cache=None, reuse=True):
    """錄影的關鍵影格（約每 6 秒一張）→ 跟上一張存下的畫面相比有變（翻頁、動畫多一步、老師畫線）就存。"""
    import av
    import cv2
    if reuse and cache and cache.exists() and out_dir.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        if all((out_dir / f["file"]).exists() for f in d["frames"]):
            say(f"[畫面] 沿用 {len(d['frames'])} 張（{out_dir.name}）")
            return d["frames"]
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    c = av.open(str(video_path))
    st = c.streams.video[0]
    st.codec_context.skip_frame = "NONKEY"
    frames, last = [], None
    for fr in c.decode(st):
        t = float(fr.pts * st.time_base)
        img = fr.to_ndarray(format="bgr24")
        sm = _small(img)
        if last is not None and (cv2.absdiff(last, sm) > 28).mean() < FRAME_CHANGE:
            continue
        if frames and t - frames[-1]["sec"] < FRAME_MIN_GAP - 0.5:
            continue
        name = f"{prefix}_{int(t):05d}.jpg"
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            (out_dir / name).write_bytes(buf.tobytes())   # cv2.imwrite 不吃中文路徑
            frames.append({"sec": round(t, 2), "file": name, "red": red_ink(img)})
            last = sm
        if len(frames) >= FRAME_MAX:
            say(f"[畫面] 超過 {FRAME_MAX} 張，後面不再存")
            break
    c.close()
    say(f"[畫面] {video_path.name}：存了 {len(frames)} 張（{time.time() - t0:.0f} 秒）")
    if cache:
        cache.write_text(json.dumps({"frames": frames}, ensure_ascii=False), encoding="utf-8")
    return frames


# ---------- 組成一場 session ----------

def fmt_vt(sec, part=None):
    sec = int(sec)
    s = f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"
    return f"P{part} {s}" if part else s


def session_path(day, lecture_no):
    return lc.OUT_DIR / f"影片_{day.strftime('%Y%m%d')}_Lecture{lecture_no}.md"


def local_video(path, k=1, n=1):
    """本機影片檔（自己錄的、或下載好的）→ 跟 YouTube 影片同樣的 dict；url 是 None（筆記裡只寫時間、不做連結）。"""
    import hashlib

    import av
    p = Path(path).resolve()
    with av.open(str(p)) as c:
        dur = float(c.duration / 1e6) if c.duration else None
    vid = "local-" + hashlib.sha1(f"{p}|{p.stat().st_size}".encode()).hexdigest()[:10]
    return {"id": vid, "title": p.stem if n == 1 else f"Part {k}", "duration": dur, "part": k if n > 1 else 0,
            "url": None, "path": str(p)}


def build(day, lecture_no, profile_key=None, urls=None, slides_pdf=None, say=print, force=False, files=None):
    """下載＋精轉＋抽畫面 → 寫 session（.json/.md）。回傳 .json 路徑；找不到錄影回 None。"""
    profile_key = profile_key or lc.default_course_profile()
    profile = lc.load_profiles()["profiles"][profile_key]
    if files:
        vids = [local_video(f, k, len(files)) for k, f in enumerate(files, 1)]
    elif urls:
        vids = [{"id": video_id(u), "title": f"Part {k}", "duration": None, "part": k if len(urls) > 1 else 0, "url": u}
                for k, u in enumerate(urls, 1)]
    elif profile.get("video_playlist"):
        vids = find_videos(profile["video_playlist"], lecture_no)
    else:
        vids = []
    if not vids:
        raise VideoNotReady(f"播放清單裡還沒有 Lecture {lecture_no} 的錄影")
    say("[錄影] " + "；".join(f"{v['title']}（{v['id']}）" for v in vids))
    if not slides_pdf:
        slides_pdf = slides.find_lecture_pdf(profile.get("slides_dir"), lecture_no)
    mat = lc.prepare_material(profile, slides_pdf)
    prompt = profile.get("whisper_prompt")
    base0 = datetime.combine(day, datetime.strptime((profile.get("schedule") or {}).get("start", "13:20"), "%H:%M").time())
    md_path = session_path(day, lecture_no)
    fdir = lc.OUT_DIR / f"{md_path.stem}_frames"
    entries, frames, videos, model_name, offset = [], [], [], None, 0.0
    multi = len(vids) > 1
    for k, v in enumerate(vids):
        part = (v["part"] or k + 1) if multi else None
        if not v.get("duration") and not v.get("path"):       # --url 直接給網址的：問一次片長
            try:
                v["duration"] = float(ytdlp("--print", "%(duration)s", "--skip-download", v["url"], timeout=300).split()[0])
            except (RuntimeError, ValueError, IndexError):
                pass
        if not v.get("path") and (v.get("duration") or 0) < MIN_VIDEO_SEC:
            raise VideoNotReady(f"{v['title']} 片長 {(v.get('duration') or 0) / 60:.0f} 分鐘，YouTube 可能還在處理")
        audio = fetch(v, "audio", say)
        check_ready(v, audio, "audio")
        items, model_name = transcribe_audio(audio, mat["hotwords"], prompt, mat["zh_prompt"], say,
                                             cache=CACHE / f"{v['id']}.asr.json", reuse=not force)
        dur = v.get("duration") or (items[-1]["end"] if items else 0)
        base = base0.timestamp() + offset
        for x in assemble(items):
            e = {"t": round(base + x["start"], 2), "ts": fmt_vt(x["start"], part), "en": x["text"], "zh": None,
                 "vid": k, "vt": int(x["start"]), "dur": round(x["end"] - x["start"], 1)}
            # 視窗判成英文、但這一句其實是中文（老師在英文段落中間插一句中文）：看漢字比例
            if x["lang"] == "zh" or asr.cjk_ratio(x["text"]) >= asr.ZH_MIN_CJK_RATIO:
                e.update(lang="zh", zh=x["text"])
            entries.append(e)
        try:
            vpath = fetch(v, "video", say)
            check_ready(v, vpath, "video")
            for f in extract_frames(vpath, fdir, f"v{k + 1}", say, cache=CACHE / f"{v['id']}.frames.json", reuse=not force):
                frames.append({"t": round(base + f["sec"], 2), "ts": fmt_vt(f["sec"], part), "file": f["file"],
                               "vid": k, "vt": int(f["sec"]), "red": f["red"]})
        except (VideoNotReady, RuntimeError, subprocess.TimeoutExpired):
            raise                       # 下載失敗：交給呼叫端晚點重試（已轉好的語音有快取）
        except Exception as ex:         # 抽畫面本身出錯：沒有畫面也能寫筆記（改用逐字稿文字對投影片）
            say(f"[畫面] 失敗，這段只用逐字稿：{type(ex).__name__}: {str(ex)[:200]}")
        videos.append({"id": v["id"], "title": v["title"], "url": v["url"], "part": part, "duration": dur, "path": v.get("path"),
                       "offset": offset})
        offset += dur + PARTS_GAP
    meta = {"version": 5, "source": "video", "profile": profile_key, "profile_label": profile["label"],
            "kind": profile.get("kind", "lecture"), "session_start": base0.isoformat(timespec="seconds"),
            "slides": slides_pdf, "lecture_no": lecture_no, "title": mat["title"], "terms": mat["terms"],
            "videos": videos, "asr_model": model_name}
    zh = sum(1 for e in entries if e.get("lang") == "zh")
    summary = (f"> [!info] 課程錄影離線精轉（{model_name}）：{len(entries)} 句（老師講中文 {zh} 句，保留原話）、"
               f"錄影畫面 {len(frames)} 張。時間是錄影裡的位置。\n> " +
               "｜".join(f"[{v['title']}]({v['url']})" if v.get("url") else f"{v['title']}（本機檔）" for v in videos))
    lc.write_session_files(md_path, meta, entries, frames, [], zh_enabled=False, summary=summary)
    say(f"[完成] {md_path.with_suffix('.json')}｜{len(entries)} 句（中文 {zh}）｜畫面 {len(frames)} 張")
    return md_path.with_suffix(".json")


def main():
    ap = argparse.ArgumentParser(description="課程錄影離線精轉")
    ap.add_argument("--date", required=True, help="上課日期（筆記與時間軸用）")
    ap.add_argument("--lecture", type=int, default=None, help="第幾講（預設用日期推算）")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--url", action="append", default=[], help="直接指定錄影網址（可多次，依 Part 順序）")
    ap.add_argument("--file", action="append", default=[], help="本機影片檔（可多次，依 Part 順序）")
    ap.add_argument("--slides", default=None)
    ap.add_argument("--list", action="store_true", help="只列出播放清單裡找到的影片")
    ap.add_argument("--force", action="store_true", help="不用快取，重新辨識與抽畫面")
    args = ap.parse_args()
    args.profile = args.profile or lc.default_course_profile()
    day = date.fromisoformat(args.date)
    profile = lc.load_profiles()["profiles"][args.profile]
    n = args.lecture or (lc.lecture_no_from_name(args.slides) if args.slides else None) \
        or slides.lecture_no_for_date(profile["first_session"], day)
    if args.list:
        for v in find_videos(profile["video_playlist"], n):
            print(f"{v['title']}｜{v['url']}｜{(v['duration'] or 0) / 60:.0f} 分鐘")
        return
    try:
        build(day, n, args.profile, urls=args.url or None, slides_pdf=args.slides, force=args.force,
              files=args.file or None)
    except VideoNotReady as e:
        sys.exit(f"[錄影] 還不能用：{e}")


if __name__ == "__main__":
    main()
