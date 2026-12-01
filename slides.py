# -*- coding: utf-8 -*-
"""簡報(PDF)處理：抽文字、抽專有名詞(給Whisper hotwords/翻譯術語表)、做大綱、
算第幾講、事後把畫面擷取對應到投影片頁。

用 PDF 不用 PPTX：這門課的 PPTX 內嵌影片動輒 250~570MB，講者備忘稿幾乎是空的；
PDF 只有 7~12MB，文字齊全，又能直接算圖給「畫面↔投影片」對齊用。
"""
import os
import re
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

try:
    import pymupdf
except ImportError:  # 舊版名稱
    import fitz as pymupdf

_URL = re.compile(r"https?://\S+|www\.\S+|\S+\.(?:com|org|net|edu|tw|io|website)\S*", re.I)
_NOISE_LINE = re.compile(r"^(credit:?|link|photo credit:?|source:?|\d{1,3}|•|●|○|▪)$", re.I)
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{1,5}s?\b")
_CAP_PHRASE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9]+(?:[-’'][A-Za-z0-9]+)*)(?:\s+(?:of|in|for|and|to|the|&)?\s*[A-Z][a-zA-Z0-9]+(?:-[A-Za-z0-9]+)*){1,3}\b")
_HYPHEN = re.compile(r"\b[A-Za-z]{2,}(?:-[A-Za-z]{2,}){1,3}\b")
_STOP_TERMS = {
    "Thank You", "Next Week", "Takeaways", "Reference", "References", "Link", "Credit",
    "What", "How", "Why", "When", "Where", "Who", "The", "This", "That", "These",
    "Focus of", "Lecture", "Released", "Week", "Date", "Topic", "Anything Else",
    "TA", "OK", "II", "III", "IV", "PDF", "PPT", "AND", "THE", "FOR",
    "Key Idea", "Key Ideas", "Key Assumption", "Summary", "Overview", "Example", "Examples", "Videos", "Video",
    "Challenges", "Question", "Questions", "Recap", "Note", "Input", "Output", "Left", "Right",
    "FROM", "Picture",
}
# 以這些字開頭的通常是投影片的敘述句/欄位標題，不是專有名詞
_STOP_FIRST = {"Explain", "Identify", "Review", "Focus", "Central", "Course", "Introduction",
               "Lecture", "Week", "Discuss", "Compare", "Recognize", "Apply", "Understand",
               "Takeaway", "Thank", "Next", "Credit", "Photo", "Special", "Grading",
               "RIGHT", "NEXT",
               # 10/27 L8：「What Happens When Calibration」「Why Does Kinematics Bicycle」這種是投影片的問句標題
               "What", "Why", "How", "When", "Where", "Which", "Who"}
_QUESTION_WORDS = {"Is", "Are", "Do", "Does", "Can", "Should", "Will", "Would", "Could", "Did", "Was", "Were"}


def lecture_no_for_date(first_session: str, today: date) -> int:
    d0 = date.fromisoformat(first_session)
    return max(1, (today - d0).days // 7 + 1)


def find_lecture_pdf(slides_dir: str, lecture_no: int):
    if not slides_dir or not os.path.isdir(slides_dir):
        return None
    pat = re.compile(rf"^Lecture\s*0?{lecture_no}\b.*\.pdf$", re.I)
    hits = [f for f in os.listdir(slides_dir) if pat.match(f)]
    return str(Path(slides_dir) / sorted(hits)[0]) if hits else None


def lecture_title(pdf_path: str) -> str:
    """'Lecture 4 - Toward Real-World Deployment of Robots - Released.pdf' → 中間那段。"""
    stem = Path(pdf_path).stem
    parts = [p.strip() for p in stem.split(" - ")]
    parts = [p for p in parts if not re.match(r"^(lecture\s*\d+|released|final|v\d+)$", p, re.I)]
    return parts[0] if parts else stem


def slug(title: str, max_words: int = 4) -> str:
    drop = {"of", "in", "the", "a", "an", "to", "and", "for", "on", "physical", "ai"}
    words = [w for w in re.split(r"[^A-Za-z0-9]+", title) if w and w.lower() not in drop]
    return "".join(w[:1].upper() + w[1:] for w in words[:max_words])   # 沒標題就回空字串，呼叫端決定要不要加底線


def extract_pages(pdf_path: str, keep_urls: bool = False):
    """回傳每頁清理過的文字（去掉每頁都出現的頁尾、Credit/Link雜訊行；預設也去掉網址）。
    keep_urls=True 給寫筆記用：參考文獻/專案網址留著，筆記可以附上。"""
    doc = pymupdf.open(pdf_path)
    raw = [[ln.strip() for ln in p.get_text().splitlines() if ln.strip()] for p in doc]
    n = max(1, len(raw))
    line_freq = Counter(ln for lines in raw for ln in set(lines))
    footer = {ln for ln, c in line_freq.items() if c / n >= 0.5}
    pages = []
    for lines in raw:
        keep = []
        for ln in lines:
            if ln in footer or _NOISE_LINE.match(ln):
                continue
            ln = (ln if keep_urls else _URL.sub("", ln)).strip(" -–—•●")
            if len(ln) >= 2:
                keep.append(ln)
        pages.append("\n".join(keep))
    return pages


_VARNAME = re.compile(r"^[A-Z]{1,3}\d+$|^[A-Z]\d*[A-Z]?\d*$")   # AX1、BX2、C1、P、ATB 這種投影片上的變數名


def _page_count(pages_low, term):
    rx = re.compile(r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])")
    return sum(1 for t in pages_low if rx.search(t))


def extract_terms(pages, base_terms=(), max_terms: int = 45, domain_terms=()):
    """給 Whisper hotwords/翻譯術語表用的專有名詞：大寫縮寫、專有名詞片語、連字號術語、人名。
    ⚠️ 會議聆聽秘書踩過：塞進提示的每個詞，在音訊聽不清時都會被硬塞進逐字稿——所以只取
    『這一講投影片真的出現過』的詞，不放通用大詞庫。
    10/13 改：L6 的術語表前 12 個是 L1–L4 的通用詞（fidelity、teleoperation…），還混進 AX1/BX2/ATB/CS 這種
    投影片變數名，真正的本講術語（disparity、stereo、triangulation…）反而擠不進 Whisper 的 420 字預算 →
    depth 被聽成 death/data 17 次。現在的順序：domain_terms（profile 的課程領域詞庫）有出現在這份投影片的
    → 投影片抽出的專有名詞 → base_terms（每講都要的少數幾個）。"""
    pages_low = [t.lower() for t in pages]
    cnt = Counter()
    stop_lower = {s.lower() for s in _STOP_TERMS}
    # 10/27：只出現在標題頁的詞（講者名字、單位、日期）不是上課會念的術語。L8 的 hotwords 混進
    # 講者名字，Whisper 聽不清時就一直吐那個名字、把 theta 聽成「YiDAR」。
    title_idx = {i for i, t in enumerate(pages) if is_title_page(t)} | {0}
    body_low = [t for i, t in enumerate(pages_low) if i not in title_idx]
    for pi, text in enumerate(pages):
        if pi in title_idx:
            continue
        seen = set()
        lines = text.splitlines()
        # 單字的投影片標題（「Triangulation」）也算：_CAP_PHRASE 只抓兩個字以上的片語
        title_words = [lines[0].strip()] if lines and re.fullmatch(r"[A-Z][a-z]{4,}(?:-[A-Za-z]+)?", lines[0].strip()) else []
        # 逐行比對，不把換行攤平——否則表格(課表)相鄰儲存格會被黏成
        # 「Week Date Topic」「Systems Evaluation Evaluation and Improvement」這種假片語。
        for line in lines:
            for rx in (_CAP_PHRASE, _HYPHEN, _ACRONYM):
                for m in rx.finditer(line):
                    t = m.group(0).strip(" -’'")
                    words = t.split()
                    # 「Is Waymo」「Are Waymo」這種是問句開頭黏到專有名詞：去掉疑問詞留專有名詞
                    if len(words) >= 2 and words[0] in _QUESTION_WORDS:
                        t = " ".join(words[1:])
                    first = t.split()[0] if t.split() else t
                    if (len(t) < 2 or t.lower() in stop_lower or first in _STOP_FIRST
                            or len(t.split()) > 4 or (t.isupper() and len(t) > 6)
                            or (t.isupper() and len(t) <= 2)
                            or any(_VARNAME.match(w) for w in t.split())):
                        continue
                    if t not in seen:
                        cnt[t] += 1
                        seen.add(t)
        for t in title_words:
            if t.lower() not in stop_lower and t not in seen:
                cnt[t] += 1
                seen.add(t)
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1], -len(kv[0])))
    domain = sorted(((t, _page_count(body_low, t)) for t in domain_terms), key=lambda kv: -kv[1])
    out, lowered = [], set()
    for t in [t for t, c in domain if c > 0] + [t for t, _ in ranked] + list(base_terms):
        k = t.lower()
        if k in lowered or any(k != o and k in o for o in lowered if len(k) <= 4):
            continue
        lowered.add(k)
        out.append(t)
        if len(out) >= max_terms:
            break
    return out


def own_block(pages, lecture_no):
    """這一講自己的頁（從「Lecture N」封面頁到下一個封面頁之前）。L8 的 PDF p1–p59 是 L7 的回顧，
    術語排序若用整份，hotwords 會被 RRT/planning 這些上一講的詞佔滿。找不到封面頁就回整份。"""
    starts = [(i, int(m.group(1))) for i, t in enumerate(pages)
              if is_title_page(t) and (m := re.match(r"^\s*lecture\s*0?(\d+)", t, re.I))]
    for k, (i, n) in enumerate(starts):
        if n == lecture_no:
            end = starts[k + 1][0] if k + 1 < len(starts) else len(pages)
            return pages[i:end]
    return pages


def lecture_terms(pages, lecture_no=None, base_terms=(), domain_terms=(), max_terms: int = 45):
    """本講自己那段投影片的術語排前面，PDF 裡夾帶的上一講回顧頁的術語接在後面。"""
    own = own_block(pages, lecture_no) if lecture_no else pages
    terms = extract_terms(own, base_terms=base_terms, domain_terms=domain_terms, max_terms=max_terms)
    if own is not pages:
        seen = {t.lower() for t in terms}
        terms += [t for t in extract_terms(pages, base_terms=base_terms, domain_terms=domain_terms, max_terms=max_terms)
                  if t.lower() not in seen]
    return terms[:max_terms]


def is_title_page(text) -> bool:
    """「Lecture K 標題＋講者＋單位＋日期」那種封面頁（文字很少、第一行是 Lecture K）。"""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    return bool(lines) and bool(re.match(r"^lecture\s*0?\d+\b", lines[0], re.I)) and len(text) < 240


def build_outline(pages, max_chars: int = 6000) -> str:
    """每頁一行『p頁碼: 標題 — 重點』，太長就截斷每頁內容，讓整份大綱塞得進摘要的 context。"""
    rows = []
    for i, text in enumerate(pages, 1):
        lines = [ln for ln in text.splitlines() if ln]
        if not lines:
            continue
        head, rest = lines[0], " / ".join(lines[1:])
        rows.append((i, head, rest))
    budget = max(40, max_chars // max(1, len(rows)))
    out = []
    for i, head, rest in rows:
        line = f"p{i}: {head}" + (f" — {rest}" if rest else "")
        out.append(line[:budget])
    return "\n".join(out)


def render_page_thumbs(pdf_path: str, width: int = 96):
    """每頁轉成小灰階縮圖（給畫面擷取↔投影片對齊用）。"""
    doc = pymupdf.open(pdf_path)
    thumbs = []
    for page in doc:
        zoom = width / page.rect.width
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        thumbs.append(arr.astype(np.float32))
    return thumbs


def render_page_png(pdf_path: str, page_no: int, out_path: str, width: int = 900):
    doc = pymupdf.open(pdf_path)
    page = doc[page_no - 1]
    zoom = width / page.rect.width
    page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).save(out_path)
    return out_path


def render_pages_png(pdf_path: str, out_dir, width: int = 900) -> int:
    """整份 PDF 每頁轉成 out_dir/pNN.png（筆記嵌圖＋直接送給 Claude 看）；已存在且比 PDF 新的就跳過。
    回傳這次新轉了幾張。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mtime = os.path.getmtime(pdf_path)
    doc = pymupdf.open(pdf_path)
    made = 0
    for i, page in enumerate(doc, 1):
        out = out_dir / f"p{i:02d}.png"
        if out.exists() and out.stat().st_mtime >= mtime:
            continue
        zoom = width / page.rect.width
        page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).save(str(out))
        made += 1
    return made


# ---------- PPTX（只讀講者備註：檔案動輒 250MB，用 zipfile 只解需要的 XML） ----------

def pptx_for(pdf_path: str):
    p = Path(pdf_path).with_suffix(".pptx")
    return str(p) if p.exists() else None


def _rel_targets(xml):
    """{rId: (Type 結尾, Target)}"""
    out = {}
    for tag in re.findall(r"<Relationship\b[^>]*>", xml):
        a = dict(re.findall(r'(\w+)="([^"]*)"', tag))
        if "Id" in a:
            out[a["Id"]] = (a.get("Type", "").rsplit("/", 1)[-1], a.get("Target", ""))
    return out


def pptx_speaker_notes(pptx_path: str, expect_pages: int = None):
    """{頁碼: 講者備註文字}。投影片張數跟 PDF 頁數對不上（有隱藏頁）就回空，免得頁碼錯位。"""
    import posixpath
    import zipfile
    from html import unescape
    out = {}
    try:
        with zipfile.ZipFile(pptx_path) as z:
            names = set(z.namelist())
            rels = _rel_targets(z.read("ppt/_rels/presentation.xml.rels").decode("utf-8"))
            order = re.findall(r'<p:sldId\b[^>]*\br:id="(rId\d+)"', z.read("ppt/presentation.xml").decode("utf-8"))
            slides_xml = [posixpath.normpath(posixpath.join("ppt", rels[r][1])) for r in order if r in rels]
            if expect_pages and len(slides_xml) != expect_pages:
                return {}
            for i, sp in enumerate(slides_xml, 1):
                rel_path = posixpath.join(posixpath.dirname(sp), "_rels", posixpath.basename(sp) + ".rels")
                if rel_path not in names:
                    continue
                for typ, target in _rel_targets(z.read(rel_path).decode("utf-8")).values():
                    if typ != "notesSlide":
                        continue
                    npath = posixpath.normpath(posixpath.join(posixpath.dirname(sp), target))
                    if npath not in names:
                        continue
                    xml = z.read(npath).decode("utf-8")
                    paras = []
                    for shape in re.findall(r"<p:sp>.*?</p:sp>", xml, re.S):
                        if 'type="body"' not in shape:      # 只要備註本文，不要頁碼/投影片縮圖的佔位框
                            continue
                        for para in re.findall(r"<a:p>.*?</a:p>", shape, re.S):
                            t = "".join(re.findall(r"<a:t>([^<]*)</a:t>", para)).strip()
                            if t:
                                paras.append(unescape(t))
                    text = "\n".join(paras).strip()
                    if text:
                        out[i] = text
    except Exception:
        return out
    return out
