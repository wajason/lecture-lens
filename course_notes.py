# -*- coding: utf-8 -*-
"""
課後整理：把某一天某門課的「錄音逐字稿 + 畫面擷取 + PDF 簡報」整理成依投影片順序的課堂筆記。

為什麼要有這支（2026-09-29）：
  - 即時字幕關窗時產生的摘要只能看逐字稿，老師常常是「指著畫面講」，事後對不起來。
  - 有畫面擷取的場次：用 OpenCV 把每張擷取畫面比對到 PDF 的哪一頁 → 每一句話都知道是在講哪張投影片。
  - 沒有畫面擷取的舊場次（例如 9/22 Lecture 3）：用 TF-IDF 把逐字稿時間窗對到投影片文字，
    再用「投影片只會往後翻」的單調限制做動態規劃對齊。
  - 錄音沒涵蓋到的投影片段落照樣整理，但明確標〔僅投影片，無錄音〕，不假裝老師有講。

10/13 起的主要用法是 --auto（即時字幕關窗後會自動在背景跑）：
  比對畫面 → 每句話對到投影片頁 → 全部投影片轉圖 → Claude 逐節寫完整筆記（每頁嵌圖、數學照圖重打 LaTeX）
  → 程式檢查 → 寫進 vault（generated_by: claude_auto）。細節見 note_writer.py。

用法：
    python course_notes.py --date 2026-10-13 --auto          # 完整筆記（Claude），進度在 transcripts/notes_work/
    python course_notes.py --date 2026-10-13 --auto --force  # 不沿用已寫好的節，全部重寫
    python course_notes.py --date 2026-09-22                 # 本機 LLM 版（沒有 Claude 時的備案）
    python course_notes.py --date 2026-09-29 --align-only    # 只看對齊結果，不呼叫 LLM
    python course_notes.py --date 2026-09-22 --transcript "transcripts/字幕_20260922_131111.md"
"""
import argparse
import json
import os
import re
import sys
import time
import traceback
import warnings
from datetime import date, datetime
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
import live_caption as lc  # noqa: E402
import llm  # noqa: E402
import note_writer as nw  # noqa: E402
import slides  # noqa: E402

GROUP_PAGES = 8          # 每幾頁投影片交給 LLM 寫一節詳細筆記
KEY_IMAGES_MAX = 14      # 每講最多嵌幾張投影片圖（放 gitignore 的 _slides/，不進版控）
ORB_MIN_INLIERS = 15     # 畫面↔投影片：RANSAC 幾何驗證後至少要這麼多個對得上的特徵點
CHUNK_MAX_PAGES = 10     # --auto：每節最多幾頁投影片（一次 Claude 呼叫）
CHUNK_MAX_CHARS = 16000  # --auto：每節逐字稿超過這麼多字（且已有 ≥3 頁）就換下一節
WORK_DIR = lc.OUT_DIR / "notes_work"


# ---------- 讀錄音 ----------

_MD_ENTRY = re.compile(r"\*\*\[(\d\d:\d\d:\d\d)\]\*\*\nEN: (.*?)\n(?:ZH: (.*?)\n)?", re.S)


def load_legacy_md(path: Path, day: date):
    """v3 以前只有 .md 逐字稿（沒有 JSON），用正規表達式解析回逐句資料。"""
    text = path.read_text(encoding="utf-8", errors="ignore")
    out = []
    for ts, en, zh in _MD_ENTRY.findall(text):
        t = datetime.combine(day, datetime.strptime(ts, "%H:%M:%S").time()).timestamp()
        out.append({"t": t, "ts": ts, "en": en.strip(), "zh": (zh or "").strip() or None})
    return out


def video_session(day: date, profile_key: str, lecture_no=None):
    """lecture_video.py 產生的錄影精轉 session（影片_YYYYMMDD_LectureN.json）；沒有回 None。"""
    pat = f"影片_{day.strftime('%Y%m%d')}_Lecture{lecture_no if lecture_no else '*'}.json"
    for p in sorted(lc.OUT_DIR.glob(pat)):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("profile") == profile_key and video_session_ok(d):
            return p, d
    return None


def video_session_ok(d):
    """錄影精轉要涵蓋得夠多才用（11/17 L11：YouTube 還在處理，只轉到 1 句，卻蓋過了 14 萬字的即時逐字稿）。"""
    ents = d.get("entries") or []
    total = sum(v.get("duration") or 0 for v in d.get("videos") or [])
    spoken = sum(e.get("dur") or 0 for e in ents)
    # 12/01 L13：影像下載逾時，舊版照樣寫出「0 張畫面」的 session → 只能用文字對投影片。有錄影就一定要有畫面。
    local = bool(d.get("videos")) and all(not v.get("url") for v in d["videos"])   # 本機檔：本來就完整，短片也算
    frames_ok = not d.get("videos") or len(d.get("frames") or []) >= (3 if local else 20)
    return len(ents) >= (5 if local else 100) and (not total or spoken >= 0.25 * total) and frames_ok


def load_sessions(day: date, profile_key: str, extra_md=None, source="live", lecture_no=None):
    """回傳 (entries, frames, gaps, sources, videos)。source="video"/"auto" 且有錄影精轉 → 只用它
    （大模型＋中英分開，比即時字幕準很多，10/27 起）；videos 是錄影清單（即時字幕的話是空的）。"""
    if source in ("video", "auto"):
        vs = video_session(day, profile_key, lecture_no)
        if vs:
            p, d = vs
            fdir = lc.OUT_DIR / f"{p.stem}_frames"
            frames = [dict(f, path=str(fdir / f["file"])) for f in d.get("frames", [])]
            return (sorted(d["entries"], key=lambda e: e["t"]), sorted(frames, key=lambda f: f["t"]), [],
                    [str(p.with_suffix(".md"))], d.get("videos") or [])
        if source == "video":
            sys.exit("找不到這天的錄影精轉（先跑 lecture_video.py）")
    entries, frames, gaps, sources = [], [], [], []
    stamp = day.strftime("%Y%m%d")
    json_stems = set()
    for p in sorted(lc.OUT_DIR.glob(f"字幕_{stamp}_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("profile") != profile_key:
            continue
        json_stems.add(p.stem)
        entries += d.get("entries", [])
        gaps += d.get("gaps", [])
        fdir = lc.OUT_DIR / f"{p.stem}_frames"
        frames += [dict(f, path=str(fdir / f["file"])) for f in d.get("frames", [])]
        sources.append(str(p.with_suffix(".md")))
    mds = [Path(m) for m in (extra_md or [])]
    for p in mds:
        if p.stem in json_stems or not p.exists():
            continue
        entries += load_legacy_md(p, day)
        sources.append(str(p))
    entries.sort(key=lambda e: e["t"])
    frames.sort(key=lambda f: f["t"])
    return entries, frames, gaps, sources, []


# ---------- 畫面 ↔ 投影片 ----------

def _gray(path, width):
    import cv2
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h = int(img.shape[0] * width / img.shape[1])
    return cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)


def _page_grays(pdf, width):
    doc = slides.pymupdf.open(pdf)
    out = []
    for page in doc:
        zoom = width / page.rect.width
        pix = page.get_pixmap(matrix=slides.pymupdf.Matrix(zoom, zoom), colorspace=slides.pymupdf.csGRAY)
        out.append(np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width))
    return out


def page_groups(pdf, thresh=0.02):
    """連續幾頁幾乎一模一樣（動畫逐步出現）→ 同一組，回傳 {頁: (起頁, 迄頁)}。
    10/27 L8：RRT 演算法示範 p28–p55 每頁只比上一頁多一個點或一條線，畫面比對分不出是哪一步，
    最佳與次佳分數太接近 → 一律判「對不到」→ 老師講了 5 分鐘的逐步示範，筆記 28 頁全標〔無錄音〕。"""
    small = [g.astype(np.int16) for g in _page_grays(pdf, 192)]
    groups, start = {}, 1
    for i in range(1, len(small) + 1):
        same = (i < len(small) and small[i - 1].shape == small[i].shape
                and float((np.abs(small[i - 1] - small[i]) > 28).mean()) < thresh)
        if not same:
            for p in range(start, i + 1):
                groups[p] = (start, i)
            start = i + 1
    return groups


def _orb_page(orb, img):
    kp, des = orb.detectAndCompute(img, None)
    return kp, des


MIN_SLIDE_AREA = 0.08   # 投影片投影到畫面上至少要佔這麼多面積（PowerPoint 編輯畫面左邊的縮圖會被誤配，10/27 L8）


def _ransac_score(bf, kf, df, kp, dp, page_shape=None, frame_shape=None):
    import cv2
    if dp is None or df is None or len(kp) < 8:
        return 0
    good = [m for m, *rest in bf.knnMatch(dp, df, k=2) if rest and m.distance < 0.75 * rest[0].distance]
    if len(good) < 10:
        return 0
    src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kf[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
    if mask is None or H is None:
        return 0
    if page_shape is not None and frame_shape is not None:
        ph, pw = page_shape[:2]
        quad = cv2.perspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]).reshape(-1, 1, 2), H)
        if abs(cv2.contourArea(quad)) < MIN_SLIDE_AREA * frame_shape[0] * frame_shape[1]:
            return 0
    return int(mask.sum())


def match_frames(frames, pdf, groups=None):
    """每張擷取畫面 → 最像的投影片頁：ORB 特徵點 + RANSAC 幾何驗證（inlier 數當分數）。
    10/12 教訓：像素樣板比對在真實上課畫面全失敗——PDF 是 A4(1.414) 但影片裡用 16:9 播、
    YouTube 播放器右下有老師鏡頭疊圖、還有內嵌影片的投影片，像素比對要嘛找錯位置、要嘛
    全搜尋慢到 10 分鐘跑不完。特徵點比對不在乎縮放/長寬比、能容忍局部遮擋。
    groups（page_groups）：最佳頁要比「不同組」的次佳頁明顯高才算數；同一組動畫頁之間分不出來沒關係。"""
    import cv2
    orb_p, orb_f = cv2.ORB_create(nfeatures=900), cv2.ORB_create(nfeatures=2500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    page_des = [_orb_page(orb_p, img) + (img.shape,) for img in _page_grays(pdf, 640)]
    groups = groups or {}

    def score(kf, df, pi, fshape):
        kp, dp, pshape = page_des[pi]
        return _ransac_score(bf, kf, df, kp, dp, pshape, fshape)

    def decide(scores):
        order = sorted(scores, key=scores.get, reverse=True)
        b = scores[order[0]] if order else 0
        if not order:
            return None, 0
        grp = groups.get(order[0] + 1, (order[0] + 1,) * 2)
        s2 = max([scores[o] for o in order[1:] if not grp[0] <= o + 1 <= grp[1]] or [0])
        return (order[0] + 1, b) if b >= ORB_MIN_INLIERS and b >= 1.3 * max(1, s2) else (None, b)

    results, last = [], None
    n = len(page_des)
    for f in frames:
        scr = _gray(f["path"], 1280)
        if scr is None:
            continue
        kf, df = orb_f.detectAndCompute(scr, None)
        page, b = None, 0
        if last is not None:   # 老師多半往後翻：先只比上一頁附近，失敗才全掃（8 分鐘 → 約 2 分鐘）
            near = range(max(0, last - 1 - 8), min(n, last - 1 + 20))
            page, b = decide({pi: score(kf, df, pi, scr.shape) for pi in near})
        if page is None:
            page, b = decide({pi: score(kf, df, pi, scr.shape) for pi in range(n)})
        if page:
            last = page
        results.append(dict(f, page=page, score=int(b)))
    return results


def match_frames_cached(frames, pdf, cache_path: Path, groups=None):
    """比對結果存檔，重跑不用再算（key=簡報路徑+修改時間+畫面清單+比對版本；簡報搬移目錄但檔名與畫面相同也沿用）。"""
    tail_key = f"|{len(frames)}|{frames[0]['file'] if frames else ''}|g{int(bool(groups))}|a{MIN_SLIDE_AREA}"
    key = f"{pdf}|{os.path.getmtime(pdf)}{tail_key}"
    if cache_path.exists():
        try:
            c = json.loads(cache_path.read_text(encoding="utf-8"))
            ck = c.get("key") or ""
            if ck == key or (ck.endswith(tail_key) and Path(ck.split("|", 1)[0]).name == Path(pdf).name):
                return c["results"]
        except Exception:
            pass
    res = match_frames(frames, pdf, groups)
    cache_path.write_text(json.dumps({"key": key, "results": res}, ensure_ascii=False), encoding="utf-8")
    return res


def other_lecture_pdfs(profile, pdf, lecture_no):
    """同一門課其他講的 PDF（跨講比對用），前面的講次排前面（老師多半是回頭補講）。"""
    d = profile.get("slides_dir")
    if not d or not os.path.isdir(d):
        return []
    out = []
    for f in os.listdir(d):
        n = lc.lecture_no_from_name(f) if f.lower().endswith(".pdf") else None
        p = os.path.join(d, f)
        if n and n != lecture_no and os.path.normcase(os.path.abspath(p)) != os.path.normcase(os.path.abspath(pdf)):
            out.append((n, p))
    return sorted(out, key=lambda x: (x[0] > (lecture_no or 0), abs(x[0] - (lecture_no or 0))))


def match_other_pdfs(matched, pdf, others, say=print, min_run=2):
    """當天那份 PDF 對不到的畫面，改拿其他講的 PDF 比（9/29 最後 50 分鐘在補 L3、用的是 L3 的 PDF；以前那段話
    會被塞到當天 PDF 的錯頁）。所有其他頁的 ORB 特徵放進一個 LSH 索引投票，前 4 名再做 RANSAC 驗證。
    跟當天 PDF 某頁幾乎一樣的頁（L8 的 PDF 開頭就複製了 L7 的投影片）改記成當天那頁。
    同一講至少連續 min_run 張才算（單獨一張多半是誤判）。結果寫進 matched：xlecture／xpage／xpdf。"""
    import cv2
    todo = [i for i, m in enumerate(matched) if not m.get("page") and not m.get("outlier")]
    if not todo or not others:
        return 0
    t0 = time.time()
    orb_p, orb_f = cv2.ORB_create(nfeatures=900), cv2.ORB_create(nfeatures=2500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    own_small = [g.astype(np.int16) for g in _page_grays(pdf, 192)]
    pages, des_all, owner = [], [], []
    for n, p in others:
        try:
            grays, smalls = _page_grays(p, 640), _page_grays(p, 192)
        except Exception:
            continue
        for k, (img, sm) in enumerate(zip(grays, smalls), 1):
            kp, des = _orb_page(orb_p, img)
            if des is None or len(kp) < 8:
                continue
            pages.append({"lecture": n, "pdf": p, "page": k, "kp": kp, "des": des, "small": sm.astype(np.int16),
                          "shape": img.shape})
            des_all.append(des)
            owner += [len(pages) - 1] * len(des)
    if not pages:
        return 0
    owner = np.array(owner)
    # key_size=20、不做 multi-probe：實測 23.5 萬個特徵每張畫面查詢 0.11 秒（key_size=12＋multi-probe 要 7 秒）；
    # 召回率低一點沒關係，只要前幾名候選裡有對的頁，後面還有 RANSAC 把關
    flann = cv2.FlannBasedMatcher(dict(algorithm=6, table_number=8, key_size=20, multi_probe_level=0), dict(checks=32))
    flann.add([np.vstack(des_all)])
    flann.train()
    hits = {}
    for i in todo:
        scr = _gray(matched[i]["path"], 1280)
        if scr is None:
            continue
        kf, df = orb_f.detectAndCompute(scr, None)
        if df is None or len(kf) < 20:
            continue
        votes = {}
        for pair in flann.knnMatch(df, k=2):
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                o = int(owner[pair[0].trainIdx])
                votes[o] = votes.get(o, 0) + 1
        cands = sorted(votes, key=votes.get, reverse=True)[:4]
        scores = {k: _ransac_score(bf, kf, df, pages[k]["kp"], pages[k]["des"], pages[k]["shape"], scr.shape) for k in cands}
        order = sorted(scores, key=scores.get, reverse=True)
        if not order or scores[order[0]] < ORB_MIN_INLIERS:
            continue
        best = pages[order[0]]
        s2 = max([scores[k] for k in order[1:] if pages[k]["lecture"] != best["lecture"]
                  or abs(pages[k]["page"] - best["page"]) > 2] or [0])
        if scores[order[0]] < 1.3 * max(1, s2):
            continue
        same = [j for j, sm in enumerate(own_small) if sm.shape == best["small"].shape
                and float((np.abs(sm - best["small"]) > 28).mean()) < 0.02]
        hits[i] = {"page": same[0] + 1} if same else {"xlecture": best["lecture"], "xpage": best["page"],
                                                      "xpdf": best["pdf"], "score": scores[order[0]]}
    # 單獨一張的跨講比對不算（前後都不是同一講）
    xs = sorted(i for i, h in hits.items() if "xlecture" in h)
    kept = 0
    for i in xs:
        nb = [j for j in xs if j != i and abs(j - i) <= 3 and hits[j]["xlecture"] == hits[i]["xlecture"]]
        if len(nb) + 1 >= min_run:
            matched[i].update(hits[i])
            kept += 1
    for i, h in hits.items():
        if "page" in h:
            matched[i].update(page=h["page"], via="duplicate_page")
    # 跨講區段中間孤立的一張當天頁（9/29 補講 L3 時 16:32 有一張被對成 L4 p42）→ 當誤判
    good = [i for i, m in enumerate(matched) if m.get("page") or m.get("xpage")]
    for a, i, b in zip(good, good[1:], good[2:]):
        if matched[i].get("page") and matched[a].get("xlecture") and matched[a].get("xlecture") == matched[b].get("xlecture"):
            matched[i]["outlier"], matched[i]["page"] = matched[i]["page"], None
    which = sorted({m["xlecture"] for m in matched if m.get("xlecture")})
    dup = sum(1 for h in hits.values() if "page" in h)
    say(f"[對齊] 跨講比對：{len(todo)} 張對不到當天 PDF 的畫面 → {kept} 張是其他講的投影片"
        + (f"（Lecture {'、'.join(map(str, which))}）" if which else "")
        + f"，{dup} 張其實是當天 PDF 的頁（{time.time() - t0:.0f} 秒）")
    return kept


def smooth_matches(matched, jump=8, near=3):
    """拿掉孤立的誤判：前後兩張都在差不多的頁（相差 ≤3），中間這張卻跳到很遠（>8 頁）。
    10/13 L6：15:45 在 p60、15:47 在 p59，中間 15:46 被對成 p72（幾乎空白的頁）→ 那段回顧被塞進
    沒講到的章節。老師真的翻回去一下（例如回 p38 指 SIFT 的圖）也會被拿掉，但那段話留在當下
    的主題裡反而比較好寫。"""
    good = [i for i, m in enumerate(matched) if m.get("page")]
    out = [dict(m) for m in matched]
    for a, i, b in zip(good, good[1:], good[2:]):
        pa, p, pb = matched[a]["page"], matched[i]["page"], matched[b]["page"]
        if abs(pa - pb) <= near and min(abs(p - pa), abs(p - pb)) > jump:
            out[i]["page"], out[i]["outlier"] = None, p
    return out


def pages_from_frames(entries, matched):
    """每句話 → 當下畫面上是哪一頁（取該句時間之前最近一張成功比對的畫面）。
    畫面是別講的投影片（跨講比對）→ e["page"]=None、e["xref"]={lecture, page, pdf}。
    第一張成功比對的畫面之前的句子（開場）算在第一個對到的頁。"""
    good = [m for m in matched if m.get("page") or m.get("xpage")]
    j, cur = 0, None
    for e in entries:
        while j < len(good) and good[j]["t"] <= e["t"] + 1.0:
            cur = good[j]
            j += 1
        e.pop("xref", None)
        if cur is not None and not cur.get("page"):
            e["page"], e["xref"] = None, {"lecture": cur["xlecture"], "page": cur["xpage"], "pdf": cur["xpdf"]}
        else:
            e["page"] = cur["page"] if cur else None
    first = next((e["page"] for e in entries if e.get("page")), None)
    for e in entries:
        if e.get("page") or e.get("xref"):
            break
        e["page"] = first


# ---------- 逐字稿文字 ↔ 投影片（沒畫面時） ----------

def pages_from_text(entries, pages, window_s=75):
    """TF-IDF 相似度 + 單調動態規劃（投影片只會往後翻，可以跳頁）。"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    if not entries:
        return
    wins, cur, t0 = [], [], entries[0]["t"]
    for e in entries:
        if cur and e["t"] - t0 > window_s:
            wins.append(cur)
            cur, t0 = [], e["t"]
        cur.append(e)
    if cur:
        wins.append(cur)
    docs = [p or " " for p in pages] + [" ".join(x["en"] for x in w) for w in wins]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=1)
    X = vec.fit_transform(docs)
    P, Wn = X[:len(pages)], X[len(pages):]
    S = (Wn @ P.T).toarray()            # windows × pages
    n_w, n_p = S.shape
    jump_pen = 0.004
    dp = np.full((n_w, n_p), -1e9)
    bp = np.zeros((n_w, n_p), dtype=int)
    dp[0] = S[0] - jump_pen * np.arange(n_p)
    for i in range(1, n_w):
        best_prev, best_idx = -1e9, 0
        for p in range(n_p):
            if dp[i - 1, p] > best_prev:
                best_prev, best_idx = dp[i - 1, p], p
            dp[i, p] = S[i, p] + best_prev - jump_pen * (p - best_idx)
            bp[i, p] = best_idx
    path = [int(np.argmax(dp[-1]))]
    for i in range(n_w - 1, 0, -1):
        path.append(int(bp[i, path[-1]]))
    path.reverse()
    for w, p in zip(wins, path):
        for e in w:
            e["page"] = p + 1


# ---------- 組筆記 ----------

def group_pages(n_pages, entries):
    groups = []
    for start in range(1, n_pages + 1, GROUP_PAGES):
        end = min(n_pages, start + GROUP_PAGES - 1)
        es = [e for e in entries if e.get("page") and start <= e["page"] <= end]
        groups.append({"start": start, "end": end, "entries": es})
    return groups


def write_group_notes(groups, pages, model, title, progress=print):
    out = []
    for gi, g in enumerate(groups, 1):
        slide_txt = "\n".join(f"p{i}: {pages[i - 1].replace(chr(10), ' / ')[:500]}"
                              for i in range(g["start"], g["end"] + 1) if pages[i - 1].strip())
        if not slide_txt and not g["entries"]:
            continue
        spoken = "\n".join(f"[{e['ts']}] (p{e.get('page')}) {e['en']}" for e in g["entries"])
        if len(spoken) > 9000:
            spoken = spoken[:9000] + "\n…（下略）"
        progress(f"寫第 {gi}/{len(groups)} 節（p{g['start']}-{g['end']}，{len(g['entries'])} 句錄音）")
        sys_msg = (
            f"你是認真的研究生助教，正在整理課程「{title}」的中文課堂筆記的其中一節。"
            "你會拿到這幾頁投影片的文字，以及老師講這幾頁時的即時語音辨識逐字稿（有同音錯字，請依投影片的正確術語理解，"
            "例如 fatality 其實是 fidelity、fiscal world 其實是 physical world）。\n"
            "請寫：### 小標題（標註頁碼範圍），然後用條列＋段落說明這幾頁在講什麼、老師怎麼解釋、舉了什麼例子、"
            "特別強調什麼。老師口頭補充而投影片沒有的內容要特別寫出來（那是最有價值的部分）。"
            + ("\n這幾頁**沒有錄音**，只能依投影片整理：在小標題後加〔僅投影片，無錄音〕，不要編造老師說過的話。"
               if not g["entries"] else "")
            + "\n可以分成 2~4 個 ### 小節。只輸出筆記本身，不要前言結語。")
        user = f"=== 投影片 p{g['start']}-{g['end']} ===\n{slide_txt or '（這幾頁幾乎只有圖片/影片，沒有文字）'}"
        if spoken:
            user += f"\n\n=== 老師講這幾頁時的逐字稿 ===\n{spoken}"
        txt = lc.ollama_chat([{"role": "system", "content": sys_msg}, {"role": "user", "content": user}],
                             model=model, num_ctx=lc.SUMMARY_NUM_CTX, temperature=0.2, timeout=420.0)
        out.append((g, txt or f"### p{g['start']}-{g['end']}（LLM 逾時，未能整理）"))
    return out


def write_overview(section_notes, outline, model, title):
    body = "\n\n".join(t for _, t in section_notes)
    if len(body) > 14000:
        body = body[:14000] + "\n…（下略）"
    sys_msg = (f"你是研究生助教。以下是課程「{title}」已經依投影片整理好的各節筆記。請寫這一講的總覽，格式：\n"
               "## 一句話總結\n## 重點摘要\n（5~8條）\n## 專有名詞表\n（表格：英文 | 中文 | 一句話解釋，只列真的出現的）\n"
               "## 老師特別強調 / 可能考點\n## 延伸思考\n（2~3題）\n只根據提供的內容，不要編造。")
    return lc.ollama_chat([{"role": "system", "content": sys_msg},
                           {"role": "user", "content": f"=== 投影片大綱 ===\n{outline[:5000]}\n\n=== 各節筆記 ===\n{body}"}],
                          model=model, num_ctx=lc.SUMMARY_NUM_CTX, temperature=0.2, timeout=420.0)


def render_key_images(pdf, groups, out_dir: Path, rel_prefix: str):
    """每節挑一張代表頁（有錄音就挑被講最久的那頁，沒有就挑第一頁有字的）轉成圖。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    picks = {}
    for g in groups:
        if len(picks) >= KEY_IMAGES_MAX:
            break
        cnt = {}
        for e in g["entries"]:
            cnt[e["page"]] = cnt.get(e["page"], 0) + 1
        page = max(cnt, key=cnt.get) if cnt else g["start"]
        fn = f"p{page:02d}.png"
        try:
            slides.render_page_png(pdf, page, str(out_dir / fn), width=720)
            picks[g["start"]] = f"{rel_prefix}/{fn}"
        except Exception:
            pass
    return picks


def write_packet(lecture_no, title, pdf, pages, entries, method, sources):
    """素材包：每一頁投影片的文字 + 老師講那頁時的逐字稿（英文＋即時中譯）。
    為什麼需要：本機 9B 模型寫出來的筆記太短、數學推導也寫不好（10/12 Lecture 5 三小時課只產出 6.5KB）。
    完整筆記改由 Claude 讀素材包＋直接看 PDF 投影片圖（公式、示意圖）來寫；本機 LLM 版當自動備援。"""
    out_dir = lc.OUT_DIR / "packets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"Lecture{lecture_no}_packet.md"
    by_page = {}
    for e in entries:
        by_page.setdefault(e.get("page"), []).append(e)
    lines = [f"# 素材包 Lecture {lecture_no}：{title}", "",
             f"- 簡報：{pdf}（{len(pages)} 頁）", f"- 對齊方式：{method}",
             f"- 逐字稿來源：{'；'.join(sources) or '無'}", f"- 錄音共 {len(entries)} 句", ""]
    if by_page.get(None):
        lines += ["## （對不到投影片的段落）", ""] + [f"[{e['ts']}] {e['en']}" for e in by_page[None]] + [""]
    for i, text in enumerate(pages, 1):
        lines += [f"## p{i}", "", "**投影片文字**", "", text.strip() or "（無文字，多半是圖/影片）", ""]
        es = by_page.get(i, [])
        if es:
            lines += [f"**老師講這頁時（{len(es)} 句）**", ""]
            for e in es:
                lines.append(f"[{e['ts']}] {e['en']}")
                if e.get("zh") and not lc.is_untranslated(e["zh"]):
                    lines.append(f"　　↳ {e['zh']}")
            lines.append("")
        else:
            lines += ["（這頁沒有對到錄音）", ""]
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


# ---------- 共用步驟 ----------

def resolve_slides(args, profile, day):
    pdf = args.slides
    lecture_no = lc.lecture_no_from_name(pdf) if pdf else None
    if not pdf:
        pdf, lecture_no = lc.auto_slides_for(profile, day)
    return pdf, lecture_no


def align(entries, frames, pages, pdf, day, profile_key, smooth=False, say=print, groups=None, others=None,
          tag=""):
    """每句話標上投影片頁碼（e['page']；別講的投影片 → e['xref']），回傳 (對齊方式的說明, 每張畫面的比對結果)。
    groups：page_groups()，動畫頁分組；others：other_lecture_pdfs()，跨講比對；tag：比對快取檔名後綴（錄影用 _video）。"""
    method, matched = "無錄音", []
    if frames:
        cpath = lc.OUT_DIR / f"_slidematch_{day.strftime('%Y%m%d')}_{profile_key}{tag}.json"
        matched = match_frames_cached(frames, pdf, cpath, groups)
        if smooth:
            matched = smooth_matches(matched)
        ok = [m for m in matched if m.get("page")]
        drop = [m for m in matched if m.get("outlier")]
        say(f"[對齊] 畫面比對成功 {len(ok)}/{len(matched)}" + (f"（另有 {len(drop)} 張孤立誤判已略過）" if drop else ""))
        if others:
            okey = [n for n, _ in others]
            cdata = json.loads(cpath.read_text(encoding="utf-8")) if cpath.exists() else {}
            if cdata.get("others_key") == okey and cdata.get("matched_after_others"):
                matched = cdata["matched_after_others"]
            else:
                match_other_pdfs(matched, pdf, others, say)
                if cpath.exists():
                    cdata["others_key"] = okey
                    cdata["matched_after_others"] = matched
                    cpath.write_text(json.dumps(cdata, ensure_ascii=False), encoding="utf-8")
        pages_from_frames(entries, matched)
        method = "畫面比對投影片"
        if sum(1 for e in entries if e.get("page") or e.get("xref")) < len(entries) * 0.5:
            pages_from_text(entries, pages)
            method = "逐字稿文字比對投影片（畫面比對不足）"
    elif entries:
        pages_from_text(entries, pages)
        method = "逐字稿文字比對投影片（沒有畫面擷取）"
    covered = sorted({e["page"] for e in entries if e.get("page")})
    xs = sorted({(e["xref"]["lecture"], e["xref"]["page"]) for e in entries if e.get("xref")})
    say(f"[對齊] 方法：{method}｜錄音涵蓋投影片 {len(covered)} 頁" + (f"｜另有 {len(xs)} 頁是其他講的投影片" if xs else ""))
    return method, matched


def fold_short_xrefs(entries, min_entries=3, min_secs=60):
    """跨講片段太短（不到 3 句或 1 分鐘，多半是老師翻一下舊投影片）→ 併回前一個當天頁，不另開一節。"""
    runs, cur = [], []
    for e in entries:
        if e.get("xref") and (not cur or cur[-1]["xref"]["lecture"] == e["xref"]["lecture"]):
            cur.append(e)
            continue
        if cur:
            runs.append(cur)
        cur = [e] if e.get("xref") else []
    if cur:
        runs.append(cur)
    for run in runs:
        if len(run) < min_entries or run[-1]["t"] - run[0]["t"] < min_secs:
            for e in run:
                e.pop("xref", None)
    last = None
    for e in entries:
        if e.get("page"):
            last = e["page"]
        elif not e.get("xref"):
            e["page"] = last


def external_blocks(entries, max_pages=CHUNK_MAX_PAGES):
    """跨講的句子 → 每一講一塊：頁碼範圍（最小到最大頁，中間沒講到的頁也寫，標〔僅投影片〕）、開始時間。"""
    by = {}
    for e in entries:
        if e.get("xref"):
            x = e["xref"]
            b = by.setdefault(x["lecture"], {"lecture": x["lecture"], "pdf": x["pdf"], "pages": set(), "t0": e["t"]})
            b["pages"].add(x["page"])
    out = []
    for b in sorted(by.values(), key=lambda b: b["t0"]):
        lo, hi = min(b["pages"]), max(b["pages"])
        for s in range(lo, hi + 1, max_pages):
            out.append(dict(b, start=s, end=min(hi, s + max_pages - 1)))
    return out


def _red_mask(img):
    b, g, r = (img[..., k].astype(np.int16) for k in range(3))
    return (r > 170) & (g < 90) & (b < 90)


def ink_frames(matched, pdf, groups=None, min_ink=600):
    """老師在投影片上用紅筆畫重點的畫面 → {頁: 畫面}。只有錄影精轉的畫面有 red（紅色像素數）。
    每頁取紅色最多的那張，用 ORB＋RANSAC 算出投影片在畫面裡的位置，把乾淨的投影片（連同一組動畫的每一頁）
    疊上去：只算「投影片範圍內、投影片本身沒有的紅色」。只比紅色像素數的版本 10/27 試過：L8 26 頁裡有
    動畫本身的紅框（RRT p32）、PowerPoint 編輯畫面的紅色介面（p1）被當成筆跡。"""
    import cv2
    by = {}
    for m in matched:
        if m.get("page") and m.get("red") is not None:
            by.setdefault(m["page"], []).append(m)
    cands = {p: max(ms, key=lambda m: m["red"]) for p, ms in by.items() if max(m["red"] for m in ms) >= min_ink}
    if not cands:
        return {}
    doc = slides.pymupdf.open(pdf)
    orb = cv2.ORB_create(nfeatures=3000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    renders = {}

    def render(p):
        if p not in renders:
            page = doc[p - 1]
            zoom = 960 / page.rect.width
            pix = page.get_pixmap(matrix=slides.pymupdf.Matrix(zoom, zoom), colorspace=slides.pymupdf.csRGB)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            renders[p] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return renders[p]

    out = {}
    for p, fr in cands.items():
        frame = cv2.imdecode(np.fromfile(fr["path"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        page = render(p)
        kp1, d1 = orb.detectAndCompute(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY), None)
        kp2, d2 = orb.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
        if d1 is None or d2 is None:
            continue
        good = [m for m, *rest in bf.knnMatch(d1, d2, k=2) if rest and m.distance < 0.75 * rest[0].distance]
        if len(good) < 12:
            continue
        H, _ = cv2.findHomography(np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2),
                                  np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2), cv2.RANSAC, 6.0)
        if H is None:
            continue
        h, w = frame.shape[:2]
        area = cv2.warpPerspective(np.full(page.shape[:2], 255, np.uint8), H, (w, h)) > 0
        if area.mean() < 0.15:          # 只配到 PowerPoint 編輯畫面的縮圖，不是這頁
            continue
        own = np.zeros((h, w), bool)
        a, b = (groups or {}).get(p, (p, p))
        for q in range(a, b + 1):     # 同一組動畫每一步的紅色元素都算投影片本身的
            own |= cv2.warpPerspective(_red_mask(render(q)).astype(np.uint8) * 255, H, (w, h)) > 0
        own = cv2.dilate(own.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        ink = (_red_mask(frame) & area & ~own).astype(np.uint8)
        ink[int(h * 0.74):, int(w * 0.69):] = 0          # 右下角老師鏡頭
        # 筆跡是細線；實心紅色塊（內嵌影片裡的 YouTube 標誌，10/27 L8 p62）開運算後還在 → 扣掉
        ink = ink & ~cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        if int(ink.sum()) >= min_ink:
            out[p] = dict(fr, ink=int(ink.sum()))
    return out


def note_name(profile, lecture_no, title):
    slug = slides.slug(title)
    return f"{profile.get('note_prefix', 'Lecture')}{lecture_no}" + (f"_{slug}" if slug else "")


def display_title(title):
    """檔名常是小寫（'depth estimation'）→ 顯示用首字大寫；本來就有大寫的（'SLAM'）不動。"""
    return title.title() if title and title == title.lower() else title


def ranges(nums):
    """[1,2,3,7,8,10] → 'p1–p3、p7–p8、p10'"""
    out, run = [], []
    for n in sorted(nums):
        if run and n != run[-1] + 1:
            out.append(run)
            run = []
        run.append(n)
    if run:
        out.append(run)
    return "、".join(f"p{r[0]}" if len(r) == 1 else f"p{r[0]}–p{r[-1]}" for r in out)


def local_note(args, day, profile, pdf, lecture_no, pages, title, outline, entries, gaps, sources, method):
    """本機 LLM 版筆記（沒有 Claude 時的備案；品質明顯較差，見 SDD 附錄 A）。"""
    groups = group_pages(len(pages), entries)
    sections = write_group_notes(groups, pages, args.model, title)
    overview = write_overview(sections, outline, args.model, title)

    notes_dir = lc.VAULT / profile.get("notes_dir", "課程筆記")
    name = note_name(profile, lecture_no, title)
    path = notes_dir / f"{name}.md"
    if path.exists() and "generated_by: live_caption" not in path.read_text(encoding="utf-8", errors="ignore")[:800]:
        path = notes_dir / f"{name}_自動筆記.md"
    img_rel = f"_slides/Lecture{lecture_no}"
    images = render_key_images(pdf, groups, notes_dir / img_rel, img_rel)

    prev = sorted(notes_dir.glob(f"{profile.get('note_prefix', 'Lecture')}{(lecture_no or 1) - 1}_*.md"))
    nxt = sorted(notes_dir.glob(f"{profile.get('note_prefix', 'Lecture')}{(lecture_no or 0) + 1}_*.md"))
    fm = ["---", f'title: "{profile.get("course_name", "")} — Lecture {lecture_no}: {title}"',
          f"date: {day.isoformat()}", "category: 課程筆記", f"profile: {args.profile}", "generated_by: live_caption",
          "slides: '" + str(pdf).replace("\\", "/") + "'", f"utterances: {len(entries)}", f"align_method: {method}",
          'tags: "課程筆記 即時字幕"', "---", ""]
    body = [f"# Lecture {lecture_no}：{title}（{day.isoformat()}）", ""]
    nav = []
    if prev:
        nav.append(f"上一講：[[{prev[0].stem}]]")
    if nxt:
        nav.append(f"下一講：[[{nxt[0].stem}]]")
    if nav:
        body += ["> " + "｜".join(nav), ""]
    body += ["> **這份筆記怎麼來的**：投影片 PDF（完整）＋上課即時錄音逐字稿，依投影片順序整理；"
             f"錄音與投影片的對應方式：{method}。沒有錄音的段落會標〔僅投影片，無錄音〕。"]
    body += ["> " + ln for ln in lc.coverage_lines(entries, gaps)] if entries else ["> - ⚠️ 這一講沒有任何錄音，整份只依投影片整理"]
    body.append("> 逐字稿：" + "；".join(f"`{s}`" for s in sources) if sources else "> 逐字稿：無")
    body += ["", overview or "", "", "---", "", "## 詳細筆記（依投影片順序）", ""]
    for g, txt in sections:
        if g["start"] in images:
            body.append(f"![[{notes_dir.name}/{images[g['start']]}|480]]")
        body += [txt, ""]
    path.write_text("\n".join(fm + body), encoding="utf-8")
    print(f"[完成] {path}")
    return path


# ---------- --auto：Claude 逐節寫完整筆記 ----------

# 11/23 實測（L9 p1–p10）：Sonnet high 寫的推導、數值驗算與 Opus 接近，定價約 1/5；L11 實測一講 $2.46（13 次、22.7 分鐘）
DEFAULT_NOTE_WRITER = {"engine": "claude", "model": "sonnet", "effort": "high", "frame_model": "sonnet", "parallel": 2,
                       "budget_usd": 3.0, "max_calls": 20}


def lecture_blocks(pages, lecture_no):
    """投影片裡的「Lecture K」標題頁 → 分段。10/13 L6 的 PDF：p1–p23 其實是 Lecture 5
    （上週沒講完的點雲配準／ICP），p24 的標題頁才是 Lecture 6。"""
    starts = []
    for i, t in enumerate(pages, 1):
        lines = [ln for ln in t.splitlines() if ln.strip()]
        m = re.match(r"^lecture\s*0?(\d+)\b", lines[0], re.I) if lines else None
        if m and len(t) < 240:
            starts.append((i, int(m.group(1))))
    if not starts or starts[0][0] != 1:
        starts.insert(0, (1, lecture_no))
    return [{"start": s, "end": nxt[0] - 1, "lecture": L}
            for (s, L), nxt in zip(starts, starts[1:] + [(len(pages) + 1, None)])]


def plan_chunks(n_pages, by_page, blocks, max_pages=CHUNK_MAX_PAGES, max_chars=CHUNK_MAX_CHARS):
    """依頁序切節：最多 10 頁、逐字稿超過 16K 字就換節、「Lecture K」分段處一定切開。"""
    starts = {b["start"] for b in blocks}
    chunks, cur, chars = [], [], 0
    for p in range(1, n_pages + 1):
        pc = sum(len(e["en"]) for e in by_page.get(p, []))
        if cur and (p in starts or len(cur) >= max_pages or (chars + pc > max_chars and len(cur) >= 3)):
            chunks.append(cur)
            cur, chars = [], 0
        cur.append(p)
        chars += pc
    if cur:
        chunks.append(cur)
    if (len(chunks) >= 2 and len(chunks[-1]) <= 2 and chunks[-1][0] not in starts
            and len(chunks[-2]) + len(chunks[-1]) <= max_pages + 2):
        tail = chunks.pop()             # 尾巴只剩 1~2 頁 → 併回前一節（不可寫 chunks[-2] += chunks.pop()）
        chunks[-1] += tail
    out = []
    for i, c in enumerate(chunks, 1):
        blk = next(b for b in blocks if b["start"] <= c[0] <= b["end"])
        out.append({"index": i, "total": len(chunks), "start": c[0], "end": c[-1],
                    "block_lecture": blk["lecture"], "has_audio": any(by_page.get(p) for p in c)})
    return out


def merge_chunks(main, ext, by_page):
    """跨講的節依時間插進主線：放在第一個「開始時間比它晚」的主線節前面（都比它早就放最後），再重新編號。"""
    def t_first(c):
        ts = [e["t"] for no in range(c["start"], c["end"] + 1) for e in by_page.get(no, [])]
        return min(ts) if ts else None
    out = list(main)
    for x in sorted(ext, key=lambda c: c["t0"]):
        pos = next((i for i, c in enumerate(out) if not c.get("ext") and (t_first(c) or 0) > x["t0"]), len(out))
        out.insert(pos, x)
    for i, c in enumerate(out, 1):
        c["index"], c["total"] = i, len(out)
    return out


def video_coverage_lines(entries, videos, hole=300):
    """錄影精轉的涵蓋範圍：每段錄影的連結與長度、中間超過 5 分鐘沒講話的時段（多半是下課）。"""
    out = []
    for v in videos:
        d = int(v.get("duration") or 0)
        name = f"[{v['title']}]({v['url']})" if v.get("url") else f"{v['title']}（本機檔）"
        out.append(f"- 錄影：{name}（{d // 3600}:{d % 3600 // 60:02d}:{d % 60:02d}）")
    for a, b in zip(entries, entries[1:]):
        if a.get("vid") == b.get("vid") and b["t"] - a["t"] >= hole:
            out.append(f"- {a['ts']} – {b['ts']} 沒有講話（{int((b['t'] - a['t']) // 60)} 分鐘，多半是下課休息）")
    return out


PENDING_MARK = "這一節還沒寫"


def pending_section(c, ctx, retry_at, budget=False):
    """額度用完時還沒寫的節：先放每頁的投影片圖與標題，等續寫時整節取代。"""
    when = datetime.fromtimestamp(retry_at).strftime("%m/%d %H:%M") if retry_at else "額度重置後"
    pre = f"L{c['ext']}-" if c.get("ext") else ""
    why = ("到了這一講的 Claude 預算，加 --budget 0 手動重跑會補寫並取代這裡" if budget
           else f"Claude 額度用完，{when} 會自動續寫並取代這裡")
    lines = [f"## {c['index']}. （{pre}p{c['start']}–p{c['end']}）", "",
             f"> [!warning] {PENDING_MARK}：{why}。", ""]
    for p in nw.chunk_pages(ctx, c):
        lines += [f"### {p['label']}", "", p["embed"], ""]
    return "\n".join(lines)


def pending_frame(retry_at):
    when = datetime.fromtimestamp(retry_at).strftime("%m/%d %H:%M") if retry_at else "額度重置後"
    note = f"> [!warning] 總結、名詞對照、自我檢測等 {when} 續寫完各節後自動補上。"
    return f"## 一句話總結\n\n{note}", f"## 自我檢測\n\n{note}"


def _link(v, sec, ts):
    if not v.get("url"):          # 本機影片：只寫時間
        return ts
    return f"[{ts}]({v['url']}&t={int(sec)}s)"


def decorate_pages(md, ctx, chunks, videos, ink_embed):
    """程式在每頁的投影片圖下面補兩樣東西（不經過 Claude，不影響各節快取）：
    老師用紅筆畫重點的錄影畫面、「▶ 錄影」連結（這頁從錄影幾分幾秒開始講，點了直接跳過去）。"""
    adds = {}
    for c in chunks:
        for p in nw.chunk_pages(ctx, c):
            extra = []
            if p.get("ink"):
                extra.append(ink_embed(p["no"]) + "\n*老師上課時在這頁畫的重點*")   # 全形括號貼著 * 不會變斜體
            tr = p["transcript"]
            if videos and tr and tr[0].get("vid") is not None and tr[0]["vid"] < len(videos):
                v = videos[tr[0]["vid"]]
                last = tr[-1]
                end = f"–{last['ts'].split()[-1]}" if last.get("vid") == tr[0]["vid"] and last is not tr[0] else ""
                extra.append(f"▶ 錄影 {_link(v, tr[0]['vt'], tr[0]['ts'])}{end}")
            if extra:
                adds[p["embed"]] = "\n\n".join(extra)
    for emb, extra in adds.items():
        i = md.find(emb)
        if i < 0:
            continue
        j = md.find("\n", i)
        j = len(md) if j < 0 else j
        md = md[:j] + "\n\n" + extra + md[j:]
    return md


def link_back_from_lecture(notes_dir, profile, c, this_stem, day):
    """跨講補講：在被補講那一講的筆記導覽列下面加一行「pA–pB 在 [[本講]] 第 k 節補講」。手寫的筆記（沒有
    generated_by）不動；已經有連到本講的就不加。"""
    hits = sorted(notes_dir.glob(f"{profile.get('note_prefix', 'Lecture')}{c['ext']}_*.md"))
    hits = [h for h in hits if not h.stem.endswith(("_自動筆記", "_完整筆記"))]
    if not hits:
        return False
    txt = hits[0].read_text(encoding="utf-8")
    if f"[[{this_stem}" in txt or not re.search(r"^generated_by:\s*\S+", txt[:2000], re.M):
        return False
    nav = re.search(r"^> 上一講：[^\n]*$|^# [^\n]*$", txt, re.M)
    if not nav:
        return False
    line = (f"> 📌 p{c['start']}–p{c['end']} 在 {day.isoformat()} 的 [[{this_stem}]] 第 {c['index']} 節"
            "回頭講了（補講／回顧）")
    hits[0].write_text(txt[:nav.end()] + "\n" + line + txt[nav.end():], encoding="utf-8")
    return True


VIDEO_WAIT_HOURS = 48      # 上課當天 0 點起算，等錄影最多這麼久
VIDEO_RETRY_HOURS = 3


def resume_pending(say=print):
    """別講還在等額度（waiting_quota）而且重置時間已過 → 在背景接著寫。這一講剛寫完代表額度又有了；
    不靠工作排程也能接上（profile 的 note_writer.schedule_resume 關掉時就靠這個）。"""
    import subprocess
    for st_path in sorted(WORK_DIR.glob("Lecture*_*/status.json")):
        try:
            st = json.loads(st_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        due = st.get("resume_at")
        if st.get("state") not in ("waiting_quota", "waiting_video") or (due and datetime.fromisoformat(due) > datetime.now()):
            continue
        py = Path(sys.executable).with_name("pythonw.exe")
        cmd = [str(py), str(Path(__file__).resolve()), "--date", st["date"], "--auto", "--slides", st["slides"]]
        subprocess.Popen(cmd, cwd=str(Path(__file__).parent), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=0x00000008 | 0x00000200, close_fds=True)
        say(f"[續寫] Lecture {st.get('lecture_no')}（{st['date']}）之前在等額度，已在背景接著寫")


WATCHDOG_HOURS = 2


def unschedule_resume(day_iso):
    """取消這一講的一次性續寫排程（寫完了就不需要看門狗）。"""
    import subprocess
    name = f"LiveCaption_resume_{day_iso.replace('-', '')}"
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                    f"Unregister-ScheduledTask -TaskName '{name}' -Confirm:$false -ErrorAction SilentlyContinue"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=nw.CREATE_NO_WINDOW)


def schedule_resume(args, pdf, retry_at, say=print, enabled=True):
    """在額度重置後 10 分鐘排一次 Windows 工作排程，自動續寫（寫好的節沿用快取）。回傳排定時間字串。
    用 PowerShell -EncodedCommand：PDF 路徑有中文，而 5.1 讀 .ps1 會把無 BOM 的中文弄壞。
    enabled=False（profile 的 note_writer.schedule_resume: false）：不建排程，等下一講寫完時 resume_pending() 接上。"""
    import base64
    import subprocess
    if not retry_at or not enabled:
        return None
    when = datetime.fromtimestamp(retry_at + 600)
    py = Path(sys.executable).with_name("pythonw.exe")
    argline = (f'"{Path(__file__).resolve()}" --date {args.date} --profile {args.profile} --auto --resume'
               f' --slides "{Path(pdf).as_posix()}" --source {args.source}')
    name = f"LiveCaption_resume_{args.date.replace('-', '')}"
    q = lambda s: "'" + str(s).replace("'", "''") + "'"           # noqa: E731
    ps = (f"$a = New-ScheduledTaskAction -Execute {q(py)} -Argument {q(argline)} -WorkingDirectory {q(Path(__file__).parent)};"
          f"$t = New-ScheduledTaskTrigger -Once -At ([datetime]{q(when.strftime('%Y-%m-%dT%H:%M:%S'))});"
          "$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries"
          " -ExecutionTimeLimit (New-TimeSpan -Hours 8);"
          f"Register-ScheduledTask -TaskName {q(name)} -Action $a -Trigger $t -Settings $s -Force | Out-Null")
    enc = base64.b64encode(ps.encode("utf-16-le")).decode("ascii")
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", creationflags=nw.CREATE_NO_WINDOW)
    if r.returncode != 0:
        say(f"[排程] 建立續寫排程失敗：{(r.stderr or r.stdout).strip()[:300]}")
        return None
    say(f"[排程] 工作排程「{name}」：{when:%m/%d %H:%M} 自動續寫")
    return when.isoformat(timespec="minutes")


def stop_jobs():
    """停掉背景的 course_notes --auto／lecture_video 與它們叫起來的 claude.exe（不碰使用者自己開的 Claude）。"""
    import psutil
    me, n = os.getpid(), 0
    for pr in psutil.process_iter(["pid", "cmdline"]):
        cmd = " ".join(pr.info.get("cmdline") or [])
        if pr.info["pid"] == me or not re.search(r"course_notes\.py.*--auto|lecture_video\.py", cmd):
            continue
        for ch in pr.children(recursive=True) + [pr]:
            try:
                ch.kill()
                n += 1
            except psutil.Error:
                pass
    print(f"[停止] 結束了 {n} 個程式" if n else "[停止] 沒有在跑的背景筆記程式")
    # 等額度／等錄影的講次：改成「使用者停掉」，之後不會被 resume_pending 或排程自動接著寫
    for st_path in WORK_DIR.glob("Lecture*_*/status.json"):
        try:
            st = json.loads(st_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if st.get("state") in ("waiting_quota", "waiting_video", "writing", "video", "aligning", "starting", "waiting_idle"):
            st.update(state="stopped_by_user", resume_at=None, updated=datetime.now().isoformat(timespec="seconds"))
            st_path.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[停止] Lecture {st.get('lecture_no')}（{st.get('date')}）不再自動續寫")
    import subprocess
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                        "Get-ScheduledTask -TaskName 'LiveCaption_resume_*' -ErrorAction SilentlyContinue | "
                        "ForEach-Object { Unregister-ScheduledTask -TaskName $_.TaskName -Confirm:$false; $_.TaskName }"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=nw.CREATE_NO_WINDOW)
    for name in (r.stdout or "").split():
        print(f"[停止] 取消排程 {name}")
    print("（要讓之後的課都不再自動用 Claude 寫：profiles.json 的 note_writer.auto 改成 false）")


def vault_note_stems():
    stems = set()
    for root, dirs, files in os.walk(lc.VAULT):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "_slides"]
        stems.update(f[:-3] for f in files if f.endswith(".md"))
    return stems


def final_note_path(notes_dir, name):
    """程式自己產生的（live_caption／claude_auto）可以覆蓋；手寫或手動請 Claude 寫的（claude_packet）絕不覆蓋。"""
    path = notes_dir / f"{name}.md"
    if path.exists():
        m = re.search(r"^generated_by:\s*(\S+)", path.read_text(encoding="utf-8", errors="ignore")[:2000], re.M)
        if not m or m.group(1) not in ("live_caption", "claude_auto"):
            return notes_dir / f"{name}_完整筆記.md"
    return path


def link_next_from_prev(prev_path, name):
    """上一講的筆記（只限程式產生的 claude_auto／live_caption）導覽列補「下一講：[[本講]]」；手寫的不動。"""
    try:
        txt = prev_path.read_text(encoding="utf-8")
    except OSError:
        return False
    m = re.search(r"^generated_by:\s*(\S+)", txt[:2000], re.M)
    if f"[[{name}]]" in txt or not m or m.group(1) not in ("claude_auto", "live_caption"):
        return False
    nav = re.search(r"^> 上一講：\[\[[^\]]+\]\][^\n]*$", txt, re.M)
    if not nav or "下一講" in nav.group(0):
        return False
    prev_path.write_text(txt[:nav.end()] + f"｜下一講：[[{name}]]" + txt[nav.end():], encoding="utf-8")
    return True


def final_checks(md, n_pages, embed, img_path, extra=()):
    """extra：跨講那幾頁的 (嵌入行, 圖檔, 標籤)。"""
    probs = []
    miss = [n for n in range(1, n_pages + 1) if embed(n) not in md]
    if miss:
        probs.append("缺投影片圖：" + ranges(miss))
    noimg = [n for n in range(1, n_pages + 1) if not Path(img_path(n)).exists()]
    if noimg:
        probs.append("圖檔不存在：" + ranges(noimg))
    xmiss = [lab for emb, img, lab in extra if emb not in md or not Path(img).exists()]
    if xmiss:
        probs.append("跨講投影片缺圖：" + "、".join(xmiss))
    probs += nw.latex_problems(md)
    if nw.simplified_chars(md):
        probs.append("有簡體字")
    return probs


def auto_note(args):
    day = date.fromisoformat(args.date)
    profile = lc.load_profiles()["profiles"][args.profile]
    cfg = dict(DEFAULT_NOTE_WRITER, **(profile.get("note_writer") or {}))
    if args.claude_model:
        cfg["model"] = args.claude_model
    if args.engine:
        cfg["engine"] = args.engine
    if args.provider:
        cfg["provider"] = args.provider
        if args.provider != "claude-cli" and not args.claude_model:
            cfg["model"] = ""            # 換後端但沒指定模型：用該後端的預設（llm.PRESETS）
        cfg.pop("frame_model", None) if not args.frame_model else None
    if args.effort:
        cfg["effort"] = args.effort
    if args.max_calls is not None:
        cfg["max_calls"] = args.max_calls or None      # 0 = 不限
    if args.budget is not None:
        cfg["budget_usd"] = args.budget or None        # 0 = 不限
    if args.claude_model and not args.frame_model:
        cfg["frame_model"] = args.claude_model         # 手動指定模型：開頭結尾也用它
    if args.frame_model:
        cfg["frame_model"] = args.frame_model
    pdf, lecture_no = resolve_slides(args, profile, day)
    if not pdf:
        sys.exit("找不到這天的簡報 PDF，請用 --slides 指定")
    work = WORK_DIR / f"Lecture{lecture_no}_{day.strftime('%Y%m%d')}"
    work.mkdir(parents=True, exist_ok=True)
    logf = open(work / "job.log", "a", encoding="utf-8")

    def say(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    st = {"lecture_no": lecture_no, "date": day.isoformat(), "slides": pdf, "state": "starting",
          "started": datetime.now().isoformat(timespec="seconds"), "pid": os.getpid()}

    def status(**kw):
        st.update(kw, updated=datetime.now().isoformat(timespec="seconds"))
        tmp = work / "status.json.tmp"
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, work / "status.json")

    if args.resume:
        try:
            prev_state = json.loads((work / "status.json").read_text(encoding="utf-8")).get("state")
        except Exception:
            prev_state = None
        if prev_state in ("done", "done_local", "budget_stopped", "stopped_by_user", "dry_run"):
            say(f"[續寫] 排程觸發，但這一講的狀態是 {prev_state}，不用再跑")
            unschedule_resume(args.date)
            return
        say(f"[續寫] 排程觸發（上次停在 {prev_state}）")
    if args.wait_idle:
        status(state="waiting_idle")
        time.sleep(args.wait_idle)
        if lc.live_session_running(args.profile):
            say("[略過] 另一段即時字幕還在錄（使用者重開了程式）；那段關窗時會再觸發完整筆記")
            status(state="skipped_live_session")
            return
    lock = work / "job.lock"
    try:
        other = int(lock.read_text().strip()) if lock.exists() else None
    except ValueError:
        other = None
    if other and other != os.getpid() and lc.pid_alive(other):
        say(f"[略過] 已有另一個完整筆記程式在跑（PID {other}）")
        return
    lock.write_text(str(os.getpid()))
    t_start = time.time()
    try:
        prov = llm.provider_of(cfg)
        if cfg.get("engine") == "local" and not cfg.get("provider"):
            exe, why = None, "engine: local（精簡版本機筆記）"
        elif prov == "claude-cli":
            exe = nw.find_claude()
            why = "" if exe else "找不到 Claude Code（claude.exe）"
        else:                                      # API 或本機模型寫完整筆記
            ok, why = llm.available(cfg)
            exe = prov if ok else None
        if not exe:
            say(f"[筆記] 完整筆記的模型不能用（{why}）→ 改寫精簡版本機筆記")
        if not (args.only or args.dry_run):
            # 11/24 L12：下課後使用者重開機／關機，背景程式在對齊時被砍掉，開機後沒有人接 → 一週都只有佔位筆記。
            # 先排一個 WATCHDOG_HOURS 小時後的一次性續寫（StartWhenAvailable：關機錯過時間的話開機後補跑），寫完就取消。
            schedule_resume(args, pdf, time.time() + WATCHDOG_HOURS * 3600 - 600, say=lambda m: None,
                            enabled=cfg.get("schedule_resume", True))
        say(f"===== Lecture {lecture_no} 完整筆記（{day}）｜"
            + (f"{llm.describe(cfg)}（開頭結尾 {cfg.get('frame_model') or cfg['model']}）／effort {cfg['effort']}／"
               f"預算 {'$' + format(cfg['budget_usd'], '.2f') if cfg.get('budget_usd') else '不限'}"
               f"／呼叫上限 {cfg.get('max_calls') or '不限'} 次" if exe
               else "本機 LLM（不花 Claude 額度）") + " =====")
        pages_txt = slides.extract_pages(pdf)
        pages_full = slides.extract_pages(pdf, keep_urls=True)
        title = display_title(slides.lecture_title(pdf))
        if (args.source in ("auto", "video") and profile.get("video_playlist")
                and not video_session(day, args.profile, lecture_no)):
            status(state="video")       # 錄影已上傳就先離線精轉（大模型、中英分開、錄影畫面），比即時逐字稿準很多
            try:
                import lecture_video
                lecture_video.build(day, lecture_no, args.profile, slides_pdf=pdf, say=say)
            except Exception as ex:
                # 錄影通常下課後幾小時內處理好：先等，不要用即時逐字稿寫一次、錄影好了又寫一次（兩倍額度）。
                # 下載失敗（11/24 是關機時 yt-dlp 被砍掉）也一樣當成暫時的；已轉好的部分有快取，重試不會重做。
                if not isinstance(ex, lecture_video.VideoNotReady):
                    ex = f"錄影下載／精轉失敗（{type(ex).__name__}: {str(ex)[:200]}）"
                waited_h = (datetime.now() - datetime.combine(day, datetime.min.time())).total_seconds() / 3600
                if args.source == "auto" and exe and waited_h < VIDEO_WAIT_HOURS:
                    retry = time.time() + VIDEO_RETRY_HOURS * 3600
                    resume = schedule_resume(args, pdf, retry - 600, say, enabled=cfg.get("schedule_resume", True))
                    status(state="waiting_video", error=str(ex)[:300],
                           resume_at=resume or datetime.fromtimestamp(retry).isoformat(timespec="minutes"))
                    say(f"[錄影] {ex}；先不寫筆記（不花額度），{VIDEO_RETRY_HOURS} 小時後再試"
                        f"（上課當天起 {VIDEO_WAIT_HOURS} 小時還沒有就改用即時逐字稿）")
                    return
                say(f"[錄影] {ex}；改用即時字幕的逐字稿")
        legacy = [str(p) for p in lc.OUT_DIR.glob(f"字幕_{day.strftime('%Y%m%d')}_*.md")]
        entries, frames, gaps, sources, videos = load_sessions(day, args.profile, legacy, source=args.source,
                                                               lecture_no=lecture_no)
        say(f"[資料] 投影片 {len(pages_txt)} 頁｜{'錄影精轉' if videos else '即時字幕'} {len(entries)} 句"
            f"（中文 {sum(1 for e in entries if e.get('lang') == 'zh')} 句）｜畫面 {len(frames)} 張｜逐字稿 {len(sources)} 份")
        corpus = "\n".join(pages_txt).lower()
        for e in entries:
            e["en"] = lc.fix_asr_text(e["en"], profile.get("asr_fixes"), corpus)
        entries = [e for e in entries if e["en"]]
        status(state="aligning")
        groups = page_groups(pdf)
        n_grouped = sum(1 for p, g in groups.items() if g[0] != g[1])
        if n_grouped:
            say(f"[對齊] 動畫頁分組：{n_grouped} 頁屬於逐步出現的動畫組（" +
                "、".join(sorted({f'p{a}–p{b}' for a, b in groups.values() if a != b}, key=lambda s: int(s[1:].split('–')[0])))
                + "）")
        others = other_lecture_pdfs(profile, pdf, lecture_no) if frames else []
        method, matched = align(entries, frames, pages_txt, pdf, day, args.profile, smooth=True, say=say,
                                groups=groups, others=others, tag="_video" if videos else "")
        fold_short_xrefs(entries)
        packet = write_packet(lecture_no, title, pdf, pages_txt, entries, method, sources)
        if not exe:
            outline = slides.build_outline(pages_txt)
            path = local_note(args, day, profile, pdf, lecture_no, pages_txt, title, outline, entries, gaps, sources, method)
            status(state="done_local", note=str(path))
            return

        notes_dir = lc.VAULT / profile.get("notes_dir", "課程筆記")
        img_dir = notes_dir / "_slides" / f"Lecture{lecture_no}"
        n_new = slides.render_pages_png(pdf, img_dir, width=nw.IMG_WIDTH)
        say(f"[投影片] {len(pages_txt)} 頁轉圖（新轉 {n_new} 張）→ {img_dir}")
        rel = f"{notes_dir.name}/_slides/Lecture{lecture_no}"
        embed = lambda no: f"![[{rel}/p{no:02d}.png|480]]"        # noqa: E731
        img_path = lambda no: img_dir / f"p{no:02d}.png"           # noqa: E731
        notes_map = {}
        pptx = slides.pptx_for(pdf)
        if pptx:
            notes_map = slides.pptx_speaker_notes(pptx, expect_pages=len(pages_full))
            say(f"[投影片] PPTX 講者備註 {len(notes_map)} 頁")
        by_page = {}
        for e in entries:
            if not e.get("xref"):
                by_page.setdefault(e.get("page"), []).append(e)
        n = len(pages_txt)
        # 動畫組：自己沒對到逐字稿、但同組別頁有 → 不算〔無錄音〕，提示 Claude 依內容分配
        page_notes, group_covered, group_talk = {}, set(), {}
        for p in range(1, n + 1):
            a, b = groups.get(p, (p, p))
            talk = [q for q in range(a, b + 1) if by_page.get(q)]
            if a != b and talk:
                group_talk[(a, b)] = [dict(e, page=q) for q in talk for e in by_page[q]]
            if a != b and talk and not by_page.get(p):
                group_covered.add(p)
                page_notes[p] = (f"（這頁是 p{a}–p{b} 同一組動畫的其中一步；老師講這組動畫的話對在 {ranges(talk)}，"
                                 "請依內容分配到對應的步驟）")
        # 老師用紅筆畫重點的錄影畫面 → _slides/LectureN/pNN_ink.jpg
        ink = {}
        for old in img_dir.glob("p*_ink.jpg"):       # 選法改了／畫面變了：舊的清掉重選
            old.unlink()
        for p, fr in ink_frames(matched, pdf, groups).items():
            dst = img_dir / f"p{p:02d}_ink.jpg"
            try:
                dst.write_bytes(Path(fr["path"]).read_bytes())
                ink[p] = dst
            except OSError:
                pass
        if ink:
            say(f"[畫面] 老師畫重點的頁：{ranges(sorted(ink))}（附錄影畫面）")
        ink_embed = lambda no: f"![[{rel}/p{no:02d}_ink.jpg|480]]"   # noqa: E731
        # 別講的投影片（跨講比對）→ 另外的節，依時間插進主線
        xpages, xby, xchunks = {}, {}, []
        for blk in external_blocks(entries):
            L = blk["lecture"]
            xdir = notes_dir / "_slides" / f"Lecture{L}"
            slides.render_pages_png(blk["pdf"], xdir, width=nw.IMG_WIDTH)
            xtexts = slides.extract_pages(blk["pdf"], keep_urls=True)
            for no in range(blk["start"], blk["end"] + 1):
                xpages[(L, no)] = {"text": xtexts[no - 1] if no <= len(xtexts) else "",
                                   "embed": f"![[{notes_dir.name}/_slides/Lecture{L}/p{no:02d}.png|480]]",
                                   "img": xdir / f"p{no:02d}.png"}
            xchunks.append({"ext": L, "start": blk["start"], "end": blk["end"], "t0": blk["t0"], "block_lecture": L,
                            "pdf": blk["pdf"], "when": next((e["ts"] for e in entries if e.get("xref")
                                                              and e["xref"]["lecture"] == L), "")})
        for e in entries:
            if e.get("xref"):
                xby.setdefault((e["xref"]["lecture"], e["xref"]["page"]), []).append(e)
        for c in xchunks:
            c["has_audio"] = any(xby.get((c["ext"], no)) for no in range(c["start"], c["end"] + 1))
        blocks = lecture_blocks(pages_txt, lecture_no)
        chunks = merge_chunks(plan_chunks(n, by_page, blocks), xchunks, by_page)
        name = note_name(profile, lecture_no, title)
        related = sorted(p.stem for p in notes_dir.glob("*.md")
                         if p.stem != name and not p.stem.endswith(("_自動筆記", "_完整筆記")))
        no_audio = [p for p in range(1, n + 1) if not by_page.get(p) and p not in group_covered]
        notes_blocks = [f"投影片 {ranges(range(b['start'], b['end'] + 1))} 是 Lecture {b['lecture']} 的內容"
                        + ("（這堂課開頭回顧／補講上一講）" if b["lecture"] < lecture_no else "")
                        for b in blocks if b["lecture"] != lecture_no]
        notes_blocks += [f"這堂課 {c['when']} 起拿 Lecture {c['ext']} 的 PDF 講了 p{c['start']}–p{c['end']}（第 {c['index']} 節）"
                         for c in chunks if c.get("ext")]
        cov = video_coverage_lines(entries, videos) if videos else lc.coverage_lines(entries, gaps)
        block_summary = "\n".join(["## 這堂課的狀況"] + [f"- {x}" for x in notes_blocks + [c.lstrip('- ') for c in cov]]
                                  + ([f"- 沒有對到錄音的頁：{ranges(no_audio)}"] if no_audio else []))
        ctx = {"course": profile.get("course_name", ""), "lecture_no": lecture_no, "title": title,
               "date": day.isoformat(), "pages": [{"no": i, "text": pages_full[i - 1], "notes": notes_map.get(i, "")}
                                                  for i in range(1, n + 1)],
               "outline": slides.build_outline(pages_txt, max_chars=9000), "by_page": by_page, "embed": embed,
               "img_path": img_path, "entries": entries, "related_notes": related, "block_summary": block_summary,
               "page_notes": page_notes, "group_talk": group_talk, "ink": ink, "xpages": xpages, "xby": xby}
        say(f"[規劃] 分成 {len(chunks)} 節：" + "、".join(f"{c['index']}:{'L' + str(c['ext']) + '-' if c.get('ext') else ''}"
                                                       f"p{c['start']}–{c['end']}" for c in chunks))
        if args.dry_run:      # 只看要送給 Claude 的內容（不含圖），不呼叫
            sep = chr(10) * 2
            for c in chunks:
                txt = sep.join(b["text"] for b in nw.chunk_blocks(ctx, c) if b["type"] == "text")
                (work / f"dryrun_section_{c['index']:02d}.txt").write_text(txt, encoding="utf-8")
            (work / "dryrun_frame_context.txt").write_text(block_summary + sep + ctx["outline"], encoding="utf-8")
            say(f"[乾跑] 每節要送的文字已寫到 {work / 'dryrun_*.txt'}")
            status(state="dry_run")
            return
        status(state="writing", sections_total=len(chunks), sections_done=0, model=cfg["model"])
        cfg["exe"] = exe
        if args.only:          # 只寫指定的節（調整撰寫規範時先試一節，不必整份重跑）
            want = {int(x) for x in args.only.split(",")}
            tdir = work / f"try_{cfg['model']}_{cfg['effort']}"
            _, usage = nw.write_note_sections(ctx, [c for c in chunks if c["index"] in want], cfg, tdir, say, status,
                                              force=args.force)
            say(f"[只寫第 {args.only} 節] 結果在 {tdir}（正式版不動）｜呼叫 {usage['calls']} 次｜定價折合 ${usage['cost_usd']:.2f}")
            status(state="partial")
            return
        deferred = None      # 每週額度用完：先把寫好的節組成筆記放進 vault，其餘排程到重置後自動續寫
        try:
            sections, usage = nw.write_note_sections(ctx, chunks, cfg, work, say, status, force=args.force)
        except nw.QuotaDeferred as qd:
            deferred, usage = qd, qd.done.get("usage") or {"calls": 0, "cost_usd": 0.0, "models": set()}
            done = qd.done.get("results") or {}
            sections = [(c, done.get(c["index"]) or pending_section(c, ctx, qd.retry_at, isinstance(qd, nw.BudgetStop)))
                        for c in chunks]
        sections_md = "\n\n".join(md.strip() for _, md in sections)
        if deferred:
            head, tail = pending_frame(deferred.retry_at)
        else:
            try:
                head, tail, finfo = nw.write_frame(ctx, sections_md, cfg, work, say, status, force=args.force)
                if finfo:   # 開頭／結尾那次呼叫也算進用量
                    usage["calls"] += 1
                    usage["cost_usd"] += finfo.get("cost_usd") or 0
            except nw.QuotaDeferred as qd:
                deferred = qd
                head, tail = pending_frame(qd.retry_at)
        sections_md = decorate_pages(sections_md, ctx, chunks, videos, ink_embed)

        prev = sorted(notes_dir.glob(f"{profile.get('note_prefix', 'Lecture')}{lecture_no - 1}_*.md"))
        nxt = sorted(notes_dir.glob(f"{profile.get('note_prefix', 'Lecture')}{lecture_no + 1}_*.md"))
        nav = ([f"上一講：[[{prev[0].stem}]]"] if prev else []) + ([f"下一講：[[{nxt[0].stem}]]"] if nxt else [])
        model_name = "、".join(sorted(m for m in usage["models"] if m and m != "?")) or cfg["model"]
        with_audio = n - len(no_audio)
        short = profile.get("course_short") or profile.get("course_name", "")
        n_zh = sum(1 for e in entries if e.get("lang") == "zh")
        if videos:
            src_txt = f"課程錄影離線精轉逐字稿（{len(entries)} 句，老師講中文 {n_zh} 句保留原話）"
            how = (f"課程錄影（YouTube）用大模型離線轉成的逐字稿（中英分開辨識，老師講中文的句子保留原話）"
                   f"＋錄影畫面逐頁對到投影片（{with_audio} 頁有老師口述；每頁附「▶ 錄影」連結可直接跳到那一段）")
        else:
            t0 = entries[0]["ts"][:5] if entries else ""
            t1 = entries[-1]["ts"][:5] if entries else ""
            src_txt = f"課堂即時錄音逐字稿（{t0}–{t1}，{len(entries)} 句）"
            how = f"整堂課的即時錄音逐字稿（用畫面擷取逐頁對到投影片，{with_audio} 頁有老師口述）"
        fm = ["---", f'title: "{short} 課程筆記 — Lecture {lecture_no}: {title}"', f"date: {day.isoformat()}",
              "category: 課程筆記", f'course: "{profile.get("course_name", "")}"', f"profile: {args.profile}",
              f'tags: "{short} 課程筆記"', "slides: '" + str(pdf).replace("\\", "/") + "'",
              f'source: "投影片 {n} 頁（每頁附圖）＋{src_txt}"',
              "packet: '" + str(packet).replace("\\", "/") + "'", "generated_by: claude_auto",
              f"note_model: {model_name}", f"pages: {n}", f"pages_with_audio: {with_audio}"]
        fm += [f"video: '{v['url']}'" for v in videos[:1]] + ["---", ""]
        intro = [f"# Lecture {lecture_no}：{title}（{day.isoformat()}）", ""]
        if nav:
            intro += ["> " + "｜".join(nav), ">"]
        intro += [f"> **這份筆記怎麼來的**：下課後由程式自動產生——投影片 {n} 頁（每頁都附圖）＋{how}，"
                  f"由 Claude（{model_name}）逐節撰寫，程式再檢查每頁都在、公式成對。",
                  "> - **公式一律以投影片圖為準**：語音辨識念不出數學式，數學全部照投影片重打成 LaTeX；投影片沒有的推導步驟標〔補充〕。",
                  "> - **老師口頭的直覺、例子、提醒來自逐字稿**，標「老師口述」；沒有錄音的頁標〔僅投影片，無錄音〕。"]
        if ink:
            intro.append(f"> - 老師上課在投影片上用紅筆畫重點的頁（{ranges(sorted(ink))}）另附當時的錄影畫面。")
        intro += [f"> - {x}" for x in notes_blocks]
        intro += ["> " + c for c in cov]
        if no_audio:
            intro.append(f"> - 沒有對到錄音的頁：{ranges(no_audio)}")
        body = intro + ["", head.strip(), "", "---", "", sections_md, "", "---", "", tail.strip(), "",
                        "## 素材來源", "", "- 投影片：`" + str(pdf).replace("\\", "/") + "`"]
        body += [f"- 逐字稿：`{s}`（同名 .json 含每句時間戳與翻譯）" for s in sources]
        body += [f"- 逐頁素材包（每頁投影片文字＋老師在那頁講的話）：`{packet}`",
                 f"- 產生紀錄與每節原稿：`{work}`"]
        md = "\n".join(fm + body) + "\n"
        md, removed = nw.fix_wikilinks(md, vault_note_stems())
        if removed:
            say(f"[檢查] 拿掉指向不存在筆記的連結：{'、'.join(sorted(set(removed)))}")
        probs = final_checks(md, n, embed, img_path, extra=[(x["embed"], x["img"], f"L{L}-p{no}")
                                                            for (L, no), x in xpages.items()])
        if not head.strip() or not tail.strip():
            probs.append("開頭／結尾（總結、名詞對照、自我檢測）沒有產生，重跑 --auto 會補寫")
        if deferred:
            when = datetime.fromtimestamp(deferred.retry_at).strftime("%m/%d %H:%M") if deferred.retry_at else "額度重置後"
            todo = [c["index"] for c, md_ in sections if PENDING_MARK in md_]
            probs = [p for p in probs if "開頭／結尾" not in p]
            warn = (f"到了這一講的 Claude 預算（{deferred}）：第 {ranges(todo) or '—'} 節與開頭結尾還沒寫，"
                    "加 `--budget 0` 手動重跑會補完（寫好的節會沿用）" if isinstance(deferred, nw.BudgetStop) else
                    f"Claude 額度用完（{deferred}）：第 {ranges(todo)} 節與開頭結尾還沒寫，"
                    f"已排程 {when} 自動續寫（寫好的節會沿用）")
            md = md.replace("\n> **這份筆記怎麼來的**", f"\n> [!warning] {warn}。\n>\n> **這份筆記怎麼來的**", 1)
        if probs:
            md = md.replace("\n> **這份筆記怎麼來的**", "\n> [!warning] 自動檢查：" + "；".join(probs) + "\n>\n> **這份筆記怎麼來的**", 1)
        path = final_note_path(notes_dir, name)
        old_existing = path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""
        if deferred and old_existing and lc.NOTE_PENDING_MARK not in old_existing and PENDING_MARK not in old_existing:
            # 已經有一份完整的舊版（例如即時逐字稿寫的）：寫一半的新版不要蓋掉它，先放 notes_work，續寫完才取代
            partial = work / f"partial_{path.name}"
            partial.write_text(md, encoding="utf-8")
            if isinstance(deferred, nw.BudgetStop):
                status(state="budget_stopped", note=str(partial), error=str(deferred)[:300])
                say(f"[預算] {deferred}：vault 裡的舊版先不動，寫好的部分在 {partial}；補完請加 --budget 0 手動重跑")
                return
            resume = schedule_resume(args, pdf, deferred.retry_at, say, enabled=cfg.get("schedule_resume", True))
            status(state="waiting_quota", note=str(partial), resume_at=resume, error=str(deferred)[:300],
                   sections_done=sum(1 for _, m in sections if PENDING_MARK not in m))
            say(f"[暫停] 額度用完；vault 裡的舊版先不動，寫好的部分在 {partial}；{resume or '（排程失敗，請手動重跑 --auto）'} 自動續寫")
            return
        if path.exists():
            old = old_existing
            if lc.NOTE_PENDING_MARK not in old:   # 被取代的舊版留一份在 notes_work（vault 的 git 不一定有它）
                (work / f"replaced_{datetime.now():%Y%m%d_%H%M%S}_{path.name}").write_text(old, encoding="utf-8")
            taxo = re.search(r"<!-- [A-Z]+-TAXO-START -->.*?<!-- [A-Z]+-TAXO-END -->", old, re.S)   # 其他工具加的分類區塊
            if taxo:
                md = md.rstrip("\n") + "\n\n" + taxo.group(0) + "\n"
        path.write_text(md, encoding="utf-8")
        stale = notes_dir / f"{name}_自動筆記.md"      # 關窗時寫的「產生中」佔位筆記
        if stale.exists() and lc.NOTE_PENDING_MARK in stale.read_text(encoding="utf-8", errors="ignore"):
            stale.unlink()
        if prev and link_next_from_prev(prev[0], path.stem):
            say(f"[連結] 在上一講 {prev[0].name} 加上「下一講」連結")
        for c in chunks:
            if c.get("ext") and link_back_from_lecture(notes_dir, profile, c, path.stem, day):
                say(f"[連結] 在 Lecture {c['ext']} 的筆記加上「p{c['start']}–p{c['end']} 在本講第 {c['index']} 節補講」")
        if deferred:
            ndone = sum(1 for _, m in sections if PENDING_MARK not in m)
            if isinstance(deferred, nw.BudgetStop):
                status(state="budget_stopped", note=str(path), error=str(deferred)[:300], sections_done=ndone)
                say(f"[預算] {deferred}：已寫好的 {ndone} 節先放進筆記 {path}；不會自動續寫。要補完手動跑："
                    f"python {Path(__file__).resolve()} --date {args.date} --auto --budget 0")
                return
            resume = schedule_resume(args, pdf, deferred.retry_at, say, enabled=cfg.get("schedule_resume", True))
            status(state="waiting_quota", note=str(path), resume_at=resume, error=str(deferred)[:300],
                   sections_done=ndone)
            say(f"[暫停] 已寫好的節先放進筆記：{path}；{resume or '（排程失敗，請手動重跑 --auto）'} 自動續寫")
            return
        mins = (time.time() - t_start) / 60
        stats = {"chars": len(md), "images": md.count("![["), "latex_blocks": md.count("$$") // 2,
                 "sections": len(chunks), "pages_with_audio": with_audio, "minutes": round(mins, 1),
                 "claude_calls": usage["calls"], "cost_usd_list_price": round(usage["cost_usd"], 2)}
        say(f"[完成] {path}｜{stats}" + (f"｜⚠️ {probs}" if probs else ""))
        status(state="done", note=str(path), problems=probs, stats=stats)
        unschedule_resume(args.date)
        resume_pending(say)
    except Exception as e:
        say(f"[失敗] {type(e).__name__}: {e}\n{traceback.format_exc()}")
        status(state="failed", error=f"{type(e).__name__}: {str(e)[:400]}")
        raise
    finally:
        try:
            lock.unlink()
        except OSError:
            pass
        logf.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None, help="上課日期 YYYY-MM-DD（--stop 以外都要）")
    ap.add_argument("--profile", default=None, help="情境（預設 profiles.json 的 default_course_profile）")
    ap.add_argument("--slides", default=None)
    ap.add_argument("--transcript", action="append", default=[], help="舊版(.md-only)逐字稿路徑，可多次")
    ap.add_argument("--model", default=None, help="精簡版本機筆記用的 Ollama 模型（預設 translator.model）")
    ap.add_argument("--align-only", action="store_true")
    ap.add_argument("--packet", action="store_true",
                    help="只輸出『每頁投影片文字＋老師在那頁講的話』素材包，不呼叫任何 LLM")
    ap.add_argument("--auto", action="store_true", help="完整筆記：Claude 逐節撰寫（即時字幕關窗後自動跑的就是這個）")
    ap.add_argument("--force", action="store_true", help="--auto：不沿用已寫好的節，全部重寫")
    ap.add_argument("--claude-model", "--llm-model", dest="claude_model", default=None,
                    help="--auto：寫筆記的模型（claude：sonnet/opus/haiku；其他後端填它的模型名稱）")
    ap.add_argument("--provider", default=None,
                    help="--auto：寫筆記的後端 claude-cli／anthropic／chatgpt／gemini／openrouter／lmstudio／ollama（見 llm.py）")
    ap.add_argument("--engine", default=None, choices=["claude", "local"],
                    help="--auto：覆蓋 note_writer.engine（local＝本機 Ollama，不花 Claude 額度，品質差很多）")
    ap.add_argument("--effort", default=None, choices=["low", "medium", "high"], help="--auto：Claude 的 effort")
    ap.add_argument("--max-calls", type=int, default=None,
                    help="--auto：這一講最多呼叫 Claude 幾次（0＝不限；到了就停，寫好的節保留）")
    ap.add_argument("--budget", type=float, default=None,
                    help="--auto：這一講最多花多少（Claude 回報的定價折合美元；0＝不限；預設 profile 的 note_writer.budget_usd）")
    ap.add_argument("--frame-model", default=None, help="--auto：開頭／結尾（總結、名詞、自我檢測）用的模型")
    ap.add_argument("--stop", action="store_true", help="停掉所有在背景跑的完整筆記／錄影精轉程式（含它叫起來的 claude.exe）")
    ap.add_argument("--resume", action="store_true", help="排程叫起來的續寫：這一講已完成／預算停／使用者停就不跑")
    ap.add_argument("--wait-idle", type=int, default=0, help="--auto：先等幾秒；若使用者又開了即時字幕就不跑")
    ap.add_argument("--dry-run", action="store_true", help="--auto：準備好每節素材但不呼叫 Claude（檢查用）")
    ap.add_argument("--only", default=None, help="--auto：只寫這幾節（例如 8 或 3,8），不組整份筆記")
    ap.add_argument("--source", default="auto", choices=["auto", "video", "live"],
                    help="逐字稿來源：auto＝錄影已上傳就先離線精轉並用它，否則用即時字幕；live＝只用即時字幕")
    args = ap.parse_args()
    args.profile = args.profile or lc.default_course_profile()
    args.model = args.model or (lc.load_profiles().get("translator") or {}).get("model") or lc.DEFAULT_LLM_MODEL
    if args.stop:
        return stop_jobs()
    if not args.date:
        ap.error("需要 --date（例如 --date 2026-12-01）")
    if args.auto:
        return auto_note(args)

    day = date.fromisoformat(args.date)
    profile = lc.load_profiles()["profiles"][args.profile]
    pdf, lecture_no = resolve_slides(args, profile, day)
    if not pdf:
        sys.exit("找不到這天的簡報 PDF，請用 --slides 指定")
    pages = slides.extract_pages(pdf)
    title = slides.lecture_title(pdf)
    outline = slides.build_outline(pages)
    legacy = args.transcript or [str(p) for p in lc.OUT_DIR.glob(f"字幕_{day.strftime('%Y%m%d')}_*.md")]
    entries, frames, gaps, sources, videos = load_sessions(day, args.profile, legacy, source=args.source,
                                                           lecture_no=lecture_no)
    print(f"[資料] Lecture {lecture_no}「{title}」{len(pages)}頁｜{'錄影精轉' if videos else '錄音'} {len(entries)} 句｜"
          f"畫面 {len(frames)} 張｜來源 {len(sources)} 份")
    method, _ = align(entries, frames, pages, pdf, day, args.profile, smooth=True, groups=page_groups(pdf),
                      others=other_lecture_pdfs(profile, pdf, lecture_no) if frames else [],
                      tag="_video" if videos else "")
    if args.align_only:
        fold_short_xrefs(entries)
        for e in entries[::max(1, len(entries) // 15)]:
            where = f"L{e['xref']['lecture']}-p{e['xref']['page']}" if e.get("xref") else f"p{e.get('page')}"
            print(f"   {e['ts']} {where}: {e['en'][:90]}")
        for b in external_blocks(entries):
            print(f"   [跨講] Lecture {b['lecture']} p{b['start']}–p{b['end']}（{datetime.fromtimestamp(b['t0']):%H:%M} 起）")
        return
    if args.packet:
        print(f"[素材包] {write_packet(lecture_no, title, pdf, pages, entries, method, sources)}")
        return
    local_note(args, day, profile, pdf, lecture_no, pages, title, outline, entries, gaps, sources, method)


if __name__ == "__main__":
    main()
