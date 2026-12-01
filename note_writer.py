# -*- coding: utf-8 -*-
"""
課程筆記自動撰寫（2026-10-13）：逐頁素材 → Claude（Claude Code CLI，非互動模式）→ 完整課程筆記。

為什麼要有這支：
  10/13 Lecture 6 關窗後，本機 9B 模型寫出的筆記只有 7.6KB——三小時的課（97K 字逐字稿、90 頁投影片）
  被壓成一頁摘要：數學推導、老師的論證、投影片圖全部不見。10/12 改成「素材包 → 開一次 Claude 對話寫」
  品質才夠，但那一步要使用者手動。這支把它自動化，而且比手動版更完整：
    1. 依投影片順序切成約 10 頁一節；每節一次 Claude 呼叫：那幾頁的投影片圖直接內嵌（數學照圖重打 LaTeX）
       ＋投影片文字＋講者備註＋老師講那幾頁的逐字稿 → 逐頁寫，每一頁都嵌投影片圖。
    2. 再一次呼叫寫開頭（一句話總結／核心問題／本講地圖）與結尾（Takeaways／跨講連結／名詞對照／自我檢測／待補）。
    3. 程式檢查：每頁的圖都在、$ 成對、沒有簡體字、節標題格式對；不合格的節帶著原因重寫一次，
       還是缺圖就由程式補上，不讓任何一頁消失。
呼叫方式：`claude -p`，stream-json 進出、`--tools ""`（不給任何工具：只能讀我們送的內容、不能動檔案）、
自訂系統提示。用的是使用者 Claude 訂閱（Pro）的額度，不是按量計費 API；額度用完就等重置再續跑，
每一節寫完就先存檔（notes_work/），中斷後重跑會從沒寫完的那節接著寫。
"""
import base64
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import llm  # noqa: E402

CREATE_NO_WINDOW = 0x08000000      # 從 pythonw / 背景行程呼叫 claude.exe 時不要跳出主控台視窗
CALL_TIMEOUT = 45 * 60             # 一節最長給 45 分鐘（Opus 寫一節實測幾分鐘）
MAX_OUTPUT_TOKENS = "64000"        # Claude Code 預設輸出上限較低，一節完整筆記可能超過
QUOTA_WAIT_MAX = 6 * 3600          # 訂閱額度用完：最多等 6 小時（5 小時重置窗）
IMG_WIDTH = 900                    # 投影片圖寬：嵌筆記用、也直接送給 Claude 看（數學字夠清楚）

# 簡體字偵測（只挑「繁體絕不會用」的字）：Claude 偶爾會在長文後段滑成簡體
_SIMPLIFIED = set("这们说为个来对会过还没从样么现进动发问题应该实际图节点边计识读写长东车开关门见观认让设证评词语资讯维齐标换阵转视觉机习网络数据处")


# ========================= Claude CLI =========================

def find_claude():
    """找 Claude Code 執行檔：環境變數 → PATH → VS Code 擴充套件內附的（版本號最新的那個）。
    這台機器的 claude 不在 PATH 上，只有 VS Code 擴充套件附的 native binary，路徑會隨擴充套件更新改變。"""
    env = os.environ.get("LIVECAPTION_CLAUDE")
    if env and Path(env).exists():
        return env
    w = shutil.which("claude")
    if w:
        return w
    home = Path.home()
    cands = glob.glob(str(home / ".vscode" / "extensions" / "anthropic.claude-code-*" / "resources" / "native-binary" / "claude.exe"))
    cands += [str(p) for p in (home / ".local" / "bin" / "claude.exe",) if p.exists()]

    def ver(p):
        m = re.search(r"claude-code-(\d+)\.(\d+)\.(\d+)", p)
        return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)
    cands.sort(key=ver)
    return cands[-1] if cands else None


ClaudeError = llm.LLMError      # 舊名字保留：所有後端的錯誤都是同一種（quota／retry_at）


class QuotaDeferred(Exception):
    """額度要等很久才重置（每週上限）：不在背景行程裡睡好幾天，改成先交出已寫好的部分、排程到重置後續跑。"""
    def __init__(self, msg, retry_at=None, done=None):
        super().__init__(msg)
        self.retry_at, self.done = retry_at, done or {}


class BudgetStop(QuotaDeferred):
    """這一講的 Claude 預算（note_writer.budget_usd／max_calls）用完：不再送，寫好的節保留，不自動續寫。
    11/23：以前一講 Opus 15 次 ≈ 每週額度 10%，使用者希望一講控制在 1~3%。"""
    def __init__(self, msg, done=None):
        super().__init__(msg, None, done)


_spend_lock = threading.Lock()


def spent(cfg):
    """這一講到目前為止送了幾次、定價折合多少（各節與開頭結尾共用，平行的節也算在一起）。"""
    return cfg.setdefault("_spent", {"calls": 0, "usd": 0.0})


def _check_budget(cfg):
    sp = spent(cfg)
    cap_calls, cap_usd = cfg.get("max_calls"), cfg.get("budget_usd")
    if cap_calls and sp["calls"] >= cap_calls:
        raise BudgetStop(f"已呼叫 {sp['calls']} 次，到這一講的上限 {cap_calls} 次")
    if cap_usd and sp["usd"] >= cap_usd:
        raise BudgetStop(f"已花定價折合 ${sp['usd']:.2f}，到這一講的預算 ${cap_usd:.2f}")


def text_block(s):
    return {"type": "text", "text": s}


def image_block(path, media_type="image/png"):
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}


_MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}


def _reset_epoch(msg, now=None):
    """額度訊息裡的重置時間 → epoch；抓不到回 None。看過的格式：'...limit reached|1760000000'、'resets 5pm'、
    10/20 實際的每週上限：'You've hit your weekly limit · resets Oct 21, 6pm (Asia/Taipei)'（舊版只認得
    'resets 5pm'，日期那種抓不到 → 當成一般錯誤重試 4 次就放棄，L7 筆記因此停在 5/15 節一整週）。"""
    m = re.search(r"\|(\d{10})\b", msg or "")
    if m:
        return int(m.group(1))
    m = re.search(r"resets?\s+(?:at\s+|on\s+)?(?:([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2}),?\s+(?:at\s+)?)?"
                  r"(\d{1,2})(?::(\d\d))?\s*(am|pm)?", msg or "", re.I)
    if not m:
        return None
    mon, day_, h, mi, ap = m.group(1), m.group(2), int(m.group(3)), int(m.group(4) or 0), (m.group(5) or "").lower()
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    now = now or datetime.now()
    if mon and mon.lower()[:3] in _MONTHS and day_:
        t = now.replace(month=_MONTHS[mon.lower()[:3]], day=int(day_), hour=h % 24, minute=mi, second=0, microsecond=0)
        if t < now.replace(hour=0, minute=0, second=0, microsecond=0):
            t = t.replace(year=t.year + 1)          # 12 月看到「resets Jan 2」
        return int(t.timestamp())
    t = now.replace(hour=h % 24, minute=mi, second=0, microsecond=0)
    if t <= now:
        t = t.fromtimestamp(t.timestamp() + 86400)
    return int(t.timestamp())


def claude_call(blocks, system, model="opus", effort="high", timeout=CALL_TIMEOUT, exe=None):
    """送一則訊息（文字＋圖片 blocks）給 Claude，回傳 (文字, 資訊 dict)。失敗丟 ClaudeError。"""
    exe = exe or find_claude()
    if not exe:
        raise ClaudeError("找不到 Claude Code 執行檔（claude.exe）")
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write(system)
        sys_path = f.name
    msg = json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}, ensure_ascii=False)
    args = [exe, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            "--tools", "", "--model", model, "--effort", effort, "--no-session-persistence",
            "--strict-mcp-config", "--system-prompt-file", sys_path]
    env = dict(os.environ, CLAUDE_CODE_MAX_OUTPUT_TOKENS=MAX_OUTPUT_TOKENS)
    try:
        r = subprocess.run(args, input=msg + "\n", capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout, env=env, creationflags=CREATE_NO_WINDOW,
                           cwd=tempfile.gettempdir())
    except subprocess.TimeoutExpired:
        raise ClaudeError(f"逾時（{timeout // 60} 分鐘）")
    finally:
        try:
            os.unlink(sys_path)
        except OSError:
            pass
    res, served = None, None
    for line in r.stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "assistant":
            served = (ev.get("message") or {}).get("model") or served
        elif ev.get("type") == "result":
            res = ev
    if res is None:
        err = (r.stderr or r.stdout or "").strip()[-600:]
        raise ClaudeError(f"沒有拿到結果（rc={r.returncode}）：{err}", quota=_looks_like_quota(err), retry_at=_reset_epoch(err))
    text = (res.get("result") or "").strip()
    if res.get("is_error") or res.get("subtype") != "success":
        raise ClaudeError(f"Claude 回報錯誤：{text[:400]}", quota=_looks_like_quota(text), retry_at=_reset_epoch(text))
    mu = res.get("modelUsage") or {}
    model_used = served or (max(mu, key=lambda k: mu[k].get("outputTokens") or 0) if mu else model)
    info = {"model": model_used, "stop_reason": res.get("stop_reason"), "cost_usd": res.get("total_cost_usd"),
            "usage": res.get("usage"), "secs": round((res.get("duration_ms") or 0) / 1000)}
    if res.get("stop_reason") == "max_tokens":
        raise ClaudeError("輸出超過上限被截斷（這節要切小一點）")
    return text, info


def _looks_like_quota(s):
    """訂閱額度／速率限制（要等重置）。伺服器暫時過載（overloaded/529）不算，走一般重試就好。
    10/20：'hit your weekly limit' 舊的 'hit your limit' 比不到。"""
    return bool(re.search(r"usage limit|rate limit|limit reached|hit your (?:\w+ )?limit|(?:weekly|daily|session) limit"
                          r"|quota|\b429\b", s or "", re.I))


# ========================= 撰寫規範（系統提示） =========================

STANDARD = """你是這門課最認真的研究生助教。你要把一堂英文授課的課，整理成繁體中文（台灣用語）的「完整課程筆記」。
讀者是修這門課的研究生：要能不看投影片、不看錄影，只靠這份筆記就完整複習、寫作業、準備考試。寧可寫多，不要漏。

## 你會拿到
- 投影片圖：最準的來源。數學式、圖表、標籤、表格數字一律以圖為準。
- 每頁從 PDF 抽出的文字：數學符號常是亂碼（例如「𝐶!T#!」），只當輔助。
- 講者備註（有的話）。
- 老師講那一頁時的語音辨識逐字稿（多半是英文，有時間戳，可能有同音錯字）。頁碼是用畫面自動對的，偶爾會錯：
  如果一段話明顯在講別頁（例如老師回頭講前面的內容、或在推導下一頁的式子），依內容放到正確的位置，
  或照實寫成「老師在這裡回顧了……」，不要硬套到不相干的投影片上。
- 標〔老師中文原話〕的句子是老師直接用中文講的（不是翻譯）：老師通常是在強調或換個方式重講，價值很高——
  意思要完整寫進筆記，可以整理成通順的書面中文，關鍵的句子可以「」引用。
- 有的頁會多附一張「老師用紅筆畫重點的錄影畫面」：說明老師圈了、畫了、箭頭指向什麼，以及為什麼那裡是重點
  （這張圖程式會自己放進筆記，你不用寫嵌入行）。
- 有的頁會註明「是 pA–pB 同一組動畫的其中一步」：那組投影片是同一張圖逐步出現（例如演算法一步一步跑），
  老師講整組動畫的話可能都對在其中一頁。依逐字稿把每一步講了什麼分配到對應的頁，或合併成「### pA–pB」一起寫
  （每頁的圖都要放），不要因為某一頁自己沒有逐字稿就標〔僅投影片，無錄音〕。

## 寫作標準（每一條都要做到）
1. 逐頁完整：每一頁都要寫，依頁碼順序。每頁（或內容連成一體的連續 2~3 頁）一個「### pN 標題」或「### pN–pM 標題」，
   標題下一行放那一頁的嵌入圖——照我給的那一行原樣照抄，一個字都不能改；合併的頁每一頁的圖都要放。
2. 投影片內容全部轉寫：文字重點、條列、表格、圖中的標註都要寫進來（翻成中文，術語保留英文）；
   照片／示意圖／影片頁要說明畫面在示範什麼、要看出什麼。
3. 數學嚴謹、不跳步：
   - 投影片上每一個式子都照圖重打成 LaTeX（行內 $...$；獨立式用 $$...$$，前後各空一行），不可省略、不可只用文字描述。
   - 每個符號第一次出現都要定義（代表什麼、單位或維度、在哪個座標系）。
   - 推導從前提一步一步寫到結論，每一步寫出根據（相似三角形、齊次座標、鏈鎖律、偏微分、一階泰勒展開、
     最小平方、令梯度為零、SVD……）。投影片只給結論的，補上完整推導並標〔補充〕。
   - 有數值例子就代數字驗算（老師舉過的數字優先；沒有就自己出一個合理的並標〔補充〕）。
   - 說明式子的幾何／物理意義、成立的假設、什麼情況會失效。
4. 論證完整：老師提出的每個論點，寫出完整邏輯鏈（問題 → 前提／假設 → 推論 → 結論），包含他舉的例子、反例、
   失敗案例、課堂提問與答案、方法之間的比較與取捨。不要只寫結論。
5. 老師口頭內容是最有價值的部分：投影片上沒有、但老師講了的直覺、比喻、例子、數字、提醒、
   「這很重要」「作業／考試會用到」，全部寫進來。不要因為覺得不重要就省略。
6. 來源標示：老師講的用「**老師口述**：」開頭的段落或條列；你自己補的推導、背景、實作提醒標〔補充〕；
   那頁沒有逐字稿就在標題後加〔僅投影片，無錄音〕，只依投影片整理，絕對不要編造老師說過的話。
7. 逐字稿有同音錯字：依投影片的術語理解，不要把錯字寫進筆記（例：death/data estimation → depth estimation；
   structure promotion / structure for motion → structure from motion；disparate → disparity；
   correspondents / core responses → correspondence；iterated closeness points → iterative closest point）。
   數字聽不清楚以投影片為準；投影片也沒有就寫「（逐字稿聽不清楚）」。
8. 語言與格式：繁體中文（台灣用語），術語第一次出現寫「中文（English）」。Obsidian Markdown：
   `##` 只用在我指定的節標題那一行；頁用 `###`；頁內小標用 `####` 或粗體。可以用表格、條列、
   callout（> [!note]、> [!warning]、> [!tip]）。不要用 HTML。不要寫前言、結語、「以下是筆記」之類的話，直接輸出筆記本文。"""

FRAME_EXTRA = """

## 這一次的任務不同
各節的逐頁筆記已經寫好（附在訊息裡）。你要寫這份筆記的「開頭」與「結尾」，讓整份筆記有總覽、能自我檢測。
開頭與結尾不要重複各節的細節，而是整合：抓主線、串起各節、點出最重要的式子與結論。
只能使用訊息裡列出的筆記名稱做 [[雙向連結]]，不要自己發明筆記名稱。"""


# ========================= 單節 =========================

def chunk_pages(ctx, chunk):
    """這一節的每一頁：{no, label, text, notes, embed, img, transcript, note, ink}。
    一般節是本講 PDF 的頁；chunk["ext"]=K 的節是 Lecture K 的 PDF 的頁（這堂課拿別講的投影片回顧／補講）。"""
    out, L = [], chunk.get("ext")
    for no in range(chunk["start"], chunk["end"] + 1):
        if L:
            x = ctx["xpages"][(L, no)]
            out.append({"no": no, "label": f"L{L}-p{no}", "text": x["text"], "notes": "", "embed": x["embed"],
                        "img": x["img"], "transcript": ctx["xby"].get((L, no), []), "note": None, "ink": None})
        else:
            pg = ctx["pages"][no - 1]
            out.append({"no": no, "label": f"p{no}", "text": pg["text"], "notes": pg.get("notes", ""),
                        "embed": ctx["embed"](no), "img": ctx["img_path"](no), "transcript": ctx["by_page"].get(no, []),
                        "note": (ctx.get("page_notes") or {}).get(no), "ink": (ctx.get("ink") or {}).get(no)})
    return out


def _line(e):
    if e.get("lang") == "zh":      # 老師講中文：逐字稿就是原話（已轉繁體），不是翻譯
        return f"[{e['ts']}] 〔老師中文原話〕{e['en']}"
    return f"[{e['ts']}] {e['en']}"


def _fmt_page(p):
    lines = [f"[{p['label']}]", f"嵌入圖（照抄這一行）：{p['embed']}"]
    if p.get("note"):
        lines.append(p["note"])
    lines.append("投影片抽出的文字：" + (p["text"].replace("\n", " / ") if p["text"].strip() else "（無文字，多半是圖或影片）"))
    if p.get("notes"):
        lines.append("講者備註：" + p["notes"])
    tr = p["transcript"]
    if tr:
        lines.append(f"老師講這頁時的逐字稿（{len(tr)} 句，{tr[0]['ts']}–{tr[-1]['ts']}）：")
        lines += [_line(e) for e in tr]
    else:
        lines.append("老師講這頁時的逐字稿：（沒有對到錄音）")
    lines.append(f"[{p['label']}] 的投影片圖：")
    return "\n".join(lines)


def chunk_blocks(ctx, chunk):
    """組一節的訊息內容：任務說明＋大綱＋每頁（文字、逐字稿、投影片圖；老師畫重點的錄影畫面）。"""
    a, b, k, K = chunk["start"], chunk["end"], chunk["index"], chunk["total"]
    L = chunk.get("ext")
    rng = f"Lecture {L} 的投影片 p{a}–p{b}" if L else f"投影片 p{a}–p{b}"
    head = [f"課程：{ctx['course']}",
            f"本講：Lecture {ctx['lecture_no']}「{ctx['title']}」（{ctx['date']}）",
            f"這一節：第 {k} 節／共 {K} 節，{rng}。"]
    if L:
        head.append(f"注意：這一節不是本講 PDF 的頁——老師在這堂課（{chunk.get('when', '')}）拿 Lecture {L} 的 PDF 回頭講"
                    f"（依逐字稿判斷是回顧已講過的、還是補講上次沒講完的）。節標題寫成「補講／回顧 Lecture {L}：…」；"
                    f"每頁的標題用「### L{L}-pN 標題」（加 L{L}- 前綴，避免跟本講的頁碼混淆）。")
    elif chunk.get("block_lecture") and chunk["block_lecture"] != ctx["lecture_no"]:
        head.append(f"注意：這幾頁是 Lecture {chunk['block_lecture']} 的投影片——這堂課開頭在回顧或補講上一講"
                    "（依逐字稿判斷是回顧已講過的，還是補講上次沒講完的），節標題要寫出來。")
    if not chunk["has_audio"]:
        head.append("這一節的頁面都沒有對到錄音（老師跳過或沒錄到）：每頁標〔僅投影片，無錄音〕，只依投影片整理，"
                    "但數學與概念一樣要寫完整（推導可標〔補充〕）。")
    head += ["", "## 全講大綱（讓你知道前後文；你只寫本節的頁）", ctx["outline"], "",
             "## 輸出格式", "第一行固定是：",
             f"## {k}. <你取的節標題，概括這幾頁的主題>（{'L' + str(L) + '-' if L else ''}p{a}–p{b}）",
             "接著依頁碼順序寫每一頁（見寫作標準第 1 條）。本節每一頁的嵌入圖都必須出現。"]
    if chunk.get("retry_reason"):
        head += ["", "## 上一次寫的版本沒有通過檢查，這次務必修正：", chunk["retry_reason"]]
    if not L:   # 動畫組跨到別節：老師講這組動畫的話對在本節以外的頁 → 一起給（只供分配到各步驟，不要整段重寫）
        for (ga, gb), talk in (ctx.get("group_talk") or {}).items():
            outside = [e for e in talk if not a <= e["page"] <= b]
            if ga <= b and gb >= a and outside:
                head += ["", f"## p{ga}–p{gb} 這組動畫：老師的口述有一部分對在本節以外的頁（供你把每一步講了什麼放到本節對應的頁）"]
                head += [f"(p{e['page']}) " + _line(e) for e in outside]
    blocks = [text_block("\n".join(head) + "\n\n## 本節投影片與逐字稿")]
    for p in chunk_pages(ctx, chunk):
        blocks.append(text_block(_fmt_page(p)))
        blocks.append(image_block(p["img"]))
        if p.get("ink") and Path(p["ink"]).exists():
            blocks.append(text_block(f"[{p['label']}] 老師上課時在這頁用紅筆畫重點的錄影畫面（紅色筆跡是老師畫的；"
                                     "右下角是老師的鏡頭）。程式會把這張圖放在投影片圖下面，你要說明老師圈／畫了什麼、"
                                     "為什麼那裡是重點："))
            blocks.append(image_block(p["ink"], "image/jpeg"))
    blocks.append(text_block(f"以上是 {rng} 的全部素材。現在輸出第 {k} 節的筆記本文（從「## {k}.」那一行開始）。"))
    return blocks


def strip_preamble(md, chunk):
    """模型偶爾在「## k.」前面多吐一段自己的思考（L11 實錄：「f9 Need to write notes for p1」「錯 Since there's no
    math here,」），以前因此整節重寫（一講多 2 次呼叫、約多花 10%）。標題行在前 1500 字內、前面沒有嵌入圖 → 直接切掉。"""
    m = re.search(rf"^##\s*{chunk['index']}\.\s", md, re.M)
    if m and 0 < m.start() <= 1500 and "![[" not in md[:m.start()]:
        return md[m.start():]
    return md


_CURRENCY = re.compile(r"(?<![\\$])\$(?=\d[\d,.]*(?:\s?(?:[KMBk]|million|billion|thousand|USD|萬|億|千|元|美元))?(?:\s+[A-Za-z\u4e00-\u9fff]|[\u3000-\u303f\uff00-\uffef,.;:)!?|]|\s*$|\s*\|))", re.M)


def escape_currency(md):
    """「$2M 獎金」這種金額的 $ 沒跳脫：Obsidian 會把它當成公式開頭，整段跑版，以前也因此整節重寫（12/01 L13 兩次）。
    只動 $ 個數不成對的段落，而且只動「$ 後面是數字、同一行 40 字內沒有收尾 $」的那種。"""
    paras = re.split(r"(\n\s*\n)", md)
    for i, para in enumerate(paras):
        body = re.sub(r"\$\$.*?\$\$", "", para, flags=re.S).replace(r"\\$", "")
        if body.count("$") % 2:
            paras[i] = _CURRENCY.sub(r"\\$", para)
    return "".join(paras)


def check_section(md, ctx, chunk):
    """回傳問題清單（空 = 通過）。"""
    probs = []
    first = md.lstrip().splitlines()[0] if md.strip() else ""
    if not re.match(rf"^##\s*{chunk['index']}\.\s", first):
        probs.append(f"第一行必須是「## {chunk['index']}. 標題（p{chunk['start']}–p{chunk['end']}）」，你寫的是：{first[:80]}")
    missing = [p for p in chunk_pages(ctx, chunk) if p["embed"] not in md]
    if missing:
        probs.append("缺少這些頁的嵌入圖（每一頁都要寫、圖要原樣照抄）：" + "、".join(f"{p['label']}：{p['embed']}" for p in missing))
    probs += latex_problems(md)
    simp = simplified_chars(md)
    if simp:
        probs.append(f"出現簡體字（{''.join(sorted(set(simp)))[:20]}），全文必須是繁體中文")
    return probs


def latex_problems(md):
    out = []
    if md.count("$$") % 2:
        out.append("$$ 沒有成對")
    body = re.sub(r"\$\$.*?\$\$", "", md, flags=re.S)
    body = re.sub(r"`[^`]*`", "", body).replace(r"\$", "")
    for para in re.split(r"\n\s*\n", body):
        if para.count("$") % 2:
            out.append("行內 $ 沒有成對：" + para.strip()[:80])
            break
    return out


def simplified_chars(md):
    hits = [c for c in md if c in _SIMPLIFIED]
    return hits if len(hits) > 3 else []


def patch_missing_embeds(md, ctx, chunk):
    """重寫後還是缺圖：程式補上（放在那頁的 ### 標題下，找不到標題就補一個小節），確保每頁都在。"""
    L = chunk.get("ext")
    for p in chunk_pages(ctx, chunk):
        if p["embed"] in md:
            continue
        pre = rf"L{L}-" if L else r"\b"
        m = re.search(rf"^###[^\n]*{pre}p0?{p['no']}\b[^\n]*$", md, re.M)
        if m:
            md = md[:m.end()] + "\n\n" + p["embed"] + "\n" + md[m.end():]
        else:
            md += f"\n\n### {p['label']}〔自動補上：撰寫時漏掉這頁，內容見投影片〕\n\n{p['embed']}\n"
    return md


# ========================= 開頭／結尾 =========================

def frame_blocks(ctx, sections):
    others = "\n".join(f"- [[{n}]]" for n in ctx["related_notes"]) or "（無）"
    first = "\n".join(_line(e) for e in ctx["entries"][:25])
    last = "\n".join(_line(e) for e in ctx["entries"][-45:])
    msg = f"""課程：{ctx['course']}
本講：Lecture {ctx['lecture_no']}「{ctx['title']}」（{ctx['date']}），投影片 {len(ctx['pages'])} 頁。
{ctx['block_summary']}

## 可以連結的筆記（只能用這些名稱）
{others}

## 全講大綱
{ctx['outline']}

## 開場逐字稿（前 25 句）
{first or '（無）'}

## 結尾逐字稿（最後 45 句：總結、作業、下週預告、Q&A 常在這裡）
{last or '（無）'}

## 各節逐頁筆記（已寫好；這裡是精簡版：標題、每頁第一段、獨立式子、表格開頭）
{sections}

## 你的輸出
嚴格依照下面格式，兩段都要有，標記行原樣輸出：

<<<HEAD>>>
## 一句話總結
（3~5 行：這一講要解決什麼問題、核心想法、跟上一講／下一講的關係）

## 今天的核心問題
（引用投影片的 Focus／Central Question 原文並翻譯；再用一個表格整理：主題 | 內容 | 一句話答案 | 頁碼）

## 本講地圖
（表格：節 | 頁碼 | 主題 | 關鍵式子或結論；最後一列可以標出沒講到的部分）
<<<TAIL>>>
## Takeaways
（投影片的 takeaways 逐條翻譯解釋＋老師結尾特別強調的話）

## 跨講連結
（跟其他講的關係，用上面列出的 [[筆記名稱]] 連結，說明哪個概念接到哪裡）

## 名詞對照
（表格：English | 中文 | 一句話解釋 | 頁碼；至少 25 個，涵蓋本講所有重要術語）

## 自我檢測
（12~18 題：概念題、推導題、計算題、論證題都要有；推導與計算題附參考答案，答案放在
> [!tip]- 參考答案（點開）
這種可摺疊 callout 裡）

## 待補／提醒
（用 - [ ] 核取清單：老師跳過或說下週補的頁、作業相關、逐字稿聽不清楚需要對照錄影確認的地方）"""
    return [text_block(msg)]


def parse_frame(text):
    m = re.search(r"<<<HEAD>>>\s*(.*?)\s*<<<TAIL>>>\s*(.*)$", text, re.S)
    if not m:
        return None, None
    head, tail = m.group(1).strip(), m.group(2).strip()
    if "## 一句話總結" not in head or "## 自我檢測" not in tail:
        return None, None
    return head, tail


# ========================= 流程 =========================

def _hash(obj):
    return hashlib.sha1(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _read_cached(path, h):
    """存檔的第一行是 <!-- input:<輸入雜湊> model:<模型> -->；輸入沒變才沿用。回傳 (本文, 模型) 或 (None, None)。"""
    if path.exists():
        txt = path.read_text(encoding="utf-8")
        m = re.match(r"<!-- input:(\w+)(?: model:(\S+))? -->\n", txt)
        if m and m.group(1) == h:
            return txt[m.end():], m.group(2)
    return None, None


def _write_cached(path, h, model, text):
    path.write_text(f"<!-- input:{h} model:{model or '?'} -->\n" + text, encoding="utf-8")


def _call_with_quota_wait(blocks, system, cfg, progress, status, label, model=None):
    """呼叫；遇到訂閱額度用完就等到重置（最多 6 小時）再試；其他錯誤（逾時、伺服器過載…）
    退避 30/60/120/240 秒最多重試 4 次——下課後沒人盯著，別因為一次暫時性錯誤就整份失敗。"""
    waited, attempts = 0, 0
    while True:
        if cfg.get("_deferred"):        # 別的節已經碰到每週上限：不再送，直接一起延後
            raise QuotaDeferred("額度用完（其他節已確認）", cfg["_deferred"])
        with _spend_lock:
            _check_budget(cfg)
            spent(cfg)["calls"] += 1     # 先佔名額：平行的節不會一起衝過上限
        try:
            if llm.provider_of(cfg) == "claude-cli":       # Claude 訂閱（Claude Code CLI）
                text, info = claude_call(blocks, system, model=model or cfg["model"], effort=cfg["effort"], exe=cfg["exe"])
            else:                                            # API／本機模型（llm.py）
                text, info = llm.complete(blocks, system, dict(cfg, model=model or cfg["model"]))
            with _spend_lock:
                spent(cfg)["usd"] += info.get("cost_usd") or 0
            return text, info
        except ClaudeError as e:
            if e.quota and (e.retry_at or 0) - time.time() > QUOTA_WAIT_MAX - waited:
                cfg["_deferred"] = e.retry_at
                raise QuotaDeferred(str(e), e.retry_at)
            if e.quota and waited < QUOTA_WAIT_MAX:
                wait = 1800
                if e.retry_at:
                    wait = max(120, min(QUOTA_WAIT_MAX - waited, e.retry_at - time.time() + 90))
                status(state="waiting_quota", error=str(e)[:300], resume_at=datetime.fromtimestamp(time.time() + wait).isoformat(timespec="minutes"))
                progress(f"[額度] {label}：{e}；等 {int(wait // 60)} 分鐘後續跑")
                time.sleep(wait)
                waited += wait
                status(state="writing", error=None, resume_at=None)
                continue
            attempts += 1
            if attempts > 4:
                raise
            progress(f"[重試 {attempts}/4] {label}：{e}")
            time.sleep(30 * 2 ** (attempts - 1))


def write_note_sections(ctx, chunks, cfg, work_dir: Path, progress, status, force=False):
    """逐節呼叫 Claude（可平行），每節寫完存檔；回傳 [(chunk, markdown)]。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    system = STANDARD
    results = {}
    usage = {"cost_usd": 0.0, "calls": 0, "models": set()}

    def one(chunk):
        # 快取鍵＝送給 Claude 的全部文字（投影片文字、逐字稿、頁註、動畫組口述、撰寫規範）＋有沒有紅筆畫面＋模型：
        # 任何一樣變了（例如換成錄影精轉的逐字稿、改了 STANDARD）這節就重寫，沒變就沿用。
        sent = [b["text"] for b in chunk_blocks(ctx, chunk) if b["type"] == "text"]
        key = {"sent": sent, "system": system, "ink": [bool(p.get("ink")) for p in chunk_pages(ctx, chunk)],
               "model": cfg["model"], "v": 5}
        h = _hash(key)
        out = work_dir / f"section_{chunk['index']:02d}.md"
        cached, cmodel = (None, None) if force else _read_cached(out, h)
        if cached is not None and not check_section(cached, ctx, chunk):
            progress(f"[筆記] 第 {chunk['index']} 節（p{chunk['start']}–p{chunk['end']}）沿用已寫好的版本")
            usage["models"].add(cmodel)
            return chunk, cached
        label = f"第 {chunk['index']}/{chunk['total']} 節（p{chunk['start']}–p{chunk['end']}）"
        progress(f"[筆記] 開始寫{label}")
        md, info = _call_with_quota_wait(chunk_blocks(ctx, chunk), system, cfg, progress, status, label)
        md = escape_currency(strip_preamble(md, chunk))
        usage["calls"] += 1
        usage["cost_usd"] += info.get("cost_usd") or 0
        usage["models"].add(info.get("model"))
        probs = check_section(md, ctx, chunk)
        if probs:
            progress(f"[檢查] {label} 沒通過：{'；'.join(p[:60] for p in probs)} → 重寫一次")
            retry = dict(chunk, retry_reason="\n".join(f"- {p}" for p in probs))
            md2, info2 = _call_with_quota_wait(chunk_blocks(ctx, retry), system, cfg, progress, status, label + "（重寫）")
            md2 = escape_currency(strip_preamble(md2, chunk))
            usage["calls"] += 1
            usage["cost_usd"] += info2.get("cost_usd") or 0
            probs2 = check_section(md2, ctx, chunk)
            if len(probs2) <= len(probs):
                md, probs = md2, probs2
            if probs:
                md = patch_missing_embeds(md, ctx, chunk)
                progress(f"[檢查] {label} 重寫後仍有：{'；'.join(p[:60] for p in probs)}（缺圖已由程式補上）")
        _write_cached(out, h, info.get("model"), md)
        u = info.get("usage") or {}
        progress(f"[筆記] 完成{label}：{len(md)} 字，{info.get('secs')} 秒，輸出 {u.get('output_tokens', '?')} tokens"
                 f"（定價折合 ${info.get('cost_usd') or 0:.2f}；Pro 訂閱不另計費，只佔額度）")
        return chunk, md

    deferred = None
    with ThreadPoolExecutor(max_workers=max(1, int(cfg.get("parallel", 2)))) as pool:
        for f in as_completed([pool.submit(one, c) for c in chunks]):
            try:
                c, md = f.result()
            except QuotaDeferred as e:
                deferred = e
                continue
            results[c["index"]] = md
            status(sections_done=len(results))
    if deferred:
        done = {"results": results, "usage": usage}
        if isinstance(deferred, BudgetStop):
            raise BudgetStop(str(deferred), done=done)
        raise QuotaDeferred(str(deferred), deferred.retry_at, done=done)
    return [(c, results[c["index"]]) for c in chunks], usage


FRAME_DIGEST_MAX = 60000


def sections_digest(md, limit=FRAME_DIGEST_MAX):
    """寫開頭／結尾用的精簡版各節筆記：標題、每頁開頭一段、獨立式子、callout 第一行、表格前幾列。
    以前把整份（18–25 萬字）再送一次，光這次的輸入就占一講花費一成多；開頭結尾只需要主線、式子與頁碼。"""
    out, para_left, rows = [], 0, 0
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith("$$"):                       # 獨立式子整塊保留
            block = [ln]
            if not (len(s) > 2 and s.endswith("$$") and s != "$$"):
                i += 1
                while i < len(lines) and "$$" not in lines[i]:
                    block.append(lines[i])
                    i += 1
                if i < len(lines):
                    block.append(lines[i])
            out += block
        elif s.startswith("#"):
            out.append(ln)
            para_left, rows = (1 if s.startswith("###") else 0), 0
        elif s.startswith("![[") or not s:
            pass
        elif s.startswith("|"):
            if rows < 4:
                out.append(ln)
            rows += 1
        elif s.startswith("> [!"):
            out.append(ln[:200])
        elif para_left > 0 or s.startswith(("**老師口述**", "- **老師口述**")):
            out.append(ln[:400])
            para_left = max(para_left - 1, 0)
            if len(s) < 40 and s.endswith(("：", ":")):     # 「**老師口述**：」這種標籤行：內容在下一段
                para_left += 1
        i += 1
    text = "\n".join(out)
    return text if len(text) <= limit else text[:limit] + "\n（以下省略）"


def write_frame(ctx, sections_md, cfg, work_dir: Path, progress, status, force=False):
    h = _hash({"sections": sections_md, "model": cfg.get("frame_model") or cfg["model"], "v": 2})
    out = work_dir / "frame.md"
    cached, _ = (None, None) if force else _read_cached(out, h)
    if cached is not None:
        head, tail = parse_frame(cached)
        if head:
            progress("[筆記] 開頭／結尾沿用已寫好的版本")
            return head, tail, {}
    progress("[筆記] 寫開頭（總結／地圖）與結尾（Takeaways／名詞／自我檢測）")
    system = STANDARD + FRAME_EXTRA
    for attempt in range(2):
        text, info = _call_with_quota_wait(frame_blocks(ctx, sections_digest(sections_md)), system, cfg, progress, status,
                                           "開頭／結尾", model=cfg.get("frame_model"))
        head, tail = parse_frame(text)
        if head and not simplified_chars(head + tail):
            _write_cached(out, h, info.get("model"), text)
            return head, tail, info
        progress("[檢查] 開頭／結尾格式不對或有簡體字，重寫一次")
    return head or "", tail or "", info


def fix_wikilinks(md, existing_stems):
    """[[X]] 指向不存在的筆記 → 改成純文字（嵌入圖 ![[...]] 不動）。回傳 (新文字, 被拿掉的連結)。"""
    removed = []

    def rep(m):
        if m.group(1):          # ![[...]] 嵌入
            return m.group(0)
        target, alias = m.group(2), m.group(4)
        name = target.split("#")[0].strip()
        if not name or name in existing_stems:
            return m.group(0)
        removed.append(name)
        return alias or target.split("#")[0]
    return re.sub(r"(!)?\[\[([^\]|]+?)(\|([^\]]+))?\]\]", rep, md), removed
