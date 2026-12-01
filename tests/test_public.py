"""Unit tests that need no GPU, no model download, no LLM call and no private data.

    python tests/test_public.py        (about 2 seconds; also runs in CI)

Every case here comes from a failure seen in real classroom use; the comment says what went wrong.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import asr  # noqa: E402
import llm  # noqa: E402
import note_writer as nw  # noqa: E402

ok = True


def check(name, got, want):
    global ok
    good = got == want
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  {name}: {got!r}" + ("" if good else f"  want {want!r}"))


# ---- Whisper hallucination clean-up ----
hot = asr.hot_terms_of("RRT, planning, kinematics, path planning, LiDAR")
prompt = "A university lecture on robotics."
check("repetition loop collapses", asr.clean_text("Bye. Bye. Bye. Bye. Bye."), "Bye.")
check("stuttered token collapses", asr.clean_text("What is T-1-1-1-1-1 between T and T-1"), "What is T-1 between T and T-1")
check("coordinates are not a loop", asr.clean_text("the origin is 0, 0, 0 here"), "the origin is 0, 0, 0 here")
check("hotword list echoed back is removed", asr.clean_text("RRT, planning, kinematics, path planning so the idea", "en", hot, prompt),
      "so the idea")
check("prompt echoed back is removed", asr.clean_text(prompt, "en", hot, prompt), "")
check("ellipsis spam collapses", asr.clean_text("The point cloud's ... ... ... ... ..."), "The point cloud's ...")
for t, want in [("Thank you for your attention.", True), ("Bye. Bye.", True), ("Okay.", False),
                ("Thank you. So now let's move on.", False)]:
    check(f"stock phrase {t!r}", asr.is_stock_phrase(t), want)

# ---- English / Mandarin code-switching ----
check("mostly English", asr.pick_language([("en", 0.6), ("zh", 0.35)], 5)[0], "en")
check("Mandarin", asr.pick_language([("zh", 0.7), ("en", 0.2)], 5)[0], "zh")
check("short clips need high confidence for Mandarin", asr.pick_language([("zh", 0.7), ("en", 0.2)], 1.2)[0], "en")
check("few Han characters -> really English", asr.cjk_ratio("So the 那個 calibration is not trivial") < asr.ZH_MIN_CJK_RATIO, True)
try:
    import opencc  # noqa: F401
    check("Simplified -> Taiwan Traditional + full-width punctuation",
          asr.clean_text("大家听懂了吗?这边有两个感测器,一个叫 LiDAR", "zh"), "大家聽懂了嗎？這邊有兩個感測器，一個叫 LiDAR")
    check("OpenCC 只/隻 fix", asr.to_traditional("不是只有camera，一只猫"), "不是只有camera，一隻貓")
except ImportError:
    print("SKIP  OpenCC not installed")

# ---- note writer guards ----
ch = {"index": 3, "start": 11, "end": 20}
check("model's stray preamble is cut instead of rewriting the section",
      nw.strip_preamble("f9 Need to write notes for p1\n\n## 3. Title (p11-p20)\nbody", ch), "## 3. Title (p11-p20)\nbody")
check("normal section untouched", nw.strip_preamble("## 3. Title\nbody", ch), "## 3. Title\nbody")
check("text before an embedded slide is real content", nw.strip_preamble("![[x.png]]\n## 3. Title", ch).startswith("![["), True)
try:
    nw._check_budget({"budget_usd": 1.0, "_spent": {"calls": 1, "usd": 1.2}})
    check("budget cap stops the run", False, True)
except nw.BudgetStop as e:
    check("budget cap stops the run (and is a QuotaDeferred)", isinstance(e, nw.QuotaDeferred), True)
try:
    nw._check_budget({"max_calls": 3, "_spent": {"calls": 3, "usd": 0.0}})
    check("call cap stops the run", False, True)
except nw.BudgetStop:
    check("call cap stops the run", True, True)
check("no caps, no stop", nw._check_budget({}) is None, True)
now = datetime(2026, 10, 20, 16, 52)
msg = "You've hit your weekly limit · resets Oct 21, 6pm (Asia/Taipei)"
check("weekly limit is a quota error", nw._looks_like_quota(msg), True)
check("reset time with a date", datetime.fromtimestamp(nw._reset_epoch(msg, now)).isoformat(), "2026-10-21T18:00:00")
check("server overload is not a quota error", nw._looks_like_quota("Overloaded (529)"), False)
md = "\n".join(["## 1. Section (p1-p2)", "### p1 Intro", "![[s/p01.png|480]]", "First paragraph " * 5] + ["Further explanation " * 30] * 6 + [
                "$$", "R = \\frac{L}{\\tan \\delta}", "$$", "### p2 Next", "**Instructor**:", "the explanation", "| a | b |"] * 50)
dg = nw.sections_digest(md, limit=10**9)
check("digest keeps headings and display math, drops embeds", ("### p2 Next" in dg, "\\tan" in dg, "![[" in dg), (True, True, False))
check("digest is much smaller", len(dg) < len(md) * 0.8, True)

check("price $ escaped so the paragraph is not one broken formula", nw.escape_currency("| prize $2M | teams |"), "| prize \\$2M | teams |")
check("real math untouched", nw.escape_currency("odd $x^2$ and $y$"), "odd $x^2$ and $y$")
check("money next to math", nw.latex_problems(nw.escape_currency("prize $1 million, speed $v=2$ m/s")), [])
# ---- LLM backend layer ----
check("old config engine=claude -> claude-cli", llm.provider_of({"engine": "claude"}), "claude-cli")
check("anthropic alias", llm.model_of({"provider": "anthropic", "model": "sonnet"}), "claude-sonnet-5-5")
check("gemini preset has a default model", bool(llm.model_of({"provider": "gemini"})), True)
blocks = [nw.text_block("slide text"), {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]
oc = llm._openai_content(blocks, vision=True)
check("OpenAI-style image part", oc[1]["image_url"]["url"].startswith("data:image/png;base64,"), True)
check("text-only models get a note instead of the image", "slide text" in llm._openai_content(blocks, vision=False), True)
om = llm._ollama_messages(blocks, "sys", vision=True)
check("Ollama images ride on the user message", om[1]["images"], ["AAAA"])
check("cost from price table", round(llm._cost("claude-sonnet-5-5", 1_000_000, 100_000, {}), 2), 3.0)
check("local models are free", llm.is_free({"provider": "ollama", "model": "x"}), True)

# ---- example profile is valid JSON with a lecture template ----
ex = json.loads((ROOT / "profiles.example.json").read_text(encoding="utf-8"))
check("example profile has a lecture template", ex["profiles"]["lecture"]["kind"], "lecture")

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
