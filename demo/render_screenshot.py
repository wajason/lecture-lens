"""Render the README screenshot from a real pipeline run (no editing of the output).

    python demo/render_screenshot.py --run D:/LectureLens_demo_run --page 7 --out docs/demo-real.png

Left: the console output of lecture_video.py and course_notes.py, verbatim (the tool logs in Chinese).
Right: one page of the generated Markdown note, rendered with markdown-it (CommonMark) + KaTeX, cropped to the window height
(Obsidian shows the same file; `![[...]]` embeds are turned into <img> here).
"""
import argparse
import html
import re
import subprocess
from pathlib import Path

from markdown_it import MarkdownIt

CHROME = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
          r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]


def note_page(md, page):
    m = re.search(rf"^### p{page}\b.*?(?=^### |\Z)", md, re.S | re.M)
    if not m:
        raise SystemExit(f"page p{page} not found")
    return m.group(0).strip()


def to_html(md, vault):
    math = []

    def keep(m):
        math.append(m.group(0))
        return f"@@MATH{len(math) - 1}@@"
    md = re.sub(r"\$\$.*?\$\$", keep, md, flags=re.S)
    md = re.sub(r"(?<![\\$])\$[^$\n]+?\$", keep, md)
    md = re.sub(r"!\[\[([^|\]]+)(?:\|(\d+))?\]\]",
                lambda m: f'<img src="{(vault / m.group(1)).as_uri()}" width="{m.group(2) or 480}">', md)
    out = MarkdownIt("commonmark").enable("table").render(md)
    out = re.sub(r"<blockquote>\s*<p>\[!(\w+)\]-?",
                 lambda m: f'<blockquote class="{m.group(1)}"><p><b>{m.group(1).upper()}</b> ', out)
    return re.sub(r"@@MATH(\d+)@@", lambda m: html.escape(math[int(m.group(1))]), out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=r"D:\LectureLens_demo_run")
    ap.add_argument("--page", type=int, default=7)
    ap.add_argument("--out", default="docs/demo-real.png")
    ap.add_argument("--height", type=int, default=1500)
    a = ap.parse_args()
    run = Path(a.run)
    vault = run / "vault"
    note = next((vault / "Notes").glob("*.md"))
    logs = []
    for name, cmd in [("lecture_video.log", "python lecture_video.py --file demo_lecture.mp4 --slides \"Lecture 3 - Gradient Descent.pdf\" --date 2026-12-01"),
                      ("course_notes.log", "python course_notes.py --slides \"Lecture 3 - Gradient Descent.pdf\" --date 2026-12-01 --auto")]:
        lines = [ln for ln in (run / name).read_text(encoding="utf-8").splitlines() if ln.strip()]
        logs.append(f'<div class="cmd">&gt; {html.escape(cmd)}</div>' +
                    "".join(f"<div>{html.escape(ln)}</div>" for ln in lines))
    page = to_html(note_page(note.read_text(encoding="utf-8"), a.page), vault)
    doc = f"""<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
 body{{margin:0;background:#0d1117;font-family:"Segoe UI","Microsoft JhengHei",sans-serif;color:#e6edf3}}
 .wrap{{display:grid;grid-template-columns:42% 58%;gap:18px;padding:18px;height:calc(100vh - 36px);box-sizing:border-box}}
 .note ul,.note ol{{margin:4px 0;padding-left:24px}} .note blockquote.tip{{border-color:#3fb950;background:#12261a}}
 .pane{{background:#161b22;border:1px solid #30363d;border-radius:10px;overflow:hidden}}
 .bar{{background:#21262d;padding:8px 14px;font-size:14px;color:#8b949e;border-bottom:1px solid #30363d}}
 .con{{font-family:Consolas,"Microsoft JhengHei",monospace;font-size:13px;line-height:1.55;padding:12px 14px;
       white-space:pre-wrap;word-break:break-all;color:#c9d1d9}}
 .con .cmd{{color:#7ee787;margin-top:10px}}
 .note{{padding:6px 26px 18px;font-size:15px;line-height:1.6;background:#1e1e1e}}
 .note h3{{font-size:22px;margin:14px 0 8px}} .note img{{display:block;margin:8px 0;border-radius:4px}}
 .note table{{border-collapse:collapse;font-size:13px}} .note td,.note th{{border:1px solid #444;padding:3px 8px}}
 .note blockquote,.callout{{border-left:4px solid #e3b341;background:#2a2510;padding:4px 12px;margin:8px 0}}
 .note code{{background:#333;padding:1px 4px;border-radius:3px}}
</style></head><body><div class="wrap">
<div class="pane"><div class="bar">Console (verbatim output)</div><div class="con">{"".join(logs)}</div></div>
<div class="pane"><div class="bar">{html.escape(note.name)} (generated note, page p{a.page})</div><div class="note">{page}</div></div>
</div><script>renderMathInElement(document.body,{{delimiters:[{{left:"$$",right:"$$",display:true}},{{left:"$",right:"$",display:false}}]}});</script>
</body></html>"""
    tmp = run / "screenshot.html"
    tmp.write_text(doc, encoding="utf-8")
    exe = next(p for p in CHROME if Path(p).exists())
    out = Path(a.out).resolve()
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size=1600,{a.height}",
                    "--virtual-time-budget=8000", f"--screenshot={out}", tmp.as_uri()], check=True,
                   capture_output=True)
    print(out)


if __name__ == "__main__":
    main()
