"""Build the synthetic demo lecture used for the README screenshots (Windows: built-in TTS + ffmpeg).

    python demo/make_demo_lecture.py          -> demo/out/Lecture 3 - Gradient Descent.pdf + demo_lecture.mp4

Everything in it is generated here, so it has no license or privacy issues:
- an 8-page slide deck about gradient descent (matplotlib), including a 3-page animation build;
- narration by the Windows voices (English, plus one sentence in Mandarin, as instructors in Taiwan often do);
- a video that shows the slides in sync with the narration, with red pen strokes drawn on page 7 partway through.
The README screenshots are the unedited output of running the real pipeline on this video.
"""
import base64
import json
import subprocess
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
W, H, DPI = 12.8, 7.2, 100
PDF_NAME = "Lecture 3 - Gradient Descent.pdf"

# (page, [(lang, sentence), ...]); lang "en" = Zira, "zh" = Hanhan (zh-TW)
SCRIPT = [
    (1, [("en", "Welcome back. Today we talk about gradient descent, the workhorse behind almost every model we train.")]),
    (2, [("en", "We want to minimize a loss function L of theta. Think of the loss as a valley, and theta as our position on the slope."),
         ("en", "The lowest point of the valley is the parameter we are looking for.")]),
    (3, [("en", "Let's run it. We start here, at the first point on the right side of the valley.")]),
    (4, [("en", "We take one step downhill, against the gradient, and we land a bit lower.")]),
    (5, [("en", "Another step, and another. Each step gets smaller because the slope gets flatter near the bottom.")]),
    (6, [("en", "This is the update rule. Theta at step t plus one equals theta at step t, minus eta times the gradient of L."),
         ("en", "Eta is the learning rate. It controls how far we move in each step.")]),
    (7, [("en", "Now the important part. If eta is too small, we crawl and it takes forever."),
         ("ink", ""),
         ("en", "If eta is too big, look here, we jump across the valley and bounce back and forth."),
         ("zh", "這裡學習率太大就會震盪，完全不會收斂，大家考試很常錯在這裡。"),
         ("en", "For L equals theta squared, any eta above one makes it diverge.")]),
    (8, [("en", "To sum up: follow the negative gradient, pick the learning rate carefully, and always watch your loss curve. See you next week.")]),
]


def bowl(ax, pts=0, title=""):
    x = np.linspace(-2.2, 2.2, 200)
    ax.plot(x, x ** 2, lw=3, color="#2563eb")
    xs = [1.9, 1.2, 0.75, 0.45, 0.28][:pts]
    ax.scatter(xs, [v ** 2 for v in xs], s=120, color="#f59e0b", zorder=3)
    for a, b in zip(xs, xs[1:]):
        ax.annotate("", xy=(b, b ** 2), xytext=(a, a ** 2), arrowprops=dict(arrowstyle="->", lw=2, color="#f59e0b"))
    ax.set_xlabel(r"$\theta$", fontsize=18)
    ax.set_ylabel(r"$L(\theta)$", fontsize=18)
    ax.set_title(title, fontsize=16)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-0.3, 5)


def slide(page):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    fig.patch.set_facecolor("white")
    t = lambda s, y=0.9, size=34, **k: fig.text(0.06, y, s, fontsize=size, weight="bold", **k)  # noqa: E731
    if page == 1:
        fig.text(0.5, 0.58, "Lecture 3", ha="center", fontsize=30, color="#555")
        fig.text(0.5, 0.44, "Gradient Descent", ha="center", fontsize=54, weight="bold")
        fig.text(0.5, 0.30, "Demo lecture (synthetic)", ha="center", fontsize=20, color="#888")
    elif page == 2:
        t("Objective: minimize the loss")
        fig.text(0.06, 0.74, r"$\theta^{*}=\arg\min_{\theta} L(\theta)$", fontsize=30)
        fig.text(0.06, 0.62, "The loss is a valley; we look for its lowest point.", fontsize=20)
        bowl(fig.add_axes([0.55, 0.12, 0.38, 0.55]))
    elif page in (3, 4, 5):
        t("Gradient descent, step by step")
        bowl(fig.add_axes([0.2, 0.1, 0.6, 0.68]), pts={3: 1, 4: 2, 5: 5}[page])
    elif page == 6:
        t("Update rule")
        fig.text(0.06, 0.68, r"$\theta_{t+1}=\theta_t-\eta\,\nabla_{\theta}L(\theta_t)$", fontsize=40)
        fig.text(0.06, 0.52, r"$\eta$: learning rate (step size)", fontsize=24)
        fig.text(0.06, 0.44, r"$\nabla_{\theta}L$: gradient, points uphill", fontsize=24)
    elif page == 7:
        t("Choosing the learning rate")
        fig.text(0.06, 0.76, r"Example: $L(\theta)=\theta^2 \Rightarrow \theta_{t+1}=(1-2\eta)\,\theta_t$", fontsize=24)
        for i, (eta, lab) in enumerate([(0.05, r"$\eta=0.05$  too small"), (0.4, r"$\eta=0.4$  good"),
                                         (1.05, r"$\eta=1.05$  too big")]):
            ax = fig.add_axes([0.06 + i * 0.31, 0.1, 0.27, 0.5])
            th = [1.8]
            for _ in range(8):
                th.append((1 - 2 * eta) * th[-1])
            ax.plot(range(9), th, "o-", color=["#64748b", "#16a34a", "#dc2626"][i])
            ax.set_title(lab, fontsize=15)
            ax.set_xlabel("step t")
    elif page == 8:
        t("Takeaways")
        for i, s in enumerate(["Move against the gradient.", r"Learning rate $\eta$ decides speed vs. stability.",
                               r"For $L=\theta^2$: converges iff $0<\eta<1$.", "Always plot the loss curve."]):
            fig.text(0.08, 0.72 - i * 0.12, "- " + s, fontsize=26)
    return fig


def tts(text, lang, path):
    voice = "Microsoft Hanhan Desktop" if lang == "zh" else "Microsoft Zira Desktop"
    ps = (f"Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          f"$s.SelectVoice('{voice}'); $s.Rate = 0; "
          f"$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, "
          f"[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono); "
          f"$s.SetOutputToWaveFile('{path}', $f); $s.Speak('{text.replace(chr(39), chr(39) * 2)}'); $s.Dispose()")
    enc = base64.b64encode(ps.encode("utf-16-le")).decode()
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc], check=True)
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def ink(png_in, png_out):
    """Red pen strokes like an instructor drawing on the slide (circle the diverging plot + an arrow)."""
    import cv2
    img = cv2.imread(str(png_in))
    cv2.ellipse(img, (1060, 470), (190, 200), 0, 0, 360, (30, 30, 220), 6)
    cv2.line(img, (760, 300), (880, 380), (30, 30, 220), 6)
    cv2.line(img, (880, 380), (850, 345), (30, 30, 220), 6)
    cv2.line(img, (880, 380), (838, 382), (30, 30, 220), 6)
    cv2.imwrite(str(png_out), img)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pngs = {}
    with PdfPages(OUT / PDF_NAME) as pdf:
        for page, _ in SCRIPT:
            fig = slide(page)
            pdf.savefig(fig)
            pngs[page] = OUT / f"slide_{page}.png"
            fig.savefig(pngs[page], dpi=DPI)
            plt.close(fig)
    ink(pngs[7], OUT / "slide_7_ink.png")
    segs, frames, k = [], [], 0          # frames: (image, seconds)
    for page, lines in SCRIPT:
        img = pngs[page]
        for lang, text in lines:
            if lang == "ink":
                img = OUT / "slide_7_ink.png"
                continue
            k += 1
            wav = OUT / f"seg_{k:02d}.wav"
            dur = tts(text, lang, wav) + 0.6
            segs.append((wav, dur))
            frames.append((img, dur))
    gap = np.zeros(int(16000 * 0.6), dtype=np.int16)
    audio = np.concatenate([np.concatenate([np.frombuffer(wave.open(str(w)).readframes(10 ** 9), np.int16), gap])
                            for w, _ in segs])
    with wave.open(str(OUT / "narration.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(audio.tobytes())
    lst = OUT / "frames.txt"
    lst.write_text("".join(f"file '{p.name}'\nduration {d:.3f}\n" for p, d in frames) + f"file '{frames[-1][0].name}'\n",
                   encoding="utf-8")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-i", str(OUT / "narration.wav"), "-vf", "fps=10,format=yuv420p", "-c:v", "libx264", "-g", "20",
                    "-c:a", "aac", "-shortest", str(OUT / "demo_lecture.mp4")], check=True, cwd=OUT)
    meta = {"pdf": str(OUT / PDF_NAME), "video": str(OUT / "demo_lecture.mp4"), "seconds": round(len(audio) / 16000, 1),
            "sentences": sum(1 for _, ls in SCRIPT for lang, _ in ls if lang != "ink")}
    (OUT / "demo.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
