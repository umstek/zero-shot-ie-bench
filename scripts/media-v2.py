# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=11", "numpy>=2"]
# ///
"""Make the drawn pictures, sounds and clips of media-v2 from code, so nobody can have
trained on them. Usage: uv run scripts/media-v2.py <out dir>. Needs ffmpeg.
Writes <id>.png/.wav/.mp4 and items.json. Speech and photos come from media-v2-ai.py."""
import json
import math
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
RATE = 16000
RNG = np.random.default_rng(20261227)
INK, BLUE, RED, GRAY = "#1a2233", "#2563eb", "#dc2626", "#94a3b8"
items: list[dict] = []


def item(id, kind, prompt, options, answer, file):
    assert answer in options
    items.append(dict(id=id, kind=kind, prompt=prompt, options=options, answer=answer, file=file))


# --- pictures: drawn at double size, then shrunk to smooth the edges
def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size * 2)


class Page:
    def __init__(self, w=960, h=640, bg="white"):
        self.w, self.h = w, h
        self.im = Image.new("RGB", (w * 2, h * 2), bg)
        self.d = ImageDraw.Draw(self.im)

    def box(self, x0, y0, x1, y1, fill=None, line=INK, width=3):
        self.d.rectangle((x0 * 2, y0 * 2, x1 * 2, y1 * 2), fill=fill, outline=line, width=width * 2)

    def dot(self, x, y, r, fill):
        self.d.ellipse(((x - r) * 2, (y - r) * 2, (x + r) * 2, (y + r) * 2), fill=fill)

    def poly(self, pts, fill):
        self.d.polygon([(x * 2, y * 2) for x, y in pts], fill=fill)

    def line(self, *pts, fill=INK, width=4):
        self.d.line([(x * 2, y * 2) for x, y in pts], fill=fill, width=width * 2, joint="curve")

    def text(self, x, y, s, size=28, fill=INK, bold=False, anchor="lm"):
        self.d.text((x * 2, y * 2), s, font=font(size, bold), fill=fill, anchor=anchor)

    def small(self):
        return self.im.resize((self.w, self.h), Image.LANCZOS)


def triangle(p, x, y, r, fill):
    p.poly([(x, y - r), (x - r, y + r * 0.8), (x + r, y + r * 0.8)], fill)


def star(p, x, y, r, fill):
    p.poly([(x + (r if k % 2 == 0 else r * 0.42) * math.sin(k * math.pi / 5),
             y - (r if k % 2 == 0 else r * 0.42) * math.cos(k * math.pi / 5)) for k in range(10)], fill)


def picture(id, prompt, options, answer, draw):
    p = Page()
    draw(p)
    p.small().save(OUT / f"{id}.png")
    item(id, "image", prompt, options, answer, f"{id}.png")


def table(rows, title):
    def draw(p):
        p.text(120, 90, title, 34, bold=True)
        for i, row in enumerate(rows):
            y = 150 + i * 80
            p.box(120, y, 840, y + 80, fill="#eef2f7" if i == 0 else None, width=2)
            for k, cell in enumerate(row):
                p.text(150 + k * 240, y + 40, cell, 28, bold=i == 0)
    return draw


def bars(values):
    def draw(p):
        p.line((140, 80), (140, 540), (860, 540))
        for v in range(0, 11, 2):
            p.text(120, 540 - v * 44, str(v), 22, anchor="rm")
        for i, (name, v) in enumerate(values):
            p.box(240 + i * 300, 540 - v * 44, 400 + i * 300, 540, fill=BLUE, line=BLUE)
            p.text(320 + i * 300, 580, name, 28, anchor="mm")
    return draw


def checkbox(rows):
    def draw(p):
        p.text(200, 130, "How should we send it?", 34, bold=True)
        for i, (name, on) in enumerate(rows):
            y = 240 + i * 140
            p.box(200, y, 260, y + 60)
            if on:
                p.line((210, y + 32), (226, y + 48), (252, y + 12), width=7)
            p.text(290, y + 30, name, 32)
    return draw


def frame_squares(third):
    def draw(p):
        p.box(200, 120, 700, 520, width=5)
        for x, y in ((260, 180), (420, 360), (third, 220)):
            p.box(x, y, x + 90, y + 90, fill=BLUE, line=BLUE)
    return draw


def shapes(with_star):
    def draw(p):
        for i in range(24):
            x, y = 135 + (i % 6) * 138, 100 + (i // 6) * 147
            if i == 15 and with_star:
                star(p, x, y, 40, BLUE)
            elif i % 3 == 1:
                triangle(p, x, y, 36, BLUE)
            else:
                p.dot(x, y, 36, BLUE)
    return draw


def two_shapes(tx, cx):
    def draw(p):
        triangle(p, tx, 320, 80, RED)
        p.dot(cx, 320, 80, BLUE)
    return draw


def receipt(rows, total):
    def draw(p):
        p.box(280, 40, 680, 600, fill="#fffdf5", line=GRAY, width=2)
        p.text(480, 90, "CORNER SHOP", 30, bold=True, anchor="mm")
        for i, (name, price) in enumerate(rows):
            p.text(320, 170 + i * 60, name, 26)
            p.text(640, 170 + i * 60, price, 26, anchor="rm")
        p.line((320, 430), (640, 430), width=2)
        p.text(320, 480, "Total", 30, bold=True)
        p.text(640, 480, total, 30, bold=True, anchor="rm")
    return draw


def route(end):
    def draw(p):
        names = {"Mill": (180, 160), "Dock": (780, 160), "Park": (180, 480), "Fort": (780, 480)}
        for x, y in names.values():
            p.dot(x, y, 26, INK)
        for n, (x, y) in names.items():
            p.text(x, y + (56 if y > 320 else -56), n, 30, bold=True, anchor="mm")
        x, y = names[end]
        dx, dy = x - 180, y - 160
        n = math.hypot(dx, dy)
        ux, uy = dx / n, dy / n
        a, b = (180 + ux * 40, 160 + uy * 40), (x - ux * 60, y - uy * 60)
        p.line(a, b, fill=RED, width=8)
        p.poly([(x - ux * 36, y - uy * 36), (b[0] - uy * 20, b[1] + ux * 20), (b[0] + uy * 20, b[1] - ux * 20)], RED)
    return draw


Q = "Which desk is assigned to Lina?"
picture("im-01a", Q, ["East", "West"], "East", table([("Name", "Desk", "Shift"), ("Lina", "East", "Day"), ("Dana", "West", "Night")], "Desk list"))
picture("im-01b", Q, ["East", "West"], "West", table([("Name", "Desk", "Shift"), ("Lina", "West", "Day"), ("Dana", "East", "Night")], "Desk list"))
Q = "Which month has the taller bar?"
picture("im-02a", Q, ["May", "June"], "June", bars([("May", 4), ("June", 8)]))
picture("im-02b", Q, ["May", "June"], "May", bars([("May", 8), ("June", 4)]))
Q = "Is the triangle to the left or to the right of the circle?"
picture("im-03a", Q, ["left", "right"], "left", two_shapes(240, 720))
picture("im-03b", Q, ["left", "right"], "right", two_shapes(720, 240))
Q = "Which box is checked?"
picture("im-04a", Q, ["pickup", "delivery"], "delivery", checkbox([("Pickup", False), ("Delivery", True)]))
picture("im-04b", Q, ["pickup", "delivery"], "pickup", checkbox([("Pickup", True), ("Delivery", False)]))
Q = "How many squares are completely inside the frame, without crossing its line?"
picture("im-05a", Q, ["two", "three"], "two", frame_squares(655))
picture("im-05b", Q, ["two", "three"], "three", frame_squares(560))
Q = "Is there a star in this picture?"
picture("im-06a", Q, ["yes", "no"], "no", shapes(False))
picture("im-06b", Q, ["yes", "no"], "yes", shapes(True))
Q = "Which item on this receipt costs the most?"
picture("im-07a", Q, ["bread", "coffee", "honey"], "honey", receipt([("Bread", "2.40"), ("Coffee", "6.15"), ("Honey", "6.51")], "15.06"))
picture("im-07b", Q, ["bread", "coffee", "honey"], "coffee", receipt([("Bread", "2.40"), ("Coffee", "6.51"), ("Honey", "6.15")], "15.06"))
Q = "The arrow starts at Mill. Where does it end?"
picture("im-08a", Q, ["Dock", "Park", "Fort"], "Fort", route("Fort"))
picture("im-08b", Q, ["Dock", "Park", "Fort"], "Park", route("Park"))


# --- sounds
def t(sec):
    return np.arange(int(sec * RATE)) / RATE


def fade(x, ms=8):
    n = int(RATE * ms / 1000)
    x = x.copy()
    x[:n] *= np.linspace(0, 1, n)
    x[-n:] *= np.linspace(1, 0, n)
    return x


def lowpass(x, k):
    return np.convolve(x, np.ones(k) / k, "same")


def knock():
    s = t(0.16)
    return (np.sin(2 * np.pi * 170 * s) + 0.5 * lowpass(RNG.normal(size=s.size), 9)) * np.exp(-s * 38)


def knocks(n=2):
    return np.concatenate([np.concatenate([knock(), np.zeros(int(0.18 * RATE))]) for _ in range(n)])


def whistle(sec=0.8):
    s = t(sec)
    return fade(0.6 * np.sin(2 * np.pi * 1900 * s + 3 * np.sin(2 * np.pi * 6 * s)), 40)


def bell(sec=1.4):
    s = t(sec)
    parts = ((1, 1, 2.2), (2.0, 0.6, 3), (2.76, 0.5, 4), (5.4, 0.25, 7))
    return fade(sum(a * np.sin(2 * np.pi * 740 * f * s) * np.exp(-s * d) for f, a, d in parts) * 0.6)


def rain(sec):
    x = RNG.normal(size=int(sec * RATE))
    return fade((x - lowpass(x, 5)) * 0.16, 60)


def clap():
    s = t(0.12)
    x = RNG.normal(size=s.size)
    return (x - lowpass(x, 12)) * np.exp(-s * 45) * 0.8


def pluck(freq, sec=0.42):
    s = t(sec)
    return fade(sum(np.sin(2 * np.pi * freq * k * s) * np.exp(-s * (4 + 2 * k)) / k for k in range(1, 6)) * 0.6, 4)


def place(total, *parts):
    x = np.zeros(int(total * RATE))
    for at, y in parts:
        i = int(at * RATE)
        x[i:i + y.size] += y[: x.size - i]
    return x


def save_wav(name, x):
    x = x / max(1e-9, np.abs(x).max()) * 0.8
    with wave.open(str(OUT / name), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def sound(id, prompt, options, answer, x, kind="sound"):
    save_wav(f"{id}.wav", x)
    item(id, kind, prompt, options, answer, f"{id}.wav")


Q = "Which sound comes first?"
sound("au-01a", Q, ["knock", "whistle"], "knock", place(3, (0.3, knocks()), (1.7, whistle())))
sound("au-01b", Q, ["knock", "whistle"], "whistle", place(3, (0.3, whistle()), (1.7, knocks())))
Q = "How many claps are there?"
sound("au-02a", Q, ["two", "three", "four"], "three", place(3, (0.4, clap()), (1.2, clap()), (2.0, clap())))
sound("au-02b", Q, ["two", "three", "four"], "four", place(3, (0.4, clap()), (0.93, clap()), (1.46, clap()), (2.0, clap())))
Q = "Does the tone rise or fall?"
up = fade(0.6 * np.sin(2 * np.pi * np.cumsum(np.linspace(350, 850, 3 * RATE)) / RATE), 40)
sound("au-03a", Q, ["rises", "falls"], "rises", up)
sound("au-03b", Q, ["rises", "falls"], "falls", up[::-1])
Q = "Does the bell ring while it is raining, or after the rain has stopped?"
sound("au-04a", Q, ["during the rain", "after the rain"], "after the rain", place(5, (0.2, rain(2.4)), (3.2, bell())))
sound("au-04b", Q, ["during the rain", "after the rain"], "during the rain", place(5, (0.2, rain(4.6)), (2.0, bell())))
Q = "Can you hear a bell in this recording?"
sound("au-05a", Q, ["yes", "no"], "yes", place(4, (0.1, rain(3.8)), (1.6, bell())))
sound("au-05b", Q, ["yes", "no"], "no", place(4, (0.1, rain(3.8))))
Q = "Which sound is heard twice?"
sound("au-06a", Q, ["bell", "whistle"], "whistle", place(5, (0.3, whistle()), (1.7, bell()), (3.7, whistle())))
sound("au-06b", Q, ["bell", "whistle"], "bell", place(5, (0.2, bell()), (2.0, whistle()), (3.4, bell())))
SCALE = [262, 294, 330, 349, 392, 440, 494, 523]
Q = "Do the notes of this tune go up or down?"
tune = lambda notes, gap=0.4: place(gap * len(notes) + 0.6, *[(0.1 + i * gap, pluck(n)) for i, n in enumerate(notes)])
sound("mu-01a", Q, ["up", "down"], "up", tune(SCALE), "music")
sound("mu-01b", Q, ["up", "down"], "down", tune(SCALE[::-1]), "music")
Q = "Does the beat get faster or slower?"
gaps = np.geomspace(0.75, 0.2, 11)
beat = lambda g: place(sum(g) + 0.6, *[(0.1 + float(sum(g[:i])), clap()) for i in range(len(g) + 1)])
sound("mu-02a", Q, ["faster", "slower"], "faster", beat(gaps), "music")
sound("mu-02b", Q, ["faster", "slower"], "slower", beat(gaps[::-1]), "music")
Q = "Two short tunes play with a pause between them. Are they the same tune?"
A, B = [330, 392, 440, 392, 523], [330, 392, 349, 294, 262]
pair = lambda x, y: np.concatenate([tune(x, 0.35), np.zeros(int(0.7 * RATE)), tune(y, 0.35)])
sound("mu-03a", Q, ["same", "different"], "same", pair(A, A), "music")
sound("mu-03b", Q, ["same", "different"], "different", pair(A, B), "music")


# --- clips. Some models look at only two frames a second, so nothing shown is shorter than 0.6 s
FPS, W, H = 24, 640, 480


def clip(id, kind, prompt, options, answer, draw, sec=4, audio=None):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    if audio is not None:
        save_wav(f"_{id}.wav", audio)
        cmd += ["-i", str(OUT / f"_{id}.wav"), "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-map_metadata", "-1", str(OUT / f"{id}.mp4")]
    raw = b""
    for i in range(sec * FPS):
        p = Page(W, H)
        draw(p, i / FPS)
        raw += p.small().tobytes()
    subprocess.run(cmd, input=raw, check=True)
    (OUT / f"_{id}.wav").unlink(missing_ok=True)
    item(id, kind, prompt, options, answer, f"{id}.mp4")


def shape(p, name, x=320, y=240, r=90):
    if name == "circle":
        p.dot(x, y, r, BLUE)
    elif name == "square":
        p.box(x - r, y - r, x + r, y + r, fill=BLUE, line=BLUE)


def flashes(a, b):
    return lambda p, s: shape(p, {1: a, 3: b}.get(int(s / 0.8), ""))


def pointer(sign):
    def draw(p, s):
        a = sign * 2 * math.pi * s / 4
        p.dot(320, 240, 170, "#e2e8f0")
        p.line((320, 240), (320 + 150 * math.sin(a), 240 - 150 * math.cos(a)), fill=RED, width=12)
        p.dot(320, 240, 14, INK)
    return draw


def movers(first):
    def draw(p, s):
        go = lambda at: 220 * math.sin(math.pi * min(max((s - at) / 1.8, 0), 1))
        ball, box = (go(0.1), go(2.1)) if first == "ball" else (go(2.1), go(0.1))
        p.dot(120 + ball, 150, 50, RED)
        p.box(70 + box, 300, 170 + box, 400, fill=BLUE, line=BLUE)
    return draw


def screen(a, b, at):
    return lambda p, s: p.box(0, 0, W, H, fill=a if s < at else b, line=None, width=0)


def door(cycles):
    def draw(p, s):
        part = (s / 4 * cycles) % 1
        w = 180 * abs(math.cos(math.pi * part))
        p.box(230, 80, 410, 400, fill="#0f172a", width=5)
        p.box(230, 80, 230 + max(w, 8), 400, fill="#b45309")
        if w > 60:
            p.dot(230 + w - 22, 240, 7, "#fde68a")
    return draw


def runner(power):
    def draw(p, s):
        p.line((60, 300), (580, 300), fill=GRAY)
        u = s / 4
        p.dot(80 + 480 * (u ** 2.2 if power else 1 - (1 - u) ** 2.2), 270, 28, RED)
    return draw


V = "video"
Q = "Which shape appears first?"
clip("vi-01a", V, Q, ["circle", "square"], "square", flashes("square", "circle"))
clip("vi-01b", V, Q, ["circle", "square"], "circle", flashes("circle", "square"))
Q = "Which way does the red pointer turn?"
clip("vi-02a", V, Q, ["clockwise", "counterclockwise"], "clockwise", pointer(1))
clip("vi-02b", V, Q, ["clockwise", "counterclockwise"], "counterclockwise", pointer(-1))
Q = "Which one moves first, the red ball or the blue box?"
clip("vi-03a", V, Q, ["ball", "box"], "ball", movers("ball"))
clip("vi-03b", V, Q, ["ball", "box"], "box", movers("box"))
Q = "Which color is on screen for longer?"
clip("vi-04a", V, Q, ["red", "blue"], "red", screen(RED, BLUE, 3))
clip("vi-04b", V, Q, ["red", "blue"], "blue", screen(RED, BLUE, 1))
Q = "The door starts closed. How many times does it open?"
clip("vi-05a", V, Q, ["once", "twice"], "twice", door(2))
clip("vi-05b", V, Q, ["once", "twice"], "once", door(1))
Q = "Does the red dot speed up or slow down as it moves?"
clip("vi-06a", V, Q, ["speeds up", "slows down"], "speeds up", runner(True))
clip("vi-06b", V, Q, ["speeds up", "slows down"], "slows down", runner(False))

# --- picture and sound together: neither one alone gives the answer
F = "audiovisual"
Q = "Which shape is on screen when the bell rings?"
for k, (order, at) in enumerate([(("circle", "square"), 0.6), (("circle", "square"), 2.6), (("square", "circle"), 0.6), (("square", "circle"), 2.6)]):
    clip(f"av-01{'abcd'[k]}", F, Q, ["circle", "square"], order[at > 2], lambda p, s, o=order: shape(p, o[s >= 2]), audio=place(4, (at, bell(1.2))))
Q = "Do you hear the knock at the same moment as the flash?"
for k, (flash, at) in enumerate([(0.7, 0.7), (0.7, 2.7), (2.7, 0.7), (2.7, 2.7)]):
    clip(f"av-02{'abcd'[k]}", F, Q, ["yes", "no"], "yes" if flash == at else "no",
         lambda p, s, f=flash: p.box(0, 0, W, H, fill="#fde047" if f <= s < f + 0.7 else "#1e293b", line=None, width=0), audio=place(4, (at, knocks())))

(OUT / "items.json").write_text(json.dumps(items, indent=1))
print(len(items), "items")
