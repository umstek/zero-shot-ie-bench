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
from concurrent.futures import ThreadPoolExecutor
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


POOL = ThreadPoolExecutor(4)
jobs = []


def clip(id, kind, prompt, options, answer, draw, sec=4, audio=None):
    item(id, kind, prompt, options, answer, f"{id}.mp4")
    jobs.append(POOL.submit(encode, id, draw, sec, audio))


def encode(id, draw, sec, audio):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    if audio is not None:
        save_wav(f"_{id}.wav", audio)
        cmd += ["-i", str(OUT / f"_{id}.wav"), "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-map_metadata", "-1", str(OUT / f"{id}.mp4")]
    frames = []
    for i in range(sec * FPS):
        p = Page(W, H)
        draw(p, i / FPS)
        frames.append(p.small().tobytes())
    subprocess.run(cmd, input=b"".join(frames), check=True)
    (OUT / f"_{id}.wav").unlink(missing_ok=True)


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

# --- harder pictures: each needs a second step after reading the picture
def hard(id, prompt, options, answer, draw):
    p = Page()
    draw(p)
    p.small().save(OUT / f"{id}.png")
    item(id, "picture-hard", prompt, options, answer, f"{id}.png")


GREEN, AMBER, PURPLE = "#16a34a", "#f59e0b", "#7c3aed"


def tangle(ends):
    """Three lines of one color that swap places; ends[i] is where line i arrives."""
    rows = (140, 320, 500)

    def draw(p):
        middle = [(ends[i] + 1) % 3 for i in range(3)]
        for i in range(3):
            stops = [rows[i], rows[middle[i]], rows[ends[i]]]
            pts = []
            for leg in range(2):
                for k in range(41):
                    t = k / 40
                    ease = (1 - math.cos(math.pi * t)) / 2
                    pts.append((180 + (leg + t) * 300, stops[leg] + (stops[leg + 1] - stops[leg]) * ease))
            p.line(*pts, width=5)
            p.text(130, rows[i], "ABC"[i], 40, bold=True, anchor="mm")
            p.text(830, rows[i], "123"[i], 40, bold=True, anchor="mm")
    return draw


Q = "Follow the line that starts at A. Which number does it reach?"
hard("hi-01a", Q, ["1", "2", "3"], "3", tangle((2, 0, 1)))
hard("hi-01b", Q, ["1", "2", "3"], "2", tangle((1, 2, 0)))


def clock(hour, minute):
    def draw(p):
        p.dot(480, 320, 262, INK)
        p.dot(480, 320, 254, "white")
        for k in range(12):
            a = k * math.pi / 6
            p.line(*[(480 + r * math.sin(a), 320 - r * math.cos(a)) for r in (220, 244)], width=6)
        for a, r, w in (((hour + minute / 60) * math.pi / 6, 130, 14), (minute * math.pi / 30, 205, 8)):
            p.line((480, 320), (480 + r * math.sin(a), 320 - r * math.cos(a)), width=w)
        p.dot(480, 320, 14, INK)
    return draw


Q = "What time does the clock show?"
O = ["1:50", "2:10", "10:10", "9:50"]
hard("hi-02a", Q, O, "1:50", clock(1, 50))
hard("hi-02b", Q, O, "9:50", clock(9, 50))


def crowd(red_dots):
    def draw(p):
        kinds = ["rd"] * red_dots + ["rt"] * 7 + ["bd"] * (18 - red_dots) + ["bt"] * 3
        order = np.random.default_rng(100 + red_dots).permutation(len(kinds))
        for i, k in enumerate(order):
            x, y = 130 + (i % 7) * 117, 110 + (i // 7) * 140
            color = RED if kinds[k][0] == "r" else BLUE
            p.dot(x, y, 34, color) if kinds[k][1] == "d" else triangle(p, x, y, 34, color)
    return draw


Q = "How many red circles are there? Do not count triangles."
O = ["7", "8", "9", "10"]
hard("hi-03a", Q, O, "8", crowd(8))
hard("hi-03b", Q, O, "9", crowd(9))


def two_lines(sales, returns):
    def draw(p):
        p.line((120, 60), (120, 520), (880, 520))
        for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun")):
            p.text(180 + i * 130, 555, m, 26, anchor="mm")
        for values, color in ((sales, BLUE), (returns, AMBER)):
            pts = [(180 + i * 130, 520 - v * 44) for i, v in enumerate(values)]
            p.line(*pts, fill=color, width=6)
            for x, y in pts:
                p.dot(x, y, 10, color)
        for x, name, color in ((300, "Sales", BLUE), (560, "Returns", AMBER)):
            p.box(x, 605, x + 30, 627, fill=color, line=color)
            p.text(x + 42, 616, name, 24)
    return draw


Q = "In which month are sales above returns for the first time?"
O = ["Feb", "Mar", "Apr", "May"]
hard("hi-04a", Q, O, "Apr", two_lines((1, 3, 4, 7, 6, 9), (5, 6, 7, 5, 4, 3)))
hard("hi-04b", Q, O, "Mar", two_lines((1, 3, 7, 6, 8, 9), (5, 6, 5, 4, 5, 3)))


def ruler(start, end):
    def draw(p):
        p.box(90, 340, 870, 460, fill="#fef3c7")
        for mm in range(0, 25):
            x = 120 + mm * 30
            p.line((x, 340), (x, 385 if mm % 2 == 0 else 362), width=3)
            if mm % 2 == 0:
                p.text(x, 415, str(mm // 2), 26, anchor="mm")
        p.box(120 + start * 60, 260, 120 + end * 60, 330, fill=BLUE, line=BLUE)
        p.text(480, 510, "centimeters", 26, anchor="mm")
    return draw


Q = "How long is the blue bar?"
O = ["5 cm", "6 cm", "8 cm", "9 cm"]
hard("hi-05a", Q, O, "5 cm", ruler(3, 8))
hard("hi-05b", Q, O, "6 cm", ruler(3, 9))

Q = "Which order costs the most in total?"
O = ["Order 1", "Order 2", "Order 3"]
hard("hi-06a", Q, O, "Order 2", table([("Order", "Pieces", "Price each"), ("Order 1", "2", "$30"),
                                       ("Order 2", "9", "$8"), ("Order 3", "12", "$5")], "Orders"))
hard("hi-06b", Q, O, "Order 3", table([("Order", "Pieces", "Price each"), ("Order 1", "2", "$30"),
                                       ("Order 2", "9", "$6"), ("Order 3", "13", "$5")], "Orders"))


def town(places):
    def draw(p):
        for i in range(5):
            p.line((240 + i * 120, 60), (240 + i * 120, 540), fill=GRAY, width=8)
            p.line((240, 60 + i * 120), (720, 60 + i * 120), fill=GRAY, width=8)
        star(p, 360, 420, 30, RED)
        for name, x, y in places:
            p.dot(240 + x * 120, 60 + y * 120, 16, BLUE)
            p.text(240 + x * 120 + 22, 60 + y * 120 - 26, name, 26, bold=True)
        p.line((850, 200), (850, 110), width=6)
        p.poly([(850, 80), (832, 116), (868, 116)], INK)
        p.text(850, 225, "N", 30, bold=True, anchor="mm")
        p.text(480, 600, "The gray lines are streets. The space between two is one block.", 24, anchor="mm")
    return draw


Q = "Start at the red star. Walk two blocks north, then one block east. Where are you?"
O = ["Bank", "Cafe", "School"]
hard("hi-07a", Q, O, "Cafe", town((("Bank", 0, 1), ("Cafe", 2, 1), ("School", 3, 2))))
hard("hi-07b", Q, O, "School", town((("Bank", 3, 2), ("Cafe", 0, 1), ("School", 2, 1))))


def turned(same):
    """A model shape and three choices: one is only turned, the others are mirrored too."""
    cells = ((0, 0), (0, 1), (0, 2), (1, 2), (1, 3))

    def place(p, cx, cy, quarter, mirror, color):
        pts = [((-x if mirror else x), y) for x, y in cells]
        for _ in range(quarter):
            pts = [(-y, x) for x, y in pts]
        mx = (min(x for x, _ in pts) + max(x for x, _ in pts) + 1) / 2
        my = (min(y for _, y in pts) + max(y for _, y in pts) + 1) / 2
        for x, y in pts:
            x0, y0 = cx + (x - mx) * 44, cy + (y - my) * 44
            p.box(x0, y0, x0 + 44, y0 + 44, fill=color, line="white", width=2)

    def draw(p):
        place(p, 480, 150, 0, False, BLUE)
        p.line((120, 290), (840, 290), fill=GRAY, width=2)
        for i, quarter in enumerate((1, 2, 3)):
            place(p, 230 + i * 250, 420, quarter, "ABC"[i] != same, INK)
            p.text(230 + i * 250, 570, "ABC"[i], 36, bold=True, anchor="mm")
    return draw


Q = "Which black shape is the blue shape turned around, and not a mirror image of it?"
hard("hi-08a", Q, ["A", "B", "C"], "C", turned("C"))
hard("hi-08b", Q, ["A", "B", "C"], "A", turned("A"))


def cards(order):
    spots = {"red": (250, 120), "blue": (360, 190), "green": (300, 260), "yellow": (420, 110)}
    colors = {"red": RED, "blue": BLUE, "green": GREEN, "yellow": AMBER}

    def draw(p):
        for name in order:
            x, y = spots[name]
            p.box(x, y, x + 260, y + 270, fill=colors[name], line="white", width=5)
    return draw


Q = "Four cards lie in a pile. Which card is at the very bottom?"
O = ["red", "blue", "green", "yellow"]
hard("hi-09a", Q, O, "blue", cards(("blue", "yellow", "red", "green")))
hard("hi-09b", Q, O, "yellow", cards(("yellow", "blue", "red", "green")))


def pie(parts):
    def draw(p):
        at = -90.0
        for i, (name, share, color) in enumerate(parts):
            box = [(v * 2) for v in (90, 90, 550, 550)]
            p.d.pieslice(box, at, at + share * 3.6, fill=color, outline="white", width=6)
            at += share * 3.6
        for i, (name, _, color) in enumerate(sorted(parts)):
            p.box(640, 180 + i * 75, 680, 220 + i * 75, fill=color, line=color)
            p.text(700, 200 + i * 75, name, 28)
    return draw


Q = "Which cost is the second largest?"
O = ["Food", "Rent", "Travel", "Phone"]
hard("hi-10a", Q, O, "Travel", pie((("Food", 20, GREEN), ("Rent", 40, BLUE), ("Phone", 10, PURPLE), ("Travel", 30, AMBER))))
hard("hi-10b", Q, O, "Food", pie((("Food", 28, BLUE), ("Rent", 42, AMBER), ("Phone", 12, GREEN), ("Travel", 18, PURPLE))))


def rooms(busy):
    def draw(p):
        for h in range(9, 15):
            x = 230 + (h - 9) * 130
            p.text(x, 90, f"{h}:00", 24, anchor="mm")
            p.line((x, 115), (x, 520), fill=GRAY, width=2)
        for i, (name, blocks) in enumerate(busy):
            y = 140 + i * 130
            p.text(40, y + 45, name, 28, bold=True)
            for a, b in blocks:
                p.box(230 + (a - 9) * 130, y, 230 + (b - 9) * 130, y + 90, fill=BLUE, line="white")
        p.text(230, 570, "Blue means the room is taken.", 24)
    return draw


Q = "Which room is free for the whole time from 11:00 to 13:00?"
O = ["Oak", "Pine", "Elm"]
hard("hi-11a", Q, O, "Pine", rooms((("Oak", ((9, 10), (12, 14))), ("Pine", ((9, 11), (13, 14))), ("Elm", ((10, 12),)))))
hard("hi-11b", Q, O, "Elm", rooms((("Oak", ((9, 11.5),)), ("Pine", ((9, 10), (12.5, 14))), ("Elm", ((9.5, 11), (13, 14))))))


def flow(first, heavy, fragile, rest):
    def draw(p):
        def step(x, y, s, fill):
            p.box(x - 130, y - 40, x + 130, y + 40, fill=fill)
            p.text(x, y, s, 24, anchor="mm")

        def arrow(x0, y0, x1, y1, word):
            p.line((x0, y0), (x1, y1), width=4)
            a = math.atan2(y1 - y0, x1 - x0)
            p.poly([(x1, y1)] + [(x1 - 20 * math.cos(a + s), y1 - 20 * math.sin(a + s)) for s in (0.4, -0.4)], INK)
            p.text((x0 + x1) / 2 + 14, (y0 + y1) / 2 - 18, word, 24, bold=True)

        step(300, 90, first, "#dbeafe")
        step(300, 300, "Is it fragile?", "#dbeafe")
        arrow(430, 90, 620, 90, "yes")
        arrow(300, 130, 300, 260, "no")
        arrow(430, 300, 620, 300, "yes")
        arrow(300, 340, 300, 470, "no")
        for x, y, s in ((750, 90, heavy), (750, 300, fragile), (300, 510, rest)):
            step(x, y, s, "#dcfce7")
    return draw


Q = "A parcel weighs 8 kg and is fragile. Which desk does it go to?"
O = ["Desk 1", "Desk 2", "Desk 3"]
hard("hi-12a", Q, O, "Desk 2", flow("Over 10 kg?", "Desk 1", "Desk 2", "Desk 3"))
hard("hi-12b", Q, O, "Desk 3", flow("Over 5 kg?", "Desk 3", "Desk 1", "Desk 2"))

# --- harder sounds: each needs counting, remembering or listening through noise.
# These come last, so the random numbers of everything above stay the same.
AH = "sound-hard"
O = ["knock", "whistle", "bell"]
Q = "Rain is falling the whole time. Which sound comes second?"
three = lambda a, b, c: place(7, (0.1, rain(6.8)), (0.6, a), (2.7, b), (4.8, c))
sound("ah-01a", Q, O, "bell", three(whistle(), bell(), knocks()), AH)
sound("ah-01b", Q, O, "whistle", three(bell(), whistle(), knocks()), AH)
Q = "You hear claps and a bell. How many claps are there? Do not count the bell."
O = ["three", "four", "five"]
mixed = lambda claps, bells: place(6, *[(at, 1.4 * clap()) for at in claps], *[(at, 0.7 * bell(0.9)) for at in bells])
sound("ah-02a", Q, O, "five", mixed((0.3, 1.0, 2.6, 3.3, 5.2), (1.5, 3.9)), AH)
sound("ah-02b", Q, O, "three", mixed((0.3, 2.6, 5.2), (0.8, 1.6, 3.2, 4.0)), AH)
Q = "Which sound comes right after the second bell?"
O = ["knock", "whistle", "clap"]
chain = lambda *xs: place(1.3 * len(xs) + 0.6, *[(0.2 + 1.3 * i, x) for i, x in enumerate(xs)])
ring = lambda: bell(1.0)
sound("ah-03a", Q, O, "knock", chain(ring(), whistle(), clap(), ring(), knocks(), whistle()), AH)
sound("ah-03b", Q, O, "clap", chain(ring(), knocks(), whistle(), ring(), clap(), knocks()), AH)
Q = "A short tune plays, then a pause, then a second tune. Is the second tune the first one played backwards, or the first one again?"
O = ["backwards", "again"]
A = [262, 294, 392, 330, 523]
sound("ah-04a", Q, O, "backwards", pair(A, A[::-1]), AH)
sound("ah-04b", Q, O, "again", pair(A, A), AH)
Q = "Three notes play, one after another. Which one is the highest?"
O = ["the first", "the second", "the third"]
notes = lambda *f: place(4, *[(0.2 + 1.2 * i, pluck(x, 0.9)) for i, x in enumerate(f)])
sound("ah-05a", Q, O, "the first", notes(494, 440, 466), AH)
sound("ah-05b", Q, O, "the third", notes(440, 415, 466), AH)

# --- harder clips: follow, count or compare. Every step is shown for 0.6 s or more
VH = "video-hard"
SLOTS = (130, 320, 510)


def cups(start, swaps):
    """The ball goes under one of three cups, then two cups at a time change places."""
    where, order = [0, 1, 2], []
    for a, b in swaps:
        order.append((where.index(a), where.index(b)))
        i, j = order[-1]
        where[i], where[j] = where[j], where[i]
    final = where[start]

    def draw(p, s):
        xs, up = list(SLOTS), [0, 0, 0]
        lift = 90 * max(0, 1 - max(0, s - 1.2) / 0.6)
        for k, (i, j) in enumerate(order):
            u = min(max((s - 2.2 - 1.8 * k) / 1.5, 0), 1)
            up[i] += 170 * math.sin(math.pi * u)  # one cup passes over the other
            xs[i], xs[j] = xs[i] + (xs[j] - xs[i]) * u, xs[j] + (xs[i] - xs[j]) * u
        if lift > 0:
            p.dot(SLOTS[start], 345, 28, RED)
        for i, x in enumerate(xs):
            y = 380 - up[i] - (lift if i == start else 0)
            p.poly([(x - 60, y), (x + 60, y), (x + 42, y - 120), (x - 42, y - 120)], BLUE)
        p.line((40, 382), (600, 382), fill=GRAY)
    return final, draw


Q = "A red ball goes under one of three cups. Then the cups change places. Where is the ball at the end?"
O = ["left", "middle", "right"]
for name, start, swaps in (("vh-01a", 2, [(1, 2), (0, 2), (0, 1)]), ("vh-01b", 1, [(0, 2), (1, 2), (0, 1)])):
    final, draw = cups(start, swaps)
    clip(name, VH, Q, O, O[final], draw, sec=8)


def bounces(n, sec=6):
    def draw(p, s):
        u = s / sec * n
        x = 60 + 500 * abs(math.sin(math.pi * u))
        p.box(560, 60, 580, 420, fill=INK)
        p.dot(min(x, 530), 160, 30, RED)
        p.box(80 + 380 * (s / sec), 320, 160 + 380 * (s / sec), 400, fill=BLUE, line=BLUE)
    return draw


Q = "How many times does the red ball touch the black wall?"
O = ["three", "four", "five"]
clip("vh-02a", VH, Q, O, "four", bounces(4), sec=6)
clip("vh-02b", VH, Q, O, "three", bounces(3), sec=6)
COLORS = {"red": RED, "blue": BLUE, "green": "#16a34a", "yellow": "#facc15"}
Q = "Four colors fill the screen, one after another. Which color comes third?"
parade = lambda order: lambda p, s: p.box(0, 0, W, H, fill=COLORS[order[min(int(s), 3)]], line=None, width=0)
clip("vh-03a", VH, Q, list(COLORS), "blue", parade(["green", "red", "blue", "yellow"]))
clip("vh-03b", VH, Q, list(COLORS), "green", parade(["yellow", "blue", "green", "red"]))


def basket(moves):
    """Balls enter the box from the left (1) or leave it to the right (-1), one at a time."""
    def draw(p, s):
        k = int(s / 1.1)
        u = min((s - 1.1 * k) / 0.9, 1)
        if k < len(moves):
            p.dot((-30 + 320 * u) if moves[k] > 0 else (350 + 330 * u), 250, 26, RED)
        p.box(220, 140, 420, 360, fill="#b45309")
    return draw


Q = "The box is empty at the start. Red balls go in from the left and come out on the right. How many balls are in the box at the end?"
O = ["one", "two", "three"]
clip("vh-04a", VH, Q, O, "two", basket([1, 1, -1, 1]), sec=5)
clip("vh-04b", VH, Q, O, "one", basket([1, 1, -1, 1, -1]), sec=6)


def race(speeds):
    def draw(p, s):
        p.line((560, 40), (560, 440), width=6)
        for y, (name, v) in zip((110, 240, 370), speeds.items()):
            p.dot(60 + min(v * s, 500), y, 28, COLORS[name])
    return draw


Q = "Three balls roll to the black line. Which one reaches it last?"
O = ["red", "blue", "green"]
clip("vh-05a", VH, Q, O, "blue", race({"red": 150, "blue": 100, "green": 200}), sec=6)
clip("vh-05b", VH, Q, O, "red", race({"red": 100, "blue": 200, "green": 150}), sec=6)

# --- invoices as pictures. The answers go to invoices.json, in the form of typed-extract
invoices = []


def invoice(id, number, due, total, *, order=None, issued="4 March 2027", note=None, rows=(("Paper", "12.00"), ("Ink", "30.00")), gold):
    p = Page(900, 1100)
    p.text(70, 90, "BRIGHT OFFICE LTD", 34, bold=True)
    p.text(70, 135, "12 Mill Lane, Leeds", 22, fill="#475569")
    p.text(830, 90, "INVOICE", 40, bold=True, anchor="rm")
    y = 210
    for name, value in (("Invoice no.", number), ("Order no.", order), ("Issued", issued), ("Payment due", due)):
        if value:
            p.text(70, y, name, 24, fill="#475569")
            p.text(300, y, value, 24, bold=True)
            y += 44
    p.line((70, 420), (830, 420), width=2)
    for i, (name, price) in enumerate(rows):
        p.text(70, 470 + i * 50, name, 24)
        p.text(830, 470 + i * 50, price, 24, anchor="rm")
    p.line((70, 700), (830, 700), width=2)
    for i, (name, value) in enumerate(total):
        p.text(440, 745 + i * 50, name, 26, bold=name == "Total due")
        p.text(830, 745 + i * 50, value, 26, bold=name == "Total due", anchor="rm")
    for i, line in enumerate((note or "").split("\n")):
        p.text(70, 980 + i * 36, line, 22)
    p.small().save(OUT / f"{id}.png")
    invoices.append(dict(id=id, file=f"{id}.png", gold=dict(zip(("invoice_number", "due_date", "total_due"), gold))))


full = lambda sub, tax, total: (("Subtotal", sub), ("Tax", tax), ("Total due", total))
invoice("ip-01", "BO-0412", "18 March 2027", full("42.00", "8.40", "USD 50.40"), gold=("BO-0412", "2027-03-18", 50.4))
invoice("ip-02", "00731", "2 April 2027", full("120.00", "24.00", "USD 144.00"), order="99120", rows=(("Desk lamp", "80.00"), ("Shelf", "40.00")), gold=("00731", "2027-04-02", 144))
invoice("ip-03", "BO-0533", None, full("42.00", "8.40", "USD 50.40"), order="A-7781", gold=("BO-0533", None, 50.4))
invoice("ip-04", None, "9 May 2027", full("15.00", "3.00", "USD 18.00"), order="A-7790", rows=(("Pens", "15.00"),), gold=(None, "2027-05-09", 18))
invoice("ip-05", "BO-0608", "21 April 2027", (("Subtotal", "310.00"), ("Tax", "62.00")), rows=(("Office chair", "310.00"),), note="The total will be confirmed in a separate letter.", gold=("BO-0608", "2027-04-21", None))
invoice("ip-06", "BO-0619", "30 April 2027", full("1,240.00", "248.00", "USD 1,488.00"), rows=(("Table", "940.00"), ("Two chairs", "300.00")), note="The payment date above has changed.\nPlease pay by 14 May 2027 instead.", gold=("BO-0619", "2027-05-14", 1488))
(OUT / "invoices.json").write_text(json.dumps(invoices, indent=1))

for job in jobs:
    job.result()  # a clip that failed must stop the script
(OUT / "items.json").write_text(json.dumps(items, indent=1))
print(len(items), "items")
