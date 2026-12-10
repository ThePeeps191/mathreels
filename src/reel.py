"""
"nobody notices the last time" — math reel renderer.

Two graphs draw together: the two halves of the heart equation, repeated every 2 units.

    pink:  y = |u|^(2/3) + sqrt(1 - u^2) + e
    cyan:  y = |u|^(2/3) - sqrt(1 - u^2) - e        u = x - 2*round(x/2),  e = max(0, x-1)/24

Heart 1 closes completely. Every heart after it opens wider. The thread between the two tips
stretches until it snaps on the band dropout, and the five "anymore" echoes put the hearts out,
newest first, so the one whole heart is the last to go.

Usage:
  .venv/bin/python src/reel.py --stills 0.5,2.55,7.4,14.6,18.1,20.6,21.2,23.0
  .venv/bin/python src/reel.py --render
"""
import argparse, math, os, subprocess
import numpy as np
import skia
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = lambda *p: os.path.join(ROOT, *p)

# ───────────────────────── format / timing (clip seconds) ─────────────────────────
W, H, FPS = 1080, 1920, 30
DUR = 26.2
T_JOIN = [-0.45, 2.5, 7.3, 10.8, 14.5, 18.05]    # where hearts join, on the music (first frame already moving)
T_DROP = 20.50                                    # band cuts out on "-more"
T_ECHO = [20.95, 21.56, 22.16, 22.74, 23.32]      # "anymore" echoes
T_DIE = {4: T_ECHO[0], 3: T_ECHO[1], 2: T_ECHO[2], 1: T_ECHO[3], 0: 24.55}   # right to left; the whole one last
T_PUSH = (22.58, 23.72)                           # camera arrives back at the first heart
# after the pull-back the camera stays centred on the hearts still alive, walking back to the first
_KT = [T_DROP, 21.40, 21.98, 22.56, 23.12, 23.74, DUR + 1]
END_CX = PchipInterpolator(_KT, [4, 4, 3, 2, 1, 0, 0])
END_LSX = PchipInterpolator(_KT, [math.log(v) for v in (92, 92, 113, 149, 216, 322, 334)])
T_FADE = (25.55, 26.15)

# on-screen lines: (in, out, fade-out seconds, text)
LINES = [
    (0.00, 3.40, 0.5, "we used to fit."),
    (7.45, 11.40, 0.5, "then the space grew."),
    (15.70, T_DROP - 0.04, 0.16, "i kept holding on."),
    (22.55, DUR, 0.5, "nobody notices the last time."),
]

# ───────────────────────── palette ─────────────────────────
BG = (4, 5, 13)
PINK, PINK_GLOW = (255, 76, 190), (255, 34, 165)
CYAN, CYAN_GLOW = (72, 214, 255), (28, 156, 255)
GRID = (96, 104, 205)
INK = (212, 220, 255)
GOLD = (255, 196, 120)

# ───────────────────────── the math ─────────────────────────
def u_of(x):
    return x - 2.0 * np.round(x / 2.0)


def eps(x):
    return np.maximum(0.0, np.asarray(x, dtype=float) - 1.0) / 18.0


def f_top(x):
    u = u_of(x)
    return np.abs(u) ** (2 / 3) + np.sqrt(np.clip(1 - u * u, 0, 1)) + eps(x)


def f_bot(x):
    u = u_of(x)
    return np.abs(u) ** (2 / 3) - np.sqrt(np.clip(1 - u * u, 0, 1)) - eps(x)


def heart_samples(k):
    """x samples for heart k (x in [2k-1, 2k+1]), dense at the vertical sides and the centre cusp."""
    u = np.sin(np.linspace(-math.pi / 2, math.pi / 2, 721))
    extra = np.array([1e-5, 1e-4, 5e-4, 1.5e-3, 3e-3, 6e-3, 1e-2])
    u = np.unique(np.concatenate([u, extra, -extra, [0.0]]))
    return 2 * k + u


HX = [heart_samples(k) for k in range(6)]
HT = [f_top(x) for x in HX]
HB = [f_bot(x) for x in HX]
Y_MID = 0.375                     # visual centre of a heart in world units

# ───────────────────────── projection ─────────────────────────
SXB, SYB = 300.0, 266.0           # px per unit while drawing (a heart is 600 px wide)
CY0 = 0.50                        # world y at screen row 960
Y_JOIN = 960 - (1.0 - CY0) * SYB  # screen row of the joins (world y = 1)

# ───────────────────────── time → x(t) ─────────────────────────
def build_time_map():
    xs = np.concatenate([HX[0]] + [h[1:] for h in HX[1:]])
    top, bot = f_top(xs), f_bot(xs)
    dx = np.diff(xs) * SXB
    ds = 0.5 * (np.hypot(dx, np.diff(top) * SYB) + np.hypot(dx, np.diff(bot) * SYB))
    s = np.concatenate([[0], np.cumsum(ds)])
    key_x = [-1, 1, 3, 5, 7, 9, 9.55]
    key_t = T_JOIN + [T_DROP]
    key_s = [float(np.interp(x, xs, s)) for x in key_x]
    v_join = [None, 210, 190, 185, 175, 105]      # px/s while passing each join (they linger there)
    L0 = 90.0
    tt = np.full_like(s, key_t[0])
    for j in range(6):
        idx = np.where((s >= key_s[j] - 1e-9) & (s <= key_s[j + 1] + 1e-9))[0]
        smid = (s[idx][1:] + s[idx][:-1]) / 2
        seg = np.diff(s[idx])
        slow, weight = np.zeros_like(smid), np.zeros_like(smid)
        for side in (j, j + 1):
            if side >= 6 or v_join[side] is None:
                continue
            b = np.exp(-((smid - key_s[side]) / L0) ** 2)
            weight += b
            slow += b / v_join[side]
        w = np.clip(weight, 0, 1)
        slow = np.where(weight > 1, slow / np.maximum(weight, 1e-9), slow)
        T = key_t[j + 1] - key_t[j]
        free = float(((1 - w) * seg).sum())
        used = float((slow * seg).sum())
        if used > T - free / 1400:
            slow, used = slow * ((T - free / 900) / used), T - free / 900
        v_mid = free / (T - used)
        tt[idx[1:]] = key_t[j] + np.cumsum((slow + (1 - w) / v_mid) * seg)
        tt[idx[-1]] = key_t[j + 1]
    last = int(np.searchsorted(s, key_s[-1] + 1e-9, side="right")) - 1      # last sample that has a time
    assert np.all(np.diff(tt[: last + 1]) >= 0), "time map must be monotonic"
    return xs, s, tt, last


XS, SS, TT, I_DROP = build_time_map()


def tip_x(t):
    if t >= T_DROP:
        return 9.55
    return float(np.interp(t, TT[: I_DROP + 1], XS[: I_DROP + 1]))


# camera path: rest on the heart being drawn, glide to the join as the tips get there
_CT = np.arange(-1.0, T_DROP + 1.5, 1 / 120)


def _cam_raw(t):
    x = tip_x(min(max(t, T_JOIN[0]), T_DROP - 0.001))
    c = 2 * math.floor((x + 1) / 2)
    u = x - c
    if c <= 0:
        return c + 0.35 * u - 0.15 * u * u + 0.5 * u ** 3
    return c + 0.2 * u - 0.3 * u * u + 0.8 * u ** 3


_CX = np.array([_cam_raw(t) for t in _CT])
_CX = gaussian_filter1d(_CX, 0.26 * 120)


def cam_x(t):
    return float(np.interp(min(t, T_DROP) - 0.22, _CT, _CX))


def cam_zoom(t):
    back = 0.0
    for k in range(1, 6):
        back = max(back, (0.17 if k == 1 else 0.11) * math.exp(-((t - T_JOIN[k] - 0.35) / 0.65) ** 2))
    stretch = 0.10 * smooth(16.6, 20.2, t)
    return (1 - back) * (1 - stretch) * (1 + 0.006 * math.sin(t * 2.1))


# ───────────────────────── audio-driven energy ─────────────────────────
def build_energy():
    import librosa
    y, sr = librosa.load(A("assets", "clip.wav"), sr=22050, mono=True)
    yp = librosa.effects.percussive(y)
    hop = 256
    pe = librosa.onset.onset_strength(y=yp, sr=sr, hop_length=hop)
    pt = librosa.times_like(pe, sr=sr, hop_length=hop)
    pe = pe / (np.percentile(pe, 99) + 1e-9)
    n = int(DUR * FPS) + 3
    fr = np.arange(n) / FPS
    raw = np.interp(fr, pt, np.clip(pe, 0, 1.4))
    env = np.zeros(n)
    decay = math.exp(-1 / (0.20 * FPS))
    for i in range(n):
        env[i] = max(raw[i], (env[i - 1] if i else 0) * decay)
    return env


# ───────────────────────── helpers ─────────────────────────
def mpl_font(name):
    import matplotlib
    return os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name)


def first_font(*paths):
    return next(p for p in paths if os.path.exists(p))



def clamp(v, a=0.0, b=1.0):
    return max(a, min(b, v))


def smooth(e0, e1, v):
    t = clamp((v - e0) / (e1 - e0))
    return t * t * (3 - 2 * t)


def ease_out(u, p=3):
    return 1 - (1 - clamp(u)) ** p


def lerp(a, b, k):
    return a + (b - a) * k


def mix(c1, c2, k):
    return tuple(c1[i] + (c2[i] - c1[i]) * k for i in range(3))


def c4(rgb, a=1.0):
    return skia.Color4f(clamp(rgb[0] / 255), clamp(rgb[1] / 255), clamp(rgb[2] / 255), clamp(a))


def col(rgb, a=1.0):
    return c4(rgb, a).toColor()


def paint(rgb, a, width=0.0, blur=0.0, add=False):
    p = skia.Paint(AntiAlias=True, Color4f=c4(rgb, a))
    if width > 0:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(width)
        p.setStrokeCap(skia.Paint.kRound_Cap)
        p.setStrokeJoin(skia.Paint.kRound_Join)
    if blur > 0:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    if add:
        p.setBlendMode(skia.BlendMode.kPlus)
    return p


def radial(cv, cx, cy, r, rgb, a, mid=0.35):
    if a <= 0.003:
        return
    sh = skia.GradientShader.MakeRadial(skia.Point(cx, cy), r, [col(rgb, a), col(rgb, a * mid), col(rgb, 0)],
                                        [0.0, 0.45, 1.0])
    cv.drawRect(skia.Rect.MakeLTRB(cx - r, cy - r, cx + r, cy + r),
                skia.Paint(Shader=sh, BlendMode=skia.BlendMode.kPlus))


def poly(px, py, close=False):
    p = skia.Path()
    p.addPoly([skia.Point(float(a), float(b)) for a, b in zip(px, py)], close)
    return p


def mini_heart(s):
    p = skia.Path()
    p.moveTo(0, 0.42 * s)
    p.cubicTo(-0.62 * s, 0.02 * s, -0.42 * s, -0.52 * s, 0, -0.18 * s)
    p.cubicTo(0.42 * s, -0.52 * s, 0.62 * s, 0.02 * s, 0, 0.42 * s)
    p.close()
    return p


def tex_image(tex, px_size):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    dpi = 300
    fig = Figure(figsize=(12, 2.5), dpi=dpi)
    FigureCanvasAgg(fig)
    fig.patch.set_alpha(0)
    fig.text(0.02, 0.5, tex, fontsize=px_size * 72 / dpi, color="white", va="center")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba()).copy()
    ys, xs = np.nonzero(buf[..., 3] > 0)
    pad = 6
    buf = buf[max(0, ys.min() - pad): ys.max() + pad, max(0, xs.min() - pad): xs.max() + pad]
    buf[..., :3] = 255
    return skia.Image.fromarray(np.ascontiguousarray(buf), colorType=skia.kRGBA_8888_ColorType,
                                alphaType=skia.kUnpremul_AlphaType)


def draw_tex(cv, img, x, y, rgb, a, scale=1.0):
    if a <= 0.01:
        return
    rect = skia.Rect.MakeXYWH(x, y, img.width() * scale, img.height() * scale)
    samp = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
    tint = skia.ColorFilters.Blend(col(rgb), skia.BlendMode.kSrcIn)
    sh = skia.Paint(ColorFilter=skia.ColorFilters.Blend(col((0, 0, 0)), skia.BlendMode.kSrcIn),
                    ImageFilter=skia.ImageFilters.Blur(8, 8))
    sh.setAlphaf(clamp(a * 0.9))
    cv.drawImageRect(img, rect, samp, sh)
    g = skia.Paint(ColorFilter=tint, ImageFilter=skia.ImageFilters.Blur(8, 8), BlendMode=skia.BlendMode.kPlus)
    g.setAlphaf(clamp(a * 0.55))
    cv.drawImageRect(img, rect, samp, g)
    p = skia.Paint(ColorFilter=tint)
    p.setAlphaf(clamp(a))
    cv.drawImageRect(img, rect, samp, p)


# the room they are in: warm when they fit, colder as they drift, black-blue when it ends
MOOD = [
    (0.0, (190, 60, 110), (220, 100, 70), 1.05),
    (2.6, (220, 70, 130), (255, 140, 80), 1.30),
    (7.3, (140, 60, 180), (230, 60, 140), 1.05),
    (10.8, (70, 60, 200), (170, 50, 180), 0.95),
    (14.5, (40, 60, 180), (120, 40, 170), 0.90),
    (18.1, (50, 40, 160), (190, 30, 110), 1.05),
    (20.45, (60, 30, 150), (210, 30, 100), 1.10),
    (20.75, (16, 34, 80), (20, 24, 62), 0.75),
    (23.3, (18, 36, 84), (34, 24, 70), 0.70),
    (25.6, (10, 14, 40), (14, 10, 34), 0.5),
]


def mood(t):
    for (t0, a0, b0, s0), (t1, a1, b1, s1) in zip(MOOD, MOOD[1:]):
        if t <= t1:
            k = smooth(t0, t1, t)
            return mix(a0, a1, k), mix(b0, b1, k), lerp(s0, s1, k)
    return MOOD[-1][1], MOOD[-1][2], MOOD[-1][3]


PANIC = [17.0, 18.05, 18.9, 19.55, 20.0, 20.32]     # their pulse quickens before it breaks


def heartbeat(t):
    if t >= T_DROP:
        return 0.0
    return sum(math.exp(-((t - b) / 0.075) ** 2) + 0.6 * math.exp(-((t - b - 0.17) / 0.07) ** 2) for b in PANIC)


JOIN_STRENGTH = [0, 1.0, 0.36, 0.28, 0.20, 0.14]
JOIN_HEARTS = [0, 36, 0, 0, 0, 0]


# ───────────────────────── the scene ─────────────────────────
class Scene:
    def __init__(self):
        self.env = build_energy()
        tf_i = skia.Typeface.MakeFromFile(first_font("/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
                                                     mpl_font("DejaVuSerif-Italic.ttf")))
        tf_s = skia.Typeface.MakeFromFile(mpl_font("STIXGeneralItalic.ttf"))
        self.tick_font = skia.Font(tf_s, 29)
        self.line_font = skia.Font(tf_i, 68)
        self.line_font.setSubpixel(True)
        self.lbl_top = tex_image(r"$y=|u|^{2/3}+\sqrt{1-u^2}+\varepsilon$", 46)
        self.lbl_bot = tex_image(r"$y=|u|^{2/3}-\sqrt{1-u^2}-\varepsilon$", 46)
        self.lbl_def = tex_image(r"$u=x-2\,\mathrm{round}(x/2)\qquad\varepsilon=\max(0,\,x-1)\,/\,18$", 34)

        rng = np.random.default_rng(11)
        self.bokeh = [dict(x=rng.uniform(0, W), y=rng.uniform(0, H), r=rng.uniform(14, 80),
                           a=rng.uniform(0.045, 0.14), vx=rng.uniform(-9, 9), vy=rng.uniform(-30, -8),
                           ph=rng.uniform(0, 6.28), z=rng.uniform(0.12, 0.5), warm=rng.uniform())
                      for _ in range(30)]
        self.stars = [dict(x=rng.uniform(0, W), y=rng.uniform(0, H), r=rng.uniform(0.7, 2.0),
                           a=rng.uniform(0.10, 0.42), w=rng.uniform(0.7, 2.6), ph=rng.uniform(0, 6.28))
                      for _ in range(170)]
        # sparks shed by the two tips
        rate = 60
        self.sparks = []
        for i in range(int(T_DROP * rate)):
            tb = i / rate
            x = tip_x(tb)
            for which, y in ((0, float(f_top(x))), (1, float(f_bot(x)))):
                ang, sp = rng.uniform(0, 6.283), rng.uniform(12, 90)
                self.sparks.append((tb, x, y, math.cos(ang) * sp, math.sin(ang) * sp - 14,
                                    rng.uniform(0.35, 1.3), rng.uniform(1.3, 3.8), which))
        self.spark_t = np.array([s[0] for s in self.sparks])
        # little hearts released at each join — plenty at first, then none
        self.join_hearts = []
        for k in range(6):
            self.join_hearts.append([dict(dx=rng.uniform(-1, 1) * 270, up=rng.uniform(60, 330), s=rng.uniform(11, 34),
                                          d=rng.uniform(0, 0.3), life=rng.uniform(1.1, 2.3), rot=rng.uniform(-35, 35),
                                          c=rng.uniform(), down=rng.uniform() < 0.28)
                                     for _ in range(JOIN_HEARTS[k])])
        # dust each heart turns into when its echo takes it
        self.dust = []
        for k in range(5):
            for _ in range(520 if k == 0 else 260):
                i = int(rng.integers(0, len(HX[k])))
                top = rng.uniform() < 0.5
                y = HT[k][i] if top else HB[k][i]
                self.dust.append((k, float(HX[k][i] - 2 * k), float(y - Y_MID), top, rng.uniform(-55, 55),
                                  rng.uniform(-170, -25), rng.uniform(0, 0.22), rng.uniform(0.6, 1.5),
                                  rng.uniform(1.2, 3.9)))

    # ── camera: world x at screen centre, screen row of the heart centres, scales ──
    def view(self, t):
        z = cam_zoom(min(t, T_DROP))
        cx, sx, sy = cam_x(t), SXB * z, SYB * z
        row = 960 - (Y_MID - CY0) * sy
        if t > T_DROP:
            u = clamp((t - T_DROP - 0.02) / 0.85)
            p = u * u * u * (u * (6 * u - 15) + 10)          # one smooth ease, no kink
            end_sx, end_cx = math.exp(float(END_LSX(t))), float(END_CX(t))
            near = clamp((math.log(end_sx) - math.log(92)) / (math.log(322) - math.log(92)))
            wl, wr = cx - 540 / sx, cx + 540 / sx
            width = math.exp(lerp(math.log(wr - wl), math.log(W / end_sx), p))
            ratio = sy / (W / (wr - wl))
            cx = lerp((wl + wr) / 2, end_cx, p)
            sx = W / width
            sy = sx * lerp(ratio, lerp(1.02, 0.90, near), p)
            row = lerp(row, lerp(930.0, 975.0, near), p)
        return cx, row, sx, sy

    def place(self, k, t):
        cx, row, sx, sy = self.view(t)
        return 540 + (2 * k - cx) * sx, row, sx, sy, clamp(sx / 260.0, 0.46, 1.0), 1.0

    def tips_xy(self, t):
        """Screen position of the two tips (pink, cyan)."""
        x = tip_x(t)
        k = min(5, int(math.floor((x + 1) / 2)))
        ox, oy, sx, sy, _, _ = self.place(k, t)
        px = ox + (x - 2 * k) * sx
        return (px, oy - (float(f_top(x)) - Y_MID) * sy), (px, oy - (float(f_bot(x)) - Y_MID) * sy)

    def frame(self, cv, t):
        fi = min(len(self.env) - 1, max(0, int(round(t * FPS))))
        beat = float(self.env[fi]) if t < T_DROP + 0.05 else 0.0
        P, C = self.tips_xy(t)
        gap = C[1] - P[1]
        after = smooth(T_DROP, T_DROP + 0.45, t)

        cv.clear(skia.Color(*BG))
        self.background(cv, t, beat, P, C, after)
        cv.save()
        hb = heartbeat(t)
        punch = 1 + 0.012 * max(0.0, beat - 0.45) + 0.016 * hb
        shake = 7.0 * smooth(18.9, 20.45, t) if t < T_DROP else 0.0
        cv.translate(540 + shake * math.sin(t * 73), 960 + 0.6 * shake * math.cos(t * 59))
        cv.scale(punch, punch)
        cv.translate(-540, -960)
        self.grid(cv, t, (1 - 0.82 * after) * (0.85 + 0.15 * beat) * (1 - smooth(T_PUSH[0], T_PUSH[1], t)))
        if t > T_PUSH[0]:
            ox, oy, sx, sy, _, _ = self.place(0, t)
            glow = smooth(T_PUSH[0], T_PUSH[1], t) * (1 - smooth(T_DIE[0], T_DIE[0] + 0.9, t))
            beat2 = math.exp(-((t - T_ECHO[4] - 0.06) / 0.10) ** 2) + 0.7 * math.exp(-((t - T_ECHO[4] - 0.34) / 0.10) ** 2)
            radial(cv, ox, oy, 1.9 * sx + 40 * beat2, (200, 70, 150), (0.19 + 0.08 * beat2) * glow)
        self.hearts(cv, t, beat)
        self.thread(cv, t, P, C, beat)
        self.joins(cv, t)
        self.draw_sparks(cv, t)
        self.tips(cv, t, P, C, beat)
        self.draw_dust(cv, t)
        cv.restore()
        self.vignette(cv, beat)
        if t >= T_DROP:
            hb = 0.9 * math.exp(-(t - T_DROP) / 0.28)
        if hb > 0.01:
            sh = skia.GradientShader.MakeRadial(skia.Point(W / 2, H * 0.5), H * 0.62,
                                                [col((255, 30, 80), 0), col((255, 30, 80), 0.05 * hb),
                                                 col((255, 20, 70), 0.30 * min(1.0, hb))], [0.35, 0.65, 1.0])
            cv.drawRect(skia.Rect.MakeWH(W, H), skia.Paint(Shader=sh, BlendMode=skia.BlendMode.kPlus))

    def overlay(self, cv, t):
        """Text, drawn after bloom so it stays crisp."""
        P, C = self.tips_xy(t)
        self.labels(cv, t, P, C)
        self.story(cv, t)
        if t > T_FADE[0]:
            cv.drawRect(skia.Rect.MakeWH(W, H), paint((0, 0, 0), smooth(*T_FADE, t)))

    # ── layers ──
    def background(self, cv, t, beat, P, C, after):
        a, b, k = mood(t)
        radial(cv, W * (0.84 + 0.10 * math.sin(t * 0.33)), H * (0.22 + 0.06 * math.cos(t * 0.27)), 900, b,
               (0.17 + 0.05 * beat) * k)
        radial(cv, W * (0.12 + 0.09 * math.cos(t * 0.29)), H * (0.76 + 0.05 * math.sin(t * 0.21)), 940, a,
               (0.19 + 0.04 * beat) * k)
        radial(cv, W * 0.5 + 120 * math.sin(t * 0.5), 980, 760, mix(a, b, 0.5), (0.08 + 0.06 * beat) * k)
        radial(cv, P[0], P[1], 360, PINK_GLOW, (0.13 + 0.06 * beat) * (1 - after))
        radial(cv, C[0], C[1], 360, CYAN_GLOW, (0.11 + 0.05 * beat) * (1 - after))
        for o in self.bokeh:
            x = (o["x"] + o["vx"] * t - cam_x(t) * SXB * o["z"]) % (W + 220) - 110
            y = (o["y"] + o["vy"] * t) % (H + 220) - 110
            c = mix(mix(a, b, o["warm"]), (255, 255, 255), 0.25)
            al = o["a"] * (0.7 + 0.3 * math.sin(t * 0.9 + o["ph"])) * (1 + 0.55 * beat) * (1 - 0.45 * after)
            r = o["r"]
            cv.drawCircle(x, y, r, paint(c, al * 0.75, blur=r * 0.12, add=True))
            cv.drawCircle(x, y, r * 0.94, paint(c, al * 0.8, width=2.0, blur=1.5, add=True))
        for s in self.stars:
            al = s["a"] * (0.5 + 0.5 * math.sin(t * s["w"] + s["ph"]))
            cv.drawCircle((s["x"] - 6 * t) % W, (s["y"] - 5 * t) % H, s["r"], paint((235, 240, 255), al, add=True))

    def grid(self, cv, t, alpha):
        if alpha <= 0.01:
            return
        ox, oy, sx, sy, _, _ = self.place(0, t)
        cx = (540 - ox) / sx                         # world x at the screen centre
        Xs = lambda x: 540 + (x - cx) * sx
        Ys = lambda y: oy - (y - Y_MID) * sy
        top_y, bot_y = 560.0, 1560.0
        cv.saveLayer()
        for i in range(math.floor((cx - 540 / sx) * 2) - 1, math.ceil((cx + 540 / sx) * 2) + 2):
            x = Xs(i / 2)
            axis, major = i == 0, i % 2 == 0
            al = (0.62 if axis else 0.32 if major else 0.18) * alpha
            cv.drawLine(x, 0, x, H, paint(INK if axis else GRID, al, width=2.2 if axis else 1.5))
            if major and not axis and 40 < x < W - 40:
                cv.drawString(f"{i // 2}".replace("-", "−"), x + 8, Ys(0) + 32, self.tick_font,
                              paint(INK, 0.55 * alpha))
        for i in range(-6, 8):
            y = Ys(i / 2)
            axis, major = i == 0, i % 2 == 0
            al = (0.62 if axis else 0.32 if major else 0.18) * alpha
            cv.drawLine(0, y, W, y, paint(INK if axis else GRID, al, width=2.2 if axis else 1.5))
            if major and not axis and top_y < y < bot_y:
                cv.drawString(f"{i // 2}".replace("-", "−"), 34, y - 9, self.tick_font, paint(INK, 0.55 * alpha))
        sh = skia.GradientShader.MakeLinear([skia.Point(0, 0), skia.Point(0, H)],
                                            [col((0, 0, 0), 0), col((0, 0, 0), 1), col((0, 0, 0), 1), col((0, 0, 0), 0)],
                                            [0.10, 0.30, 0.76, 0.93])
        cv.drawRect(skia.Rect.MakeWH(W, H), skia.Paint(Shader=sh, BlendMode=skia.BlendMode.kDstIn))
        cv.restore()

    def hearts(self, cv, t, beat):
        xt = tip_x(t)
        for k in (5, 4, 3, 2, 1, 0):                 # far ones first
            x = HX[k]
            if x[0] > xt:
                continue
            full = xt >= x[-1] - 1e-6
            if k == 5:                               # where they pull away
                fade = 1 - smooth(T_DROP, T_DROP + 0.22, t)
            else:
                fade = 1 - smooth(T_DIE[k] + 0.10, T_DIE[k] + (0.85 if k == 0 else 0.55), t)
            if fade <= 0.003:
                continue
            if full:
                xx, yt, yb = x, HT[k], HB[k]
            else:
                n = int(np.searchsorted(x, xt))
                xx = np.append(x[:n], xt)
                yt = np.append(HT[k][:n], f_top(xt))
                yb = np.append(HB[k][:n], f_bot(xt))
            ox, oy, sx, sy, wk, bright = self.place(k, t)
            px = ox + (xx - 2 * k) * sx
            if px[-1] < -90 or px[0] > W + 90:
                continue
            ptop = oy - (yt - Y_MID) * sy
            pbot = oy - (yb - Y_MID) * sy
            path_t, path_b = poly(px, ptop), poly(px, pbot)

            Tc = T_JOIN[k + 1] if k < 5 else 1e9
            pop = 0.0
            if k == 0 and full and t >= Tc:
                pop = math.exp(-(t - Tc) / 0.5) * min(1.0, (t - Tc) / 0.06)
            last = 0.0                               # its final heartbeat, on its echo
            beat_at = T_ECHO[4] if k == 0 else T_DIE.get(k, 1e9)
            if k < 5 and t >= beat_at:
                d = t - beat_at
                strength = [0.55, 0.60, 0.72, 0.85, 1.0][k]
                last = strength * (math.exp(-((d - 0.05) / 0.07) ** 2) + 0.7 * math.exp(-((d - 0.27) / 0.08) ** 2))
            alive = 0.018 * max(0.0, beat - 0.3) if full else 0.0
            sc = 1 + alive + (0.06 if k == 0 else 0.025) * pop + 0.075 * last
            cv.save()
            cv.translate(ox, oy)
            cv.scale(sc, sc)
            cv.translate(-ox, -oy)

            if full and k < 5:
                born = smooth(0, 0.35, t - Tc)
                base = [0.30, 0.19, 0.13, 0.085, 0.055][k]       # each one a little emptier
                a = (base * (0.85 + 0.45 * beat) + 0.15 * pop + (0.10 if k == 0 else 0.22) * last) * born * fade
                top_y, bot_y = oy - 1.55 * sy, oy + 1.45 * sy
                c_top = mix(PINK, GOLD, 0.45 if k == 0 else 0.0)
                sh = skia.GradientShader.MakeLinear(
                    [skia.Point(0, top_y), skia.Point(0, bot_y)],
                    [col(c_top, a), col((190, 80, 240), a * 0.72), col(CYAN, a * 0.42)], [0.0, 0.55, 1.0])
                p = skia.Paint(AntiAlias=True, Shader=sh, BlendMode=skia.BlendMode.kPlus)
                p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 6))
                cv.drawPath(poly(np.concatenate([px, px[::-1]]), np.concatenate([ptop, pbot[::-1]]), True), p)

            glow = (0.85 + 0.28 * beat + 0.5 * pop + 0.9 * last) * fade * bright
            w = 6.4 * (0.42 + 0.58 * wk)
            for path, c, gc in ((path_t, PINK, PINK_GLOW), (path_b, CYAN, CYAN_GLOW)):
                cv.drawPath(path, paint(gc, 0.34 * glow, width=27 * wk, blur=19 * wk, add=True))
                cv.drawPath(path, paint(gc, 0.62 * glow, width=11 * wk, blur=5 * wk, add=True))
                cv.drawPath(path, paint(c, fade * (0.55 + 0.45 * bright), width=w))
                cv.drawPath(path, paint(mix(c, (255, 255, 255), 0.72), 0.8 * fade * bright, width=w * 0.36))
            cv.restore()

    def thread(self, cv, t, P, C, beat):
        """The line between them. It carries messages while they talk, then only strain, then it breaks."""
        snap = t - T_DROP
        if snap > 0.75:
            return
        L = C[1] - P[1]
        if L < 5:
            return
        tension = smooth(120, 760, L) * smooth(10.8, 19.5, t)
        taut = clamp(tension)
        sway = (1 - 0.85 * taut) * min(46.0, L * 0.09) * math.sin(t * 3.3)
        sway2 = (1 - 0.85 * taut) * min(34.0, L * 0.06) * math.sin(t * 4.7 + 1.9)
        shake = 9.0 * smooth(16.5, 20.4, t)

        def pt(u):
            env = math.sin(math.pi * u)
            x = P[0] + env * sway + math.sin(2 * math.pi * u) * sway2
            x += env * shake * math.sin(u * 34 + t * 61) * (0.6 + 0.4 * math.sin(t * 23))
            return x, P[1] + L * u

        flow = 46.0 * min(t, 10.8) + 16.0 * clamp(t - 10.8, 0.0, 3.7)     # dots move while they still talk

        def seg(u0, u1, a, curl=0.0):
            path = skia.Path()
            n = 90
            for i in range(n + 1):
                u = u0 + (u1 - u0) * i / n
                x, y = pt(u)
                f = i / n if u0 < 0.5 else 1 - i / n
                x += curl * math.sin(f * 4.2) * f
                path.moveTo(x, y) if i == 0 else path.lineTo(x, y)
            dot = skia.DashPathEffect.Make([0.5, 13.0 + 13.0 * taut], flow % (13.5 + 13.0 * taut))
            core = mix((226, 205, 255), (255, 150, 165), taut)
            g = paint(core, a * 0.45, width=11, blur=5, add=True)
            g.setPathEffect(dot)
            c = paint(core, a, width=4.8 - 1.2 * taut, add=True)
            c.setPathEffect(dot)
            cv.drawPath(path, g)
            cv.drawPath(path, c)
            if taut > 0.35:                              # a hair-thin strand that is about to give
                cv.drawPath(path, paint((255, 225, 235), a * 0.55 * smooth(0.35, 0.9, taut), width=1.2, add=True))

        al = (0.74 + 0.22 * taut + 0.1 * beat) * smooth(0.5, 1.2, t)
        if snap <= 0:
            seg(0.0, 1.0, al)
            beads = []                                   # (start, duration, how far it gets, direction)
            beads += [(0.1 + 0.6 * i, 0.55, 1.0, i % 2) for i in range(16)]       # chatting
            beads += [(10.3 + 1.2 * i, 0.9, 1.0, i % 2) for i in range(4)]        # less
            beads += [(15.5, 2.2, 0.52, 0)]                                       # one that never arrives
            for tb, dur, reach, back in beads:
                u = (t - tb) / dur
                if 0 <= u <= 1:
                    uu = u * u * (3 - 2 * u) * reach
                    fade = min(1.0, math.sin(math.pi * min(u, 0.98)) * 1.4)
                    if reach < 1:
                        fade = smooth(0, 0.12, u) * (1 - smooth(0.62, 1.0, u))
                    x, y = pt(1 - uu if back else uu)
                    c = CYAN if back else PINK
                    cv.drawCircle(x, y, 18, paint(c, 0.6 * fade, blur=9, add=True))
                    cv.drawCircle(x, y, 5.0, paint((255, 255, 255), 0.95 * fade, add=True))
        else:
            r = ease_out(snap / 0.55, 3)
            a = (1 - smooth(0.03, 0.24, snap)) * 0.95
            seg(0.0, 0.5 - 0.47 * r, a, curl=90 * r)
            seg(0.5 + 0.47 * r, 1.0, a, curl=-90 * r)
            mx, my = pt(0.5)
            radial(cv, mx, my, 340, (255, 220, 240), 0.95 * math.exp(-snap / 0.14))
            rng = np.random.default_rng(5)
            for _ in range(70):
                ang, sp = rng.uniform(0, 6.283), rng.uniform(80, 620)
                life = rng.uniform(0.3, 0.75)
                if snap < life:
                    d = sp * (1 - math.exp(-snap * 3.2)) / 3.2
                    q = 1 - snap / life
                    cv.drawCircle(mx + math.cos(ang) * d, my + math.sin(ang) * d + 120 * snap * snap,
                                  3.6 * q + 0.6, paint((255, 205, 232), q, add=True))

    def joins(self, cv, t):
        for k in range(1, 6):
            tk = T_JOIN[k]
            d = t - tk
            if not (-0.4 <= d <= 2.6):
                continue
            ox, oy, sx, sy, _, _ = self.place(k - 1, t)
            kx, ky = ox + sx, oy - (1.0 - Y_MID) * sy
            half = float(eps(2 * k - 1)) * sy        # half the gap, px
            st = JOIN_STRENGTH[k]
            warm = (255, 196, 150) if k == 1 else (120, 150, 255)
            if d < 0:
                radial(cv, kx, ky, 230, warm, 0.32 * smooth(-0.4, 0.0, d) * st)
                continue
            f = math.exp(-d / (0.42 if k == 1 else 0.28))
            radial(cv, kx, ky, 170 + 230 * st, warm, 0.30 * f * st)
            if f > 0.02:
                span = 240 + 380 * st * ease_out(d / 0.5)
                sh = skia.GradientShader.MakeLinear([skia.Point(kx - span, ky), skia.Point(kx + span, ky)],
                                                    [col((140, 190, 255), 0), col((255, 238, 250), 0.72 * f * st),
                                                     col((140, 190, 255), 0)], [0, 0.5, 1])
                p = skia.Paint(Shader=sh, BlendMode=skia.BlendMode.kPlus)
                p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3))
                cv.drawRect(skia.Rect.MakeLTRB(kx - span, ky - 2.8, kx + span, ky + 2.8), p)
            u = clamp(d / 1.05)
            r = 30 + (150 + 280 * st) * ease_out(u)
            al = (1 - u) ** 2 * st * 0.8
            if k == 1:
                cv.drawCircle(kx, ky, r, paint(mix(PINK, warm, 0.5), 0.55 * al, width=10, blur=10, add=True))
                cv.drawCircle(kx, ky, r, paint((255, 238, 250), 0.85 * al, width=2.0, add=True))
            if k >= 2 and d < 0.75:                  # sparks that try to jump the gap and fail
                rng = np.random.default_rng(int(1000 * k + d * 22))
                for _ in range(6 - k):
                    path = skia.Path()
                    path.moveTo(kx, ky - half)
                    reach = rng.uniform(0.45, 0.8)
                    for i in range(1, 8):
                        q = i / 7
                        path.lineTo(kx + rng.uniform(-16, 16) * math.sin(math.pi * q * 0.9), ky - half + 2 * half * q * reach)
                    a = (1 - d / 0.75) * (0.55 + 1.2 * st)
                    cv.drawPath(path, paint((180, 200, 255), 0.7 * a, width=7, blur=5, add=True))
                    cv.drawPath(path, paint((250, 250, 255), a, width=1.8, add=True))
            for h in self.join_hearts[k]:
                q = (d - h["d"]) / h["life"]
                if not (0 <= q <= 1):
                    continue
                e = ease_out(q, 2)
                hx = kx + h["dx"] * e * (0.45 + 0.55 * st) + 15 * math.sin(q * 7 + h["c"] * 6)
                hy = ky + (h["up"] * 0.6 * e if h["down"] else -h["up"] * e)
                a = smooth(0, 0.08, q) * (1 - smooth(0.55, 1.0, q))
                cv.save()
                cv.translate(hx, hy)
                cv.rotate(h["rot"] * (0.4 + q))
                path = mini_heart(h["s"] * (0.6 + 0.5 * min(1, q * 3)) * (0.75 + 0.25 * st))
                c = mix(mix(PINK, (255, 200, 228), h["c"]), (150, 170, 255), 1 - st)
                cv.drawPath(path, paint(c, 0.6 * a, blur=8, add=True))
                cv.drawPath(path, paint(c, 0.93 * a))
                cv.restore()

    def draw_sparks(self, cv, t):
        if t > T_DROP + 1.3:
            return
        i0 = int(np.searchsorted(self.spark_t, t - 1.3))
        i1 = int(np.searchsorted(self.spark_t, t, side="right"))
        ox, oy, sx, sy, _, _ = self.place(0, t)
        for tb, x, y, vx, vy, life, r, which in self.sparks[i0:i1]:
            age = t - tb
            if age >= life or age < 0.02:
                continue
            q = (1 - age / life) * (1 - smooth(T_DROP, T_DROP + 0.4, t))
            if q <= 0:
                continue
            d = (1 - math.exp(-age * 2.0)) / 2.0
            c = PINK if which == 0 else CYAN
            px, py = ox + x * sx + vx * d, oy - (y - Y_MID) * sy + vy * d
            cv.drawCircle(px, py, r * 2.5 * q, paint(c, 0.3 * q, blur=4, add=True))
            cv.drawCircle(px, py, r * 0.78 * q + 0.4, paint(mix(c, (255, 255, 255), 0.55), 0.92 * q, add=True))

    def tips(self, cv, t, P, C, beat):
        fade = 1 - smooth(T_DROP, T_DROP + 0.26, t)
        if fade <= 0 or t > T_DROP + 0.26:
            return
        recoil = 130 * ease_out((t - T_DROP) / 0.6) if t > T_DROP else 0.0
        P, C = (P[0], P[1] - recoil), (C[0], C[1] + recoil)
        for (x, y), c, gc in ((P, PINK, PINK_GLOW), (C, CYAN, CYAN_GLOW)):
            r = 13.5 + 3.2 * max(0.0, beat - 0.2)
            cv.drawCircle(x, y, r * 3.2, paint(gc, (0.32 + 0.14 * beat) * fade, blur=r * 1.5, add=True))
            cv.drawCircle(x, y, r * 1.5, paint(gc, 0.55 * fade, blur=r * 0.55, add=True))
            cv.drawCircle(x, y, r, paint(c, fade))
            cv.drawCircle(x, y, r * 0.52, paint((255, 250, 255), fade))
            L = 34 + 28 * beat
            for dx, dy in ((L, 0), (0, L * 0.7)):
                sh = skia.GradientShader.MakeLinear([skia.Point(x - dx, y - dy), skia.Point(x + dx, y + dy)],
                                                    [col(c, 0), col((255, 255, 255), 0.75 * fade), col(c, 0)], [0, .5, 1])
                p = skia.Paint(AntiAlias=True, Shader=sh, Style=skia.Paint.kStroke_Style, StrokeWidth=2.0,
                               BlendMode=skia.BlendMode.kPlus)
                cv.drawLine(x - dx, y - dy, x + dx, y + dy, p)

    def draw_dust(self, cv, t):
        if t < T_ECHO[0]:
            return
        places = [self.place(k, t) for k in range(5)]
        for k, lx, ly, top, vx, vy, delay, life, r in self.dust:
            q = (t - T_DIE[k] - 0.10 - delay) / (life * (1.2 if k == 0 else 1.0))
            if not (0 <= q <= 1):
                continue
            ox, oy, sx, sy, wk, bright = places[k]
            age = q * life
            px = ox + lx * sx + vx * age * wk + 16 * math.sin(age * 4 + lx * 9 + ly * 5) * q
            py = oy - ly * sy + vy * age * (0.35 + 0.65 * q) * (0.5 + 0.5 * wk)
            c = PINK if top else CYAN
            a = (1 - q) ** 1.4 * smooth(0, 0.08, q) * (0.45 + 0.55 * bright)
            rr = r * (0.55 + 0.45 * wk)
            cv.drawCircle(px, py, rr * 2.4, paint(c, 0.32 * a, blur=4, add=True))
            cv.drawCircle(px, py, rr * (1 - 0.4 * q), paint(mix(c, (255, 255, 255), 0.45), a, add=True))

    def vignette(self, cv, beat):
        sh = skia.GradientShader.MakeRadial(skia.Point(W / 2, H * 0.49), H * (0.68 + 0.014 * beat),
                                            [col((0, 0, 0), 0), col((0, 0, 0), 0.16), col((0, 0, 0), 0.70)],
                                            [0.42, 0.72, 1.0])
        cv.drawRect(skia.Rect.MakeWH(W, H), skia.Paint(Shader=sh))

    def labels(self, cv, t, P, C):
        a = smooth(0.35, 1.0, t) * (1 - smooth(T_DROP - 0.08, T_DROP + 0.05, t))
        s = 0.72
        a *= (1 - 0.10 * smooth(7.0, 9.0, t))
        a *= 1 - 0.85 * smooth(75, 8, C[1] - P[1]) * smooth(0.6, 1.2, t)
        if a > 0.01:
            gap = C[1] - P[1]
            push = max(0.0, 120 - gap) * 0.35
            for img, (x, y), dy, c in ((self.lbl_top, P, -(self.lbl_top.height() * s + 28 + push), PINK),
                                       (self.lbl_bot, C, 30 + push, CYAN)):
                w, h = img.width() * s, img.height() * s
                top = y + dy
                if img is self.lbl_bot:
                    _, row, _, sy = self.view(t)
                    axis = row + Y_MID * sy                    # screen row of y = 0
                    if top < axis + 46 and top + h > axis - 10:
                        top = axis + 48
                draw_tex(cv, img, clamp(x + 38, 28, W - w - 30), top, c, a, s)
        # under the hearts at the end
        a2 = smooth(T_DROP + 0.7, T_DROP + 1.3, t) * (1 - 0.3 * smooth(T_PUSH[0], T_PUSH[1], t))
        if a2 > 0.01:
            s2 = 0.80
            top_y = lerp(1180.0, 1476.0, smooth(T_PUSH[0], T_PUSH[1], t))
            for img, c, y in ((self.lbl_top, PINK, top_y), (self.lbl_bot, CYAN, top_y + 66)):
                draw_tex(cv, img, (W - img.width() * s2) / 2, y, c, a2, s2)

    def story(self, cv, t):
        font = self.line_font
        for tin, tout, fade_out, text in LINES:
            if not (tin - 0.01 <= t <= tout + fade_out):
                continue
            first = tin <= 0.0
            a = (1.0 if first else smooth(tin, tin + 0.45, t)) * (1 - smooth(tout, tout + fade_out, t))
            if a <= 0.004:
                continue
            x = (W - font.measureText(text)) / 2
            y = 322 + (0 if first else 14 * (1 - ease_out((t - tin) / 0.6)))
            cv.drawString(text, x, y, font, paint((0, 0, 0), 0.75 * a, blur=11))
            cv.drawString(text, x, y, font, paint((255, 160, 220), 0.55 * a, blur=14, add=True))
            cv.drawString(text, x, y, font, paint((250, 246, 255), a))


# ───────────────────────── output ─────────────────────────
class Renderer:
    def __init__(self):
        self.scene = Scene()
        self.surf = skia.Surface(W, H)
        self.small = skia.Surface(W // 4, H // 4)
        rng = np.random.default_rng(2)
        self.noise = [rng.integers(-1, 2, (H, W, 1)).astype(np.int16) for _ in range(5)]
        m = [1.5, 0, 0, 0, -0.42, 0, 1.5, 0, 0, -0.42, 0, 0, 1.5, 0, -0.42, 0, 0, 0, 1, 0]
        self.bright = skia.ColorFilters.Matrix(m)

    def render(self, t, i=0):
        cv = self.surf.getCanvas()
        self.scene.frame(cv, t)
        img = self.surf.makeImageSnapshot()                       # bloom
        sc = self.small.getCanvas()
        sc.clear(skia.ColorBLACK)
        samp = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
        sc.drawImageRect(img, skia.Rect.MakeWH(W // 4, H // 4), samp, skia.Paint(ColorFilter=self.bright))
        small = self.small.makeImageSnapshot()
        for sigma, alpha in ((5, 0.40), (16, 0.34)):
            p = skia.Paint(ImageFilter=skia.ImageFilters.Blur(sigma, sigma), BlendMode=skia.BlendMode.kPlus)
            p.setAlphaf(alpha)
            cv.save()
            cv.scale(4, 4)
            cv.drawImage(small, 0, 0, samp, p)
            cv.restore()
        self.scene.overlay(cv, t)
        arr = self.surf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
        rgb = np.clip(arr[..., :3].astype(np.int16) + self.noise[i % 5], 0, 255).astype(np.uint8)
        return np.ascontiguousarray(np.dstack([rgb, np.full((H, W), 255, np.uint8)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", default="")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", default=A("out", "nobody_notices.mp4"))
    args = ap.parse_args()

    print("gap at each join (units):", [round(float(2 * eps(x)), 3) for x in (1, 3, 5, 7, 9)])
    print("gap at each join (px)   :", [int(2 * eps(x) * SYB) for x in (1, 3, 5, 7, 9)])
    r = Renderer()

    if args.stills:
        os.makedirs(A("out", "stills"), exist_ok=True)
        for v in args.stills.split(","):
            t = float(v)
            arr = r.render(t)
            skia.Image.fromarray(arr, colorType=skia.kRGBA_8888_ColorType).save(A("out", "stills", f"t{t:06.2f}.png"))
            print("still", t)

    if args.render:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        n = int(round(DUR * FPS))
        cmd = ["ffmpeg", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-i", A("assets", "clip.wav"), "-map", "0:v", "-map", "1:a",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
               "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-maxrate", "20M", "-bufsize", "40M",
               "-profile:v", "high",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-t", f"{DUR}", "-movflags", "+faststart", args.out]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for i in range(n):
            proc.stdin.write(r.render(i / FPS, i).tobytes())
            if i % 90 == 0:
                print(f"frame {i}/{n}", flush=True)
        proc.stdin.close()
        proc.wait()
        print("wrote", args.out)


if __name__ == "__main__":
    main()
