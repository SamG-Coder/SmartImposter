"""Compose the explainer video (docs/video/how_smartimposter_works.mp4) from the engine's frames.

    python tools/explainer_video.py <stage shots/vid folder> <out frames folder> [<seconds>]

The engine's clips come from `--path docs/video/*.path --shot <folder>` runs (src/campath.rs) and
the atlas layers from `--dump-atlas`; this draws the slides round them (1080x1080, 30 fps: a
headline, a grey line under it, one diagram that builds, a number beside the picture it comes
from) and writes numbered PNG frames for ffmpeg. With <seconds>, one still per slide at that
second instead (layout checks). Every number on a slide is the README's or measured; the
STORYBOARD (docs/video/STORYBOARD.md) names the source of each.
"""
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from PIL import Image, ImageDraw, ImageFont

W = H = 1080
FPS = 30
BG = (19, 19, 16)
WHITE = (244, 243, 238)
GREY = (176, 174, 168)
DIM = (92, 91, 86)
LINE = (58, 57, 52)
YELLOW = (254, 200, 65)
RED = (234, 95, 91)
GREEN = (98, 205, 112)
PANEL = (30, 29, 26)
# The typeface: one setting (EXPLAINER_TYPEFACE=segoe or inter; Inter's files are looked for in
# EXPLAINER_FONT_DIR, default C:/Windows/Fonts): headline, bold, semibold, regular.
TYPEFACES = {
    "segoe": ("C:/Windows/Fonts/seguibl.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/segoeui.ttf"),
    "inter": tuple(os.path.join(os.environ.get("EXPLAINER_FONT_DIR", "C:/Windows/Fonts"), f)
                   for f in ("Inter-ExtraBold.ttf", "Inter-Bold.ttf", "Inter-SemiBold.ttf", "Inter-Regular.ttf")),
}
TYPEFACE = os.environ.get("EXPLAINER_TYPEFACE", "segoe")
FONT_H, FONT_B, FONT_SB, FONT_R = TYPEFACES[TYPEFACE]

# Beech 01_A in the gallery (docs/video/tree.path): where it stands and how the orbit circles it
TREE = (-12.4, -6.45)
ORBIT = dict(secs=13.0, yaw0=-20.0, yaw1=110.0, R=34.0, h0=6.0, h1=20.0, aim=13.0)
GRID = 12

_fonts = {}


def font(path, size):
    k = (path, size)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(path, size)
    return _fonts[k]


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ramp(t, a, b):
    return ease((t - a) / (b - a)) if b > a else float(t >= a)


def mix(c, a, base=BG):
    """Colour c faded in by a over the background."""
    return tuple(int(base[i] + (c[i] - base[i]) * a) for i in range(3))


class Clip:
    """A folder of engine frames (00000.png ...), looked up by seconds."""

    def __init__(self, folder, recolour=False):
        self.folder = folder
        # (LOD views: the engine draws impostors red; here impostors are yellow throughout)
        self.recolour = recolour
        self.n = len([f for f in os.listdir(folder) if f.endswith(".png")])
        if self.n == 0:
            raise SystemExit(f"no frames in {folder}")

    def frame(self, t):
        i = min(max(int(round(t * FPS)), 0), self.n - 1)
        im = Image.open(os.path.join(self.folder, f"{i:05d}.png")).convert("RGB")
        if self.recolour:
            # The engine's LOD view (main.rgen debug 1) draws the mesh green (0.25, 0.85, 0.35)
            # and impostors red (0.95, 0.22, 0.20; near ones orange); inside the band each ray
            # takes one or the other and the denoiser averages them into a red-brown. Each plant
            # pixel is split into its share of the two by its red : green ratio and drawn again
            # in the palette (green model, yellow stand-in), so a mixed pixel shows both.
            import numpy as np
            a = np.asarray(im).astype(np.float32)
            r, g, b = a[..., 0], a[..., 1], a[..., 2]
            hi, lo = np.maximum(r, g), np.minimum(np.minimum(r, g), b)
            plant = (hi > b * 1.15) & (hi - lo > 14)
            w = np.clip((r / np.maximum(r + g, 1) - 0.24) / (0.78 - 0.24), 0, 1)[..., None]
            gr, ye = np.array(GREEN, np.float32) / 205.0, np.array(YELLOW, np.float32) / 254.0
            lum = (np.minimum(70.0 + hi * 1.5, 255.0))[..., None]
            out = ((1 - w) * gr + w * ye) * lum
            a = np.where(plant[..., None], out, a)
            im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        return im


def fit(img, w, h, focus=(0.5, 0.5)):
    """Scale to cover w x h and crop round the focus point (fractions of the image)."""
    s = max(w / img.width, h / img.height)
    im = img.resize((max(w, round(img.width * s)), max(h, round(img.height * s))), Image.LANCZOS)
    x = min(max(int(im.width * focus[0] - w / 2), 0), im.width - w)
    y = min(max(int(im.height * focus[1] - h / 2), 0), im.height - h)
    return im.crop((x, y, x + w, y + h))


def contain(img, w, h):
    s = min(w / img.width, h / img.height)
    return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)


def round_mask(size, r):
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), r, fill=255)
    return m


def panel(page, img, box, r=14, focus=(0.5, 0.5)):
    x, y, w, h = box
    im = fit(img, w, h, focus)
    page.paste(im, (x, y), round_mask(im.size, r))


def text(d, xy, s, size, fill=WHITE, f=FONT_B, anchor="la"):
    # (legible at phone width: no text under 23 px)
    d.text(xy, s, font=font(f, max(size, 23)), fill=fill, anchor=anchor)


def tw(d, s, size, f=FONT_B):
    return d.textlength(s, font=font(f, size))


def rich(d, xy, parts, size, f=FONT_B, align="l"):
    """One line in several colours: parts = [(text, colour), ...]; align l, c or r."""
    total = sum(tw(d, s, size, f) for s, _ in parts)
    x, y = xy
    if align == "c":
        x -= total / 2
    elif align == "r":
        x -= total
    for s, c in parts:
        d.text((x, y), s, font=font(f, size), fill=c)
        x += tw(d, s, size, f)


def header(d, t, title, sub=None):
    """The headline lands with the cut; the grey line under it follows a moment later."""
    y = 46
    for line in title:
        rich(d, (60, y), line, 52, FONT_H)
        y += 66
    if sub:
        text(d, (62, y + 2), sub, 30, mix(GREY, ramp(t, 0.25, 0.65)), FONT_R)


def footnote(d, t, s, y=1018):
    text(d, (540, y), s, 27, mix((160, 158, 152), ramp(t, 0.6, 1.0)), FONT_R, "ma")


def label(d, xy, s, col, size=30, anchor="la"):
    text(d, xy, s, size, col, FONT_SB, anchor)


def pill(d, cx, cy, parts, a=1.0, col=YELLOW, size=38, filled=True):
    """A figure in a rounded frame under its picture (filled: the one the slide is about)."""
    if a <= 0:
        return
    w = sum(tw(d, s, size, FONT_SB) for s, _ in parts)
    pad = 32
    box = (cx - w / 2 - pad, cy - size * 0.92, cx + w / 2 + pad, cy + size * 0.92)
    if filled:
        d.rounded_rectangle(box, size, fill=mix(tuple(int(c * 0.2) for c in col), a), outline=mix(col, a), width=3)
    # (unfilled: the figure it is set against, as plain text)
    rich(d, (cx, cy - size * 0.66), [(s, mix(c, a)) for s, c in parts], size, FONT_SB, "c")


def arrow(d, x0, y, x1, col=YELLOW, w=4):
    d.line((x0, y, x1, y), fill=col, width=w)
    d.line((x1 - 13, y - 11, x1, y, x1 - 13, y + 11), fill=col, width=w, joint="curve")


def dot(d, xy, r, col):
    d.ellipse((xy[0] - r, xy[1] - r, xy[0] + r, xy[1] + r), fill=col)


def legend(d, x, y, items, size=25):
    for name, col in items:
        dot(d, (x + 8, y + size * 0.62), 8, col)
        text(d, (x + 24, y), name, size, GREY, FONT_R)
        x += 24 + tw(d, name, size, FONT_R) + 26


# ---------------------------------------------------------------- the atlas (shared.glsl)

def hemi_oct_encode(v):
    x, y, z = v
    y = max(y, 0.0)
    s = abs(x) + y + abs(z)
    x, z = x / s, z / s
    return ((x + z) * 0.5 + 0.5, (x - z) * 0.5 + 0.5)


def orbit_cam(t):
    """The orbit clips' camera at t (tree.path): position and yaw."""
    o = ORBIT
    u = min(max(t / o["secs"], 0.0), 1.0)
    yaw = o["yaw0"] + (o["yaw1"] - o["yaw0"]) * u
    h = o["h0"] + (o["h1"] - o["h0"]) * (0.5 - 0.5 * math.cos(math.pi * u))
    r = math.radians(yaw)
    return (TREE[0] - o["R"] * math.sin(r), h, TREE[1] + o["R"] * math.cos(r)), yaw


def orbit_dir(t):
    """From the tree's middle towards the orbit camera (pickFrame's v)."""
    (x, y, z), _ = orbit_cam(t)
    v = (x - TREE[0], y - ORBIT["aim"], z - TREE[1])
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def three_views(v, n=GRID):
    """pickFrame: the 3 frames around v and their sharpened weights."""
    u = hemi_oct_encode(v)
    gp = (u[0] * (n - 1), u[1] * (n - 1))
    base = (min(math.floor(gp[0]), n - 2), min(math.floor(gp[1]), n - 2))
    fr = (gp[0] - base[0], gp[1] - base[1])
    if fr[0] + fr[1] < 1:
        cells = [base, (base[0] + 1, base[1]), (base[0], base[1] + 1)]
        w = [1 - fr[0] - fr[1], fr[0], fr[1]]
    else:
        cells = [(base[0] + 1, base[1] + 1), (base[0] + 1, base[1]), (base[0], base[1] + 1)]
        w = [fr[0] + fr[1] - 1, 1 - fr[1], 1 - fr[0]]
    w = [x ** 4 for x in w]
    s = sum(w)
    return gp, cells, [x / s for x in w]


class Atlas:
    def __init__(self, prefix):
        self.layers = {k: Image.open(f"{prefix}_{k}.png").convert("RGB") for k in ("albedo", "depth", "normal", "sky")}
        a = self.layers["albedo"]
        self.cw, self.ch = a.width // GRID, a.height // GRID
        # (a frame's texel rows run up the tree: each frame is turned the right way up to be shown,
        # in place, so the frames keep their places in the grid)
        for k, im in self.layers.items():
            out = im.copy()
            for y in range(GRID):
                for x in range(GRID):
                    b = (x * self.cw, y * self.ch, (x + 1) * self.cw, (y + 1) * self.ch)
                    out.paste(im.crop(b).transpose(Image.FLIP_TOP_BOTTOM), b[:2])
            self.layers[k] = out
        # (where the tree is: the texels with colour; the depth there, stretched to be seen, as
        # the baked values sit in a narrow band)
        mask = self.layers["albedo"].convert("L").point(lambda v: 255 if v > 8 else 0)
        dep = self.layers["depth"].convert("L")
        h = dep.histogram(mask)
        vs = [v for v in range(256) if h[v]]
        lo, hi = vs[0], vs[-1]
        self.depth_lo, self.depth_hi = lo, hi
        # (a colour ramp, far blue to near warm white, so it cannot be taken for the sky layer)
        # (by rank among the tree's texels: the values bunch up, a straight stretch shows one colour)
        cum, tot = [], sum(h)
        acc = 0
        for v in range(256):
            acc += h[v]
            cum.append(acc / max(tot, 1))
        ramp_lut = []
        for v in range(256):
            u = cum[v]
            c0, c1 = (40, 70, 170), (255, 226, 150)
            ramp_lut.append(tuple(int(c0[i] + (c1[i] - c0[i]) * u) for i in range(3)))
        dv = Image.new("RGB", dep.size)
        dv.putdata([ramp_lut[v] for v in dep.getdata()])
        self.layers["depth_view"] = Image.composite(dv, Image.new("RGB", dep.size, (0, 0, 0)), mask)
        sky = self.layers["sky"].convert("L")
        hs = sky.histogram(mask)
        scum, acc, stot = [], 0, sum(hs)
        for v in range(256):
            acc += hs[v]
            scum.append(acc / max(stot, 1))
        sv = sky.point(lambda v: int(45 + 210 * scum[v]))
        self.layers["sky_view"] = Image.composite(sv, Image.new("L", dep.size, 0), mask).convert("RGB")
        self.layers["mask"] = mask.convert("RGB")
        self._small = {}

    def cell(self, layer, c):
        x, y = c
        return self.layers[layer].crop((x * self.cw, y * self.ch, (x + 1) * self.cw, (y + 1) * self.ch))

    def small(self, w, h):
        k = (w, h)
        if k not in self._small:
            self._small[k] = self.layers["albedo"].resize((w, h), Image.LANCZOS)
        return self._small[k]


# ---------------------------------------------------------------- slides

class Video:
    def __init__(self, shots):
        c = lambda name: Clip(os.path.join(shots, name))
        self.hook_lit, self.hook_lod = c("forest/hook_lit"), Clip(os.path.join(shots, "forest/hook_lod"), True)
        self.orbit_mesh = c("tree/orbit_mesh")
        self.heavy_lit, self.heavy_wire = c("tree/heavy_lit"), c("tree/heavy_wire")
        self.orbit_box, self.orbit_imp = c("tree/orbit_box"), c("tree/orbit_imp")
        self.shadow_mesh, self.shadow_imp = c("tree/shadow_mesh"), c("tree/shadow_imp")
        self.lod_sweep = Clip(os.path.join(shots, "tree/lod_sweep"), True)
        # (EXPLAINER_NO_GLOBE: lay the slides out before the globe clip exists)
        self.globe = self.hook_lit if os.environ.get("EXPLAINER_NO_GLOBE") else c("globe/descent")
        self.atlas = Atlas(os.path.join(shots, "..", "atlas", "beech"))
        self.slides = [
            (5.5, self.s_hook),
            (6.5, self.s_heavy),
            (6.0, self.s_bake),
            (5.0, self.s_layers),
            (5.0, self.s_box),
            (5.0, self.s_shader),
            (7.0, self.s_march),
            (5.0, self.s_report),
            (5.0, self.s_shadow),
            (8.0, self.s_lod),
            (6.0, self.s_cost),
            (6.0, self.s_table),
            (7.0, self.s_globe),
            (3.5, self.s_title),
        ]

    def side_frame(self):
        """The frame seen from the side (towards +x, a little above): the one most like a photo."""
        _, cells, w = three_views((1.0, 0.18, 0.0))
        return cells[max(range(3), key=lambda k: w[k])]

    # 1. the result first
    def s_hook(self, p, d, t):
        header(d, t, [[("Millions of trees, ray traced", WHITE)]], "near trees are the real model; far trees and low plants, a cheap stand-in")
        label(d, (60, 246), "The forest", WHITE)
        label(d, (552, 246), "What draws each pixel", WHITE)
        text(d, (1020, 252), "22 m up", 24, GREY, FONT_R, "ra")
        panel(p, self.hook_lit.frame(t), (60, 290, 468, 540))
        panel(p, self.hook_lod.frame(t), (552, 290, 468, 540))
        legend(d, 572, 848, [("real model (mesh)", GREEN), ("stand-in (impostor)", YELLOW)])
        k = ramp(t, 0.5, 2.0)
        pill(d, 294, 935, [("Trees ", WHITE), (f"{5.87 * k:.2f}M", WHITE)], ramp(t, 0.5, 0.8), WHITE, filled=False)
        pill(d, 786, 935, [("Frame ", WHITE), ("about 10 ms", WHITE)], ramp(t, 1.2, 1.6), WHITE)
        footnote(d, t, "RTX 5080 graphics card, 2560 × 1440")

    # 2. why it is hard: the weight shown, from the whole tree in to one bough
    def s_heavy(self, p, d, t):
        header(d, t, [[("One real tree is ", WHITE), ("too heavy", RED)]], "a scanned European beech: every leaf is real geometry")
        label(d, (60, 246), "The real tree", WHITE)
        label(d, (552, 246), "Its triangles", WHITE)
        text(d, (1020, 252), "edges drawn", 24, GREY, FONT_R, "ra")
        panel(p, self.heavy_lit.frame(t), (60, 290, 468, 540))
        panel(p, self.heavy_wire.frame(t), (552, 290, 468, 540))
        text(d, (786, 850), "smaller than a pixel: solid white", 22, GREY, FONT_R, "ma")
        if t < 3.6:
            k = ramp(t, 0.6, 2.4)
            pill(d, 540, 935, [(f"{round(316 * k)}", GREEN), (" parts  ·  ", WHITE), (f"{22.1 * k:.1f}M", GREEN), (" triangles", WHITE)], ramp(t, 0.6, 0.9), GREEN)
        else:
            pill(d, 540, 935, [("One leafy bough: ", WHITE), ("52,000–92,000", GREEN), (" triangles", WHITE)], ramp(t, 3.6, 3.9), GREEN, 34)
        footnote(d, t, "a trunk of 152,640 triangles and 315 leafy boughs: 22.1M in all")

    # 3. the bake
    def s_bake(self, p, d, t):
        header(d, t, [[("Far trees become ", WHITE), ("stand-ins", YELLOW)]], "impostors: the tree photographed once from 144 directions")
        # (the left of the frame: the beech without its neighbour)
        panel(p, self.orbit_mesh.frame(t).crop((60, 0, 700, 1080)), (60, 400, 270, 320))
        text(d, (195, 740), "Real model", 26, GREY, FONT_R, "ma")
        arrow(d, 354, 560, 414)
        a = self.atlas
        ah = 600
        aw = round(ah * a.layers["albedo"].width / a.layers["albedo"].height)
        ax, ay = 440 + (580 - aw) // 2, 260
        d.rounded_rectangle((ax - 12, ay - 12, ax + aw + 12, ay + ah + 12), 14, fill=PANEL)
        img = a.small(aw, ah)
        shown = int(GRID * GRID * ramp(t, 0.3, 2.6))
        cw, ch = aw / GRID, ah / GRID
        for i in range(shown):
            cx, cy = i % GRID, i // GRID
            b = (round(cx * cw), round(cy * ch), round((cx + 1) * cw), round((cy + 1) * ch))
            p.paste(img.crop(b), (ax + b[0], ay + b[1]))
        if t > 2.8:
            gp, cells, w = three_views(orbit_dir(t))
            c = cells[max(range(3), key=lambda k: w[k])]
            d.rectangle((ax + c[0] * cw, ay + c[1] * ch, ax + (c[0] + 1) * cw, ay + (c[1] + 1) * ch), outline=YELLOW, width=3)
        text(d, (ax + aw / 2, ay + ah + 24), "12 × 12 atlas", 26, GREY, FONT_R, "ma")
        if t > 2.8:
            label(d, (ax + aw / 2, ay + ah + 60), "boxed: the frame facing the camera", YELLOW, 24, "ma")
        footnote(d, t, "each frame 320 × 448 pixels; the whole atlas 89.3 MB")

    # 4. how a direction finds its frames
    def s_directions(self, p, d, t):
        header(d, t, [[("Which ", WHITE), ("frames", YELLOW), (" face the camera?", WHITE)]], "every direction above the ground, folded flat onto the 12 × 12 grid")
        X, Y, S = 70, 300, 440
        d.rectangle((X, Y, X + S, Y + S), outline=DIM, width=2)
        d.line((X + S / 2, Y, X + S, Y + S / 2, X + S / 2, Y + S, X, Y + S / 2, X + S / 2, Y), fill=LINE, width=2)
        for i in range(GRID):
            for j in range(GRID):
                dot(d, (X + i / (GRID - 1) * S, Y + j / (GRID - 1) * S), 2.5, DIM)
        dot(d, (X + S / 2, Y + S / 2), 5, GREY)
        text(d, (X + S / 2, Y + S + 14), "middle: from overhead · edge: from the horizon", 22, GREY, FONT_R, "ma")

        def spiral(u):
            # (a camera that circles the tree and climbs from the horizon to nearly overhead)
            az, el = math.radians(20 + 300 * u), math.radians(4 + 70 * u)
            return (math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az))
        uu = ramp(t, 0.3, 4.6)
        path = [hemi_oct_encode(spiral(uu * k / 60)) for k in range(61)]
        d.line([(X + u * S, Y + v * S) for u, v in path], fill=mix(YELLOW, 0.5), width=3)
        gp, cells, w = three_views(spiral(uu))
        cam = (X + gp[0] / (GRID - 1) * S, Y + gp[1] / (GRID - 1) * S)
        tri = [(X + c[0] / (GRID - 1) * S, Y + c[1] / (GRID - 1) * S) for c in cells]
        d.polygon(tri, outline=YELLOW, width=2)
        for q in tri:
            dot(d, q, 6, YELLOW)
        dot(d, cam, 9, WHITE)
        label(d, (cam[0] - 16, cam[1] + 14), "camera", WHITE, 26, "ra")
        # ("overhead" at the middle, while the camera is not passing over it)
        near = math.hypot(cam[0] - (X + S / 2), cam[1] - (Y + S / 2)) < 110
        text(d, (X + S / 2, Y + S / 2 - 34), "overhead", 22, mix(GREY, 0.0 if near else 1.0), FONT_R, "ma")
        a = self.atlas
        ah = 440
        aw = round(ah * a.layers["albedo"].width / a.layers["albedo"].height)
        ax, ay = 600 + (420 - aw) // 2, 300
        p.paste(a.small(aw, ah), (ax, ay))
        cw, ch = aw / GRID, ah / GRID
        for k, c in enumerate(cells):
            d.rectangle((ax + c[0] * cw, ay + c[1] * ch, ax + (c[0] + 1) * cw, ay + (c[1] + 1) * ch), outline=YELLOW, width=3)
        label(d, (X, Y - 44), "Directions", WHITE, 28)
        label(d, (ax, Y - 44), "Atlas", WHITE, 28)
        arrow(d, 530, Y + S / 2, 580)
        pill(d, 540, 860, [("Each ray uses ", WHITE), ("one", YELLOW), (" of the 3 nearest frames", WHITE)], ramp(t, 1.2, 1.6), YELLOW, 32)
        footnote(d, t, "picked at random, the nearest most often; over a few frames the picks blend smoothly")

    # 5. what a frame holds
    def s_layers(self, p, d, t):
        header(d, t, [[("Each frame keeps ", WHITE), ("four layers", YELLOW)]], "per pixel, so the stand-in can be lit like the real tree")
        c = self.side_frame()
        names = [("albedo", "Colour", "the leaves' own"), ("depth_view", "Depth", "near warm, far blue"),
                 ("normal", "Normal", "which way it faces"), ("sky_view", "Sky seen", "bright: open sky")]
        for k, (layer, name, what) in enumerate(names):
            a = ramp(t, 0.1 + k * 0.3, 0.4 + k * 0.3)
            if a <= 0:
                continue
            x = 60 + k * 245
            y = 280
            im = contain(self.atlas.cell(layer, c), 225, 440)
            if a < 1:
                im = Image.blend(Image.new("RGB", im.size, (0, 0, 0)), im, a)
            p.paste(im, (x, y), round_mask(im.size, 12))
            label(d, (x + 2, y + im.height + 16), name, mix(WHITE, a), 30)
            text(d, (x + 2, y + im.height + 58), what, 23, mix(GREY, a), FONT_R)
        pill(d, 540, 930, [("3.25 bytes", YELLOW), (" a pixel, compressed", WHITE)], ramp(t, 1.8, 2.2))
        footnote(d, t, "one frame of the 144, seen from the side")

    # 6. the box
    def s_box(self, p, d, t):
        header(d, t, [[("As a stand-in, a tree is ", WHITE), ("one box", YELLOW)]], "the GPU's ray tracing hardware finds every ray that enters a box")
        label(d, (60, 246), "Every tree here drawn as a stand-in, its box outlined", WHITE, 26)
        panel(p, self.orbit_box.frame(t), (60, 290, 960, 560))
        rich(d, (294, 900), [("Real model: ", GREY), ("22.1M triangles", GREEN)], 34, FONT_SB, "c")
        pill(d, 786, 925, [("Stand-in: ", WHITE), ("1 box", YELLOW)], ramp(t, 0.8, 1.2), YELLOW, 34)
        footnote(d, t, "each box fits its tree's widest reach")

    # 7. what runs in the box: the three steps that follow
    def s_shader(self, p, d, t):
        header(d, t, [[("Inside the box: a small program", WHITE)]], "on the GPU, for every ray that enters any tree's box")
        X, Y, BW, BH = 110, 360, 290, 470
        DX, DY = 70, -50  # (the box's depth, drawn in perspective)
        tree = contain(self.atlas.cell("albedo", self.side_frame()), BW - 10, BH - 10)
        mk = contain(self.atlas.cell("mask", self.side_frame()), BW - 10, BH - 10).convert("L")
        tx, ty = X + (BW - tree.width) // 2 + DX // 2, Y + (BH - tree.height) // 2 + DY // 2
        back = [(X + DX, Y + DY), (X + BW + DX, Y + DY), (X + BW + DX, Y + BH + DY), (X + DX, Y + BH + DY)]
        front = [(X, Y), (X + BW, Y), (X + BW, Y + BH), (X, Y + BH)]
        d.line(back + [back[0]], fill=mix(YELLOW, 0.45), width=2)
        p.paste(tree, (tx, ty), mk)
        for a_, b_ in zip(front, back):
            d.line((a_, b_), fill=YELLOW, width=3)
        d.line(front + [front[0]], fill=YELLOW, width=3)
        # the ray: in from the upper left to the first leaf on its line
        x0, y0 = X - 60, Y - 70
        hit = None
        for k in range(1, 400):
            u = k / 400
            x, y = x0 + (X + BW * 0.7 - x0) * u, y0 + (Y + BH * 0.55 - y0) * u
            ix, iy = int(x - tx), int(y - ty)
            if 0 <= ix < mk.width and 0 <= iy < mk.height and mk.getpixel((ix, iy)) > 128:
                hit = (x, y)
                break
        hit = hit or (X + BW * 0.5, Y + BH * 0.4)
        k = ramp(t, 0.3, 1.2)
        d.line((x0, y0, x0 + (hit[0] - x0) * k, y0 + (hit[1] - y0) * k), fill=WHITE, width=4)
        dot(d, (x0, y0), 9, WHITE)
        label(d, (x0 + 18, y0 - 36), "ray", WHITE, 26)
        if t > 2.6:
            d.ellipse((hit[0] - 13, hit[1] - 13, hit[0] + 13, hit[1] + 13), outline=WHITE, width=4)
            label(d, (hit[0] - 20, hit[1] - 40), "hit", WHITE, 26, "ra")
        steps = [("1", "Pick a frame", "the one facing the ray"), ("2", "March its depth", "step along the ray to the leaves"),
                 ("3", "Report the leaf", "its colour, normal and sky")]
        for i, (n, head, sub) in enumerate(steps):
            a = ramp(t, 0.9 + i * 0.45, 1.25 + i * 0.45)
            if a <= 0:
                continue
            y = 380 + i * 150
            d.ellipse((540, y, 596, y + 56), outline=mix(YELLOW, a), width=3)
            text(d, (568, y + 28), n, 30, mix(YELLOW, a), FONT_B, "mm")
            text(d, (620, y - 2), head, 36, mix(WHITE, a), FONT_B)
            text(d, (620, y + 44), sub, 26, mix(GREY, a), FONT_R)
            if i == 0:
                # (the three frames round a direction a little off the side one, the nearest boxed)
                _, cells, w = three_views((1.0, 0.3, 0.25))
                best = max(range(3), key=lambda k: w[k])
                for j, cc in enumerate(cells):
                    th = contain(self.atlas.cell("albedo", cc), 40, 56)
                    if a < 1:
                        th = Image.blend(Image.new("RGB", th.size, BG), th, a)
                    fx = 880 + j * 48
                    p.paste(th, (fx, y - 8))
                    d.rectangle((fx - 2, y - 10, fx + th.width + 2, y - 6 + th.height), outline=mix(YELLOW if j == best else DIM, a), width=2 if j == best else 1)
        footnote(d, t, "the same program answers shadow rays too")

    # 8. the march, drawn from the real depth of one frame
    def s_march(self, p, d, t):
        header(d, t, [[("Marching ", WHITE), ("the baked depth", YELLOW)]], "step along the ray until it is behind a leaf: that leaf is the hit")
        c = self.side_frame()
        dep = self.atlas.cell("depth", c).convert("L")
        msk = self.atlas.cell("mask", c).convert("L")
        alb = self.atlas.cell("albedo", c)

        def longest(r):
            best = run = 0
            for i in range(dep.width):
                run = run + 1 if msk.getpixel((i, r)) else 0
                best = max(best, run)
            return best
        ry = max(range(dep.height // 8, dep.height * 7 // 8), key=longest)
        im = contain(self.atlas.cell("depth_view", c), 230, 520)
        s = im.width / dep.width
        lx, ly = 70, 300
        d.rounded_rectangle((lx - 10, ly - 10, lx + im.width + 10, ly + im.height + 10), 12, fill=PANEL)
        p.paste(im, (lx, ly))
        cols = [i for i in range(dep.width) if msk.getpixel((i, ry))]
        c0, c1 = cols[0], cols[-1] + 1  # (the tree's extent in that row: the cut is drawn across it)
        d.line((lx + c0 * s, ly + ry * s, lx + c1 * s, ly + ry * s), fill=YELLOW, width=3)
        text(d, (lx + im.width / 2, ly + im.height + 22), "the frame's depth;", 24, GREY, FONT_R, "ma")
        text(d, (lx + im.width / 2, ly + im.height + 50), "cut along the yellow line", 24, GREY, FONT_R, "ma")
        # the cut: across the frame left to right, depth from the camera's side (top) to the far side
        X0, Y0, DW, DH = 400, 330, 610, 470
        d.rectangle((X0, Y0, X0 + DW, Y0 + DH), outline=DIM, width=2)
        text(d, (X0 + DW, Y0 + DH + 6), "across the tree, along the yellow line →", 22, GREY, FONT_R, "ra")
        # the depth axis: down the left side, from the camera's side to the far side
        d.line((X0 - 18, Y0 + 30, X0 - 18, Y0 + DH - 10), fill=GREY, width=2)
        d.line((X0 - 26, Y0 + DH - 22, X0 - 18, Y0 + DH - 8, X0 - 10, Y0 + DH - 22), fill=GREY, width=2)
        text(d, (X0 - 26, Y0 + DH / 2 - 12), "deeper", 22, GREY, FONT_R, "ra")
        n = c1 - c0
        lo, hi = self.atlas.depth_lo, self.atlas.depth_hi
        prof = [None if not msk.getpixel((c0 + i, ry)) else 0.12 + 0.72 * (1.0 - (dep.getpixel((c0 + i, ry)) - lo) / max(hi - lo, 1)) for i in range(n)]
        sm = []
        for i in range(n):
            win = sorted(z for z in prof[max(0, i - 3):i + 4] if z is not None)
            sm.append(win[len(win) // 2] if prof[i] is not None and win else None)
        # (the farthest layer, the back of the crown, left out: it reads as noise at this size)
        prof = [z if z is not None and z < 0.80 else None for z in sm]
        P = lambda x, z: (X0 + x * DW, Y0 + z * DH)
        SHELL = 0.12
        for i, z in enumerate(prof):
            if z is not None:
                d.rectangle((X0 + i / n * DW, Y0 + z * DH, X0 + (i + 1) / n * DW, Y0 + min(z + SHELL, 1.0) * DH), fill=(84, 68, 26))
        seg = []
        for i, z in enumerate(prof):
            if z is None:
                if len(seg) > 1:
                    d.line(seg, fill=YELLOW, width=4)
                seg = []
            else:
                seg.append(P((i + 0.5) / n, z))
        if len(seg) > 1:
            d.line(seg, fill=YELLOW, width=4)
        runs, cur = [], []
        for i, z in enumerate(prof):
            if z is not None:
                cur.append(i)
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        best = max(runs, key=len)
        tx = (best[len(best) // 2] + 0.5) / n
        tz = prof[best[len(best) // 2]]
        A = (0.03, 0.0)
        B = ((tx - A[0]) / (tz + 0.03), 1.0)
        solid = lambda x, z: (lambda zs: zs is not None and zs <= z <= zs + SHELL)(prof[min(max(int(x * n), 0), n - 1)])
        steps, hit = [], None
        for i in range(41):
            u = i / 40
            x, z = A[0] + B[0] * u, A[1] + B[1] * u
            if not (0 <= x < 1 and 0 <= z <= 1):
                break
            steps.append((x, z))
            if i > 0:
                for k in range(1, 33):
                    v = (i - 1 + k / 32) / 40
                    q = (A[0] + B[0] * v, A[1] + B[1] * v)
                    if solid(*q):
                        hit = q
                        break
            if hit:
                break
        m = max(1, int(len(steps) * ramp(t, 0.8, 3.6)))
        start = P(*A)
        d.line((start, P(*steps[m - 1])), fill=WHITE, width=2)
        for j in range(m):
            dot(d, P(*steps[j]), 5, WHITE)
        dot(d, start, 9, WHITE)
        label(d, (start[0] + 14, start[1] - 38), "ray from the camera", WHITE, 24)
        done = hit and m == len(steps) and t > 3.8
        if done:
            q = P(*hit)
            d.ellipse((q[0] - 16, q[1] - 16, q[0] + 16, q[1] + 16), outline=WHITE, width=4)
            col = alb.getpixel((c0 + min(int(hit[0] * n), n - 1), ry))
            hx = X0 + 20
            d.line((q[0] - 18, q[1], hx + 250, q[1]), fill=WHITE, width=2)
            d.rounded_rectangle((hx + 206, q[1] - 22, hx + 250, q[1] + 22), 8, fill=col, outline=WHITE, width=2)
            label(d, (hx, q[1] - 17), "hit: its colour", WHITE, 26)
        legend(d, 400, 860, [("leaves, as the frame saw them", YELLOW), ("each dot: one step", WHITE)], 24)
        cap = "first step behind a leaf: that leaf is what the ray hit" if done else "every step so far is still in front of the leaves"
        if t > 0.9:
            pill(d, 540, 950, [(cap, WHITE)], 1.0, YELLOW if done else GREY, 28, filled=bool(done))
        footnote(d, t, "the real depth of one frame (the back of the crown left out) · up to 40 steps")

    # 9. the result beside the mesh
    def s_report(self, p, d, t):
        header(d, t, [[("The ", WHITE), ("stand-in", YELLOW), (" beside the ", WHITE), ("real tree", GREEN)]], "from any side, lit with its baked normal and sky; close up, softer")
        label(d, (60, 246), "Real model", GREEN)
        label(d, (552, 246), "Stand-in", YELLOW)
        text(d, (1020, 252), "camera circling", 24, GREY, FONT_R, "ra")
        tt = 3.0 + t * 2.0  # (the orbit at twice its pace: the turn is plain to see)
        panel(p, self.orbit_mesh.frame(tt), (60, 290, 468, 540), focus=(0.42, 0.5))
        panel(p, self.orbit_imp.frame(tt), (552, 290, 468, 540), focus=(0.42, 0.5))
        rich(d, (294, 910), [("22.1M triangles", GREEN)], 38, FONT_SB, "c")
        pill(d, 786, 935, [("1 box", YELLOW)], ramp(t, 0.6, 1.0))
        footnote(d, t, "the stand-in: paler, thin at the top, its shadow softer, no branches")

    # 10. shadows: the same march, toward the sun
    def s_shadow(self, p, d, t):
        header(d, t, [[("Shadows: ", WHITE), ("the march toward the sun", YELLOW)]], "from a point on the ground, march toward the sun through the frame")
        # left: the diagram, with the real coverage of the side frame
        PX, PY, PW, PH = 60, 290, 468, 540
        d.rounded_rectangle((PX, PY, PX + PW, PY + PH), 14, fill=PANEL)
        c = self.side_frame()
        msk = self.atlas.cell("mask", c).convert("L")
        tree = contain(self.atlas.cell("albedo", c), 180, 300)
        mk = contain(msk.convert("RGB"), 180, 300).convert("L")
        bx, by = PX + PW - 200, PY + 150
        gy = by + tree.height  # the ground
        p.paste(tree, (bx, by), mk)
        d.rectangle((bx, by, bx + tree.width, gy), outline=YELLOW, width=2)
        d.line((PX + 14, gy, PX + PW - 14, gy), fill=GREY, width=3)
        # the sun up to the right, 38 degrees over the horizon (left in the picture: rays go up-right)
        el = math.radians(38)
        dx, dy = math.cos(el), -math.sin(el)
        sun = (PX + PW - 60, PY + 60)
        d.ellipse((sun[0] - 22, sun[1] - 22, sun[0] + 22, sun[1] + 22), fill=YELLOW)
        label(d, (sun[0] - 30, sun[1] - 12), "sun", YELLOW, 24, "ra")
        xs = [PX + 24 + k * 30 for k in range(13)]
        shown = int(len(xs) * ramp(t, 0.6, 3.2)) if t > 0.6 else 0
        for k, x0 in enumerate(xs[:shown]):
            x, y, blocked = float(x0), float(gy), None
            while y > PY + 10 and x < PX + PW - 10:
                x += dx * 3
                y += dy * 3
                ix, iy = int(x - bx), int(y - by)
                if 0 <= ix < mk.width and 0 <= iy < mk.height and mk.getpixel((ix, iy)) > 128:
                    blocked = (x, y)
                    break
            end = blocked or (x, y)
            d.line((x0, gy, end[0], end[1]), fill=GREY if blocked else WHITE, width=2)
            if blocked:
                d.ellipse((end[0] - 5, end[1] - 5, end[0] + 5, end[1] + 5), outline=GREY, width=2)
            d.rectangle((x0 - 13, gy + 4, x0 + 13, gy + 14), fill=(8, 8, 8) if blocked else (226, 214, 160))
        text(d, (PX + 16, gy + 22), "the ground: dark where in shade", 22, GREY, FONT_R)
        legend(d, PX + 16, PY + PH - 44, [("hits a leaf: shade", GREY), ("reaches the sun: lit", WHITE)], 22)
        # right: the impostor's shadow in the engine
        label(d, (552, 246), "The stand-in's shadow", YELLOW)
        panel(p, self.shadow_imp.frame(t + 1.0), (552, 290, 468, 540))
        label(d, (60, 246), "Rays toward the sun", WHITE)
        footnote(d, t, "left: drawn with one frame's real leaves")

    # 11. near the camera
    def s_lod(self, p, d, t):
        header(d, t, [[("Near the camera: ", WHITE), ("the real model", GREEN)]], "across a band each ray picks one or the other, so no tree pops")
        # (the sweep, slowed while the near beech is inside the band: clip frames 94-120)
        if t < 1.4:
            f = 60 + 34 * t / 1.4
        elif t < 5.4:
            f = 94 + 26 * (t - 1.4) / 4.0
        else:
            f = 120 + 105 * min((t - 5.4) / 1.6, 1.0)
        fr = self.lod_sweep.frame(f / FPS)
        # (the picture cropped to the trees: less of the flat sky and ground of the engine's view)
        crop = (300, 30, 1380, 705)
        panel(p, fr.crop(crop), (60, 250, 960, 600))

        # the magnifier, four times, over the near beech's crown
        a = ramp(t, 1.6, 2.0) * (1 - ramp(t, 6.4, 6.8))
        if a > 0:
            src = (600, 170, 720, 290)
            k = 960 / (crop[2] - crop[0])
            sb = (60 + (src[0] - crop[0]) * k, 250 + (src[1] - crop[1]) * k, 60 + (src[2] - crop[0]) * k, 250 + (src[3] - crop[1]) * k)
            ib = (700, 290, 990, 580)
            zoom = fr.crop(src).resize((290, 290), Image.NEAREST)
            if a < 1:
                zoom = Image.blend(p.crop(ib), zoom, a)  # (fading over the picture, not through black)
            col = mix(WHITE, a)
            d.rectangle(sb, outline=col, width=2)
            d.line((sb[2], sb[1], ib[0], ib[1]), fill=col, width=2)
            d.line((sb[2], sb[3], ib[0], ib[3]), fill=col, width=2)
            p.paste(zoom, (ib[0], ib[1]))
            d.rectangle(ib, outline=col, width=3)
            if a > 0.5:
                d.rounded_rectangle((ib[0] - 60, ib[3] + 6, ib[2] + 14, ib[3] + 44), 8, fill=BG)
                label(d, (ib[0] + 135, ib[3] + 10), "× 4: each pixel one or the other", WHITE, 24, "ma")
        legend(d, 60, 862, [("real model", GREEN), ("both: the band", (150, 205, 90)), ("stand-in", YELLOW)], 24)
        # where this beech switches (the path's lod keys: the mesh distance for a 16 m tree; this
        # 26 m beech's LOD scale is 1.2, its band (lod - 6 .. lod + 6) x 1.2, README §6)
        keys = [(0.0, 4.0), (0.8, 4.0), (6.2, 60.0), (7.5, 60.0)]
        ct = f / FPS
        lod = keys[-1][1]
        for (t0, l0), (t1, l1) in zip(keys, keys[1:]):
            if t0 <= ct <= t1:
                u = (ct - t0) / (t1 - t0)
                lod = l0 + (l1 - l0) * u * u * (3 - 2 * u)
                break
        b0, b1 = max(lod - 6, 0) * 1.2, (lod + 6) * 1.2
        X0, X1, Y = 150, 1010, 950
        dmax = 80.0
        sx = lambda m: X0 + (X1 - X0) * min(max(m, 0), dmax) / dmax
        d.rounded_rectangle((X0, Y, X1, Y + 18), 6, fill=YELLOW)
        d.rectangle((X0, Y, sx(b1), Y + 18), fill=(150, 205, 90))
        d.rounded_rectangle((X0, Y, sx(b0), Y + 18), 6, fill=GREEN)
        for m in (0, 20, 40, 60, 80):
            text(d, (sx(m), Y + 24), f"{m} m", 23, GREY, FONT_R, "ma")
        # this beech, about 34 m from the camera
        bx = sx(34)
        d.polygon([(bx, Y - 4), (bx - 9, Y - 18), (bx + 9, Y - 18)], fill=WHITE)
        text(d, (bx, Y - 56), "the near beech, 34 m away", 24, WHITE, FONT_SB, "ma")
        text(d, (X0 - 14, Y - 6), "distance", 23, GREY, FONT_R, "ra")
        # (the caveat from the start of the card: the switch is moved out to show the band)
        text(d, (60, 214), "Demo: the switch sweeps out from the camera; normally this beech switches at 53–67 m", 24, WHITE, FONT_SB)

    # 12. what it costs
    def s_cost(self, p, d, t):
        header(d, t, [[("The whole forest: about 10 ms a frame", WHITE)]], "5.87M trees ray traced at 2560 × 1440, then cleaned up by an AI denoiser")
        rows = [("Clearing at eye level", 9.9), ("Forest interior", 10.5), ("From 45 m up", 8.6)]
        X0, X1 = 60, 900
        sc = (X1 - X0) / 18.0
        xr = X0 + 16.7 * sc
        BAR = (214, 211, 200)
        for k, (name, v) in enumerate(rows):
            y = 290 + k * 165
            label(d, (60, y), name, WHITE, 32)
            g = ramp(t, 0.5 + k * 0.35, 1.5 + k * 0.35)
            yy = y + 56
            d.rounded_rectangle((X0, yy, X1, yy + 52), 8, fill=PANEL)
            if g > 0:
                d.rounded_rectangle((X0, yy, X0 + max(16, v * sc * g), yy + 52), 8, fill=BAR)
            if g >= 1:
                text(d, (X0 + v * sc + 16, yy + 2), f"{v} ms", 40, WHITE, FONT_B)
        d.line((xr, 330, xr, 800), fill=GREY, width=2)
        text(d, (xr, 806), "16.7 ms = 60 frames a second", 23, GREY, FONT_R, "ma")
        text(d, (60, 880), "Without stand-ins there is no number to show: each beech alone is 316 instances,", 25, GREY, FONT_R)
        text(d, (60, 914), "and the engine stops at 8M instances, about 25,000 such trees, not 5.87M.", 25, GREY, FONT_R)
        footnote(d, t, "RTX 5080 graphics card · NVIDIA DLSS Ray Reconstruction")

    # 13. the globe
    def s_globe(self, p, d, t):
        header(d, t, [[("Then the whole Earth, full size", WHITE)]], "streamed in from orbit down to forests drawn as stand-ins")
        # (a moment on the whole Earth, quickly through the middle heights, then slowly to the lake)
        n = self.globe.n - 1
        if t < 0.7:
            f = 0
        elif t < 2.8:
            f = 0.55 * n * (t - 0.7) / 2.1
        else:
            f = 0.55 * n + 0.45 * n * min((t - 2.8) / 3.6, 1.0)
        panel(p, self.globe.frame(f / FPS), (60, 250, 960, 640))
        pill(d, 540, 960, [("Lake Como from 300 m: ", WHITE), ("15.7 ms", WHITE), (" a frame", WHITE)], ramp(t, 3.8, 4.2), WHITE, 32)
        footnote(d, t, "the globe adds terrain, water and clouds to the forest", 1036)

    # 14. side by side
    def s_table(self, p, d, t):
        header(d, t, [[("Side by side", WHITE)]], "one beech, near and far")
        c0, c1 = 430, 770
        label(d, (c0, 270), "Real model", GREEN, 32)
        label(d, (c1, 270), "Stand-in", YELLOW, 32)
        rows = [("Triangles", "22.1M", "none: one box"), ("In the scene", "316 parts", "1 box"), ("Drawn", "nearer than 53 m", "beyond 67 m"),
                ("Baked once", "—", "89.3 MB atlas")]
        for k, (name, a, b) in enumerate(rows):
            al = ramp(t, 0.3 + k * 0.35, 0.6 + k * 0.35)
            if al <= 0:
                continue
            y = 360 + k * 110
            d.line((60, y - 28, 1020, y - 28), fill=LINE, width=2)
            text(d, (60, y), name, 32, mix(GREY, al), FONT_R)
            text(d, (c0, y), a, 32, mix(GREEN, al), FONT_SB)
            text(d, (c1, y), b, 32, mix(YELLOW, al), FONT_SB)
        footnote(d, t, "for this 26 m beech; smaller plants switch nearer")

    # 15. title card over the dimmed opening
    def s_title(self, p, d, t):
        bg = Image.new("RGB", (W, H), BG)
        panel(bg, self.hook_lit.frame(4.4), (230, 250, 300, 380))
        panel(bg, self.hook_lod.frame(4.4), (550, 250, 300, 380))
        p.paste(Image.blend(Image.new("RGB", (W, H), BG), bg, 0.2))
        d = ImageDraw.Draw(p)
        rich(d, (540, 380), [("SmartImposter", YELLOW)], 74, FONT_H, "c")
        rich(d, (540, 480), [("ray-marched stand-ins", WHITE)], 50, FONT_H, "c")
        rich(d, (540, 544), [("for millions of trees", WHITE)], 50, FONT_H, "c")
        for k, line in enumerate(["Rust + Vulkan hardware ray tracing · DLSS Ray Reconstruction",
                                  "Plant models: Quixel Megascans (Fab)",
                                  "Octahedral impostors: Ryan Brucks (2018)"]):
            text(d, (540, 860 + k * 40), line, 26, GREY, FONT_R, "ma")


_video = None


def _render_slide(args):
    shots, out, k, first = args
    global _video
    if _video is None:
        _video = Video(shots)
    secs, fn = _video.slides[k]
    n = round(secs * FPS)
    for i in range(n):
        page = Image.new("RGB", (W, H), BG)
        fn(page, ImageDraw.Draw(page), i / FPS)
        page.save(os.path.join(out, f"{first + i:05d}.png"), compress_level=1)
    return n


if __name__ == "__main__":
    shots, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    v = Video(shots)
    if len(sys.argv) > 3:
        at = float(sys.argv[3])
        for k, (secs, fn) in enumerate(v.slides):
            page = Image.new("RGB", (W, H), BG)
            fn(page, ImageDraw.Draw(page), min(at, secs - 1 / FPS))
            page.save(os.path.join(out, f"slide{k:02d}.png"))
        sys.exit(0)
    starts, s = [], 0
    for secs, _ in v.slides:
        starts.append(s)
        s += round(secs * FPS)
    with ProcessPoolExecutor(8) as ex:
        total = sum(ex.map(_render_slide, [(shots, out, k, starts[k]) for k in range(len(v.slides))]))
    print(f"{total} frames, {total / FPS:.1f} s")
