"""Leaves: their outline, their mesh and their textures.

A broadleaf is a small mesh cut to the leaf's outline (two rows of triangles either side of the
midrib, folded a little along it and curled towards the tip), so nothing is alpha tested and the
texture only has to carry the veins and the colour. Four pictures of the leaf sit side by side in
the texture (a typical one, a paler, a darker, one going yellow at the edge); each leaf uses one.

Needles are too many for that (a pine carries millions): a needle species is drawn as cards
round its twigs, with the needles painted on them and the rest cut away by the texture's alpha
(`"alpha": true` in the pack, the engine's route for Megascans cards).

Textures, as the engine reads them (tri.rchit): `_CA` sRGB colour + alpha; `_NT` normal x, y
(DirectX) and translucency in blue.
"""
import numpy as np
from PIL import Image

CELLS = 4
PETIOLE = 0.14  # of the blade's length
XPAD = 1.2      # the cell is this much wider than the blade
YPAD = 1.03


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def half_width(shape, t):
    """The blade's half width (0..1 of the greatest) at t = 0 (base) .. 1 (tip)."""
    t = np.clip(np.asarray(t, float), 0.0, 1.0)
    if shape in ("ovate", "pinnate"):
        w = np.sin(np.pi * t ** 0.68) ** 0.85
    elif shape == "lanceolate":
        w = np.sin(np.pi * t ** 0.62) ** 1.15
    elif shape == "obovate":
        w = np.sin(np.pi * t ** 1.45) ** 0.85
    elif shape == "round":
        w = np.sqrt(np.clip(1.0 - (2.0 * t - 1.0) ** 2, 0.0, 1.0)) ** 0.9
    elif shape == "lobed":
        # (an oak: four or five rounded lobes a side, deepest in the middle of the blade)
        env = np.sin(np.pi * t ** 1.15) ** 0.6
        w = env * (0.64 + 0.36 * np.cos(2.0 * np.pi * 4.5 * t + np.pi) * np.sin(np.pi * t) ** 0.5)
    else:  # elliptic
        w = np.sin(np.pi * t) ** 0.8
    return np.clip(w, 0.0, None)


def segments(shape):
    if shape == "lobed":
        return np.linspace(0.0, 1.0, 19)
    if shape == "round":
        return np.array([0.0, 0.06, 0.18, 0.35, 0.5, 0.65, 0.82, 0.94, 1.0])
    return np.array([0.0, 0.1, 0.26, 0.45, 0.65, 0.84, 1.0])


def cell_uv(x_n, t, cell):
    """Texture coordinates of a point of leaf `cell`: x_n in half widths, t along the midrib."""
    u = 0.5 + np.asarray(x_n) / (2.0 * XPAD)
    v = 1.0 - (np.asarray(t) + PETIOLE) / ((1.0 + PETIOLE) * YPAD)
    return np.stack([(cell + u) / CELLS, v], -1)


def blade(shape, length, width, rng, cell=0, fold=None, curl=None, petiole=True, ts=None):
    """One leaf: (positions, uvs, triangles). Base at the origin, midrib along +y, upper side +z."""
    ts = segments(shape) if ts is None else ts
    w = half_width(shape, ts)
    w = w / max(half_width(shape, np.linspace(0, 1, 101)).max(), 1e-6)
    fold = rng.uniform(0.05, 0.22) if fold is None else fold     # the two halves lifted (radians)
    curl = rng.uniform(0.02, 0.22) if curl is None else curl     # the tip bent down
    twist = rng.uniform(-0.25, 0.25)
    hw = 0.5 * width
    y = ts * length
    zc = -curl * length * ts ** 2
    pos, uv = [], []
    for k in range(len(ts)):
        ang = twist * ts[k]
        for side in (-1.0, 0.0, 1.0):
            x = side * w[k] * hw
            z = abs(x) * np.tan(fold) * (1.0 + 0.4 * np.sin(6.0 * ts[k] + side))
            xr, zr = x * np.cos(ang) - z * np.sin(ang), x * np.sin(ang) + z * np.cos(ang)
            pos.append([xr, y[k], zr + zc[k]])
            uv.append(cell_uv(side * w[k], ts[k], cell))
    tris = []
    for k in range(len(ts) - 1):
        l0, m0, r0, l1, m1, r1 = 3 * k, 3 * k + 1, 3 * k + 2, 3 * k + 3, 3 * k + 4, 3 * k + 5
        tris += [[l0, m0, m1], [l0, m1, l1], [m0, r0, r1], [m0, r1, m1]]
    if petiole:
        pw = 0.045
        base = len(pos)
        for yy in (-PETIOLE * length, 0.0):
            for side in (-1.0, 1.0):
                pos.append([side * pw * hw, yy, 0.0])
                uv.append(cell_uv(side * pw, yy / length, cell))
        tris += [[base, base + 1, base + 3], [base, base + 3, base + 2]]
    pos, uv, tris = np.array(pos), np.array(uv), np.array(tris)
    # drop the triangles that have no area (the base and the tip are points)
    a = np.linalg.norm(np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]), axis=1)
    tris = tris[a > 1e-12]
    if petiole:
        pos[:, 1] += PETIOLE * length  # the petiole's foot at the origin
    return pos, uv, tris


def pinnate(length, width, pairs, rng, cell=0):
    """A compound leaf: a rachis with `pairs` of leaflets and one at the end (rowan, ash, acacia)."""
    pos, uv, tris = [], [], []
    n = 0

    def add(p, u, t):
        nonlocal n
        pos.append(p)
        uv.append(u)
        tris.append(t + n)
        n += len(p)

    lf_len = min(0.42 * width, 1.9 * length / (pairs + 1.5))
    lf_wid = 0.36 * lf_len
    sag = rng.uniform(0.05, 0.25)
    # the rachis: a narrow strip, in the petiole's part of the picture
    ys = np.linspace(0.0, length, 6)
    rw = 0.012 * length
    rp, ru, rt = [], [], []
    for k, yy in enumerate(ys):
        z = -sag * length * (yy / length) ** 2
        for side in (-1.0, 1.0):
            rp.append([side * rw, yy, z])
            ru.append(cell_uv(side * 0.03, -PETIOLE * 0.5, cell))
        if k:
            a = 2 * k - 2
            rt += [[a, a + 1, a + 3], [a, a + 3, a + 2]]
    add(np.array(rp), np.array(ru), np.array(rt))
    places = [(0.22 + 0.74 * (k + 0.5) / pairs, s) for k in range(pairs) for s in (-1.0, 1.0)] + [(1.0, 0.0)]
    for t, side in places:
        # (a leaflet is small: four triangles, a diamond, carry its picture)
        p, u, tr = blade("elliptic", lf_len * rng.uniform(0.85, 1.1) * (1.0 - 0.25 * abs(t - 0.5)), lf_wid * 1.25, rng, cell, petiole=False, ts=np.array([0.0, 0.5, 1.0]))
        ang = side * np.radians(rng.uniform(55, 72))
        c, s = np.cos(ang), np.sin(ang)
        tilt = rng.uniform(-0.25, 0.15)
        q = np.stack([p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c, p[:, 2] + p[:, 1] * tilt], 1)
        q += [0.0, t * length, -sag * length * t ** 2]
        add(q, u, tr)
    return np.concatenate(pos), np.concatenate(uv), np.concatenate(tris)


def _noise(rng, h, w, sy, sx):
    f = np.fft.fft2(rng.standard_normal((h, w)))
    ky, kx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    n = np.real(np.fft.ifft2(f * np.exp(-0.5 * ((ky * sy) ** 2 + (kx * sx) ** 2) * (2 * np.pi) ** 2)))
    return (n - n.mean()) / (n.std() + 1e-9)


def leaf_textures(shape, colour, rng, cell_px=(256, 512)):
    """(CA, NT) images of the broadleaf's four pictures. The blade's colour fills the whole
    image (alpha 255): the mesh is the outline, and the mips never bleed a background in."""
    cw, ch = cell_px
    base = srgb_to_linear(colour)
    shp = "elliptic" if shape == "pinnate" else shape
    vs, us = np.mgrid[0:ch, 0:cw]
    u, v = (us + 0.5) / cw, (vs + 0.5) / ch
    xn = (u - 0.5) * 2.0 * XPAD
    t = (1.0 - v) * (1.0 + PETIOLE) * YPAD - PETIOLE
    wmax = half_width(shp, np.linspace(0, 1, 201)).max()
    w = half_width(shp, t) / wmax
    rel = np.abs(xn) / np.maximum(w, 1e-3)
    ca = np.zeros((ch, cw * CELLS, 4), "u1")
    nt = np.zeros((ch, cw * CELLS, 3), "u1")
    # (cell: brightness, how far towards yellow, how far towards brown at the edge)
    looks = [(1.0, 0.0, 0.0), (1.3, 0.14, 0.0), (0.6, -0.08, 0.05), (0.95, 0.3, 0.4)]
    yellow = np.array([0.55, 0.42, 0.05])
    brown = np.array([0.20, 0.11, 0.04])
    for cell, (gain, yel, edge_brown) in enumerate(looks):
        midrib = np.exp(-(xn / 0.055) ** 2)
        nv = 7.5 if shp != "lanceolate" else 11.0
        ph = t * nv - np.abs(xn) * 1.1 + 0.15 * np.sin(cell * 1.7)
        vein = np.exp(-(((ph % 1.0) - 0.5) / 0.07) ** 2) * np.clip(1.0 - rel, 0.0, 1.0) ** 0.4 * (t > 0.02)
        blot = _noise(rng, ch, cw, 40, 40)
        fine = _noise(rng, ch, cw, 4, 4)
        margin = np.clip((rel - 0.72) / 0.28, 0.0, 1.0)
        col = base * gain
        col = col * (1.0 - abs(yel)) + (yellow * np.linalg.norm(base) * 1.6 if yel > 0 else col * 0.8) * abs(yel)
        img = col[None, None, :] * (1.0 + 0.10 * blot + 0.04 * fine)[..., None]
        img = img * (1.0 - 0.14 * margin[..., None])
        img = img * (1.0 - edge_brown * margin[..., None]) + brown * (edge_brown * margin[..., None])
        pale = np.clip(col * 1.9 + 0.02, 0, 1)
        k = np.clip(0.75 * midrib + 0.35 * vein, 0.0, 0.85)[..., None]
        img = img * (1.0 - k) + pale * k
        ca[:, cell * cw:(cell + 1) * cw, :3] = (linear_to_srgb(img) * 255.0 + 0.5).astype("u1")
        ca[:, cell * cw:(cell + 1) * cw, 3] = 255
        height = -0.9 * midrib - 0.45 * vein + 0.12 * blot + 0.05 * fine
        gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 1.6
        gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 1.6
        n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        trans = np.clip(0.82 - 0.45 * midrib - 0.18 * vein + 0.05 * blot, 0.1, 1.0)
        nt[:, cell * cw:(cell + 1) * cw] = (np.stack([n[..., 0] * 0.5 + 0.5, n[..., 1] * 0.5 + 0.5, trans], -1) * 255.0 + 0.5).astype("u1")
    return Image.fromarray(ca, "RGBA"), Image.fromarray(nt, "RGB")


# ------------------------------------------------------------------------------------ needles

NEEDLE_ANGLE = 52.0  # degrees between a needle and its twig


def needle_textures(colour, twig_colour, rng, px=(512, 1024), per_side=70):
    """(CA, NT) of a needle card: a twig up the middle with needles leaving it on both sides,
    pointing forwards; everything else transparent. Drawn at 4x and reduced, so a needle's edge
    is a ramp of alpha and its cover holds in the mips."""
    w, h = px
    S = 3
    W, H = w * S, h * S
    from PIL import ImageDraw

    base = srgb_to_linear(colour)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    a = np.radians(NEEDLE_ANGLE)
    reach = 0.47 * W / np.sin(a)
    for k in range(per_side * 2):
        side = -1.0 if k % 2 else 1.0
        y0 = H * (0.985 - 0.93 * rng.uniform(0.0, 1.0))
        ang = a + rng.normal(0.0, 0.16)
        ln = reach * rng.uniform(0.72, 1.0)
        x1, y1 = W / 2 + side * ln * np.sin(ang), y0 - ln * np.cos(ang)
        g = rng.uniform(0.72, 1.3)
        c = linear_to_srgb(base * g * np.array([rng.uniform(0.9, 1.12), 1.0, rng.uniform(0.85, 1.1)]))
        d.line([(W / 2, y0), (x1, y1)], fill=tuple(int(x * 255) for x in c) + (255,), width=int(S * rng.uniform(3.2, 4.6)))
    tc = tuple(int(x * 255) for x in np.clip(twig_colour, 0, 1)) + (255,)
    d.line([(W / 2, H), (W / 2, H * 0.03)], fill=tc, width=int(S * 7))
    img = img.resize((w, h), Image.LANCZOS)
    arr = np.asarray(img).astype(float)
    # the colour under the transparent texels: the needles' own (no dark fringe in the mips)
    fill = linear_to_srgb(base) * 255.0
    alpha = arr[..., 3:4] / 255.0
    rgb = np.where(alpha > 0.02, arr[..., :3] / np.maximum(alpha, 1e-3) * np.minimum(alpha * 50, 1) + fill * (1 - np.minimum(alpha * 50, 1)), fill)
    ca = np.concatenate([np.clip(rgb, 0, 255), np.clip(alpha * 255.0 * 1.25, 0, 255)], -1).astype("u1")
    nt = np.zeros((h, w, 3), "u1")
    nt[..., 0] = 128
    nt[..., 1] = 128
    nt[..., 2] = 150
    return Image.fromarray(ca, "RGBA"), Image.fromarray(nt, "RGB")


def brush(points, needle_len, rng, planes=3):
    """Needle cards round a twig (a polyline): `planes` strips through its axis, each the
    picture of the twig with its needles. (positions, uvs, triangles), both faces seen."""
    points = np.asarray(points, float)
    seg = np.diff(points, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    s = np.concatenate([[0.0], np.cumsum(ln)])
    total = max(s[-1], 1e-6)
    hw = needle_len * np.sin(np.radians(NEEDLE_ANGLE))
    # the picture is 2 hw wide and 4 hw tall: it repeats along a long twig
    rep = max(1.0, round(total / (4.0 * hw)))
    tang = np.gradient(points, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    ref = np.array([0.0, 0.0, 1.0]) if abs(tang[0][2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    pos, uv, tris = [], [], []
    roll0 = rng.uniform(0, np.pi)
    for pl in range(planes):
        ang = roll0 + np.pi * pl / planes
        base = len(pos)
        for k, p in enumerate(points):
            side = np.cross(tang[k], ref)
            side /= max(np.linalg.norm(side), 1e-9)
            up = np.cross(side, tang[k])
            dvec = side * np.cos(ang) + up * np.sin(ang)
            v = 1.0 - (s[k] / total) * rep
            # (the needles point forwards: the card's edge runs ahead of the twig's point)
            ahead = tang[k] * needle_len * np.cos(np.radians(NEEDLE_ANGLE)) * 0.0
            pos += [p - dvec * hw + ahead, p + dvec * hw + ahead]
            uv += [[0.0, v], [1.0, v]]
            if k:
                a = base + 2 * k - 2
                tris += [[a, a + 1, a + 3], [a, a + 3, a + 2]]
    return np.array(pos), np.array(uv), np.array(tris)
