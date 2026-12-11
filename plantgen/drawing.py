"""Stage 1, the drawing route: a structure drawing <-> a structure file.

A structure drawing is the picture the idea came from: the plant's wood drawn black, as thick as
it is, and the outline of each clump of foliage drawn green, on a light ground; seen from the side
and, if there is one, from above. Anything may have made it: a person, another program, or
`render` below (which is how every structure made here is saved for looking at).

`read` turns one back into a structure:

* the black is thinned to a skeleton (imageops.skeleton); a node's radius is how far it is from
  the edge of the black;
* the green outlines are closed and filled: what they enclose is the crown, which is covered
  with a grid of small clumps (imageops.cells);
* depth. With a top view: every clump of the side view takes the depth of the top view's clump
  it matches best (by its place across and its size), and a bough the mean slope of its clumps.
  Without: imageops.lift (boughs drawn short point at the viewer).

Colours of bark and leaf, the leaf's shape and the height in metres are not in a drawing: they
come from the hints.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

import imageops


def _load(path, least=1100):
    """The picture as floats 0..1, enlarged if it is small (a branch one pixel wide thins badly)."""
    im = Image.open(path).convert("RGB")
    k = max(1, int(np.ceil(least / max(im.size))))
    if k > 1:
        im = im.resize((im.width * k, im.height * k), Image.BICUBIC)
    return np.asarray(im).astype(float) / 255.0, k


def masks(rgb):
    """(wood, green outline) of a structure drawing."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    green = (g > r + 0.1) & (g > b + 0.1)
    # (a thin branch is a grey line once the picture is enlarged: darker than mid grey counts)
    wood = (mx < 0.6) & (mx - mn < 0.2) & ~ndimage.binary_dilation(green, iterations=1)
    return wood, green


def crown_mask(green, wood):
    """What the green outlines enclose. The outlines are open where branches enter them and
    where one lobe runs into the next, so they are closed with a reach of a twentieth of the
    drawing before the inside is filled."""
    reach = max(4, int(0.05 * max(green.shape)))
    pad = reach + 2
    g = np.pad(green, pad)
    # (closing with a disc of that radius, by two distance transforms)
    grown = ndimage.distance_transform_edt(~g) <= reach
    closed = ndimage.distance_transform_edt(grown) > reach
    solid = ndimage.binary_fill_holes(closed | g)
    return solid[pad:-pad, pad:-pad]


def read_view(path):
    """One view: (node xy px, parent, radius px, discs [(x, y, r, density)], image shape, zoom)."""
    rgb, zoom = _load(path)
    wood, green = masks(rgb)
    wood = ndimage.binary_closing(wood, iterations=1)
    pos, par, rad = imageops.skeleton(wood, every=max(5, int(0.012 * max(rgb.shape[:2]))))
    crown = crown_mask(green, wood)
    wide = np.nonzero(crown.any(0))[0]
    size = max(6.0, 0.085 * (wide.max() - wide.min())) if len(wide) else 6.0
    discs = imageops.cells(crown, crown.astype(float), size)
    return pos, par, rad, discs, rgb.shape[:2], zoom, dict(wood=wood, green=green, crown=crown)


def read(side, top=None, height=None, seed=0):
    """A structure's skeleton and clumps from a side view (and a top view). Metres, y up."""
    rng = np.random.default_rng(seed)
    pos, par, rad, discs, shape, _, dbg = read_view(side)
    if len(pos) == 0:
        raise SystemExit(f"{side}: no black skeleton found")
    foot = pos[0]
    top_row = min([pos[:, 1].min()] + [d[1] - d[2] for d in discs])
    px_h = foot[1] - top_row
    height = float(height or 12.0)
    m = height / px_h  # metres per pixel
    xy = np.stack([(pos[:, 0] - foot[0]) * m, (foot[1] - pos[:, 1]) * m], 1)
    cl = [((d[0] - foot[0]) * m, (foot[1] - d[1]) * m, d[2] * m) for d in discs]
    depth_r = [c[2] for c in cl]
    known = None
    if top is not None:
        tpos, tpar, trad, tdiscs, _, _, _ = read_view(top)
        if tdiscs:
            # the top view's scale: as wide as the side view's crown; its middle: its trunk (the
            # thickest of its wood), or the middle of its crown
            sx = [c[0] - c[2] for c in cl] + [c[0] + c[2] for c in cl]
            tx = [d[0] - d[2] for d in tdiscs] + [d[0] + d[2] for d in tdiscs]
            mt = (max(sx) - min(sx)) / max(max(tx) - min(tx), 1e-6)
            mid = tpos[np.argmax(trad)] if len(tpos) else np.array([np.mean([d[0] for d in tdiscs]), np.mean([d[1] for d in tdiscs])])
            off = 0.5 * (max(sx) + min(sx)) - (0.5 * (max(tx) + min(tx)) - mid[0]) * mt
            tops = [((d[0] - mid[0]) * mt + off, (d[1] - mid[1]) * mt, d[2] * mt) for d in tdiscs]
            used = np.zeros(len(tops), int)
            known = np.full(len(cl), np.nan)
            # each clump of the side view takes the depth of the top view's clump it matches
            # best: by its place across, its size, and how often that one is taken already
            mid_s = 0.5 * (max(sx) + min(sx))
            for k in np.argsort([-c[2] for c in cl]):
                # (the crown is no deeper at a height than the side view shows it wide there)
                wide = max(abs(o[0] - mid_s) + o[2] for o in cl if abs(o[1] - cl[k][1]) < 1.5 * cl[k][2])
                cost = [abs(t[0] - cl[k][0]) + 0.5 * abs(t[2] - cl[k][2]) + 0.35 * cl[k][2] * used[j] + (1e3 if abs(t[1]) > wide else 0.0) for j, t in enumerate(tops)]
                j = int(np.argmin(cost))
                used[j] += 1
                known[k] = tops[j][1]
                depth_r[k] = tops[j][2]
    pos3, c3 = imageops.lift(xy, par, rad * m, cl, rng, known)
    radius = rad * m
    cr = np.array([c[2] for c in cl])
    cz = np.array(depth_r)
    if known is None:
        # no top view: the boughs again a quarter turn round, and the crown round its axis (the
        # stem's line up to the fork, the crown's middle above it)
        trunk = imageops.chains(xy, par, rad)[1][0][2]
        fork = xy[trunk[max(len(trunk) * 2 // 3, 1) - 1]]
        mid_x = float(np.mean([c[0] for c in cl]))
        low = min(c[1] - c[2] for c in cl)

        def axis_x(y):
            if y <= fork[1]:
                return xy[trunk[int(np.argmin(np.abs(xy[trunk, 1] - y)))], 0]
            f = min((y - fork[1]) / max(low + 0.3 * (height - low) - fork[1], 1e-6), 1.0)
            return fork[0] * (1 - f) + mid_x * f

        pos3, par, radius, _, _ = imageops.revolve(pos3, par, radius, np.zeros((0, 3)), np.zeros(0), rng)
        clumps = imageops.rings(cl, [0.8] * len(cl), axis_x, rng)
    else:
        clumps = [dict(center=[float(x) for x in c3[k]], radii=[float(cr[k]), float(cr[k] * 0.8), float(cz[k])], density=0.8) for k in range(len(c3))]
    skeleton = [dict(id=i, parent=int(par[i]), pos=[float(x) for x in pos3[i]], radius=float(radius[i])) for i in range(len(pos3))]
    return dict(height=height, skeleton=skeleton, clumps=clumps, free_clumps=known is None, habit={"hollow": 0.0}), dbg


# ------------------------------------------------------------------------------------ render

def render(struct, path=None, px=900, views=("side", "top")):
    """The structure as a drawing: black wood, green clump outlines; the side and from above.
    Returns the picture (and saves it; `path` + `_side.png` / `_top.png` singly as well)."""
    S = 3
    sk = struct["skeleton"]
    ids = {n["id"]: n for n in sk}
    pts = np.array([n["pos"] for n in sk], float)
    cen = np.array([c["center"] for c in struct["clumps"]], float)
    rad = np.array([c["radii"] for c in struct["clumps"]], float)
    lo = np.minimum(pts.min(0), (cen - rad).min(0))
    hi = np.maximum(pts.max(0), (cen + rad).max(0))
    span = max(hi[1] - lo[1], hi[0] - lo[0], hi[2] - lo[2]) * 1.08
    k = px * S / span
    cx, cz = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[2] + hi[2])
    out = []
    for view in views:
        im = Image.new("RGB", (px * S, px * S), (255, 255, 255))
        d = ImageDraw.Draw(im)

        def at(p):
            if view == "side":
                return (px * S / 2 + (p[0] - cx) * k, px * S * 0.97 - (p[1] - lo[1]) * k)
            return (px * S / 2 + (p[0] - cx) * k, px * S / 2 + (p[2] - cz) * k)

        for c, r in zip(cen, rad):
            a = at(c)
            ry = r[1] if view == "side" else r[2]
            d.ellipse([a[0] - r[0] * k, a[1] - ry * k, a[0] + r[0] * k, a[1] + ry * k], outline=(30, 160, 40), width=max(2, S * 2))
        for n in sk:
            if n["parent"] in ids:
                p = ids[n["parent"]]
                w = max(S * 1.6, (n["radius"] + p["radius"]) * k)
                a, b = at(p["pos"]), at(n["pos"])
                d.line([a, b], fill=(0, 0, 0), width=int(round(w)))
                rr = w / 2
                d.ellipse([b[0] - rr, b[1] - rr, b[0] + rr, b[1] + rr], fill=(0, 0, 0))
        out.append(im.resize((px, px), Image.LANCZOS))
    both = Image.new("RGB", (px * len(out), px), (255, 255, 255))
    for i, im in enumerate(out):
        both.paste(im, (i * px, 0))
    if path:
        both.save(path + ".png")
        for im, view in zip(out, views):
            im.save(f"{path}_{view}.png")
    return both
