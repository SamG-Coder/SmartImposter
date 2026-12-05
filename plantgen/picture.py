"""Stage 1, the picture route: a photo or a render of one plant -> a structure.

What is measured from the picture, with no model and no person in the loop:

* *the plant against its background.* A picture with an alpha channel: the alpha. A plain
  background (a render on grey, an illustration on white): what differs from the colour of the
  picture's border. A plant against the sky on open ground: what differs, row by row, from that
  row's colour at the picture's two sides; below the horizon only what differs in *hue* (a
  shadow on the ground is the ground's colour, darker). A mask given with `--mask` overrides all.
* *wood and leaves*, by colour: green and yellow-green with some saturation is leaf; the rest of
  the plant, where it hangs together with the trunk's foot, is wood.
* *the trunk and the boughs that can be seen*: the wood's skeleton and its thickness
  (imageops.skeleton), from the foot up to where the leaves hide it.
* *the crown*: the leaves' mask, blurred to clumps and covered with discs, each with the share
  of it the leaves fill (the sky that shows through).
* *the colours*: the leaves' and the bark's hue from their pixels of middling brightness (not the
  highlights, not the shade); how bright the bark is beside the leaves.

What a single picture cannot give, and where it comes from instead:

* *scale*: `height` in the hints (else 12 m for a tree, 1.5 m for a shrub);
* *depth*: assumed. The boughs seen are turned out of the picture's plane (imageops.lift), and
  each clump of the outline is repeated round the trunk's axis, as far out as it was seen;
* *the wood inside the crown*: not seen, grown by stage 2;
* *the leaf's shape and size, the bark's kind*: the hints (a person or a model that has looked at
  the picture, or knows the species), else the defaults.
"""
import numpy as np
from PIL import Image
from scipy import ndimage

import imageops
from leaves import linear_to_srgb, srgb_to_linear


def load(path, most=1300):
    im = Image.open(path)
    alpha = None
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        im = im.convert("RGBA")
        alpha = np.asarray(im)[..., 3].astype(float) / 255.0
        if alpha.min() > 0.98:
            alpha = None
    k = min(1.0, most / max(im.size))
    if k < 1.0:
        size = (int(im.width * k), int(im.height * k))
        if alpha is not None:
            alpha = np.asarray(Image.fromarray((alpha * 255).astype("u1")).resize(size, Image.LANCZOS)).astype(float) / 255.0
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im.convert("RGB")).astype(float) / 255.0, alpha


def foreground(rgb, alpha=None):
    """(the plant's mask, how it was found, the background's colour behind every pixel, the foot's
    row if the picture has a ground)."""
    h, w, _ = rgb.shape
    m = max(2, int(0.03 * min(h, w)))
    border = np.concatenate([rgb[:m].reshape(-1, 3), rgb[:, :m].reshape(-1, 3), rgb[:, -m:].reshape(-1, 3), rgb[-m:].reshape(-1, 3)])
    if alpha is not None:
        return alpha > 0.5, "alpha", None, None, None
    # a plain background: most of the border is one colour (the plant may reach the border)
    bg = np.median(border, 0)
    same = np.abs(border - bg).max(-1) < 0.05
    if same.mean() > 0.6:
        border = border[same]
        d = np.abs(rgb - bg).max(-1)
        # (a leaf in the shade is as dark as a dark background, but it is green: that counts too)
        tint = rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2]) - (bg[1] - max(bg[0], bg[2]))
        mask = (d > max(0.07, 4.0 * border.std(0).mean())) | (tint > 0.02)
        mask = ndimage.binary_closing(mask, iterations=2) & ndimage.binary_dilation(mask, iterations=2)
        return mask, "plain background", np.broadcast_to(bg, rgb.shape), None, None
    # sky above, ground below: each row against its own two ends
    side = max(4, int(0.06 * w))
    ends = np.concatenate([rgb[:, :side], rgb[:, -side:]], 1)
    row = np.median(ends, 1)
    # (a bough that reaches the picture's edge is in a few rows' ends: a row's colour is the
    # middle one of its neighbours', which those rows do not move)
    row = ndimage.median_filter(row, size=(max(5, h // 12) | 1, 1), mode="nearest")
    lum = np.median(ends, 1).mean(-1)
    grad = np.abs(np.diff(ndimage.gaussian_filter1d(lum, 1.0)))
    horizon = int(np.argmax(grad[h // 6:]) + h // 6) + 1
    # (the sky's rows and the ground's smoothed apart: nothing is averaged across the horizon)
    k = max(3, h // 100)
    row[:horizon] = ndimage.uniform_filter1d(row[:horizon], size=min(k, max(horizon, 1)), axis=0, mode="nearest")
    row[horizon:] = ndimage.uniform_filter1d(row[horizon:], size=min(k, max(h - horizon, 1)), axis=0, mode="nearest")
    noise = ndimage.uniform_filter1d(ends.std(1).mean(-1), size=max(3, h // 50))
    bg = np.broadcast_to(row[:, None, :], rgb.shape)
    d = np.abs(rgb - bg).max(-1)
    mask = d > np.maximum(0.09, 3.5 * noise)[:, None]
    # (a streak of cloud differs from its row's ends as well, but it is sky-coloured: as blue
    # for its brightness as the sky at the picture's sides is, which no leaf or bark is)
    share = rgb[..., 2] / np.maximum(rgb.sum(-1), 1e-3)
    sky = ends[:max(horizon - 3, 1)]
    sky_share = sky[..., 2] / np.maximum(sky.sum(-1), 1e-3)
    mask &= (share < np.percentile(sky_share, 2) - 0.006) | (rgb.mean(-1) < bg.mean(-1) - 0.25)
    mask[max(horizon - 2, 0):] = False
    # below the horizon the plant is its trunk: the run of the mask that stands on the horizon,
    # followed down to its foot (the ground's shadows and tufts beside it are not the plant)
    foot = horizon
    above = mask[max(horizon - 14, 0):max(horizon - 3, 1)]
    cols = above.mean(0) > 0.7
    lab, n = ndimage.label(cols)
    if n:
        xs = np.nonzero(mask[:horizon].any(0))[0]
        mid = np.median(np.nonzero(mask[:horizon])[1])
        runs = [(np.nonzero(lab == i)[0].min(), np.nonzero(lab == i)[0].max()) for i in range(1, n + 1)]
        x0, x1 = min(runs, key=lambda r: abs(0.5 * (r[0] + r[1]) - mid))
        pad = max(3, int(0.8 * (x1 - x0 + 1)))
        a, b = max(x0 - pad, 0), min(x1 + pad + 1, w)
        mask[horizon - 3:horizon, x0:x1 + 1] = True
        gap = 0
        for y in range(horizon - 2, h):
            run = d[y, a:b] > 0.06
            # (the trunk: a run about as wide as it was above, not the whole corridor)
            if run.sum() >= 0.4 * (x1 - x0 + 1) and run.sum() <= 0.9 * (b - a):
                mask[y, a:b] = run
                foot, gap = y, 0
            else:
                gap += 1
                if gap > 3:
                    break
    return mask, f"sky and ground (horizon at row {horizon} of {h})", bg, foot, horizon


def classify(rgb, mask, bg, foot_row, top_row, horizon=None):
    """(leaf mask, wood mask). A pixel at the edge of a leaf is part leaf and part sky, and that
    mixture is as grey as pale bark, so greyness does not tell wood. What does: bark is redder
    (less green for its red) than the leaves and than the sky, and so than any mixture of the
    two. The bark's own redness is read at the plant's foot."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    green = mask & (g >= r * 0.98) & (g > b * 1.12) & (sat > 0.18)
    if green.sum() < 20:
        return green, mask & ~green
    red = (r - g) / np.maximum(r + g + b, 1e-3)
    span = max(foot_row - top_row, 10)
    low = np.zeros_like(mask)
    low[max(int(foot_row - 0.12 * span), 0):foot_row + 1] = True
    base = mask & low & ~green
    if base.sum() < 12:
        return mask, np.zeros_like(mask)  # no wood to be seen
    red_bark = float(np.median(red[base]))
    if bg is None:
        bg = np.broadcast_to(np.median(rgb[~mask], 0) if (~mask).any() else np.ones(3), rgb.shape)
    red_bg = (bg[..., 0] - bg[..., 1]) / np.maximum(bg.sum(-1), 1e-3)
    other = np.maximum(float(np.median(red[green])), red_bg)
    # (and no yellower than the bark: a leaf in the shade is dull and olive, with little blue)
    blue = b / np.maximum(r + g + b, 1e-3)
    blue_bark = float(np.median(blue[base]))
    wood = mask & ~green & (red > 0.5 * (red_bark + other)) & (red_bark > other + 0.008) & (blue > blue_bark - 0.045)
    if horizon is not None:
        wood[horizon - 3:] = mask[horizon - 3:]  # below the horizon the mask is the trunk (foreground)
    # wood is a thing that hangs together: single pixels of it among the leaves are not
    near = ndimage.uniform_filter(wood.astype(float), 3) * 9
    wood &= near >= 3
    return mask & ~wood, wood


def full_green(rgb, leaf):
    """The pixels that are leaf all over (not a leaf's edge mixed with the sky)."""
    mx, mn = rgb.max(-1), rgb.min(-1)
    return leaf & (rgb[..., 1] >= rgb[..., 0] * 0.98) & (rgb[..., 1] > rgb[..., 2] * 1.25) & ((mx - mn) / np.maximum(mx, 1e-3) > 0.3)


def tidy(pos, par, rad, least):
    """The skeleton of a mask of wood has the mask's faults: steps where pieces were joined,
    stubs. The trunk and the boughs longer than `least` pixels are kept, and each is smoothed."""
    of, br = imageops.chains(pos * np.array([1.0, -1.0]), par, rad)
    n = len(par)
    ch = [[] for _ in range(n)]
    for i in range(1, n):
        ch[par[i]].append(i)
    reach = np.zeros(n)
    for i in range(n - 1, 0, -1):
        reach[par[i]] = max(reach[par[i]], reach[i] + np.linalg.norm(pos[i] - pos[par[i]]))
    keep = np.zeros(n, bool)
    keep[br[0][2]] = True
    for foot, order, nodes in br[1:]:
        if keep[foot] and reach[nodes[0]] + np.linalg.norm(pos[nodes[0]] - pos[foot]) >= least:
            keep[nodes] = True
    sm = pos.copy()
    for _ in range(6):
        nxt = sm.copy()
        for foot, order, nodes in br:
            for a in range(1, len(nodes) - 1):
                nxt[nodes[a]] = 0.25 * sm[nodes[a - 1]] + 0.5 * sm[nodes[a]] + 0.25 * sm[nodes[a + 1]]
        sm = nxt
    new = -np.ones(n, int)
    new[keep] = np.arange(keep.sum())
    return sm[keep], np.array([new[par[i]] if par[i] >= 0 else -1 for i in np.nonzero(keep)[0]]), rad[keep]


def read(path, hints=None, mask_path=None, seed=0):
    """(structure pieces: height, skeleton, clumps, bark colour, leaf colour, habit guesses;
    notes on how each was found; pictures for looking at)."""
    hints = hints or {}
    rng = np.random.default_rng(seed)
    rgb, alpha = load(path)
    h, w, _ = rgb.shape
    notes = {}
    mk, how, bg, foot_seen, horizon = foreground(rgb, alpha)
    if mask_path:
        mk = np.asarray(Image.open(mask_path).convert("L").resize((w, h))) > 127
        how, foot_seen, horizon = "mask given", None, None
    notes["plant found by"] = how
    # specks far from the plant are not it: keep what lies within the bulk of the mask
    ys, xs = np.nonzero(mk)
    if len(ys) < 50:
        raise SystemExit(f"{path}: no plant found against its background (give --mask)")
    x0, x1 = np.percentile(xs, [0.3, 99.7])
    y0 = np.percentile(ys, 0.2)
    mk[:, : max(int(x0) - 3, 0)] = False
    mk[:, int(x1) + 4:] = False
    foot_row = int(foot_seen if foot_seen is not None else np.nonzero(mk.any(1))[0].max())
    top_row = int(y0)
    leaf, wood = classify(rgb, mk, bg, foot_row, top_row, horizon)

    # the wood that hangs together with the foot of the plant
    # (the leaves cut a bough into pieces: pieces a few pixels apart are one bough)
    joined = ndimage.binary_closing(wood, structure=np.ones((3, 3)), iterations=max(2, int(0.004 * h)))
    # (and a trunk the crown hides in places is one trunk: pieces above one another)
    joined |= ndimage.binary_closing(np.pad(wood, ((h // 20, h // 20), (0, 0))), structure=np.ones((max(3, int(0.035 * h)), 1)))[h // 20:-(h // 20)]
    lab, n = ndimage.label(joined, structure=np.ones((3, 3)))
    trunk_wood = np.zeros_like(wood)
    if n:
        sizes = np.asarray(ndimage.sum(joined, lab, range(1, n + 1)))
        lows = np.asarray(ndimage.maximum(np.arange(h)[:, None] * np.ones((1, w)), lab, range(1, n + 1)))
        cand = np.nonzero(lows >= foot_row - 0.04 * (foot_row - top_row))[0]
        if len(cand):
            trunk_wood = lab == cand[np.argmax(sizes[cand])] + 1
    leaf = mk & ~trunk_wood
    has_trunk = trunk_wood.sum() > 0.0015 * mk.sum()
    px_h = max(foot_row - top_row, 10)
    kind = hints.get("kind") or ("tree" if has_trunk else "shrub")
    height = float(hints.get("height") or (12.0 if kind == "tree" else 1.5))
    m = height / px_h
    notes["height"] = "hint" if hints.get("height") else "default (a picture has no scale)"

    if has_trunk:
        pos, par, rad = imageops.skeleton(trunk_wood, every=max(5, int(0.012 * h)))
        # (no bough is thicker than what carries it)
        # (and the foot, where shadow and grass join the trunk in the mask, is no wider than
        # the stem a little way up, plus a flare)
        up = (foot_row - pos[:, 1]) / max(foot_row - top_row, 1)
        stem = rad[(up > 0.1) & (up < 0.22)]
        if len(stem):
            rad[up <= 0.1] = np.minimum(rad[up <= 0.1], 1.12 * np.median(stem))
        pos, par, rad = tidy(pos, par, rad, 0.05 * (foot_row - top_row))
        for i in range(1, len(pos)):
            rad[i] = min(rad[i], rad[par[i]])
    else:
        pos = np.zeros((0, 2))
    if len(pos) < 2:
        # no wood to be seen (a bush in leaf): a short stem under the middle of the mask
        cx = float(np.mean(np.nonzero(mk)[1]))
        pos = np.array([[cx, foot_row], [cx, foot_row - 0.15 * px_h]])
        par = np.array([-1, 0])
        rad = np.array([0.012 * px_h, 0.008 * px_h])
        notes["skeleton"] = "no wood visible: a short stem assumed under the crown"
    else:
        notes["skeleton"] = f"{len(pos)} nodes from the visible wood"
    foot = pos[0].copy()
    xy = np.stack([(pos[:, 0] - foot[0]) * m, (foot[1] - pos[:, 1]) * m], 1)

    # the crown: where leaves are, at the scale of a clump
    sigma = max(1.5, 0.012 * px_h)
    dens = ndimage.gaussian_filter(leaf.astype(float), sigma)
    crown = dens > 0.22
    crown = ndimage.binary_opening(crown, iterations=max(1, int(sigma / 2)))
    if not crown.any():
        raise SystemExit(f"{path}: no foliage found (leaves are told by their green: give --mask or a structure)")
    # the crown as it lies in the picture: a grid of small clumps, one wherever there are
    # leaves, each as dense as the leaves are there (a few big balls would lose the layers the
    # foliage lies in, and the sky between them)
    cell_px = max(6.0, 0.045 * px_h)
    discs = imageops.cells(crown, leaf.astype(float), cell_px, least=0.2)
    fill = float(leaf[crown].mean())
    cl = [((d[0] - foot[0]) * m, (foot[1] - d[1]) * m, d[2] * m) for d in discs]
    cden = [float(np.clip(0.3 + 1.2 * d[3], 0.3, 1.0)) for d in discs]
    pos3, c3 = imageops.lift(xy, par, rad * m, cl, rng)

    # depth of the crown: each clump of the outline again round the axis, as far out as it was
    # seen (the axis: the trunk where it shows, the crown's middle above that)
    crown_x = float(np.average([c[0] for c in cl], weights=[c[2] ** 2 for c in cl]))
    trunk = imageops.chains(xy, par, rad)[1][0][2]
    t_top = xy[trunk[-1]]

    def axis_x(y):
        if y <= t_top[1]:
            j = int(np.argmin(np.abs(xy[trunk, 1] - y)))
            return xy[trunk[j], 0]
        f = min((y - t_top[1]) / max(height - t_top[1], 1e-6), 1.0)
        return t_top[0] * (1 - f) + crown_x * f

    clumps = imageops.rings(cl, cden, axis_x, rng)
    notes["crown"] = f"{len(discs)} cells of foliage in the picture, {len(clumps)} clumps after repeating them round the axis"

    # the leader: a trunk seen running straight up into the crown goes on to its top
    tr = xy[trunk]
    if t_top[1] > 0.45 * height and t_top[1] < 0.93 * height and abs(tr[-1, 0] - tr[0, 0]) < 0.2 * t_top[1]:
        last = len(pos3) - 1
        ids = [trunk[-1]]
        r0 = rad[trunk[-1]] * m
        steps = max(2, int((0.96 * height - t_top[1]) / (0.06 * height)))
        new_p, new_par, new_r = [], [], []
        for k in range(1, steps + 1):
            f = k / steps
            y = t_top[1] + f * (0.96 * height - t_top[1])
            new_p.append([axis_x(y), y, 0.0])
            new_par.append(ids[-1])
            ids.append(last + k)
            new_r.append(max(r0 * (1.0 - 0.85 * f), 0.004))
        pos3 = np.concatenate([pos3, new_p])
        par = np.concatenate([par, new_par])
        rad = np.concatenate([rad, np.array(new_r) / m])
        xy = pos3[:, :2].copy()
        notes["leader"] = f"assumed from {t_top[1]:.1f} m (where the trunk was last seen) to the top"

    # the leaf's size, if single leaves can be told apart in the picture
    lab_l, nl = ndimage.label(full_green(rgb, leaf))
    leaf_len = None
    if nl > 30:
        # (a speck is one leaf or a few: the smaller specks are the single leaves; a leaf of
        # length L covers about 0.37 L^2)
        areas = np.asarray(ndimage.sum(np.ones_like(lab_l), lab_l, range(1, nl + 1)))
        areas = areas[(areas >= 4) & (areas <= 200)]
        if len(areas) > 30:
            px = 1.64 * np.sqrt(np.percentile(areas, 30))
            if px >= 2.5:
                leaf_len = float(np.clip(px * m, 0.01, 0.3))
                notes["leaf size"] = f"{leaf_len * 100:.0f} cm, from the smaller of {len(areas)} separate specks of leaf (at {m * 100:.1f} cm a pixel: a rough measure)"

    # colours
    def tone(sel, lo, hi):
        px = srgb_to_linear(rgb[sel])
        if len(px) < 20:
            return None
        l = px @ np.array([0.2126, 0.7152, 0.0722])
        a, b = np.percentile(l, [lo, hi])
        mid = px[(l >= a) & (l <= b)]
        return mid.mean(0) if len(mid) else px.mean(0)

    # (the leaves' colour from the pixels that are leaf all over: at a leaf's edge it is mixed
    # with the sky)
    mx_, mn_ = rgb.max(-1), rgb.min(-1)
    full = full_green(rgb, leaf)
    lf = tone(full if full.sum() > 200 else leaf, 15, 55)
    del mx_, mn_
    bk = tone(trunk_wood, 45, 85) if has_trunk else None
    lum = np.array([0.2126, 0.7152, 0.0722])
    leaf_col = bark_col = None
    if lf is not None:
        # (a lit leaf in a picture is brighter and yellower than the leaf: the engine sets the
        # brightness itself, so only the hue is kept, a little less saturated)
        c = lf / max(lf @ lum, 1e-6) * 0.085
        grey = np.full(3, c @ lum)
        leaf_col = linear_to_srgb(np.clip(grey + (c - grey) * 1.0, 0.002, 1.0))
        notes["leaf colour"] = "from the picture's leaf pixels (hue), brightness set by the engine"
    if bk is not None and lf is not None:
        rel = float(np.clip((bk @ lum) / max(lf @ lum, 1e-6), 0.35, 2.6))
        c = bk / max(bk @ lum, 1e-6) * 0.085 * rel
        grey = np.full(3, c @ lum)
        bark_col = linear_to_srgb(np.clip(grey + (c - grey) * 0.85, 0.004, 1.0))
        notes["bark colour"] = "from the picture's wood pixels, as bright beside the leaves as in the picture"

    # the angle the visible boughs leave the trunk at
    of, br = imageops.chains(xy, par, rad)
    angles = []
    for foot_n, order, nodes in br:
        if order == 1 and len(nodes) >= 3:
            d = xy[nodes[min(3, len(nodes) - 1)]] - xy[foot_n]
            if np.linalg.norm(d) > 0.02 * height:
                angles.append(np.degrees(np.arctan2(abs(d[0]), d[1])))
    habit = {}
    if len(angles) >= 3:
        habit["branch_angle"] = float(np.clip(np.median(angles), 25, 85))
        notes["branch angle"] = f"median of {len(angles)} visible boughs"
    habit["leaf_density"] = float(np.clip(0.55 + 0.9 * fill, 0.5, 1.5))
    notes["leaf density"] = f"the leaves fill {fill:.0%} of the crown's outline"

    skeleton = [dict(id=i, parent=int(par[i]), pos=[float(x) for x in pos3[i]], radius=float(max(rad[i] * m, 0.002))) for i in range(len(pos3))]
    out = dict(kind=kind, height=height, skeleton=skeleton, clumps=clumps, habit=habit)
    out["habit"]["hollow"] = 0.0  # (the clumps are small cells of the crown: leaves all through them)
    # a spray no longer than a cell is wide (a longer one reaches into the sky between the
    # layers); and as much leaf as the picture has: a crown that is half sky carries less
    out["habit"]["spray_length"] = float(np.clip(1.1 * 0.62 * cell_px * m, 0.12, 1.0))
    out["habit"]["lai"] = float(1.5 + 5.0 * fill)
    out["free_clumps"] = True
    if leaf_col is not None:
        out["leaf"] = {"colour": [float(x) for x in leaf_col]}
    if leaf_len is not None:
        out.setdefault("leaf", {})
        out["leaf"]["length"] = leaf_len
        out["leaf"]["width"] = 0.6 * leaf_len
    if bark_col is not None:
        out["bark"] = {"colour": [float(x) for x in bark_col]}
    look = np.full((h, w, 3), 255, "u1")
    look[mk] = (150, 150, 150)
    look[leaf] = (60, 150, 50)
    look[trunk_wood] = (90, 55, 30)
    return out, notes, dict(classes=Image.fromarray(look))
