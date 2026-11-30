"""Coconut palms, grown from the scan of a young palm.

    python tools/palm_trees.py [--source Shrub_Alexandra_Palm] [--variants 6]
    -> assets/species_palm/Tree_Coconut_Palm.mtree / .json

The library has no grown palm: its palms are scans of plants a man's height, a rosette of fronds
with no trunk yet. A grown coconut palm is the same rosette on a trunk: 7 to 14 m of it, a hand
and a half thick, swollen at the foot, leaning out of the vertical and curving back up, with the
old fronds hanging under the crown. Each variant here is:

1. a trunk: a tapering tube along such a curve (its own mesh; the bark material);
2. the crown: a scanned rosette at about 3.4 times its size, standing on the trunk's top along the
   trunk's own direction there;
3. the old fronds: another of the scans, opened out and bent down round the crown (a mesh of
   its own: every vertex moved outwards and down by how far it is from the plant's axis).

The pack keeps the scan's foliage texture, with a deeper and duller green (a grown palm's
fronds, not a seedling's), and gets a bark texture made here: light grey, ringed by leaf scars,
as the species' descriptions have it (Kew's Plants of the World Online; NParks Flora & Fauna
Web: "grey, prominently ringed with old leaf scars"; Britannica: a "slender, leaning, ringed
trunk" from a swollen base, a crown of thirty or so fronds).
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mtree_io  # noqa: E402

MAT_BARK, MAT_LEAF = 0, 1


def normals(pos, idx):
    n = np.zeros_like(pos)
    f = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])
    for k in range(3):
        np.add.at(n, idx[:, k], f)
    l = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.maximum(l, 1e-12)).astype("f4")


def opaque_uv(texture):
    """The middle of a block of the texture that is opaque all over (uv, image space)."""
    a = np.asarray(Image.open(texture).convert("RGBA"))[..., 3]
    n = a.shape[0] // 64
    b = a[: n * 64, : (a.shape[1] // n) * n].reshape(64, n, -1, n).min((1, 3))
    ys, xs = np.nonzero(b > 250)
    if len(ys) == 0:
        ys, xs = np.unravel_index([b.argmax()], b.shape)
    k = len(ys) // 2
    return (xs[k] + 0.5) * n / a.shape[1], (ys[k] + 0.5) * n / a.shape[0]


def bark_textures(out_root, rng):
    """A coconut palm's trunk, 1.2 m of it, tiling: light grey (weathered, never brown), ringed
    every hand's breadth by the scars of fallen fronds, finely cracked along its length, with
    paler lichen and darker stains. Colour, and normal x / y with occlusion in blue."""
    w, h = 512, 1024

    def noise(sy, sx):
        # (random values smoothed in the frequency domain: it tiles)
        f = np.fft.fft2(rng.standard_normal((h, w)))
        ky, kx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
        n = np.real(np.fft.ifft2(f * np.exp(-0.5 * ((ky * sy) ** 2 + (kx * sx) ** 2) * (2 * np.pi) ** 2)))
        return (n - n.mean()) / (n.std() + 1e-9)

    y = np.arange(h)[:, None] / h
    rings = 12  # in 1.2 m: one every 10 cm
    wob = 0.012 * noise(40, 60) + 0.004 * noise(8, 30)
    ph = ((y + wob) * rings) % 1.0
    groove = np.exp(-((ph - 0.5) / 0.045) ** 2)  # the scar: a narrow dark line
    lip = np.exp(-((ph - 0.62) / 0.07) ** 2)  # and the paler lip under it
    cracks = np.clip(noise(26, 1.3) * 0.8 + noise(9, 0.8) * 0.5, -2, 2)
    blotch = noise(70, 55)
    lichen = np.clip((noise(45, 40) - 1.3) * 1.2, 0, 1)
    height_f = -0.9 * groove + 0.25 * lip + 0.16 * cracks
    # (a mid grey-brown: about a tenth of the light comes back off it; lighter and it is a birch)
    lum = 0.37 + 0.05 * blotch + 0.03 * cracks - 0.17 * groove + 0.05 * lip + 0.07 * lichen
    col = np.stack([lum * 1.07, lum * 1.0, lum * 0.89], -1)
    col = col * (1.0 - 0.12 * lichen[..., None]) + np.array([0.62, 0.66, 0.58]) * 0.12 * lichen[..., None]
    Image.fromarray((np.clip(col, 0, 1) * 255).astype("u1"), "RGB").save(os.path.join(out_root, "T_Coconut_Palm_Bark_C.png"))
    gy = (np.roll(height_f, -1, 0) - np.roll(height_f, 1, 0)) * 2.2
    gx = (np.roll(height_f, -1, 1) - np.roll(height_f, 1, 1)) * 2.2
    n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    ao = np.clip(1.0 - 0.45 * groove - 0.1 * np.clip(-cracks, 0, 1), 0, 1)
    nah = np.stack([n[..., 0] * 0.5 + 0.5, n[..., 1] * 0.5 + 0.5, ao], -1)
    Image.fromarray((nah * 255).astype("u1"), "RGB").save(os.path.join(out_root, "T_Coconut_Palm_Bark_NAH.png"))


def trunk(rng, height, uv):
    """A palm's trunk: positions, normals, uvs, triangles; and its top (place, direction)."""
    seg, sides = 30, 14
    az = rng.uniform(0, 2 * np.pi)
    out = np.array([np.cos(az), 0.0, np.sin(az)])
    lean = rng.uniform(0.02, 0.16)  # how far the top stands out, in heights
    sway = rng.uniform(-0.05, 0.05)
    side = np.array([-out[2], 0.0, out[0]])
    r0 = rng.uniform(0.195, 0.25)

    def centre(t):
        # out from the foot fast, then back towards the vertical: the palm's sweep
        return out * (height * lean * (1.0 - (1.0 - t) ** 2.2)) + side * (height * sway * np.sin(np.pi * t)) + np.array([0.0, height * t, 0.0])

    ts = np.linspace(0.0, 1.0, seg + 1)
    pts = np.array([centre(t) for t in ts])
    pos, uvs = [], []
    for k, t in enumerate(ts):
        d = centre(min(t + 0.01, 1.0)) - centre(max(t - 0.01, 0.0))
        d /= np.linalg.norm(d)
        u = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        # swollen at the foot, a little thicker again under the crown, ringed by the leaf scars
        r = r0 * (0.62 + 0.75 * np.exp(-t * height / 0.45) + 0.38 * (1.0 - t) + 0.1 * np.exp(-(1.0 - t) * height / 0.6)) * (1.0 + 0.035 * np.sin(k * 2.1))
        # (a column more than there are sides: the bark's picture closes round the trunk)
        for s in range(sides + 1):
            a = 2 * np.pi * s / sides
            pos.append(pts[k] + (u * np.cos(a) + w * np.sin(a)) * r)
            uvs.append([s / sides, t * height / 1.2])
    idx = []
    row = sides + 1
    for k in range(seg):
        for s in range(sides):
            a, b = k * row + s, k * row + s + 1
            idx += [[a, b, a + row], [b, b + row, a + row]]
    pos, idx = np.array(pos, "f4"), np.array(idx, "u4")
    top_dir = centre(1.0) - centre(0.97)
    return pos, normals(pos, idx), np.array(uvs, "f4"), idx, pts[-1], top_dir / np.linalg.norm(top_dir)


def droop(mesh, rng):
    """A rosette opened out and hanging: each vertex out from the axis and down by its reach."""
    p = mesh["pos"].astype("f8").copy()
    r = np.hypot(p[:, 0], p[:, 2])
    reach = max(r.max(), 1e-3)
    turn = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(turn), np.sin(turn)
    x, z = p[:, 0] * c - p[:, 2] * s, p[:, 0] * s + p[:, 2] * c
    k = 1.55 + 0.25 * (p[:, 1] / max(p[:, 1].max(), 1e-3))
    y = p[:, 1] * 0.22 - 0.95 * reach * (r / reach) ** 1.7 - 0.25 * (p[:, 1] / max(p[:, 1].max(), 1e-3)) * r
    pos = np.stack([x * k, y, z * k], 1).astype("f4")
    return dict(name=mesh["name"] + "_droop", pos=pos, nrm=normals(pos, mesh["idx"]), uv=mesh["uv"], idx=mesh["idx"], mat=mesh["mat"])


def frame(at, up, turn, scale):
    """3x4: the plant's y along `up`, turned about it, scaled, at `at`."""
    x = np.cross(up, [0.0, 0.0, 1.0] if abs(up[2]) < 0.9 else [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    z = np.cross(x, up)
    c, s = np.cos(turn), np.sin(turn)
    x, z = x * c + z * s, z * c - x * s
    return np.concatenate([np.stack([x, up, z], 1) * scale, np.asarray(at)[:, None]], 1).astype("f4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="Shrub_Alexandra_Palm")
    ap.add_argument("--variants", type=int, default=6)
    a = ap.parse_args()
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "species")
    out_root = os.path.join(root, "..", "species_palm")
    os.makedirs(out_root, exist_ok=True)
    meshes, trees = mtree_io.read(os.path.join(root, a.source + ".mtree"))
    info = json.load(open(os.path.join(root, a.source + ".json"), encoding="utf8"))
    uv = opaque_uv(os.path.normpath(os.path.join(root, info["textures"]["foliage_ca"])))
    print("trunk uv", uv)
    rng = np.random.default_rng(7)
    out_meshes, out_trees = list(meshes), []
    # (tallest first: the catalog's variants run from old to young)
    heights = sorted(rng.uniform(6.5, 14.0, a.variants), reverse=True)
    for k, h in enumerate(heights):
        name = f"Tree_Coconut_Palm_Var{chr(65 + k)}"
        pos, nrm, uvs, idx, top, up = trunk(rng, h, uv)
        out_meshes.append(dict(name=name + "_trunk", pos=pos, nrm=nrm, uv=uvs, idx=idx, mat=np.full(len(idx), MAT_BARK, "u1")))
        trunk_i = len(out_meshes) - 1
        crown = int(rng.integers(len(meshes)))
        out_meshes.append(droop(meshes[(crown + 1 + k) % len(meshes)], rng))
        droop_i = len(out_meshes) - 1
        size = rng.uniform(2.6, 3.2) * (0.8 + 0.2 * h / 14.0)
        ident = np.concatenate([np.eye(3, dtype="f4"), np.zeros((3, 1), "f4")], 1)
        # The crown: a grown palm carries twenty-five or thirty fronds, from the spear standing
        # at the top to the ones that arch out level; the scan is a seedling's six or seven.
        # So the scanned rosette several times over, each turned and tipped outwards from the
        # trunk's line (one upright, three at 35 degrees, three at 65), and two opened out and
        # hanging under them.
        side0 = np.cross(up, [0.0, 0.0, 1.0] if abs(up[2]) < 0.9 else [1.0, 0.0, 0.0])
        side0 /= np.linalg.norm(side0)
        side1 = np.cross(up, side0)
        parts = [(trunk_i, ident), (crown, frame(top - up * 0.25, up, rng.uniform(0, 6.28), size))]
        for tip, count, k in ((35.0, 3, 1.0), (65.0, 3, 0.92)):
            start = rng.uniform(0, 6.28)
            for c in range(count):
                az = start + 6.2832 * c / count + rng.uniform(-0.3, 0.3)
                out = side0 * np.cos(az) + side1 * np.sin(az)
                a = np.radians(tip + rng.uniform(-8, 8))
                axis = up * np.cos(a) + out * np.sin(a)
                parts.append((int(rng.integers(len(meshes))), frame(top - up * 0.3, axis / np.linalg.norm(axis), rng.uniform(0, 6.28), size * k)))
        parts.append((droop_i, frame(top - up * 0.15, up, rng.uniform(0, 6.28), size * 0.95)))
        parts.append((droop_i, frame(top - up * 0.35, up, rng.uniform(0, 6.28), size * 0.8)))
        lo, hi = pos.min(0), pos.max(0)
        for mi, m in parts[1:]:
            q = out_meshes[mi]["pos"] @ m[:, :3].T + m[:, 3]
            lo, hi = np.minimum(lo, q.min(0)), np.maximum(hi, q.max(0))
        out_trees.append(dict(name=name, box=np.concatenate([lo, hi]).astype("f4"), parts=parts))
        print(name, f"{h:.1f} m", "box", np.round(lo, 1), np.round(hi, 1))
    # only the meshes the palms use
    used = sorted({mi for t in out_trees for mi, _ in t["parts"]})
    remap = {m: i for i, m in enumerate(used)}
    out_meshes = [out_meshes[m] for m in used]
    for t in out_trees:
        t["parts"] = [(remap[mi], m) for mi, m in t["parts"]]
    name = "Tree_Coconut_Palm"
    mtree_io.write(os.path.join(out_root, name + ".mtree"), out_meshes, out_trees)
    info["species"] = name
    info["kind"] = "tree"
    bark_textures(out_root, rng)
    info["textures"]["bark_c"] = "T_Coconut_Palm_Bark_C.png"
    info["textures"]["bark_nah"] = "T_Coconut_Palm_Bark_NAH.png"
    info["bark_tint"] = [0.5, 0.5, 0.5]
    # (the scan is a seedling's fronds, a bright yellow-green that glows lime with the sun
    # behind it: a grown palm's are a deeper, duller green and pass less light)
    info["leaf_tint"] = [0.20, 0.30, 0.33]
    info["translucency_tint"] = [0.10, 0.17, 0.07]
    info["variants"] = [t["name"] for t in out_trees]
    info["height"] = [float(t["box"][4] - t["box"][1]) for t in out_trees]
    json.dump(info, open(os.path.join(out_root, name + ".json"), "w", encoding="utf8"), indent=1)
    print("wrote", os.path.join(out_root, name + ".mtree"))


if __name__ == "__main__":
    main()
