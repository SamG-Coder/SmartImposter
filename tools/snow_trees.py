"""Snow-laden forks of tree species: real snow geometry on the boughs.

    python tools/snow_trees.py Tree_Norway_Spruce [--only C] [--cell 0.04] [--depth 0.22]
    -> assets/species_snow/<species>_Snow.mtree / .json

Each variant's snow is a mesh of its own, made by letting snow fall on the tree:

1. The tree (every part instance) is sampled into a grid of `cell`-sized voxels: how much needle
   and wood each holds.
2. Snow comes down every column of the grid. Passing through foliage, a share of it is caught,
   more the denser the foliage (so the top of a bough catches most, the boughs under it what
   sifts through, and the inside of the crown little); what is not caught goes on down, spreading
   a little sideways as it sifts.
3. What a place has caught lies on it as a pad, as deep as the catch and as the bough under it is
   broad (a twig holds a ridge of snow, a broad bough a cushion): voxels above the catch are
   filled, the field is blurred (snow rounds itself: pillows, no edges), and its surface is taken
   with marching cubes.

The snow triangles carry material 3 (tri.rchit: snow). The fork's json has "snow": true.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage
from skimage import measure

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mtree_io  # noqa: E402

MAT_SNOW = 3


def sample_points(meshes, parts, per_mesh=60000, rng=None):
    """Points on the tree (tree space), with what they are (1 foliage, 0 wood): each part mesh's
    triangle centroids (thinned to `per_mesh`), through the part's transform."""
    rng = rng or np.random.default_rng(1)
    cache = {}
    for mi, xf in parts:
        if mi not in cache:
            m = meshes[mi]
            c = m["pos"][m["idx"]].mean(1)
            leaf = (m["mat"] & 3) == 1
            # weight by triangle area (thinning keeps the mass)
            tri = m["pos"][m["idx"]]
            area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            if len(c) > per_mesh:
                k = rng.choice(len(c), per_mesh, replace=False, p=area / area.sum())
                w = np.full(per_mesh, area.sum() / per_mesh, "f4")
                c, leaf = c[k], leaf[k]
            else:
                w = area.astype("f4")
            # (bark holds little: trunks and bare branches are steep and smooth)
            w = np.where(leaf, w, w * 0.2).astype("f4")
            cache[mi] = (c.astype("f4"), leaf, w)
        c, leaf, w = cache[mi]
        yield c @ xf[:, :3].T + xf[:, 3], leaf, w * abs(np.linalg.det(xf[:, :3])) ** (2.0 / 3.0)


def bend(meshes, tree, k, rng):
    """The tree under the snow's weight: boughs sag, the more the further they reach from the
    trunk (a loaded cantilever: the drop grows with the square of the reach, y -= k r^2, and the
    bough's end points down by atan(2 k r)). The limbs are part of the trunk's mesh: its vertices
    are moved (a mesh of its own for the fork); the sprays on them are parts: moved down with
    their limb and turned down by its slope there, each a little more or less than its
    neighbours. Returns (new meshes to append, the tree's parts bent)."""
    height = float(tree["box"][4] - tree["box"][1])
    new_meshes, parts = [], []
    base = len(meshes)
    for mi, xf in tree["parts"]:
        m = meshes[mi]
        size = m["pos"].max(0) - m["pos"].min(0)
        if (xf[:, :3] @ size)[1] > 0.5 * height or abs(size[1]) > 0.5 * height:
            # the trunk and its limbs: in tree space, bent
            pos = m["pos"] @ xf[:, :3].T + xf[:, 3]
            nrm = m["nrm"] @ np.linalg.inv(xf[:, :3])
            r2 = pos[:, 0] ** 2 + pos[:, 2] ** 2
            pos = pos.copy()
            pos[:, 1] -= k * r2
            nrm = nrm.copy()
            nrm[:, 0] += 2 * k * pos[:, 0] * nrm[:, 1]
            nrm[:, 2] += 2 * k * pos[:, 2] * nrm[:, 1]
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
            new_meshes.append(dict(name=m["name"] + "_bent", pos=pos.astype("f4"), nrm=nrm.astype("f4"), uv=m["uv"], idx=m["idx"], mat=m["mat"]))
            ident = np.concatenate([np.eye(3, dtype="f4"), np.zeros((3, 1), "f4")], 1)
            parts.append((base + len(new_meshes) - 1, ident))
            continue
        o = xf[:, 3]
        r = float(np.hypot(o[0], o[2]))
        kk = k * (0.75 + 0.5 * rng.random())
        th = np.arctan(2 * kk * r) * 1.15  # (the spray itself gives a little more than its limb)
        x = xf.copy()
        if r > 1e-3 and th > 1e-4:
            u = np.array([o[0] / r, 0.0, o[2] / r])
            a = np.array([u[2], 0.0, -u[0]])  # up x u: turning about it tips the outward direction down
            K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            Rm = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
            x[:, :3] = (Rm @ xf[:, :3]).astype("f4")
        x[1, 3] = o[1] - kk * r * r
        parts.append((mi, x))
    return new_meshes, parts


def snow_mesh(meshes, tree, cell, depth, catch, log=print):
    lo = tree["box"][:3] - 0.3
    hi = tree["box"][3:] + np.array([0.3, depth + 0.4, 0.3], "f4")
    n = np.ceil((hi - lo) / cell).astype(int)
    log(f"  grid {n[0]}x{n[1]}x{n[2]} ({n.prod() / 1e6:.0f}M voxels of {cell * 100:.0f} cm)")
    # (x, y, z) with y up: the area of foliage and of wood in each voxel (m^2)
    occ = np.zeros(n, "f4")
    for p, leaf, w in sample_points(meshes, tree["parts"]):
        i = ((p - lo) / cell).astype(np.int64)
        ok = ((i >= 0) & (i < n)).all(1)
        np.add.at(occ, (i[ok, 0], i[ok, 1], i[ok, 2]), w[ok])
    # as a share of the voxel's cross-section that is covered (0..), smoothed over a few
    # centimetres: needles hold snow between them
    occ /= cell * cell
    dens = ndimage.gaussian_filter(occ, (1.2, 0.6, 1.2))
    del occ
    # snowfall, top down
    flux = np.ones((n[0], n[2]), "f4")
    dep = np.zeros(n, "f4")
    for y in range(n[1] - 1, -1, -1):
        a = 1.0 - np.exp(-catch * dens[:, y, :])
        # (what falls straight down, and a share that the wind carries in under the boughs above:
        # the inner and lower boughs are dusted too, thinly)
        dep[:, y, :] = np.maximum(flux, 0.07) * a
        flux *= 1.0 - a
        if y % 3 == 0:
            flux = ndimage.gaussian_filter(flux, 0.7)  # sifting sideways on the way down
    # Catch, summed over the ~12 cm of foliage a pad rests on, and how broad the support is there
    # (the catch within ~15 cm around): a pad is as deep as both allow.
    held = ndimage.uniform_filter1d(dep, 3, axis=1) * 3.0
    broad = ndimage.gaussian_filter(held, (3.5, 0.0, 3.5))
    # (a thin layer wherever snow was caught at all: every bough's top is white; the deep
    # cushions only where the catch is heavy and the bough broad)
    h = depth * (0.28 * np.clip(held * 1.6, 0.0, 1.0) + 0.72 * np.clip(held * 1.1, 0.0, 1.0) * np.clip(broad * 2.0, 0.0, 1.0))
    # A pad is no bigger than the spray under it can carry: it breaks into clumps of 10-25 cm
    # (and has slid off here and there), instead of one cushion over a whole bough.
    rng = np.random.default_rng(7)
    clump = ndimage.gaussian_filter(rng.random(h.shape, dtype="f4"), 0.07 / cell)
    clump = (clump - clump.mean()) / max(float(clump.std()), 1e-6)
    h *= np.clip(0.55 + 0.6 * clump, 0.0, 1.0)
    del clump
    h[:, : int(0.25 / cell), :] = 0.0  # (the ground's snow is the ground's)
    del dep, held, broad
    log(f"  snow on {(h > 0.02).mean() * 100:.2f}% of the voxels, deepest {h.max() * 100:.0f} cm")
    # fill upward from each catch, to its depth
    rho = np.clip(h / cell, 0.0, 1.0)
    kmax = int(np.ceil(depth / cell)) + 1
    for k in range(1, kmax):
        rho[:, k:, :] = np.maximum(rho[:, k:, :], np.clip(h[:, :-k, :] / cell - k, 0.0, 1.0))
    del h
    # snow sinks a little into the needles it lies on, and rounds itself
    rho = ndimage.gaussian_filter(rho, 0.7)
    verts, faces, normals, _ = measure.marching_cubes(rho, 0.3, spacing=(cell, cell, cell))
    verts = verts + lo + 0.5 * cell
    # (marching cubes' normals point down the field's gradient: out of the snow)
    log(f"  {len(faces) / 1e3:.0f}k snow triangles")
    return verts.astype("f4"), faces.astype("u4"), normals.astype("f4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("species")
    ap.add_argument("--only", default="", help="variants by the letters their names end in (e.g. CD)")
    ap.add_argument("--cell", type=float, default=0.0, help="voxel size (m); 0: 2.5 cm for small trees, up to 4 cm for the tallest")
    ap.add_argument("--depth", type=float, default=0.0, help="deepest pad on a bough (m); 0: by the tree's size")
    ap.add_argument("--catch", type=float, default=2.2, help="how readily foliage catches snow")
    ap.add_argument("--sag", type=float, default=0.045, help="how far the boughs sag under the load: metres of drop per metre of reach squared")
    a = ap.parse_args()
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "species")
    out_root = os.path.join(root, "..", "species_snow")  # (a folder of its own: only the snow scene loads it)
    os.makedirs(out_root, exist_ok=True)
    meshes, trees = mtree_io.read(os.path.join(root, a.species + ".mtree"))
    info = json.load(open(os.path.join(root, a.species + ".json"), encoding="utf8"))
    keep = [i for i, t in enumerate(trees) if not a.only or t["name"][-1] in a.only]
    out_meshes, out_trees = list(meshes), []
    rng = np.random.default_rng(3)
    for i in keep:
        t0 = time.time()
        tree = trees[i]
        print(tree["name"])
        height = float(tree["box"][4] - tree["box"][1])
        cell = a.cell or float(np.clip(0.016 + height * 0.0008, 0.02, 0.036))
        # (a sapling's twigs hold a few centimetres, an old spruce's boughs a deep cushion)
        depth = a.depth or float(np.clip(0.035 + height * 0.0025, 0.045, 0.1))
        # (spruce boughs give under snow, a pine's stiffer limbs less)
        bent_meshes, bent_parts = bend(out_meshes, tree, a.sag, rng)
        out_meshes.extend(bent_meshes)
        tree = dict(tree, parts=bent_parts)
        v, f, nrm = snow_mesh(out_meshes, tree, cell, depth, a.catch)
        out_meshes.append(dict(name=tree["name"] + "_snow", pos=v, nrm=nrm, uv=np.zeros((len(v), 2), "f4"), idx=f, mat=np.full(len(f), MAT_SNOW, "u1")))
        box = tree["box"].copy()
        box[:3] = np.minimum(box[:3], v.min(0))
        box[3:] = np.maximum(box[3:], v.max(0))
        ident = np.concatenate([np.eye(3, dtype="f4"), np.zeros((3, 1), "f4")], 1)
        out_trees.append(dict(name=tree["name"] + "_Snow", box=box, parts=tree["parts"] + [(len(out_meshes) - 1, ident)]))
        print(f"  {time.time() - t0:.0f}s")
    name = a.species + "_Snow"
    mtree_io.write(os.path.join(out_root, name + ".mtree"), out_meshes, out_trees)
    info["species"] = name
    info["snow"] = True
    info["variants"] = [t["name"] for t in out_trees]
    info["height"] = [float(t["box"][4] - t["box"][1]) for t in out_trees]
    json.dump(info, open(os.path.join(out_root, name + ".json"), "w", encoding="utf8"), indent=1)
    print("wrote", name)


if __name__ == "__main__":
    main()
