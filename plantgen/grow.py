"""Stage 2: a structure file -> a plant, as meshes the engine's species packs hold.

The structure says where the wood is known to be (the trunk, any boughs that could be seen) and
where the crown's clumps of foliage are. What lies between is not known and is grown:

1. *Variation.* The structure is turned about its axis, scaled to the variant's age, its trunk
   given a slow bend and every clump moved and resized a little, all from the seed.
2. *Boughs.* Points are scattered in the clumps (mostly in their outer shell: leaves grow where
   the light is) and the wood grows towards them by space colonisation (Runions, Lane and
   Prusinkiewicz 2007): every round, each point pulls on the node of the tree nearest to it, each
   pulled node grows one step towards the mean of its points, and a point is used up once wood
   comes close. The growth is done in a sheared space, in which a point is lowered by its distance
   from the trunk's axis times the cotangent of the branch angle: a bough that grows level there
   leaves the trunk at that angle here.
3. *Shape.* The grown boughs are smoothed, made crooked by a random walk along each (gnarl) and
   hung by their length (droop).
4. *Thickness.* The pipe model (Shinozaki 1964; da Vinci's rule with an exponent of 2.4): a
   branch's section is the sum of its children's. Known wood keeps the thickness it was seen
   with; a grown bough is scaled to fit where it leaves known wood.
5. *Wood mesh.* A tube along each branch, its bark's picture wrapped round it; a flare at the foot.
6. *Leaves.* Sprays (a twig, its side twigs and their leaves: spray meshes shared by every
   variant) are set on the ends of the grown wood and along its last lengths, turned towards
   the outside of their clump and the sky.

Everything is drawn from one `numpy` generator seeded with the variant's seed: the same structure
and seed give the same plant, byte for byte.
"""
import numpy as np
from scipy.spatial import cKDTree

import leaves
import structure as st
from bark import TILE_U, TILE_V

MAT_BARK, MAT_LEAF = 0, 1
PIPE = 2.4
SPRAYS = 6  # spray meshes per species


class Mesh:
    def __init__(self):
        self.pos, self.uv, self.idx, self.mat, self.nrm = [], [], [], [], []
        self.n = 0

    def add(self, pos, uv, tris, mat, nrm=None):
        pos = np.asarray(pos, float)
        tris = np.asarray(tris, np.int64)
        if len(tris) == 0:
            return
        self.pos.append(pos)
        self.uv.append(np.asarray(uv, float))
        self.idx.append(tris + self.n)
        self.mat.append(np.broadcast_to(np.asarray(mat, np.uint8), (len(tris),)).copy())
        self.nrm.append(None if nrm is None else np.asarray(nrm, float))
        self.n += len(pos)

    def done(self, name):
        pos = np.concatenate(self.pos)
        idx = np.concatenate(self.idx)
        auto = smooth_normals(pos, idx)
        nrm, at = auto.copy(), 0
        for p, n in zip(self.pos, self.nrm):
            if n is not None:
                nrm[at:at + len(p)] = n
            at += len(p)
        return dict(name=name, pos=pos.astype("f4"), nrm=nrm.astype("f4"), uv=np.concatenate(self.uv).astype("f4"), idx=idx.astype("u4"), mat=np.concatenate(self.mat))


def smooth_normals(pos, idx):
    n = np.zeros_like(pos)
    f = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])
    for k in range(3):
        np.add.at(n, idx[:, k], f)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def perpendicular(d):
    ref = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    return unit(np.cross(d, ref))


def rotate(v, axis, angle):
    axis = unit(axis)
    return v * np.cos(angle) + np.cross(axis, v) * np.sin(angle) + axis * np.dot(axis, v) * (1.0 - np.cos(angle))


# ------------------------------------------------------------------------------------- tubes

def tube(points, radii, sides, u_rep, v0=0.0):
    """A tube along a polyline: (positions, normals, uvs, triangles)."""
    points, radii = np.asarray(points, float), np.asarray(radii, float)
    n = len(points)
    tang = unit(np.gradient(points, axis=0))
    nrm = np.zeros((n, 3))
    nrm[0] = perpendicular(tang[0])
    for k in range(1, n):  # parallel transport: no twist along the branch
        v = nrm[k - 1] - tang[k] * np.dot(nrm[k - 1], tang[k])
        nrm[k] = unit(v) if np.linalg.norm(v) > 1e-6 else perpendicular(tang[k])
    bi = np.cross(tang, nrm)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    a = 2.0 * np.pi * np.arange(sides + 1) / sides
    ring = np.cos(a)[None, :, None] * nrm[:, None, :] + np.sin(a)[None, :, None] * bi[:, None, :]
    pos = points[:, None, :] + ring * radii[:, None, None]
    uv = np.stack(np.broadcast_arrays((np.arange(sides + 1) / sides * u_rep)[None, :], (v0 + arc / TILE_V)[:, None]), -1)
    row = sides + 1
    k, s = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij")
    a0 = (k * row + s).ravel()
    tris = np.concatenate([np.stack([a0, a0 + 1, a0 + row], 1), np.stack([a0 + 1, a0 + row + 1, a0 + row], 1)])
    return pos.reshape(-1, 3), ring.reshape(-1, 3), uv.reshape(-1, 2), tris


# ------------------------------------------------------------------------------------ sprays

# which of the leaf's four pictures (typical, pale, dark, yellowing) a spray's leaves use: sprays
# differ, so a crown has paler and darker patches and not one green
MIXES = ([0.5, 0.2, 0.24, 0.06], [0.3, 0.52, 0.12, 0.06], [0.3, 0.08, 0.58, 0.04], [0.55, 0.15, 0.2, 0.1], [0.4, 0.3, 0.26, 0.04], [0.36, 0.1, 0.4, 0.14])


def build_spray(s, rng, kit, mix=MIXES[0]):
    """One spray, in its own space: from the origin along +y, its upper side +z. Metres.
    A spray is a branchlet: a twig, its side twigs, their side twigs, and the leaves on all of
    them. Returns (mesh, number of leaves)."""
    leaf, habit = s["leaf"], s["habit"]
    L = habit["spray_length"]
    flat = float(np.clip(habit["flat"], 0.0, 1.0))
    dens = habit["leaf_density"]
    m = Mesh()
    needle = leaf["shape"] == "needle"
    ll, lw = leaf["length"], leaf["width"]
    inter = (0.2 * ll if needle else (0.9 * ll if leaf["shape"] == "pinnate" else max(0.6 * lw, 0.34 * ll))) / max(dens, 0.2)
    count = [0]

    def twig(p0, d0, length, normal, bend, r0):
        n = max(4, int(length / (0.1 * L)) + 2)
        ts = np.linspace(0.0, 1.0, n)
        side = unit(np.cross(d0, normal))
        wob = rng.uniform(-0.1, 0.1)
        pts = p0[None, :] + d0[None, :] * (length * ts)[:, None] + normal[None, :] * (-bend * length * ts ** 2)[:, None] + side[None, :] * (wob * length * np.sin(np.pi * ts))[:, None]
        rad = r0 * (1.0 - 0.7 * ts)
        return pts, rad

    def leaves_on(pts, normal, first, scale):
        seg = np.diff(pts, axis=0)
        ln = np.linalg.norm(seg, axis=1)
        arc = np.concatenate([[0.0], np.cumsum(ln)])
        total = arc[-1]
        if needle:
            p, u, t = leaves.brush(pts[max(1, int(len(pts) * first)) - 1:], ll, rng)
            m.add(p, u, t, MAT_LEAF | (int(rng.integers(64)) << 2))
            m.add(p, u, t[:, ::-1], MAT_LEAF | (int(rng.integers(64)) << 2))  # the cards' other face
            count[0] += max(1, int(total / max(inter, 1e-3)))
            return
        k = 0
        at = first * total + rng.uniform(0, inter)
        while at <= total + 1e-9:
            j = int(np.clip(np.searchsorted(arc, at) - 1, 0, len(seg) - 1))
            f = (at - arc[j]) / max(ln[j], 1e-9)
            p = pts[j] + seg[j] * f
            d = unit(seg[j])
            last = at + inter > total
            side = 1.0 if k % 2 == 0 else -1.0
            # in a flat spray leaves stand left and right of the twig in its plane; otherwise
            # they go round it by the golden angle
            roll = (side * np.pi / 2) * flat + (k * 2.39996 + 1.3) * (1.0 - flat) + rng.normal(0, 0.25)
            away = rotate(unit(np.cross(d, normal)), d, roll - np.pi / 2)
            ang = 0.0 if last else np.radians(rng.uniform(42, 68))
            ld = unit(d * np.cos(ang) + away * np.sin(ang))
            ld = unit(ld - normal * rng.uniform(0.0, 0.35))  # leaves hang a little
            ln_up = unit(normal - ld * np.dot(normal, ld))
            if flat < 0.999:
                # round the twig: a leaf's upper side faces the twig's tip and the sky between
                ln_up = unit(ln_up * (0.35 + 0.65 * flat) + unit(np.cross(np.cross(ld, d), ld) + 1e-6) * (1.0 - flat) * 0.65 + normal * 0.2)
                ln_up = unit(ln_up - ld * np.dot(ln_up, ld))
            ln_up = rotate(ln_up, ld, rng.normal(0, 0.2))
            lx = np.cross(ld, ln_up)
            size = scale * rng.uniform(0.7, 1.12) * (0.8 if last else 1.0)
            cell = int(rng.choice(leaves.CELLS, p=mix))
            lp, lu, lt = kit(size, cell, rng)
            world = p[None, :] + lp[:, 0:1] * lx[None, :] + lp[:, 1:2] * ld[None, :] + lp[:, 2:3] * ln_up[None, :]
            m.add(world, lu, lt, MAT_LEAF | (int(rng.integers(64)) << 2))
            count[0] += 1
            k += 1
            at += inter * rng.uniform(0.8, 1.25)

    up = np.array([0.0, 0.0, 1.0])
    r0 = float(np.clip(0.0075 * L / 1.0, 0.0022, 0.011))
    reach = max(ll, lw) if not needle else ll

    def branchlet(p0, d0, length, normal, level, r):
        pts, rad = twig(p0, d0, length, normal, rng.uniform(0.04, 0.2) + 0.5 * habit["droop"], r)
        p, n, u, t = tube(pts, rad, 3 if level else 4, 1.0, v0=rng.uniform(0, 1))
        m.add(p, u, t, MAT_BARK, n)
        leaves_on(pts, normal, 0.3 if level == 0 else 0.08, 1.0 if level == 0 else 0.94)
        if level >= 2 or length < 3.0 * reach:
            return
        gap = max(0.13 * L, 1.3 * reach) * (1.0 if level == 0 else 0.8)
        n_lat = int(np.clip(round(0.7 * length / gap + rng.uniform(-0.5, 0.5)), 1, 9))
        for k in range(n_lat):
            t = 0.16 + 0.7 * (k + rng.uniform(0.15, 0.85)) / n_lat
            f = t * (len(pts) - 1)
            j = min(int(f), len(pts) - 2)
            q = pts[j] + (pts[j + 1] - pts[j]) * (f - j)
            d = unit(pts[j + 1] - pts[j])
            side = 1.0 if k % 2 == 0 else -1.0
            roll = (side * np.pi / 2) * flat + (k * 2.39996 + level) * (1.0 - flat) + rng.normal(0, 0.25)
            away = rotate(unit(np.cross(d, normal)), d, roll - np.pi / 2)
            ang = np.radians(rng.uniform(34, 60))
            ld = unit(d * np.cos(ang) + away * np.sin(ang))
            nrm_l = unit(normal - ld * np.dot(normal, ld))
            branchlet(q, ld, length * rng.uniform(0.34, 0.6) * (1.0 - 0.45 * t), nrm_l, level + 1, r * 0.55)

    branchlet(np.zeros(3), np.array([0.0, 1.0, 0.0]), L, up, 0, r0)
    return m, count[0]


def leaf_kit(s):
    """A function (size, cell, rng) -> one leaf's (positions, uvs, triangles), for the species."""
    leaf = s["leaf"]
    shape, ll, lw = leaf["shape"], leaf["length"], leaf["width"]
    if shape == "pinnate":
        return lambda size, cell, rng: leaves.pinnate(ll * size, lw * size, int(leaf.get("pairs", 6)), rng, cell)
    return lambda size, cell, rng: leaves.blade(shape, ll * size, lw * size, rng, cell)


# ------------------------------------------------------------------------------------ growth

def colonise(nodes, parent, attract, step, kill, max_iter=500):
    """Space colonisation: grow `nodes` (N, 3; `parent` their parents) towards `attract`."""
    nodes, parent = [np.asarray(nodes, float)], [np.asarray(parent)]
    count = len(nodes[0])
    attract = np.asarray(attract, float)
    stall = np.zeros(len(attract), int)
    for _ in range(max_iter):
        allp = np.concatenate(nodes)
        tree = cKDTree(allp)
        d, near = tree.query(attract)
        keep = (d > kill) & (stall < 3)
        attract, near, d, stall = attract[keep], near[keep], d[keep], stall[keep]
        if len(attract) == 0:
            break
        pull = (attract - allp[near]) / d[:, None]
        acc = np.zeros((count, 3))
        np.add.at(acc, near, pull)
        grow = np.unique(near)
        dirs = acc[grow]
        weak = np.linalg.norm(dirs, axis=1) < 0.35
        if weak.any():
            # pulled both ways at once: go for the first of its points
            first = {}
            for k, n in enumerate(near):
                first.setdefault(n, k)
            for w in np.nonzero(weak)[0]:
                dirs[w] = pull[first[grow[w]]]
        new = allp[grow] + step * unit(dirs)
        dd, _ = tree.query(new)
        ok = dd > 0.4 * step
        if ok.any():
            # (two nodes may grow to the same place: keep one)
            cand = new[ok]
            pairs = cKDTree(cand).query_pairs(0.4 * step)
            drop = {b for _, b in pairs}
            sel = np.array([k for k in range(len(cand)) if k not in drop])
            nodes.append(cand[sel])
            parent.append(grow[ok][sel])
            count += len(sel)
            grew = set(grow[ok][sel].tolist())
        else:
            grew = set()
        stall += np.array([0 if n in grew else 1 for n in near.tolist()])
    return np.concatenate(nodes), np.concatenate(parent)


def children_of(parent):
    ch = [[] for _ in parent]
    for i, p in enumerate(parent):
        if p >= 0:
            ch[p].append(i)
    return ch


def grow(struct, seed, age=1.0, turn=None):
    """One variant: dict(wood=mesh, sprays=[(spray index, 3x4)], rig=..., stats=...).
    `struct`: a structure made ready by `prepare`."""
    s = struct
    habit = s["habit"]
    rng = np.random.default_rng(seed)
    pos, par, rad = st.arrays(s)
    cen = np.array([c["center"] for c in s["clumps"]], float)
    crad = np.array([c["radii"] for c in s["clumps"]], float)
    cden = np.array([c["density"] for c in s["clumps"]], float)

    # 1. variation: turned, aged, bent, the clumps moved
    theta = rng.uniform(0, 2 * np.pi) if turn is None else turn
    c_, s_ = np.cos(theta), np.sin(theta)
    rot = np.array([[c_, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c_]])
    # (a young tree is not a small old one: it is narrower for its height, and its stem thinner)
    young = np.array([age ** 1.25, age, age ** 1.25])
    pos, cen = pos @ rot.T * young, cen @ rot.T * young
    rad = rad * age ** 1.45
    crad = crad * young
    juv = float(np.clip((0.85 - age) / 0.4, 0.0, 1.0)) if s["kind"] != "shrub" else 0.0
    if juv > 0:
        # a young tree keeps its leader and carries its branches low: of the known wood only the
        # trunk stays, run on up into the crown; the crown comes down the stem and narrows upward
        keep, i = [0], 0
        kids = children_of(par)
        while kids[i]:
            i = max(kids[i], key=lambda c: rad[c])
            keep.append(i)
        pos, rad = pos[keep], rad[keep]
        par = np.arange(-1, len(keep) - 1)
        ybot, ytop = (cen[:, 1] - crad[:, 1]).min(), (cen[:, 1] + crad[:, 1]).max()
        t = (cen[:, 1] - ybot) / max(ytop - ybot, 1e-6)
        nbot = ybot * (1.0 - 0.45 * juv)
        axis = pos[-1].copy()
        cen[:, 1] = nbot + t * (ytop - nbot)
        crad[:, 1] *= (ytop - nbot) / max(ytop - ybot, 1e-6)
        narrow = (1.0 - 0.5 * juv * np.clip(t, 0, 1))[:, None]
        cen[:, [0, 2]] = axis[[0, 2]] + (cen[:, [0, 2]] - axis[[0, 2]]) * narrow
        crad[:, [0, 2]] *= narrow
        lead = ytop - 0.12 * (ytop - nbot)
        if pos[-1, 1] < lead:
            mid = 0.5 * (pos[-1] + np.array([axis[0], lead, axis[2]]))
            pos = np.concatenate([pos, [mid, [axis[0], lead, axis[2]]]])
            rad = np.concatenate([rad, [rad[-1] * 0.55, rad[-1] * 0.18]])
            par = np.arange(-1, len(pos) - 1)
    height = max(pos[:, 1].max(), (cen[:, 1] + crad[:, 1]).max())
    ph = rng.uniform(0, 2 * np.pi, 6)
    amp = 0.014 * (0.4 + habit["gnarl"]) * height

    def bend(p):
        t = np.clip(p[:, 1] / height, 0.0, 1.5)
        out = p.copy()
        out[:, 0] += amp * (np.sin(1.6 * np.pi * t + ph[0]) - np.sin(ph[0]) + 0.4 * (np.sin(4.3 * np.pi * t + ph[2]) - np.sin(ph[2])))
        out[:, 2] += amp * (np.sin(1.3 * np.pi * t + ph[1]) - np.sin(ph[1]) + 0.4 * (np.sin(3.7 * np.pi * t + ph[3]) - np.sin(ph[3])))
        return out

    if s.get("free_clumps"):
        # clumps that hang on no known bough (a picture's crown): each height of the crown is
        # turned about the axis by its own angle, so no two variants carry it the same way
        axis0 = pos[np.argmax(pos[:, 1])]
        tw = rng.uniform(0, 2 * np.pi, 3)
        ang = 0.9 * np.sin(2 * np.pi * cen[:, 1] / height * 1.3 + tw[0]) + 0.6 * np.sin(2 * np.pi * cen[:, 1] / height * 3.1 + tw[1])
        dx, dz = cen[:, 0] - axis0[0], cen[:, 2] - axis0[2]
        cen[:, 0] = axis0[0] + dx * np.cos(ang) - dz * np.sin(ang)
        cen[:, 2] = axis0[2] + dx * np.sin(ang) + dz * np.cos(ang)
    pos, cen = bend(pos), bend(cen)
    cen = cen + rng.normal(0, 0.2, cen.shape) * crad
    crad = crad * rng.uniform(0.82, 1.18, crad.shape)
    if len(cen) > 5:
        # (no two alike: every variant leaves out some of the clumps)
        keep = rng.uniform(0, 1, len(cen)) > 0.12
        if keep.sum() >= 4:
            cen, crad, cden = cen[keep], crad[keep], cden[keep]

    lo, hi = (cen - crad).min(0), (cen + crad).max(0)
    crown_r = 0.25 * ((hi[0] - lo[0]) + (hi[2] - lo[2]))
    hollow = float(np.clip(habit["hollow"], 0.0, 0.92))
    vol = 4.0 / 3.0 * np.pi * crad.prod(1) * (1.0 - hollow ** 3)

    # how many sprays the crown carries: its leaf area over a spray's
    L = habit["spray_length"]
    area = min(float((np.pi * crad[:, 0] * crad[:, 2] * cden).sum()), np.pi * 0.25 * (hi[0] - lo[0]) * (hi[2] - lo[2]) * float(cden.mean()))
    target = int(np.clip(habit["lai"] * area * habit["leaf_density"] / s["_spray_area"], 6, 2600))
    n_pts = int(np.clip(1.3 * target, 30, 2600))
    spacing = float((vol.sum() / n_pts) ** (1.0 / 3.0))
    want = np.maximum(np.round(n_pts * cden * vol / (cden * vol).sum()), 2).astype(int)
    pts = []
    for k in range(len(cen)):
        n = int(want[k] * 1.7) + 4
        d = unit(rng.standard_normal((n, 3)))
        f = (hollow ** 3 + rng.uniform(0, 1, n) * (1.0 - hollow ** 3)) ** (1.0 / 3.0)
        # (the underside of a clump is thin: its leaves are in the shade of the rest)
        keep = (d[:, 1] > -0.2) | (rng.uniform(0, 1, n) < 0.14)
        q = (d * f[:, None])[keep][: want[k]]
        pts.append(cen[k] + (q * crad[k]) @ rot.T)
    attract = np.concatenate(pts)
    attract[:, 1] = np.maximum(attract[:, 1], 0.03 * height)

    # the known wood, in steps no longer than the growth's
    step = 0.6 * spacing
    npos, npar, nrad = [pos[0]], [-1], [rad[0]]
    last = {0: 0}
    for i in range(1, len(pos)):
        a = last[par[i]]
        n = max(1, int(np.ceil(np.linalg.norm(pos[i] - pos[par[i]]) / (1.5 * step))))
        for k in range(1, n + 1):
            f = k / n
            npos.append(pos[par[i]] * (1 - f) + pos[i] * f)
            nrad.append(rad[par[i]] * (1 - f) + rad[i] * f)
            npar.append(a)
            a = len(npos) - 1
        last[i] = a
    pos, par, rad = np.array(npos), np.array(npar), np.array(nrad)
    given = len(pos)

    # 2. boughs, grown in a sheared space: a point is lowered by rise(distance from the axis),
    # so that a bough growing level there climbs steeply from the trunk here, arches over and
    # runs out nearly level; and by more or less in different directions (no two boughs at
    # one angle)
    top = pos[np.argmax(pos[:, 1])]
    k_shear = 1.0 / np.tan(np.radians(np.clip(habit["branch_angle"], 15.0, 89.0)))
    k_shear *= 1.0 - 0.45 * juv
    rho0 = max(0.38 * crown_r, 1e-3)
    norm = crown_r / (rho0 * (1.0 - np.exp(-crown_r / rho0)))
    az = rng.uniform(0, 2 * np.pi, 3)

    def rise(p):
        dx, dz = p[:, 0] - top[0], p[:, 2] - top[2]
        rho, phi = np.hypot(dx, dz), np.arctan2(dz, dx)
        vary = 1.0 + 0.3 * np.sin(2 * phi + az[0]) + 0.22 * np.sin(3 * phi + az[1]) + 0.12 * np.sin(7 * phi + az[2])
        return norm * rho0 * (1.0 - np.exp(-rho / rho0)) * vary

    floor = 0.0 if s["kind"] == "shrub" else (0.8 - 0.5 * juv) * max((cen[:, 1] - crad[:, 1]).min(), 0.0)
    room = (cen[:, 1] - floor) / np.maximum(rise(cen), 1e-3)
    k_shear = float(min(k_shear, max(np.percentile(room, 3), 0.0)))

    def shear(p, sign):
        q = p.copy()
        q[:, 1] -= sign * k_shear * rise(p)
        return q

    # first one bough to the middle of each clump (so a clump hangs on a bough of its own and
    # is not reached by a rank of twigs side by side from the trunk), then the rest of it
    # (a crown of many small clumps hangs on a few heavy boughs, not on one spoke each: the
    # boughs go to the middles of groups of clumps)
    goals = cen
    if len(cen) > 40:
        k = int(np.clip(len(cen) // 14, 8, 26))
        goals = cen[rng.choice(len(cen), k, replace=False)].copy()
        for _ in range(8):
            own = cKDTree(goals).query(cen)[1]
            for g in range(k):
                if (own == g).any():
                    goals[g] = cen[own == g].mean(0)
    gpos, gpar = colonise(shear(pos, 1.0), par, shear(goals, 1.0), 1.25 * step, 1.6 * step)
    gpos, gpar = colonise(gpos, gpar, shear(attract, 1.0), step, 0.8 * step)
    gpos = shear(gpos, -1.0)
    gpos[:given] = pos
    pos, par = gpos, gpar
    n = len(pos)
    ch = children_of(par)

    # 3. shape: crooked (a random walk along each bough), smoothed, hung by its length
    off = np.zeros((n, 3))
    path = np.zeros(n)
    sig = habit["gnarl"] * step * 0.7
    for i in range(given, n):
        off[i] = 0.9 * off[par[i]] + rng.normal(0, sig, 3)
        path[i] = path[par[i]] + np.linalg.norm(pos[i] - pos[par[i]])
    pos = pos + off
    for _ in range(3):
        sm = pos.copy()
        for i in range(given, n):
            if len(ch[i]) == 1:
                sm[i] = 0.25 * pos[par[i]] + 0.5 * pos[i] + 0.25 * pos[ch[i][0]]
        pos = sm
    reach = max(crown_r, 1e-3)
    # a limb sags under its weight along its length, and its end turns up to the light
    to_end = np.zeros(n)
    for i in range(n - 1, given - 1, -1):
        if ch[i]:
            to_end[i] = max(to_end[c] + np.linalg.norm(pos[c] - pos[i]) for c in ch[i])
    whole = np.maximum(path + to_end, 1e-6)
    frac = np.where(np.arange(n) >= given, path / whole, 0.0)
    sag = (0.06 + habit["droop"]) * whole * np.sin(np.pi * np.clip(frac, 0, 1) * 0.85) ** 2 * np.minimum(whole / reach, 1.5) * 0.45
    upturn = (1.0 - min(habit["droop"] * 2.0, 1.0)) * 0.1 * whole * np.clip((frac - 0.6) / 0.4, 0, 1) ** 2
    pos[:, 1] += upturn - sag
    pos[given:, 1] = np.maximum(pos[given:, 1], 0.02 * height)

    # 4. thickness: the pipe model, and every length of wood adds a little of its own
    r_tip = float(np.clip(0.004 * (L / 0.8) ** 0.5, 0.0018, 0.006))
    pipe = np.zeros(n)
    tips = np.zeros(n, int)
    to_tip = np.zeros(n)  # the longest way on to a tip
    for i in range(n - 1, -1, -1):
        own = (0.55 * r_tip) ** PIPE
        if not ch[i]:
            pipe[i], tips[i] = r_tip, 1
        else:
            pipe[i] = (sum(pipe[c] ** PIPE for c in ch[i]) + own) ** (1.0 / PIPE)
            tips[i] = sum(tips[c] for c in ch[i])
            to_tip[i] = max(to_tip[c] + np.linalg.norm(pos[c] - pos[i]) for c in ch[i])
    gain = max(rad[0], r_tip) / max(pipe[0], 1e-6)  # how the seen trunk compares with the model's
    r = pipe.copy()
    known = rad > 0
    r[:given] = np.where(known, np.maximum(rad, r_tip), np.maximum(pipe[:given] * gain, r_tip))
    for i in range(given, n):
        p = par[i]
        if p < given:
            # a grown bough leaving known wood: no thicker than fits there
            target_r = max(min(pipe[i] * max(gain, 0.5), 0.6 * r[p]), r_tip)
            g = np.log(target_r / r_tip) / max(np.log(pipe[i] / r_tip), 1e-6) if pipe[i] > r_tip * 1.001 else 1.0
            stack = [i]
            while stack:
                j = stack.pop()
                r[j] = r_tip * (pipe[j] / r_tip) ** g
                stack += ch[j]
    for i in range(1, given):
        if not ch[i]:
            r[i] = min(r[i], max(r_tip, 0.5 * r[par[i]]))  # known wood that carries nothing ends as a twig

    # 5. the wood: one tube per branch (a branch goes on into its thickest child)
    wood = Mesh()
    order = np.zeros(n, int)
    starts = [0]
    while starts:
        i = starts.pop()
        chain = [par[i], i] if par[i] >= 0 else [i]
        j = i
        while ch[j]:
            kids = sorted(ch[j], key=lambda c: -r[c])
            for c in kids[1:]:
                order[c] = order[j] + 1
                starts.append(c)
            order[kids[0]] = order[j]
            j = kids[0]
            chain.append(j)
        if len(chain) < 2:
            continue
        pts = pos[chain].copy()
        rr = r[chain].copy()
        if par[i] >= 0:
            # the collar: a branch swells where it joins, and starts inside what carries it
            rr[0] = min(rr[1] * 1.55, 0.9 * r[par[i]])
            if len(rr) > 2:
                rr[1] = min(rr[1] * 1.12, rr[0])
        else:
            # the foot: the trunk swells into its roots
            yy = pts[:, 1] - pts[0, 1]
            rr = rr * (1.0 + 0.5 * np.exp(-yy / max(1.6 * rr[0], 1e-3)))
            pts[0, 1] -= 0.25 * rr[0] + 0.05  # into the ground
        rr[-1] *= 0.35
        sides = int(np.clip(round(4 + 60 * rr[0]), 4, 22))
        u_rep = max(1.0, float(round(2 * np.pi * rr[0] / TILE_U)))
        p, nn, u, t = tube(pts, rr, sides, u_rep, v0=rng.uniform(0, 1))
        wood.add(p, u, t, MAT_BARK, nn)

    # 6. the sprays: on every end, and along the outer lengths of every limb until the crown
    # carries its leaf area
    ctree = cKDTree(cen)
    up = np.array([0.0, 1.0, 0.0])
    places = []
    leafy = max(3.0 * L, 0.55 * crown_r)
    flat_h = float(np.clip(habit["flat"], 0.0, 1.0))

    def place(i, terminal, size):
        d = unit(pos[i] - pos[par[i]])
        _, ci = ctree.query(pos[i])
        out = unit(pos[i] - cen[ci])
        a = d
        if not terminal:
            a = rotate(d, perpendicular(d), np.radians(rng.uniform(40, 80)))
            a = rotate(a, d, rng.uniform(0, 2 * np.pi))
        a = unit(a + 0.4 * out + 0.2 * up - 0.7 * habit["droop"] * up)
        # (a flat spray lies out level, in layers, as a beech's or an elm's do)
        a = unit(a * np.array([1.0, 1.0 - 0.6 * flat_h, 1.0]))
        low = -0.12 - 1.2 * habit["droop"]
        if a[1] < low:
            a = unit(np.array([a[0], 0.0, a[2]]) * np.sqrt(max(1.0 - low * low, 0.0)) / max(np.hypot(a[0], a[2]), 1e-6) + up * low)
        nrm = up - a * np.dot(up, a)
        nrm = unit(nrm) if np.linalg.norm(nrm) > 0.15 else perpendicular(a)
        nrm = rotate(nrm, a, rng.normal(0, 0.4 * (1.0 - 0.7 * flat_h)))
        x = np.cross(a, nrm)
        m = np.concatenate([np.stack([x, a, nrm], 1) * size, pos[i][:, None]], 1)
        places.append((int(rng.integers(SPRAYS)), m.astype("f4")))

    grown = np.arange(given if n > given else 1, n)
    ends = [i for i in grown if not ch[i]]
    for i in ends:
        place(i, True, rng.uniform(0.85, 1.2))
    inner = np.array([i for i in grown if ch[i] and to_tip[i] < leafy and r[i] < 0.03], int)
    if len(inner) and len(places) < target:
        # nearer the end first, some chance for all of them
        w = (1.0 - to_tip[inner] / leafy) ** 1.5 + 0.08
        for _ in range(3):
            need = target - len(places)
            if need <= 0:
                break
            pick = rng.choice(inner, size=min(need, len(inner)), replace=False, p=w / w.sum())
            for i in pick:
                place(i, False, rng.uniform(0.7, 1.05) * (1.0 - 0.3 * to_tip[i] / leafy))

    rig = dict(pos=pos, parent=par, radius=r, order=order, given=given)
    stats = dict(nodes=n, given=given, tips=int(tips[0]), sprays=len(places), target=target, points=len(attract), step=step, spray_length=L, height=float(height), k_shear=k_shear)
    return dict(wood=wood, sprays=places, rig=rig, stats=stats)


def prepare(struct, seed=1):
    """Fill in what depends on the plant's size, and build the species' sprays.
    Returns (structure, spray meshes)."""
    s = st.validate(struct)
    cen = np.array([c["center"] for c in s["clumps"]], float)
    crad = np.array([c["radii"] for c in s["clumps"]], float)
    lo, hi = (cen - crad).min(0), (cen + crad).max(0)
    crown = float(np.mean(hi - lo))
    given = (struct.get("habit") or {})
    if "spray_length" not in given:
        s["habit"]["spray_length"] = float(np.clip(0.13 * crown, 0.1, 1.25))
    kit = leaf_kit(s)
    meshes, counts = [], []
    for k in range(SPRAYS):
        m, c = build_spray(s, np.random.default_rng([seed, 100 + k]), kit, MIXES[k % len(MIXES)])
        meshes.append(m.done(f"{s['name']}_spray{k}"))
        counts.append(c)
    leaf = s["leaf"]
    one = 0.62 * leaf["length"] * leaf["width"] * (2.0 * leaf.get("pairs", 6) * 0.12 if leaf["shape"] == "pinnate" else 1.0)
    if leaf["shape"] == "needle":
        one = leaf["length"] * 0.0015 * 12
    s["_spray_area"] = float(max(np.mean(counts) * one, 1e-5))
    s["_spray_leaves"] = float(np.mean(counts))
    return s, meshes
