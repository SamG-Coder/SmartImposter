"""What the picture reader and the drawing reader share: from a mask of wood to a skeleton with
radii, from a mask of crown to clumps, and from the flat (x, y) of one view to (x, y, z)."""
import numpy as np
from scipy import ndimage


def thin(mask):
    """Zhang-Suen thinning: the mask's one-pixel skeleton."""
    img = np.pad(mask.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
            p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
            p8, p9 = img[1:-1, :-2], img[:-2, :-2]
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            b = sum(seq[:8])
            a = sum(((seq[k] == 0) & (seq[k + 1] == 1)).astype(np.uint8) for k in range(8))
            if step == 0:
                c = ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                c = ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            rem = (img[1:-1, 1:-1] == 1) & (b >= 2) & (b <= 6) & (a == 1) & c
            if rem.any():
                img[1:-1, 1:-1][rem] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1].astype(bool)


def skeleton(mask, every=6, root=None):
    """The wood mask's skeleton as a tree rooted at its lowest point (or `root` = (row, col)):
    (xy in pixels (col, row), parent index, radius in pixels), parents before children."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros((0, 2)), np.zeros(0, int), np.zeros(0)
    if root is None:
        rows = np.nonzero(mask.any(1))[0]
        low = rows.max()
        cols = np.nonzero(mask[low])[0]
        root = (low, int(np.median(cols)))
    main = lab == (lab[root] if lab[root] else np.bincount(lab.ravel())[1:].argmax() + 1)
    dt = ndimage.distance_transform_edt(main)
    sk = thin(main)
    ys, xs = np.nonzero(sk)
    if len(ys) == 0:
        return np.zeros((0, 2)), np.zeros(0, int), np.zeros(0)
    index = -np.ones(sk.shape, int)
    index[ys, xs] = np.arange(len(ys))
    start = int(np.argmin((ys - root[0]) ** 2 + (xs - root[1]) ** 2))
    par = -np.ones(len(ys), int)
    seen = np.zeros(len(ys), bool)
    seen[start] = True
    order, q = [], [start]
    nb = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while q:
        nxt = []
        for i in q:
            order.append(i)
            for dy, dx in nb:
                y, x = ys[i] + dy, xs[i] + dx
                if 0 <= y < sk.shape[0] and 0 <= x < sk.shape[1]:
                    j = index[y, x]
                    if j >= 0 and not seen[j]:
                        seen[j] = True
                        par[j] = i
                        nxt.append(j)
        q = nxt
    order = np.array(order)
    kids = np.zeros(len(ys), int)
    for i in order[1:]:
        kids[par[i]] += 1
    # spurs: a tip whose way back to its fork is no longer than the wood is thick there
    alive = seen.copy()
    for i in order[::-1]:
        if kids[i] == 0 and alive[i] and i != start:
            chain, j = [i], par[i]
            while j >= 0 and kids[j] == 1 and j != start:
                chain.append(j)
                j = par[j]
            if j >= 0 and len(chain) < max(4.0, 1.4 * dt[ys[j], xs[j]]):
                alive[chain] = False
                kids[j] -= 1
    # the nodes: the root, tips, forks, and every few pixels between
    depth = np.zeros(len(ys), int)
    key = np.zeros(len(ys), bool)
    for i in order:
        if not alive[i]:
            continue
        if par[i] >= 0:
            depth[i] = depth[par[i]] + 1
        key[i] = i == start or kids[i] != 1 or depth[i] % every == 0
    ids = -np.ones(len(ys), int)
    pos, parent, rad = [], [], []
    for i in order:
        if not (alive[i] and key[i]):
            continue
        j = par[i]
        while j >= 0 and not key[j]:
            j = par[j]
        ids[i] = len(pos)
        pos.append([xs[i], ys[i]])
        parent.append(ids[j] if j >= 0 else -1)
        rad.append(max(dt[ys[i], xs[i]], 0.5))
    return np.array(pos, float), np.array(parent), np.array(rad, float)


def disc_cover(mask, most=28, least=0.2, fill=None):
    """Cover a crown mask with discs, largest first: [(x, y, r, density)] in pixels. `fill`: the
    raw foliage mask the density of each disc is read from (how much sky shows through)."""
    dt = ndimage.distance_transform_edt(mask)
    left = dt.copy()
    top = dt.max()
    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    out = []
    while len(out) < most:
        i = np.argmax(left)
        y, x = np.unravel_index(i, left.shape)
        r = left[y, x]
        if r < max(least * top, 2.0):
            break
        d2 = (yy - y) ** 2 + (xx - x) ** 2
        left[d2 < (0.95 * r) ** 2] = 0.0
        # (what is left near a disc only counts for what sticks out of it)
        ring = (d2 >= (0.95 * r) ** 2) & (d2 < (1.6 * r) ** 2)
        left[ring] = np.minimum(left[ring], np.sqrt(d2[ring]) - 0.6 * r)
        dens = 0.8
        if fill is not None:
            inside = d2 < r * r
            dens = float(fill[inside].mean()) if inside.any() else 0.8
        out.append((float(x), float(y), float(r), dens))
    return out


def chains(pos, parent, rad):
    """The tree as branches: each goes on into the child that carries the most wood, the other
    children begin branches of their own. Returns (branch of every node, [(foot node or -1,
    order, nodes)] with a branch's parent branch always before it)."""
    n = len(parent)
    ch = [[] for _ in range(n)]
    for i in range(1, n):
        ch[parent[i]].append(i)
    weight = np.zeros(n)
    for i in range(n - 1, -1, -1):
        weight[i] = rad[i] ** 2 + sum(weight[c] for c in ch[i])
    of = -np.ones(n, int)
    out = []
    todo = [(0, -1, 0)]
    while todo:
        start, foot, order = todo.pop(0)
        nodes, i = [start], start
        of[start] = len(out)
        while ch[i]:
            # (the heaviest; of two alike, the one that goes on up)
            nxt = max(ch[i], key=lambda c: weight[c] * (1.0 + 0.5 * max(0.0, pos[c][1] - pos[i][1]) / (np.linalg.norm(pos[c] - pos[i]) + 1e-9)))
            for c in ch[i]:
                if c != nxt:
                    todo.append((c, i, order + 1))
            i = nxt
            of[i] = len(out)
            nodes.append(i)
        out.append((foot, order, nodes))
    return of, out


def lift(pos, parent, rad, clumps, rng, clump_z=None):
    """Depth for a side view. A side view shows every bough, the ones that point at the viewer
    too: those are the ones drawn short. So each branch is turned about the upright through its
    foot, the more the shorter it is drawn beside its like, alternately towards the viewer and
    away, and its own branches again about theirs. Seen from the side the result is the
    drawing again: only depth is added.
    pos: (N, 2) x right, y up, any unit; clumps: (x, y, r); clump_z: depths known from a top
    view (nan where not), which a branch then follows instead. Returns (pos3, clumps3)."""
    n = len(parent)
    pos3 = np.concatenate([pos, np.zeros((n, 1))], 1)
    clumps = np.array(clumps, float).reshape(-1, 3)
    c3 = np.concatenate([clumps[:, :2], np.zeros((len(clumps), 1))], 1)
    if n == 0:
        return pos3, c3
    of, br = chains(pos, parent, rad)
    owner = np.array([of[int(np.argmin((pos[:, 0] - c[0]) ** 2 + (pos[:, 1] - c[1]) ** 2))] for c in clumps], int)
    reach = np.zeros(len(br))
    for b, (foot, order, nodes) in enumerate(br):
        if foot >= 0:
            reach[b] = np.abs(pos[nodes, 0] - pos[foot, 0]).max()
    for k, c in enumerate(clumps):
        foot = br[owner[k]][0]
        if foot >= 0:
            reach[owner[k]] = max(reach[owner[k]], abs(c[0] - pos[foot, 0]))
    best = {}
    for b, (foot, order, nodes) in enumerate(br):
        best[order] = max(best.get(order, 0.0), reach[b])
    slope = np.zeros(len(br))
    turn = {}
    for b, (foot, order, nodes) in enumerate(br):
        if foot < 0:
            continue
        known = [k for k in np.nonzero(owner == b)[0] if clump_z is not None and np.isfinite(clump_z[k])]
        dx = np.array([clumps[k, 0] - pos[foot, 0] for k in known])
        if len(known) and (dx ** 2).sum() > 1e-9:
            dz = np.array([clump_z[k] for k in known]) - pos3[foot, 2]
            slope[b] = float(np.clip((dz * dx).sum() / (dx ** 2).sum(), -3.0, 3.0))
        else:
            parent_branch = of[foot]
            turn[parent_branch] = turn.get(parent_branch, int(rng.integers(2))) + 1
            if order == 1:
                cosv = float(np.clip(reach[b] / max(best[order], 1e-9), 0.55, 1.0))
                ang = np.clip(np.arccos(cosv) * 0.8 + rng.uniform(0.05, 0.35), 0.0, 0.9)
                slope[b] = np.tan(ang) * (1.0 if turn[parent_branch] % 2 else -1.0)
            else:
                # (a bough's own branches: a little either way out of its plane)
                slope[b] = rng.uniform(0.15, 0.7) * (1.0 if turn[parent_branch] % 2 else -1.0)
        pos3[nodes, 2] = pos3[foot, 2] + (pos[nodes, 0] - pos[foot, 0]) * slope[b]
    for k, c in enumerate(clumps):
        b = owner[k]
        foot = br[b][0]
        if clump_z is not None and np.isfinite(clump_z[k]):
            c3[k, 2] = clump_z[k]
        elif foot >= 0:
            c3[k, 2] = pos3[foot, 2] + (c[0] - pos[foot, 0]) * slope[b]
        else:
            # on the trunk itself: before it or behind, by its distance from it
            i = int(np.argmin((pos[:, 0] - c[0]) ** 2 + (pos[:, 1] - c[1]) ** 2))
            c3[k, 2] = (c[0] - pos[i, 0]) * rng.uniform(-1.0, 1.0)
    return pos3, c3


def revolve(pos3, parent, rad, clumps3, clump_r, rng, turn=90.0, spread=25.0):
    """A side drawing shows the boughs that lie across the picture; a tree has as many towards
    the viewer and away. So every bough that leaves the trunk (the stem up to its first fork
    into limbs of like size) is set a second time, turned about the upright through its foot
    by a quarter turn or so, alternately to the front and to the back, a little shorter and
    thinner, with its clumps. Returns the lengthened (pos3, parent, rad, clumps3, clump_r)."""
    n = len(parent)
    ch = [[] for _ in range(n)]
    for i in range(1, n):
        ch[parent[i]].append(i)
    weight = np.zeros(n)
    for i in range(n - 1, -1, -1):
        weight[i] = rad[i] ** 2 + sum(weight[c] for c in ch[i])
    trunk, i = [0], 0
    heads = []
    while ch[i]:
        kids = sorted(ch[i], key=lambda c: -weight[c])
        if len(kids) > 1 and weight[kids[1]] >= 0.35 * weight[kids[0]]:
            heads += kids  # the fork: every limb is a bough
            break
        heads += kids[1:]
        i = kids[0]
        trunk.append(i)
    pos3, parent, rad = [pos3], [np.asarray(parent)], [np.asarray(rad, float)]
    clumps3, clump_r = [np.asarray(clumps3, float).reshape(-1, 3)], [np.asarray(clump_r, float)]
    base = pos3[0]
    near = np.array([int(np.argmin(((base - c) ** 2).sum(1))) for c in clumps3[0]], int)
    count = n
    for k, h in enumerate(heads):
        sub, stack = [], [h]
        while stack:
            j = stack.pop()
            sub.append(j)
            stack += ch[j]
        sub = sorted(sub)
        foot = base[parent[0][h]]
        ang = np.radians((turn + rng.uniform(-spread, spread)) * (1.0 if k % 2 == 0 else -1.0))
        c_, s_ = np.cos(ang), np.sin(ang)
        scale = rng.uniform(0.8, 1.0)

        def spin(p):
            d = (p - foot) * np.array([scale, 1.0, scale])
            return foot + np.stack([d[:, 0] * c_ - d[:, 2] * s_, d[:, 1] * rng.uniform(0.92, 1.06), d[:, 0] * s_ + d[:, 2] * c_], 1)

        new = {j: count + m for m, j in enumerate(sub)}
        pos3.append(spin(base[sub]))
        parent.append(np.array([new.get(parent[0][j], parent[0][j]) for j in sub]))
        rad.append(rad[0][sub] * 0.85)
        count += len(sub)
        mine = np.isin(near, sub)
        if mine.any():
            clumps3.append(spin(clumps3[0][mine]))
            clump_r.append(clump_r[0][mine] * scale)
    return np.concatenate(pos3), np.concatenate(parent), np.concatenate(rad), np.concatenate(clumps3), np.concatenate(clump_r)


def cells(crown, fill, size, least=0.1):
    """A crown mask as a grid of small clumps, one wherever `fill` (0..1: how much of the place
    is leaf) is not empty: [(x, y, r, density)] in pixels. A few big discs would lose the layers
    the foliage lies in and the sky between them."""
    out = []
    ys, xs = np.nonzero(crown)
    if len(ys) == 0:
        return out
    for gy in np.arange(ys.min() + size / 2, ys.max() + size / 2, size * 0.8):
        for gx in np.arange(xs.min() + size / 2, xs.max() + size / 2, size):
            a, b, c, d = max(int(gy - size * 0.4), 0), int(gy + size * 0.4) + 1, max(int(gx - size / 2), 0), int(gx + size / 2) + 1
            box = fill[a:b, c:d]
            if box.size and box.mean() > least:
                yy, xx = np.nonzero(box > 0.1)
                out.append((c + xx.mean(), a + yy.mean(), 0.62 * size, float(box.mean())))
    return out


def rings(cl, dens, axis_x, rng):
    """Depth for a crown seen from one side: each clump (x, y, r) again round the axis
    (`axis_x(y)`), as far out as it was seen, over the half turn on its own side (the clumps of
    the other side fill the other half). Returns clump dicts for the structure."""
    out = []
    top = max(c[1] for c in cl)
    low = min(c[1] for c in cl)
    for k, c in enumerate(cl):
        ax = axis_x(c[1])
        dx = c[0] - ax
        rho, sign = abs(dx), (1.0 if dx >= 0 else -1.0)
        # a crown is bare inside: its leaves are out where the light is. What the picture shows
        # in front of the trunk is the foliage of the near side, not of the middle
        wide = max(abs(o[0] - axis_x(o[1])) + o[2] for o in cl if abs(o[1] - c[1]) < 1.5 * c[2])
        if rho < 0.3 * wide and c[1] < top - 0.12 * (top - low) and wide > 3.0 * c[2]:
            continue
        if rho < 0.6 * c[2]:
            out.append(dict(center=[c[0], c[1], 0.0], radii=[c[2], c[2] * 0.7, c[2]], density=dens[k]))
            continue
        n = max(1, int(round(np.pi * rho / (2.1 * c[2]))))
        for j in range(n):
            mid = n % 2 == 1 and j == (n - 1) // 2
            phi = (j - (n - 1) / 2) * np.pi / n + (0.0 if mid else rng.uniform(-0.12, 0.12))
            rr = c[2] * (1.0 if mid else rng.uniform(0.85, 1.1))
            out.append(dict(center=[ax + sign * rho * np.cos(phi), c[1] + (0.0 if mid else rng.uniform(-0.25, 0.25) * c[2]), rho * np.sin(phi)], radii=[rr, rr * 0.7, rr], density=dens[k]))
    return out
