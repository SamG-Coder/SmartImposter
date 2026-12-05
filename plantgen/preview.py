"""A quick look at a grown plant without the engine: every triangle as a dot, lit from the upper
left, seen from the side and from above. For checking shapes while working; the pictures that
count are the engine's (show.py)."""
import numpy as np
from PIL import Image

from leaves import linear_to_srgb, srgb_to_linear


def render(meshes, tree, struct, path, px=900):
    pts, cols = [], []
    leaf = srgb_to_linear(struct["leaf"]["colour"])
    bark = srgb_to_linear(struct["bark"]["colour"])
    light = np.array([-0.45, 0.75, 0.5])
    light /= np.linalg.norm(light)
    parts = tree["parts"]
    total = sum(len(meshes[mi]["idx"]) for mi, _ in parts)
    if total > 2_500_000:
        # (enough dots to see the shape: every n-th spray of a heavy plant)
        n = int(np.ceil(total / 2_500_000))
        parts = parts[:1] + parts[1::n]
    for mi, m in parts:
        me = meshes[mi]
        p = me["pos"].astype(float) @ np.asarray(m, float)[:, :3].T + np.asarray(m, float)[:, 3]
        i = me["idx"]
        a, b, c = p[i[:, 0]], p[i[:, 1]], p[i[:, 2]]
        n = np.cross(b - a, c - a)
        area = np.linalg.norm(n, axis=1)
        n /= np.maximum(area[:, None], 1e-12)
        isleaf = (me["mat"] & 3) == 1
        shade = np.where(isleaf, 0.45 + 0.55 * np.abs(n @ light), 0.3 + 0.7 * np.clip(n @ light, 0, 1))
        col = np.where(isleaf[:, None], leaf, bark) * shade[:, None]
        # (dots at the corners' middles as well: big triangles are not left as one dot)
        for q in ((a + b + c) / 3, (a + b) / 2, (b + c) / 2, (c + a) / 2):
            pts.append(q)
            cols.append(col)
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    lo, hi = pts.min(0), pts.max(0)
    span = max(hi[1] - lo[1], hi[0] - lo[0], hi[2] - lo[2]) * 1.05
    cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
    out = Image.new("RGB", (px * 2, px), (236, 238, 240))
    for view in range(2):
        if view == 0:
            u, v, depth = (pts[:, 0] - cx) / span + 0.5, 1.0 - (pts[:, 1] - lo[1]) / span - 0.02, pts[:, 2]
        else:
            u, v, depth = (pts[:, 0] - cx) / span + 0.5, (pts[:, 2] - cz) / span + 0.5, pts[:, 1]
        x, y = np.clip((u * px).astype(int), 0, px - 1), np.clip((v * px).astype(int), 0, px - 1)
        img = np.full((px, px, 3), 236 / 255.0)
        o = np.argsort(depth)
        img[y[o], x[o]] = linear_to_srgb(np.clip(cols[o] * 2.2, 0, 1))
        out.paste(Image.fromarray((img * 255).astype("u1")), (view * px, 0))
    out.save(path)
