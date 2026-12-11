"""Stage 3, the part done here: a grown species written as the engine's species pack.

  <out>/<Name>.mtree   meshes and variants (the format of src/asset.rs, written by tools/mtree_io.py)
  <out>/<Name>.json    kind, textures, tints, variants, heights (src/catalog.rs)
  <out>/T_<Name>_Foliage_CA.png / _NT.png, T_<Name>_Bark_C.png / _NAH.png
  <out>/<Name>.rig        the skeleton of each variant: not read by the engine yet (see README: wind)

The impostor itself is baked by the engine the first time it loads the pack (renderer.rs
bake_impostors, cached in assets/cache/impostors): the same baker, the same atlas, as every other
species. Nothing here writes an atlas.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import mtree_io  # noqa: E402

import bark  # noqa: E402
import grow  # noqa: E402
import leaves  # noqa: E402

# (age, the share of full size) of the variants: the catalog's run from old to young
AGES = (1.0, 0.9, 0.72, 0.5)


def build(struct, out_dir, seed=1, variants=4, log=print):
    """Grow `variants` plants from the structure and write the pack. Returns timings and counts."""
    t0 = time.time()
    s, meshes = grow.prepare(struct, seed)
    name = s["name"]
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng([seed, 0x51])
    spray_box = [(m["pos"].min(0), m["pos"].max(0)) for m in meshes]
    trees, rigs, stats = [], {}, []
    for v in range(variants):
        age = AGES[v % len(AGES)] * (1.0 if v < len(AGES) else 0.95)
        g = grow.grow(s, seed * 1000 + v, age=age)
        vname = f"{name}_{chr(65 + v)}"
        wood = g["wood"].done(vname + "_wood")
        meshes.append(wood)
        ident = np.concatenate([np.eye(3), np.zeros((3, 1))], 1).astype("f4")
        parts = [(len(meshes) - 1, ident)] + g["sprays"]
        lo, hi = wood["pos"].min(0), wood["pos"].max(0)
        for mi, m in g["sprays"]:
            a, b = spray_box[mi]
            corners = np.array([[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])])
            q = corners @ m[:, :3].T + m[:, 3]
            lo, hi = np.minimum(lo, q.min(0)), np.maximum(hi, q.max(0))
        lo[1] = min(lo[1], 0.0)
        trees.append(dict(name=vname, box=np.concatenate([lo, hi]).astype("f4"), parts=parts))
        rig = g["rig"]
        rigs[vname] = dict(
            pos=np.round(rig["pos"], 4).tolist(), parent=rig["parent"].tolist(), radius=np.round(rig["radius"], 5).tolist(), order=rig["order"].tolist(),
            sprays=[dict(mesh=int(mi), xform=np.round(m, 5).tolist()) for mi, m in g["sprays"]],
        )
        tris = len(wood["idx"]) + sum(len(meshes[mi]["idx"]) for mi, _ in g["sprays"])
        g["stats"].update(name=vname, age=age, wood_tris=len(wood["idx"]), tris=tris, box=[float(x) for x in lo] + [float(x) for x in hi])
        stats.append(g["stats"])
        log(f"  {vname}: {hi[1] - lo[1]:.1f} m, {g['stats']['nodes']} nodes, {len(g['sprays'])} sprays, {tris / 1e6:.2f}M triangles")
    # tallest first
    ordr = sorted(range(len(trees)), key=lambda k: -(trees[k]["box"][4] - trees[k]["box"][1]))
    trees = [trees[k] for k in ordr]
    mtree_io.write(os.path.join(out_dir, name + ".mtree"), meshes, trees)
    t_grow = time.time() - t0

    t1 = time.time()
    needle = s["leaf"]["shape"] == "needle"
    if needle:
        ca, nt = leaves.needle_textures(s["leaf"]["colour"], s["bark"]["colour"], rng)
    else:
        ca, nt = leaves.leaf_textures(s["leaf"]["shape"], s["leaf"]["colour"], rng)
    bc, bn = bark.textures(s["bark"]["style"], s["bark"]["colour"], rng)
    files = {"foliage_ca": f"T_{name}_Foliage_CA.png", "foliage_nt": f"T_{name}_Foliage_NT.png", "bark_c": f"T_{name}_Bark_C.png", "bark_nah": f"T_{name}_Bark_NAH.png"}
    for img, key in ((ca, "foliage_ca"), (nt, "foliage_nt"), (bc, "bark_c"), (bn, "bark_nah")):
        img.save(os.path.join(out_dir, files[key]))
    lc = leaves.srgb_to_linear(s["leaf"]["colour"])
    info = {
        "species": name,
        "kind": s["kind"],
        "generated": "plantgen",
        "textures": files,
        "leaf_tint": [0.5, 0.5, 0.5],
        "bark_tint": [0.5, 0.5, 0.5],
        # (the light that comes through a leaf is yellower than the leaf: its blue is absorbed)
        "translucency_tint": [float(x) for x in np.clip(0.5 * np.array([1.0, 0.92, 0.45]) * (0.6 + 0.4 * lc / max(lc.max(), 1e-6)), 0.05, 0.6)],
        "variants": [t["name"] for t in trees],
        "height": [float(t["box"][4] - t["box"][1]) for t in trees],
    }
    if needle:
        info["alpha"] = True
    json.dump(info, open(os.path.join(out_dir, name + ".json"), "w", encoding="utf8"), indent=1)
    json.dump(rigs, open(os.path.join(out_dir, name + ".rig"), "w", encoding="utf8"))
    t_tex = time.time() - t1
    return dict(name=name, seconds_grow=t_grow, seconds_textures=t_tex, variants=stats, meshes=meshes, trees=trees, structure=s)
