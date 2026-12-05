"""One picture of a plant in, a species the engine loads out.

    python plantgen/plantgen.py INPUT --name Tree_Something [--hints hints.json] [--height 18]
                                [--top top.png] [--seed 1] [--variants 4] [--out plantgen/plants]
                                [--install <assets folder>]

INPUT is one of
  * a photo or render of one plant                      (picture.py reads it)
  * a structure drawing: black wood, green clump outlines, on white; `--top` its view from above
                                                        (drawing.py reads it)
  * a structure file, `.json`                           (taken as it is)

Each stage leaves its result in `<out>/<name>/`:

  input.png                     the picture as given
  classes.png                   picture route: what was taken for leaf (green), wood (brown), plant (grey)
  structure.json                stage 1: the structure (edit it and run again on it to change the plant)
  structure.png, _side, _top    the structure as a drawing
  preview.png                   stage 2: the grown plant, quickly (dots; the engine's pictures are show.py's)
  pack/<name>.mtree, .json, T_*.png, .rig    stage 3: the species pack
  timings.json                  seconds per stage, counts per variant

`--install <assets>` copies the pack to `<assets>/species_gen/`, where the engine finds it; the
engine bakes its impostor atlas the first time it loads it. (`show.py` does that in a private
stage and takes the pictures.)

Hints (`--hints file.json`, or single ones on the command line) are what a picture does not
hold: {"kind", "height", "leaf": {...}, "bark": {...}, "habit": {...}} as in structure.py.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drawing  # noqa: E402
import pack  # noqa: E402
import picture  # noqa: E402
import preview  # noqa: E402
import structure  # noqa: E402


def is_drawing(path):
    """A structure drawing: a light ground, and of what is not ground nearly all black or green."""
    rgb = np.asarray(Image.open(path).convert("RGB").resize((256, 256))).astype(float) / 255.0
    mx, mn = rgb.max(-1), rgb.min(-1)
    ground = mn > 0.8
    if ground.mean() < 0.5:
        return False
    ink = ~ground
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    black = (mx < 0.6) & (mx - mn < 0.2)
    green = (g > r + 0.1) & (g > b + 0.1)
    soft = (mx - mn < 0.12)  # the grey edge of a black line
    return ink.any() and ((black | green | soft) & ink).sum() / ink.sum() > 0.9 and green.sum() > 20


def merge(s, hints):
    for k, v in hints.items():
        if isinstance(v, dict):
            d = dict(s.get(k) or {})
            d.update(v)
            s[k] = d
        elif k not in ("by", "note"):
            s[k] = v
    return s


def run(inp, name, out_root, hints=None, top=None, seed=1, variants=4, mask=None, log=print):
    hints = dict(hints or {})
    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)
    times, notes = {}, {}
    t0 = time.time()
    if inp.lower().endswith(".json"):
        s = json.load(open(inp, encoding="utf8"))
        route = "structure file"
    else:
        Image.open(inp).convert("RGB").save(os.path.join(out, "input.png"))
        if top:
            Image.open(top).convert("RGB").save(os.path.join(out, "input_top.png"))
        if is_drawing(inp):
            route = "structure drawing"
            s, _ = drawing.read(inp, top, hints.get("height"), seed=seed)
            notes = {"skeleton": "thinned from the black", "crown": "a grid of small clumps over what the green encloses", "depth": "from the top view" if top else "assumed: the drawn boughs given a little depth, and each set again a quarter turn round (imageops.lift, revolve)"}
        else:
            route = "picture"
            s, notes, looks = picture.read(inp, hints, mask, seed=seed)
            looks["classes"].save(os.path.join(out, "classes.png"))
    s = merge(s, hints)
    s["name"] = name
    s["source"] = dict(route=route, input=os.path.basename(inp), found=notes, hints=hints)
    s = structure.validate(s)
    structure.save(os.path.join(out, "structure.json"), s)
    drawing.render(s, os.path.join(out, "structure"))
    times["1 structure"] = time.time() - t0
    log(f"{name}: {route} -> structure: {len(s['skeleton'])} skeleton nodes, {len(s['clumps'])} clumps, {s['height']:.1f} m ({times['1 structure']:.1f} s)")
    for k, v in notes.items():
        log(f"    {k}: {v}")

    t1 = time.time()
    r = pack.build(s, os.path.join(out, "pack"), seed=seed, variants=variants, log=log)
    times["2 grow"] = r["seconds_grow"]
    times["3 textures and pack"] = time.time() - t1 - r["seconds_grow"]
    preview.render(r["meshes"], r["trees"][0], r["structure"], os.path.join(out, "preview.png"))
    info = dict(name=name, route=route, seconds=times, spray_leaves=r["structure"]["_spray_leaves"], variants=r["variants"])
    json.dump(info, open(os.path.join(out, "timings.json"), "w", encoding="utf8"), indent=1)
    log(f"{name}: grown in {times['2 grow']:.1f} s, textures and pack {times['3 textures and pack']:.1f} s -> {os.path.join(out, 'pack')}")
    return out, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--name", required=True)
    ap.add_argument("--hints")
    ap.add_argument("--height", type=float)
    ap.add_argument("--kind", choices=("tree", "shrub"))
    ap.add_argument("--top")
    ap.add_argument("--mask")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "plants"))
    ap.add_argument("--install")
    a = ap.parse_args()
    hints = json.load(open(a.hints, encoding="utf8")) if a.hints else {}
    if a.height:
        hints["height"] = a.height
    if a.kind:
        hints["kind"] = a.kind
    out, _ = run(a.input, a.name, a.out, hints, a.top, a.seed, a.variants, a.mask)
    if a.install:
        dst = os.path.join(a.install, "species_gen")
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(os.path.join(out, "pack")):
            if f.endswith((".mtree", ".json", ".png")):
                shutil.copy2(os.path.join(out, "pack", f), dst)
        print("installed in", dst)


if __name__ == "__main__":
    main()
