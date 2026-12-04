"""Stage 4: the generated species in the engine, in pictures. Everything runs in a private stage
(engine.py); the engine bakes the impostor atlases there as it loads the packs.

    python plantgen/show.py <plant folder> [--beside Tree_European_Beech] [--mix Beech,Alder]

writes into the plant's folder:
  close_front.png, close_back.png     the tallest variant, sun behind the camera / behind the plant
  variants.png                        all variants in a row
  detail.png                          a few metres from the crown
  forest_near.png, forest_mid.png, forest_far.png, forest_near_impostors.png   a forest of it alone
  mixed_near.png, mixed_mid.png, mixed_far.png      growing among existing species (--mix)
  beside_*.png                        the same views of an existing species and of this one (--beside)
  engine.json                         seconds for the first load (the impostor bake) and frame times
"""
import argparse
import json
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import engine  # noqa: E402
import mtree_io  # noqa: E402

STAGE = os.path.join(HERE, "work", "stage")
TAN = np.tan(np.radians(30.0))  # the camera's half angle, upright


def boxes(mtree):
    return [t["box"] for t in mtree_io.read(mtree)[1]]


def gallery_places(bx):
    """Where World::gallery stands a species' variants when it is the only row: (x, z, box)."""
    width = sum(b[3] - b[0] + 1.5 for b in bx)
    depth = max(b[5] - b[2] for b in bx)
    x = -width * 0.5
    out = []
    for b in bx:
        tw = b[3] - b[0] + 1.5
        out.append((x + tw * 0.5, -depth * 0.5, b))
        x += tw
    return out


def view(x, h, z, yaw, pitch, lod=None):
    return ",".join(f"{v:.2f}" for v in ([x, h, z, yaw, pitch] + ([lod] if lod is not None else [])))


def shots(species, views, prefix, size, extra=(), gallery=True, log=None):
    """One engine run: the views as <prefix>_<n>.png. Returns (seconds, output)."""
    args = (["--gallery"] if gallery else []) + ["--species", species, "--size", f"{size[0]}x{size[1]}", "--frames", "90", "--clouds", "off", "--views", ";".join(views), "--shot", os.path.abspath(prefix) + ".png"] + list(extra)
    return engine.run(STAGE, args, log=log)


def label(im, text):
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 9 + 7 * len(text), 20], fill=(0, 0, 0))
    d.text((5, 4), text, fill=(255, 255, 255))
    return im


def side_by_side(paths, labels, out, height=None):
    ims = [Image.open(p).convert("RGB") for p in paths]
    h = height or min(i.height for i in ims)
    ims = [i.resize((int(i.width * h / i.height), h), Image.LANCZOS) for i in ims]
    ims = [label(i, t) for i, t in zip(ims, labels)]
    w = sum(i.width for i in ims) + 6 * (len(ims) - 1)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    x = 0
    for i in ims:
        canvas.paste(i, (x, 0))
        x += i.width + 6
    canvas.save(out)


def portrait_views(place, lit):
    """Views of one gallery plant: the whole of it, sun behind the camera ('front') or behind it."""
    x, z, b = place
    hgt = b[4] - b[1]
    half = max(0.5 * hgt, 0.6 * max(b[3] - b[0], b[5] - b[2]))
    d = 1.22 * half / TAN
    if lit == "front":
        return view(x, 0.5 * hgt, z - d, 180, 0, 2000)
    return view(x, 0.5 * hgt, z + d, 0, 0, 2000)


def frame_times(out):
    m = re.findall(r"timing over \d+ frames: avg ([\d.]+) ms", out)
    return [float(x) for x in m]


def crop_mid(path, frac_h, frac_w, zoom):
    """The middle of a picture (the plant a distant view looks at), enlarged without smoothing."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    cw, ch = int(w * frac_w), int(h * frac_h)
    im = im.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2))
    return im.resize((im.width * zoom, im.height * zoom), Image.NEAREST)


DIST = (("near", None, 2000.0, 1), ("mid", 150.0, 4.0, 3), ("far", 500.0, 4.0, 8))


def distance_views(place, hgt_ref):
    """The three views of a gallery plant, sun behind the camera: near (the mesh, the plant
    filling the picture), 150 m and 500 m (the impostor: the mesh distance set to 4 m)."""
    x, z, b = place
    out = []
    for name, d, lod, zoom in DIST:
        d = d or 1.22 * 0.5 * hgt_ref / TAN
        out.append(view(x, 0.5 * hgt_ref, z - d, 180, 0, lod))
    return out


def run(plant_dir, beside=None, mix=None, log=print):
    name = os.path.basename(os.path.normpath(plant_dir))
    packd = os.path.join(plant_dir, "pack")
    mix = [m for m in (mix or []) if m]
    existing = sorted(set(([beside] if beside else []) + mix))
    engine.make_stage(STAGE, existing=existing, generated=[packd])
    info = {}
    gen = gallery_places(boxes(os.path.join(packd, name + ".mtree")))
    x, z, b = gen[0]
    hgt = b[4] - b[1]
    ref = hgt
    size = (1200, 1500)
    if beside:
        old = gallery_places(boxes(os.path.join(STAGE, "assets", "species", beside + ".mtree")))
        ref = max(hgt, old[0][2][4] - old[0][2][1])
    # 1. the plant alone
    row_w = sum(p[2][3] - p[2][0] + 1.5 for p in gen)
    d_row = 0.62 * row_w / (TAN * size[0] / size[1] * 1.6)
    views = distance_views(gen[0], ref) + [portrait_views(gen[0], "back"), view(0, 0.45 * hgt, z - max(d_row, 1.3 * hgt), 180, 0, 2000),
                                           view(x + 0.25 * (b[3] - b[0]), 0.62 * hgt, z - 0.5 * (b[5] - b[2]) - 2.5, 180, 4, 2000)]
    pre = os.path.join(plant_dir, "_g")
    t, out = shots(name, views, pre, (1600, 1200), log=os.path.join(plant_dir, "engine_first_load.log"))
    info["first load seconds"] = round(t, 1)
    for key, pat in (("impostor bake seconds", r"Baked \d+ impostors .* in ([\d.]+)s"), ("renderer ready seconds", r"Renderer ready in ([\d.]+)s"), ("mesh acceleration structures seconds", r"BLAS: \d+ meshes built in ([\d.]+)s")):
        m = re.search(pat, out)
        if m:
            info[key] = float(m.group(1))
    info["baked"] = re.findall(r"Baked (\S+) +(\d+) parts +([\d.]+)M tris -> +(\d+)x(\d+) *px frames.*?, +([\d.]+) MB", out)
    info["gallery frame ms"] = frame_times(out)
    for k, nm in enumerate(("close_front", "impostor_150m", "impostor_500m", "close_back", "variants", "detail")):
        os.replace(f"{pre}_{k}.png", os.path.join(plant_dir, nm + ".png"))
    hfrac = lambda d: min(1.0, 1.5 * ref / (2 * d * TAN))  # noqa: E731
    for nm, d, zoom in (("impostor_150m", 150.0, 3), ("impostor_500m", 500.0, 8)):
        crop_mid(os.path.join(plant_dir, nm + ".png"), hfrac(d), hfrac(d) * 0.75, zoom).save(os.path.join(plant_dir, nm + ".png"))
    log(f"{name}: first load {t:.0f} s (impostor bake {info.get('impostor bake seconds')} s)")
    # 2. beside an existing species: the same three views of each
    if beside:
        pre2 = os.path.join(plant_dir, "_b")
        shots(beside, distance_views(old[0], ref), pre2, (1600, 1200))
        pre3 = os.path.join(plant_dir, "_c")
        shots(name, distance_views(gen[0], ref), pre3, (1600, 1200))
        for k, (nm, d, lod, zoom) in enumerate(DIST):
            a, c = f"{pre2}_{k}.png", f"{pre3}_{k}.png"
            for p in (a, c):
                crop_mid(p, hfrac(d) if d else 1.0, hfrac(d) * 0.75 if d else 0.5, zoom).save(p)
            what = "mesh" if not d else f"impostor at {d:.0f} m, enlarged x{zoom}"
            side_by_side([a, c], [f"{beside} ({what})", f"{name} (generated; {what})"], os.path.join(plant_dir, f"beside_{nm}.png"))
            os.remove(a)
            os.remove(c)
    # 3. a forest of it, and 4. among existing species
    fviews = ["0,1.7,0,0,2", "0,1.7,0,0,2,3", "0,30,0,30,-8", "0,200,0,30,-15"]
    fnames = ("near", "near_impostors", "mid", "far")
    for tag, species in (("forest", name), ("mixed", ",".join([name] + mix) if mix else None)):
        if not species:
            continue
        pre4 = os.path.join(plant_dir, "_f")
        t, out = shots(species, fviews, pre4, (1600, 1000), gallery=False, log=os.path.join(plant_dir, f"engine_{tag}.log"))
        for k, nm in enumerate(fnames):
            os.replace(f"{pre4}_{k}.png", os.path.join(plant_dir, f"{tag}_{nm}.png"))
        m = re.search(r"Placed (\d+) trees", out)
        info[f"{tag} trees"] = int(m.group(1)) if m else None
        info[f"{tag} frame ms (near, near impostors, mid, far)"] = frame_times(out)
        info[f"{tag} instances"] = [int(v) for v in re.findall(r"TLAS instances (\d+)", out)]
        log(f"{name}: {tag}: {info[f'{tag} trees']} trees, frame ms {info[f'{tag} frame ms (near, near impostors, mid, far)']}")
    json.dump(info, open(os.path.join(plant_dir, "engine.json"), "w", encoding="utf8"), indent=1)
    return info


def to_jpeg(plant_dir):
    """The engine's captures as JPEG (a tenth of the size, for keeping in the repository); the
    stage pictures (input, classes, structure, preview) stay PNG."""
    keep = ("input", "classes", "structure", "preview")
    for f in os.listdir(plant_dir):
        if f.endswith(".png") and not f.startswith(keep):
            p = os.path.join(plant_dir, f)
            Image.open(p).convert("RGB").save(p[:-4] + ".jpg", quality=92)
            os.remove(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plant")
    ap.add_argument("--beside")
    ap.add_argument("--mix", default="")
    ap.add_argument("--jpeg", action="store_true", help="store the captures as JPEG")
    a = ap.parse_args()
    run(a.plant, a.beside, a.mix.split(","))
    if a.jpeg:
        to_jpeg(a.plant)
