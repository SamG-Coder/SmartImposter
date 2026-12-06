"""The foliage colour audit (tools/stage/README.md): one place per sub-biome, a street and an air
view each, with the colour changes on (colour=0) and off (colour=23: every look, the dryness
tint and the far crown tints; the tree-to-tree tint stays), each at 10:30 local solar time, all
in one engine process (through the shared lock helper, as capture.py). Then a labelled sheet.

    python tools/stage/colour_audit.py STAGE EXE TAG run|sheet
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from places import ALL

PLACES = [  # (sub-biome, key)
    (1, "01_"), (2, "02_"), (3, "03_"), (4, "04_"), (5, "05_"), (6, "06_"), (7, "07_"), (8, "08_"), (9, "09_"),
    (10, "10_"), (11, "11_"), (12, "12_"), (13, "13_"), (14, "14_"), (15, "15n_"), (16, "16n_"), (17, "21n_"),
    (18, "18n_"), (19, "45n_"), (20, "19n_"), (21, "15_mojave"), (22, "17n_"), (23, "43n_"),
]
YOSEMITE = ("yosemite", "Yosemite Valley (after the fix: the biome's own trees)", 37.7225, -119.6400, 80)
VIEWS = (("street", 2.5, 0.0), ("air", 250.0, -30.0))


def plan():
    rows = [(5, YOSEMITE)]
    for sub, pre in PLACES:
        rows.append((sub, next(p for p in ALL if p[0].startswith(pre))))
    out = []
    for sub, (key, name, lat, lon, hd) in rows:
        views = VIEWS if key != "yosemite" else (("as_owner", 150.0, -5.0),)
        for v, h, pitch in views:
            for c in (0, 23):
                out.append((sub, key, name, v, c, f"{lat},{lon},{h},{hd},{pitch}"))
    return out


def main():
    stage, exe, tag, what = sys.argv[1:5]
    views = plan()
    shots = os.path.join(stage, "shots", "audit_" + tag)
    if what == "run":
        os.makedirs(shots, exist_ok=True)
        spec = ";".join(v[5] for v in views)
        opts = ";".join(f"colour={v[4]},solar=10.5" for v in views)
        with open(os.path.join(shots, "run.log"), "w") as log:
            run = os.environ.get("SI_ENGINE_RUN", "D:/SmartImposter/.claude/engine-lock/engine_run.sh")
        r = subprocess.run(["bash", run, stage, exe, "--size", "1920x1080", "--frames", "240", "--globe", "--views", spec, "--view-opts", opts,
                                "--weather", "fair", "--wind", "0", "--shot", f"shots/audit_{tag}/v.png"], cwd=stage, stdout=log, stderr=subprocess.STDOUT)
        print(len(views), "views, exit", r.returncode)
    else:
        from PIL import Image, ImageDraw
        W, H = 640, 360
        pairs = {}
        for i, (sub, key, name, v, c, _) in enumerate(views):
            pairs.setdefault((sub, key, name, v), {})[c] = os.path.join(shots, f"v_{i}.png")
        rows = list(pairs.items())
        sheet = Image.new("RGB", (W * 2, (H + 28) * len(rows) + 40), (20, 20, 20))
        d = ImageDraw.Draw(sheet)
        d.text((10, 12), "left: colour changes ON (as built)    right: colour changes OFF (no look, dryness or far crown tint)", fill=(255, 255, 255))
        for r, ((sub, key, name, v), cs) in enumerate(rows):
            y = 40 + r * (H + 28)
            d.text((10, y + 6), f"sub-biome {sub}: {name} - {v}", fill=(255, 255, 160))
            for col, c in enumerate((0, 23)):
                p = cs.get(c)
                if p and os.path.exists(p):
                    sheet.paste(Image.open(p).convert("RGB").resize((W, H)), (col * W, y + 28))
        out = os.path.join(stage, "shots", f"colour_audit_{tag}.jpg")
        sheet.save(out, quality=85)
        print(out)


if __name__ == "__main__":
    main()
