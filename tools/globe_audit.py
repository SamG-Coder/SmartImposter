"""Survey all 14 biome sites and a small set of coast and weather cameras.

Use --tag old with the baseline executable, then --compare old with the new
build. Open index.html locally. See docs/RENDER_QUALITY.md for conditions.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import zlib

import numpy as np
from PIL import Image

from stage.places import FIRST

ROOT = Path(__file__).resolve().parents[1]
LEVELS = [(2.5, -5), (250, -26), (3500, -43), (35000, -65), (350000, -79), (8500000, -89)]
# Location, latitude, longitude, height, yaw, pitch, requested weather, wind.
WEATHER = [
    ("Beach", 26.1204, -80.1031, 4, 150, -8, "fair", 6),
    ("Beach", 26.1204, -80.1031, 38, 180, -25, "fair", 6),
    ("Sand and surf", 25.79, -80.1279, 12, 7, -18, "fair", 6),
    ("Adriatic coast", 44.06, 12.7, 6, 90, -6, "fair", 5),
    ("Open ocean", 45, -30, 10, 60, -4, "fair", 10),
    ("Open ocean", 45, -30, 400, 60, -30, "fair", 10),
    ("Below clouds", 49.87, 10.48, 120, 90, -6, "cloudy", 4),
    ("Inside clouds", 49.87, 10.48, 1800, 90, -13, "cloudy", 4),
    ("Above clouds", 49.87, 10.48, 4200, 90, -16, "cloudy", 4),
    ("Cloud field", 49.87, 10.48, 16000, 90, -34, "cloudy", 4),
    ("Forest rain", 49.87, 10.48, 6, 90, -12, "rain", 5),
    ("Storm search", 49.87, 10.48, 88, 90, -13, "storm", 11),
    ("Coastal rain", 26.1204, -80.1031, 6, 125, -12, "rain", 6),
]


def check_sites():
    """Check the local ecoregion grid at each starting point."""
    root = ROOT / "assets/earth/ecoregions"
    raw = (root / "eco_grid.bin").read_bytes()
    w, h = struct.unpack_from("<II", raw, 8)
    grid = np.frombuffer(zlib.decompress(raw[16:]), dtype="<u2").reshape(h, w)
    table = json.loads((root / "eco_table.json").read_bytes())
    seen = set()
    for key, name, lat, lon, _ in FIRST:
        code = grid[int((90 - lat) / 180 * h), int((lon + 180) / 360 * w)]
        biome = int(table[str(code)][0])
        if biome != int(key[:2]):
            raise ValueError(f"{name} maps to biome {biome}, expected {key}")
        seen.add(biome)
    if seen != set(range(1, 15)):
        raise ValueError(f"Incomplete survey, found {seen}")


def capture(exe, prefix, views, size, frames, clouds):
    coords = [",".join(map(str, v[1:6])) for v in views]
    options = [f"reset=1,weather={v[6]},wind={v[7]}" if clouds else "reset=1" for v in views]
    cmd = [exe, "--globe", "--size", size, "--dlss", "quality", "--frames", str(frames)]
    cmd += ["--clouds", "on"] if clouds else ["--wind", "0", "--clouds", "off"]
    cmd += ["--at", coords[0], "--views", ";".join(coords), "--view-opts", ";".join(options),
            "--shot", str(prefix) + ".png"]
    with open(str(prefix) + ".log", "wb") as log:
        subprocess.run(cmd, cwd=ROOT, check=True, env=dict(os.environ, SI_ROADS="off", SI_MEM="1"),
                       stdout=log, stderr=subprocess.STDOUT)


def load_rgb(file, size):
    with Image.open(file) as image:
        if "%dx%d" % image.size != size:
            raise ValueError(f"Unexpected dimensions for {file}")
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        if rgb.max() == rgb.min():
            raise ValueError(f"Blank frame {file}")
        return rgb


def capture_info(folder, stem, tag, views, frames):
    log = (folder / f"{stem}{tag}.log").read_bytes()
    # Redirected PowerShell logs and direct subprocess logs.
    lines = log.decode("utf-16" if log.startswith(b"\xff\xfe") else "utf-8", errors="replace")
    counts = re.findall(r"^gpu: stream .*?\((\d+) frames\)", lines, re.M)
    weather = re.findall(r"^weather: (.+)", lines, re.M)
    if len(counts) != len(views) or (stem and len(weather) != len(views)):
        raise ValueError(f"Check capture log for {stem}{tag}, missing frame or weather records")
    for i, count in enumerate(counts):
        if int(count) >= 2000 + frames:
            raise ValueError(f"{stem}{tag}_{i}.png reached the streaming limit")
    return counts, [s.strip() for s in weather]


def strip_range(luma):
    # At 250 m the grass cull crosses this central band in the grassland
    # and tundra fixtures. Keep scene contrast separate from image noise.
    strips = luma[260:, 410:550].reshape(8, 35, 140)
    return round(float(np.ptp(np.median(strips, axis=(1, 2)))), 2)


def analyse(folder, stem, tag, compare, views, size, frames):
    counts, weather = capture_info(folder, stem, tag, views, frames)
    if compare:
        _, baseline_weather = capture_info(folder, stem, compare, views, frames)
        if baseline_weather != weather:
            raise ValueError(f"Weather differs across {stem}{tag} and {stem}{compare}")
    for i, (name, lat, lon, height, yaw, pitch, request, wind) in enumerate(views):
        file = f"{stem}{tag}_{i}.png"
        rgb = load_rgb(folder / file, size)
        luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        before, delta = "", ""
        if compare:
            before = f"{stem}{compare}_{i}.png"
            delta = round(float(np.abs(rgb - load_rgb(folder / before, size)).mean()), 3)
        yield dict(name=name, lat=lat, lon=lon, height=height, yaw=yaw, pitch=pitch,
                   weather=weather[i] if stem else request, wind=wind, frames=counts[i],
                   strip_range=strip_range(luma) if not stem and height == 250 else "",
                   mean_luma=round(float(luma.mean()), 2), delta_rgb=delta, before=before, after=file)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--tag", default="new")
    ap.add_argument("--compare")
    ap.add_argument("--exe", type=Path, default=ROOT / "target/release/smart_imposter.exe")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    for tag in (args.tag, args.compare):
        if tag is not None and not re.fullmatch("[A-Za-z0-9_-]+", tag):
            ap.error("Use letters, digits, underscores and hyphens for tags")
    if args.compare == args.tag:
        ap.error("Use separate tags for the two builds")
    folder = args.folder.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    check_sites()
    sites = [(key, lat, lon, h, yaw, pitch, "clouds off", 0)
             for key, _, lat, lon, yaw in FIRST for h, pitch in LEVELS]
    rows = []
    for stem, views, size, frames in [("", sites, "960x540", 48), ("weather-", WEATHER, "1280x720", 72)]:
        if not args.analyse_only:
            capture(args.exe.resolve(), folder / (stem + args.tag), views, size, frames, bool(stem))
        rows.extend(analyse(folder, stem, args.tag, args.compare, views, size, frames))
    with (folder / f"{args.tag}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    data = dict(sites=[name for _, name, *_ in FIRST], levels=len(LEVELS), rows=rows)
    template = Path(__file__).with_suffix(".html").read_text("utf-8")
    html = template.replace("/*AUDIT_DATA*/", json.dumps(data).replace("<", r"\u003c"))
    (folder / "index.html").write_text(html, encoding="utf-8")
    print(f"Verified {len(rows)} views. Open {folder / 'index.html'}")


if __name__ == "__main__":
    main()
