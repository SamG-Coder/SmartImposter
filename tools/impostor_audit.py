"""Compare the same gallery rays as meshes and impostors. Run from the repo root.

python tools/impostor_audit.py shots/audit
Outputs diagnostic PNGs, render logs, and per-view metrics.csv. Identical frame
counters keep jitter paired. Use --accumulated for 16-frame lit comparisons.
Install numpy and Pillow. The renderer needs its normal assets and environment.
"""
import argparse
import csv
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image


def measure(paths):
    def read(i):
        return np.asarray(Image.open(paths[i]).convert("RGB"), dtype=np.float32)

    mesh, imp = read(0), read(3)
    a, b = mesh[..., 2] > 0, imp[..., 2] > 0
    both = a & b
    if not both.any() or (mesh[..., 2][a] != 128).any() or (imp[..., 2][b] != 255).any():
        raise ValueError(f"Empty or mixed LOD mask in {paths[0]} or {paths[3]}")
    cm = np.array([256, 1], dtype=np.float32)
    if any((im[..., :2][both] == 255).all(axis=1).any() for im in (mesh, imp)):
        raise ValueError(f"Saturated ray depth in {paths[0]} or {paths[3]}")
    dz = ((imp[..., :2] - mesh[..., :2])[both] @ cm) * 0.01
    result = dict(mesh_px=a.sum(), imp_px=b.sum(), shared_px=both.sum(),
                  iou=both.sum() / (a | b).sum(), coverage_ratio=b.sum() / a.sum(),
                  depth_bias_m=dz.mean(), depth_mae_m=np.abs(dz).mean(),
                  depth_p95_m=np.percentile(np.abs(dz), 95))
    for k, name in [(1, "albedo"), (2, "lit")]:
        # Displayed sRGB-like bytes for lit, debug 3 = 1.4 * sqrt(linear albedo).
        ref, test = read(k), read(k + 3)
        if name == "albedo":
            ref, test = (ref / 357) ** 2, (test / 357) ** 2
        delta = test[both] - ref[both]
        result[name + "_mae"] = np.abs(delta).mean()
        result[name + "_mean_rgb_error"] = np.abs(delta.mean(axis=0)).mean()
        for ch, value in zip("rgb", delta.mean(axis=0)):
            result[name + "_bias_" + ch] = value
    return result


def accumulated(paths):
    # Blue is a constant per hit, so only this channel can be averaged over
    # frames. RG packs bytes of distance and must not be used after filtering.
    def read(i):
        return np.asarray(Image.open(paths[i]).convert("RGB"), dtype=np.float32)

    a, b = read(0)[..., 2] / 128, read(2)[..., 2] / 255
    if not a.any() or not b.any() or a.max() > 1.01 or b.max() < 0.8:
        raise ValueError(f"Check LOD masks in {paths[0]} and {paths[2]}")
    ref, test = read(1), read(3)
    footprint = (a + b) > 0
    core = (a >= 0.9) & (b >= 0.9)
    if not core.any():
        raise ValueError(f"No opaque core in {paths[0]}")
    delta = test - ref
    result = dict(iou=np.minimum(a, b).sum() / np.maximum(a, b).sum(),
                  coverage_ratio=b.sum() / a.sum(), core_px=core.sum(),
                  lit_mae=np.abs(delta[footprint]).mean(),
                  lit_mean_rgb_error=np.abs(delta[core].mean(axis=0)).mean())
    for ch, value in zip("rgb", delta[core].mean(axis=0)):
        result["lit_bias_" + ch] = value
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--exe", type=Path, default=Path("target/release/smart_imposter.exe"))
    ap.add_argument("--species", nargs="+", default=["Black_Poplar", "European_Beech", "Norway_Spruce"])
    ap.add_argument("--distances", nargs="+", type=float, default=[40, 65, 120, 240])
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--mesh-reference", type=Path,
                    help="Read mesh frames from a second run with the same cameras and modes")
    ap.add_argument("--accumulated", action="store_true",
                    help="16-frame lit comparison with coverage masks instead of per-ray depths")
    args = ap.parse_args()
    if any(not math.isfinite(d) or not 0 < d <= 550 for d in args.distances):
        ap.error("Use positive distances up to 550 m to stay within the packed depth range")
    if any(not name or "/" in name or "\\" in name or ":" in name for name in args.species):
        ap.error("Supply species names as they appear in the catalogue")
    modes = [13, 0] if args.accumulated else [13, 3, 0]
    count = 2 * len(modes)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    # Distances to the gallery origin in the horizontal plane, not to a tree's front.
    for species in args.species:
        prefix = args.out / species
        views, cases = [], []
        for d in args.distances:
            for yaw, pitch in [(0, 0), (27, -18), (180, 0)]:
                angle = math.radians(yaw)
                h = 13 - d * math.tan(math.radians(pitch))
                cam = f"{-d * math.sin(angle):.5f},{h:.5f},{d * math.cos(angle):.5f},{yaw},{pitch}"
                cases.append((d, yaw, pitch))
                for lod in [1500, 0]:
                    views.extend(f"{cam},{lod},{mode}" for mode in modes)
        if args.mesh_reference:
            # Each gallery run restarts the frame numbering. Equal image sizes
            # alone would not detect a different view sequence or capture mode.
            with (args.mesh_reference / "metrics.csv").open(newline="") as source:
                reference = csv.DictReader(source)
                per_ray = "depth_mae_m" in (reference.fieldnames or [])
                views_ref = [(float(r["distance_m"]), int(r["yaw"]), int(r["pitch"]))
                             for r in reference if r["species"] == species]
            if cases != views_ref or per_ray == args.accumulated:
                ap.error(f"Mismatched mesh reference for {species}")
        if not args.analyse_only:
            cmd = [str(args.exe.resolve()), "--species", species, "--gallery", "--wind", "0",
                   "--clouds", "off", "--dlss", "off", "--ss", "1", "--sharpen", "0",
                   "--size", args.size, "--frames", "16" if args.accumulated else "4", "--sun", "155,35", "--haze", "0",
                   "--views", ";".join(views), "--view-opts", ";".join(["reset=1"] * len(views)),
                   "--shot", str(prefix) + ".png"]
            if not args.accumulated:
                cmd.append("--no-taa")
            started = time.time_ns()
            with prefix.with_suffix(".log").open("w") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        for i, (d, yaw, pitch) in enumerate(cases):
            paths = [Path(f"{prefix}_{count*i+k}.png") for k in range(count)]
            if not args.analyse_only and any(p.stat().st_mtime_ns < started for p in paths):
                raise RuntimeError(f"Stale captures for {species}, see {prefix}.log")
            if args.mesh_reference:
                for k in range(len(modes)):
                    paths[k] = args.mesh_reference / paths[k].name
            metrics = accumulated(paths) if args.accumulated else measure(paths)
            rows.append(dict(species=species, distance_m=d, yaw=yaw, pitch=pitch, **metrics))
        print(f"{species} measured", flush=True)
    filename = "fixed-mesh.csv" if args.mesh_reference else "metrics.csv"
    with (args.out / filename).open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Equal weight per view")
    for d in [*args.distances, None]:
        selection = [r for r in rows if d is None or r["distance_m"] == d]
        print(d or "All", " ".join(f"{k}={np.mean([r[k] for r in selection]):.5f}"
                                  for k in ["iou", "coverage_ratio", "depth_bias_m", "depth_mae_m",
                                            "albedo_mae", "lit_mae", "lit_mean_rgb_error"] if k in rows[0]))


if __name__ == "__main__":
    main()
