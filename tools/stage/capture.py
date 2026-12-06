"""Capture survey places in one engine process (tools/stage/README.md).

    python tools/stage/capture.py STAGE EXE TAG KEY_PREFIX... [--views street,air,high] [--debug N]

Copies EXE into STAGE/bin/TAG/smart_imposter.exe (the build folder stays free), then runs it once
from STAGE with every view of every place given (--views), 1920x1080, fair weather, no wind.
Pictures: STAGE/shots/<key>_<TAG>_<view>.png; log: STAGE/shots/run_<TAG>.log, with the engine's
own `gpu:` line per view (SI_PROF_FRAMES=120).

The globe's clock is 10:30 local solar time at the FIRST view's longitude (main.rs): places far
apart in longitude are not all at 10:30, so give places of one region per run, or one place.

It refuses to start while any smart_imposter.exe runs on this machine (the owner's window, another
session's capture): one engine at a time on the GPU.
"""
import os, shutil, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from places import ALL, VIEWS


def engine_running():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq smart_imposter.exe"], capture_output=True, text=True).stdout
    return "smart_imposter.exe" in out


def main():
    args = sys.argv[1:]
    views = ["street", "air"]
    debug = None
    if "--views" in args:
        i = args.index("--views")
        views = args[i + 1].split(",")
        del args[i:i + 2]
    if "--debug" in args:
        i = args.index("--debug")
        debug = int(args[i + 1])
        del args[i:i + 2]
    stage, exe, tag, prefixes = args[0], args[1], args[2], args[3:]
    todo = [p for p in ALL if any(p[0].startswith(x) for x in prefixes)]
    if not todo:
        sys.exit("no place matches " + " ".join(prefixes))
    if engine_running():
        sys.exit("a smart_imposter.exe is running: not starting another")
    bindir = os.path.join(stage, "bin", tag)
    os.makedirs(bindir, exist_ok=True)
    shutil.copy2(exe, os.path.join(bindir, "smart_imposter.exe"))
    os.makedirs(os.path.join(stage, "shots"), exist_ok=True)
    spec, names = [], []
    for key, _name, lat, lon, hd in todo:
        for v in views:
            h, pitch = VIEWS[v]
            spec.append(f"{lat},{lon},{h},{hd},{pitch}" + (f",-1,{debug}" if debug is not None else ""))
            names.append(f"{key}_{tag}_{v}")
    env = dict(os.environ, SI_PROF_FRAMES="120")
    log_path = os.path.join(stage, "shots", f"run_{tag}.log")
    t0 = time.time()
    with open(log_path, "w") as log:
        r = subprocess.run([os.path.join(bindir, "smart_imposter.exe"), "--size", "1920x1080", "--frames", "240", "--globe",
                            "--views", ";".join(spec), "--weather", "fair", "--wind", "0", "--shot", f"shots/v_{tag}.png"],
                           cwd=stage, env=env, stdout=log, stderr=subprocess.STDOUT)
    txt = open(log_path, errors="replace").read()
    gpu = [l.split("=")[1].split("ms")[0].strip() for l in txt.splitlines() if l.startswith("gpu:")]
    for i, n in enumerate(names):
        src = os.path.join(stage, "shots", f"v_{tag}_{i}.png")
        ok = os.path.exists(src)
        if ok:
            os.replace(src, os.path.join(stage, "shots", n + ".png"))
        print(f"{n:44s} {'' if ok else 'MISSING '}gpu ms {gpu[i] if i < len(gpu) else '?'}")
    print(f"{len(names)} views in one engine run, exit {r.returncode}, {time.time() - t0:.0f} s; log {log_path}")


if __name__ == "__main__":
    main()
