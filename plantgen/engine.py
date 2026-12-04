"""Running the engine on generated plants without touching the shared assets.

The engine reads everything under `assets/` of the folder it is started in, bakes each variant's
impostor atlas the first time it loads it (renderer.rs bake_impostors -> assets/cache/impostors)
and prunes the cache files no loaded variant uses. So an experiment gets a *stage*: a private
folder with its own `assets/`, holding

  assets/species/      the existing species wanted beside the generated ones: copies of their
                       packs, with the texture paths made absolute (the textures are read where
                       they are, never copied)
  assets/species_gen/  the generated species (the engine loads this folder as well)
  assets/cache/        this stage's own caches
  assets/dlss/         a copy of the DLSS runtime, if the shared assets have one

and the engine is started there. Only one engine runs at a time on this machine: `run` waits
for any other to exit first.
"""
import json
import os
import shutil
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def find_exe():
    for d in ("target-dev", "target"):
        p = os.path.join(REPO, d, "release", "smart_imposter.exe")
        if os.path.exists(p):
            return p
    raise SystemExit("no engine build: CARGO_TARGET_DIR=target-dev cargo build --release")


def shared_assets():
    """The assets the existing species live in (PLANTGEN_ASSETS, else beside the main checkout)."""
    for p in (os.environ.get("PLANTGEN_ASSETS"), os.path.join(REPO, "assets"), r"D:\SmartImposter\assets"):
        if p and os.path.isdir(os.path.join(p, "species")):
            return os.path.abspath(p)
    return None


def make_stage(stage, existing=(), generated=()):
    """Create or refresh a stage. `existing`: names of species packs of the shared assets;
    `generated`: folders written by plantgen (each holds <Name>.mtree, .json and its textures)."""
    shared = shared_assets()
    a = os.path.join(stage, "assets")
    for d in ("species", "species_gen", "cache"):
        os.makedirs(os.path.join(a, d), exist_ok=True)
    if shared:
        # (the caches that only depend on the engine: copied, so this stage never writes the shared ones)
        for f in ("erosion_v2_1024_72000.bin", "cloud_noise.bin"):
            src, dst = os.path.join(shared, "cache", f), os.path.join(a, "cache", f)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
        dll = os.path.join(shared, "dlss", "nvngx_dlssd.dll")
        if os.path.exists(dll) and not os.path.exists(os.path.join(a, "dlss", "nvngx_dlssd.dll")):
            os.makedirs(os.path.join(a, "dlss"), exist_ok=True)
            shutil.copy2(dll, os.path.join(a, "dlss"))
    want = set()
    for name in existing:
        if not shared:
            raise SystemExit("no shared assets found for " + name)
        src = os.path.join(shared, "species", name)
        info = json.load(open(src + ".json", encoding="utf8"))
        for k, v in list(info.get("textures", {}).items()):
            if v:
                info["textures"][k] = os.path.normpath(os.path.join(shared, "species", v.replace("\\", "/")))
        dst = os.path.join(a, "species", name)
        json.dump(info, open(dst + ".json", "w", encoding="utf8"), indent=1)
        if not os.path.exists(dst + ".mtree") or os.path.getsize(dst + ".mtree") != os.path.getsize(src + ".mtree"):
            shutil.copy2(src + ".mtree", dst + ".mtree")
        want.add(name)
    for f in os.listdir(os.path.join(a, "species")):
        if os.path.splitext(f)[0] not in want:
            os.remove(os.path.join(a, "species", f))
    want = set()
    for folder in generated:
        for f in os.listdir(folder):
            if f.endswith((".mtree", ".json", ".png")) and not f.startswith("_"):
                src, dst = os.path.join(folder, f), os.path.join(a, "species_gen", f)
                if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src) or os.path.getsize(dst) != os.path.getsize(src):
                    shutil.copy2(src, dst)
                want.add(f)
    for f in os.listdir(os.path.join(a, "species_gen")):
        if f not in want:
            os.remove(os.path.join(a, "species_gen", f))
    return stage


def engine_running():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq smart_imposter.exe", "/NH"], capture_output=True, text=True).stdout
    return "smart_imposter.exe" in out


def run(stage, args, log=None, timeout=1800, env=None):
    """Start the engine in the stage with `args`, wait for it; returns (seconds, output)."""
    waited = 0
    while engine_running():
        if waited == 0:
            print("  (another smart_imposter.exe is running: waiting for it)", flush=True)
        time.sleep(5)
        waited += 5
        if waited > 3600:
            raise SystemExit("another engine has been running for an hour")
    e = dict(os.environ)
    e.update(env or {})
    t0 = time.time()
    p = subprocess.run([find_exe()] + [str(x) for x in args], cwd=stage, capture_output=True, text=True, timeout=timeout, env=e, errors="replace")
    out = p.stdout + p.stderr
    if log:
        open(log, "w", encoding="utf8").write(out)
    if p.returncode != 0:
        raise SystemExit(f"engine failed ({p.returncode}):\n" + out[-3000:])
    return time.time() - t0, out
