"""Cut a recorded `--cine` (an OBS recording, tools/record_cine.ps1) into the finished video.

    python tools/cine_post.py <recording> <out.mp4> [--paced] [--seconds 174]

The sequence is dark while its first frame streams in and dark again once it has ended: the
take is what lies between the recording's first and last stretch of black (found with ffmpeg's
blackdetect; the short darks inside the take, where one eye is exchanged for another, stay).

A sequence recorded at `--cine-pace 16.667` is in real time: the take is cut out and encoded,
nothing else. One recorded at a longer pace (`--paced`) ran slower than real time, every
rendered frame held for two or more of the recorder's: a frame is kept only where it differs
from the last one kept, and the kept frames play at 60 a second, which is real time again (the
sequence steps 1/60 s a frame). `--seconds`: the sequence's length, to check the frame count.

Output: H.264, CRF 16, 60 fps, no audio. Needs ffmpeg (and numpy for --paced).
"""

import re
import subprocess
import sys


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "default=nw=1:nk=1", path],
                       capture_output=True, text=True, check=True)
    w, h, d = r.stdout.split()
    return int(w), int(h), float(d)


def take(path):
    """(start, end) of the take, in seconds of the recording."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vf", "blackdetect=d=0.6:pic_th=0.995:pix_th=0.03", "-an", "-f", "null", "-"],
                       capture_output=True, text=True)
    blacks = [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", r.stderr)]
    total = probe(path)[2]
    start = next((b for a, b in blacks if a < 1.0), 0.0)
    end = next((a for a, b in reversed(blacks) if b > total - 1.0), total)
    return start, end


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    rec, out = args[:2]
    paced = "--paced" in sys.argv
    seconds = float(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else None
    w, h, total = probe(rec)
    a, b = take(rec)
    print(f"recording {w}x{h}, {total:.1f} s; the take: {a:.2f} .. {b:.2f} s ({b - a:.2f} s)")
    enc = ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-r", "60", "-movflags", "+faststart", "-an", out]
    if not paced:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", rec] + enc, check=True)
        kept = round((b - a) * 60)
    else:
        import numpy as np

        n = w * h * 3 // 2  # yuv420p
        dec = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", rec, "-an", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
        out_p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "60", "-i", "-"] + enc, stdin=subprocess.PIPE)
        last, kept, seen = None, 0, 0
        while True:
            buf = dec.stdout.read(n)
            if len(buf) < n:
                break
            seen += 1
            y = np.frombuffer(buf, np.uint8, w * h).reshape(h, w)[::4, ::4].astype(np.float32)
            # (a new frame differs from the last kept; a held one only by the recorder's noise)
            if last is None or np.abs(y - last).mean() > 0.4:
                out_p.stdin.write(buf)
                last = y
                kept += 1
        out_p.stdin.close()
        if out_p.wait() != 0 or dec.wait() != 0:
            sys.exit("ffmpeg failed")
        print(f"{seen} recorded frames, {kept} kept")
    print(f"{out}: {kept} frames, {kept / 60:.2f} s at 60 fps")
    if seconds is not None and abs(kept / 60 - seconds) > 0.02 * seconds:
        print(f"WARNING: the sequence is {seconds:.0f} s: {abs(kept / 60 - seconds):.1f} s differ (frames lost or repeated in the recording?)")


if __name__ == "__main__":
    main()
