"""Mean colour of the lit and shaded canopy in a capture (tools/stage/README.md).

    python tools/stage/canopy_colour.py MASK.png PICTURE.png [PICTURE.png ...]

MASK is a debug view 1 capture of the same camera (main.rgen: impostor hits red or orange,
mesh hits green, terrain grey, each times 0.35 + 0.65 * N.L * shadow). Canopy pixels are the
plant hits; lit ones the third of them with the highest light factor, shaded the lowest third. For each
picture, the mean linear RGB of each set, and r/g and b/g (green foliage: r/g under 1).
"""
import sys
import numpy as np
from PIL import Image


def lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def masks(p):
    m = load(p)
    r, g, b = m[..., 0], m[..., 1], m[..., 2]
    mx = m.max(-1)
    grey = (mx - m.min(-1)) < 0.04
    mesh = (g > r * 1.6) & ~grey
    imp = (r > g * 1.15) & ~grey
    # the light factor: the hit colour's brightest channel is 1.0 (impostors' red 1.0 / 0.95,
    # meshes' green 0.85) times the factor
    k = np.where(mesh, g / 0.85, np.where(imp, r / np.where(g > r * 0.5, 1.0, 0.95), 0.0))
    plant = mesh | imp
    # (lit and shaded by the view's own light: the brightest and the darkest third of the canopy,
    # as the light factor is low all over under a cloudy sky)
    hi, lo = np.quantile(k[plant], [2 / 3, 1 / 3])
    return plant & (k >= hi), plant & (k <= lo), plant.mean()


def main():
    lit, shade, share = masks(sys.argv[1])
    print(f"canopy {share:.0%} of the frame: lit {lit.mean():.0%}, shaded {shade.mean():.0%}")
    for p in sys.argv[2:]:
        a = lin(load(p))
        out = []
        for name, m in (("lit", lit), ("shaded", shade)):
            c = a[m].mean(0) if m.any() else np.zeros(3)
            out.append(f"{name} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f} (r/g {c[0] / max(c[1], 1e-6):.2f}, b/g {c[2] / max(c[1], 1e-6):.2f})")
        print(f"{p}: " + "; ".join(out))


if __name__ == "__main__":
    main()
