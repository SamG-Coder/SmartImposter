"""Bark textures, made here (no scan is used): colour, and normal x / y with occlusion in blue,
both tiling. One picture is TILE_U m round the trunk and TILE_V m up it (grow.py's uvs).

Styles:
  furrowed  long vertical ridges and deep cracks between them (oak, poplar, old ash)
  smooth    an even skin with fine horizontal lenticels and a few scars (beech, hornbeam, young trees)
  plated    plates between a net of cracks (pine, plane, old maple)
  ringed    rings round the stem (palms, cherry, birch bands)
"""
import numpy as np
from PIL import Image

from leaves import linear_to_srgb, srgb_to_linear

TILE_U, TILE_V = 0.6, 1.2


def _noise(rng, h, w, sy, sx):
    """Smoothed random values that tile; sy, sx: the size of a feature, in texels."""
    f = np.fft.fft2(rng.standard_normal((h, w)))
    ky, kx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    n = np.real(np.fft.ifft2(f * np.exp(-0.5 * ((ky * sy) ** 2 + (kx * sx) ** 2) * (2 * np.pi) ** 2)))
    return (n - n.mean()) / (n.std() + 1e-9)


def textures(style, colour, rng, size=(512, 1024)):
    w, h = size
    base = srgb_to_linear(colour)
    y, x = np.mgrid[0:h, 0:w]
    blotch = _noise(rng, h, w, 90, 70) + 0.8 * _noise(rng, h, w, 260, 180)
    fine = _noise(rng, h, w, 3, 3)
    if style == "furrowed":
        # ridges: a noise stretched along the stem, folded so its zero crossings are the cracks
        n = _noise(rng, h, w, 150, 9) + 0.5 * _noise(rng, h, w, 60, 5)
        ridge = 1.0 - np.exp(-(n / 0.45) ** 2)          # 0 in a crack, 1 on a ridge
        height = ridge * (0.75 + 0.25 * _noise(rng, h, w, 30, 12)) + 0.1 * fine
        lum = 0.62 + 0.42 * ridge + 0.14 * blotch + 0.05 * fine
        ao = 0.45 + 0.55 * ridge
        k = 2.6
    elif style == "plated":
        # a net of cracks: the edges between the cells of two folded noises
        a, b = _noise(rng, h, w, 70, 26), _noise(rng, h, w, 55, 34)
        crack = np.exp(-(a / 0.22) ** 2) + np.exp(-(b / 0.22) ** 2)
        crack = np.clip(crack, 0.0, 1.0)
        plate = _noise(rng, h, w, 80, 50)
        height = (1.0 - crack) * (0.8 + 0.2 * plate) + 0.12 * fine
        lum = 0.78 + 0.22 * plate - 0.42 * crack + 0.06 * fine + 0.13 * blotch
        ao = 1.0 - 0.6 * crack
        k = 2.4
    elif style == "ringed":
        rings = 14
        wob = 0.01 * _noise(rng, h, w, 40, 60)
        ph = ((y / h + wob) * rings) % 1.0
        groove = np.exp(-((ph - 0.5) / 0.06) ** 2)
        height = -0.9 * groove + 0.2 * _noise(rng, h, w, 30, 2) + 0.08 * fine
        lum = 0.95 + 0.14 * blotch - 0.35 * groove + 0.05 * fine
        ao = 1.0 - 0.45 * groove
        k = 2.0
    else:  # smooth
        lent = np.clip(_noise(rng, h, w, 1.6, 14) - 1.6, 0.0, 2.0)      # short horizontal lenticels
        scar = np.clip(_noise(rng, h, w, 14, 40) - 2.1, 0.0, 1.5)        # the odd branch scar
        height = 0.25 * _noise(rng, h, w, 60, 18) - 0.35 * lent - 0.6 * scar + 0.05 * fine
        lum = 0.95 + 0.17 * blotch + 0.04 * fine - 0.16 * lent - 0.3 * scar + 0.06 * _noise(rng, h, w, 200, 25)
        ao = 1.0 - 0.25 * np.clip(lent + scar, 0, 1)
        k = 1.2
    # (lichen and weather: paler, greyer patches)
    lichen = np.clip(_noise(rng, h, w, 50, 45) - 1.2, 0.0, 1.0)
    col = base[None, None, :] * lum[..., None]
    grey = np.array([0.42, 0.45, 0.40]) * np.linalg.norm(base) * 1.3
    col = col * (1.0 - 0.45 * lichen[..., None]) + grey * (0.45 * lichen[..., None])
    # darker, greener stains (algae, damp) in other patches, and a drift of warm and cool
    stain = np.clip(_noise(rng, h, w, 120, 60) - 0.9, 0.0, 1.0)[..., None]
    col = col * (1.0 - 0.4 * stain) + col * np.array([0.5, 0.62, 0.42]) * 0.4 * stain
    col = col * (1.0 + 0.06 * _noise(rng, h, w, 180, 140)[..., None] * np.array([1.0, 0.0, -1.0]))
    c = Image.fromarray((linear_to_srgb(col) * 255.0 + 0.5).astype("u1"), "RGB")
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * k
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * k
    n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    nah = np.stack([n[..., 0] * 0.5 + 0.5, n[..., 1] * 0.5 + 0.5, np.clip(ao, 0, 1)], -1)
    return c, Image.fromarray((nah * 255.0 + 0.5).astype("u1"), "RGB")
