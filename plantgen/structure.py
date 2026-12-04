"""The structure file: what stage 1 (picture.py, drawing.py, or a person) hands to stage 2 (grow.py).

A plain JSON file, in metres, y up, the plant's foot at the origin:

  {
    "plantgen_structure": 1,
    "name": "Tree_Something",        the species' name in the engine
    "kind": "tree" | "shrub",
    "height": 18.0,                  metres (a picture has no scale: a hint, or a guess by kind)
    "skeleton": [                    the wood that is known: the trunk at least
      {"id": 0, "parent": -1, "pos": [x, y, z], "radius": r}, ...
    ],
    "clumps": [                      the crown: ellipsoids of foliage
      {"center": [x, y, z], "radii": [rx, ry, rz], "density": 0..1}, ...
    ],
    "bark": {"colour": [r, g, b], "style": "furrowed" | "smooth" | "plated" | "ringed"},
    "leaf": {
      "colour": [r, g, b],           sRGB 0..1, the leaf's own colour (not the lit picture's)
      "shape": "ovate" | "elliptic" | "lanceolate" | "obovate" | "round" | "lobed" | "pinnate" | "needle",
      "length": 0.08, "width": 0.045,   metres
      "pairs": 6                     pinnate: pairs of leaflets
    },
    "habit": {
      "branch_angle": 50,            degrees from the vertical at which boughs leave the trunk
      "droop": 0.0,                  how far branch ends hang (0 none, 1 weeping)
      "spray_length": 0.7,           metres: the leafy end of a branch (a twig with its side twigs)
      "flat": 0.8,                   1: sprays lie in a plane (beech), 0: leaves all round the twig
      "leaf_density": 1.0,
      "lai": 4.0,                    leaf area over the ground the crown covers (sets how many sprays)
      "hollow": 0.55,                how much of a clump's inside is bare (leaves on the outside)
      "gnarl": 0.25                  how crooked the boughs are
    }
  }

Anything left out gets the default below. `validate` fills them in and checks the tree is one.
"""
import json

import numpy as np

DEFAULT_BARK = {"colour": [0.38, 0.355, 0.32], "style": "furrowed"}
DEFAULT_LEAF = {"colour": [0.23, 0.31, 0.13], "shape": "ovate", "length": 0.08, "width": 0.045, "pairs": 6}
DEFAULT_HABIT = {"branch_angle": 50.0, "droop": 0.0, "spray_length": 0.7, "flat": 0.8, "leaf_density": 1.0, "lai": 6.0, "hollow": 0.25, "gnarl": 0.35}
SHAPES = ("ovate", "elliptic", "lanceolate", "obovate", "round", "lobed", "pinnate", "needle")
BARKS = ("furrowed", "smooth", "plated", "ringed")


def validate(s):
    s = dict(s)
    s.setdefault("plantgen_structure", 1)
    s.setdefault("name", "Tree_Generated")
    s.setdefault("kind", "tree")
    for key, default in (("bark", DEFAULT_BARK), ("leaf", DEFAULT_LEAF), ("habit", DEFAULT_HABIT)):
        d = dict(default)
        d.update(s.get(key) or {})
        s[key] = d
    if s["leaf"]["shape"] not in SHAPES:
        raise ValueError(f"leaf shape {s['leaf']['shape']!r}: one of {SHAPES}")
    if s["bark"]["style"] not in BARKS:
        raise ValueError(f"bark style {s['bark']['style']!r}: one of {BARKS}")
    sk = s.get("skeleton") or []
    if not sk:
        raise ValueError("the structure has no skeleton (a trunk at least)")
    ids = {n["id"]: i for i, n in enumerate(sk)}
    roots = [n for n in sk if n["parent"] == -1 or n["parent"] not in ids]
    if len(roots) != 1:
        raise ValueError(f"the skeleton has {len(roots)} roots, not one")
    if not s.get("clumps"):
        raise ValueError("the structure has no crown clumps")
    for c in s["clumps"]:
        c.setdefault("density", 0.8)
        if np.isscalar(c["radii"]):
            c["radii"] = [c["radii"]] * 3
    top = max(max(n["pos"][1] for n in sk), max(c["center"][1] + c["radii"][1] for c in s["clumps"]))
    s.setdefault("height", float(top))
    return s


def load(path):
    return validate(json.load(open(path, encoding="utf8")))


def save(path, s):
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items() if not str(k).startswith("_")}
        if isinstance(v, (list, tuple, np.ndarray)):
            return [clean(x) for x in v]
        if isinstance(v, (np.floating, float)):
            return round(float(v), 4)
        if isinstance(v, np.integer):
            return int(v)
        return v

    with open(path, "w", encoding="utf8") as f:
        f.write(to_text(clean(s)))


def to_text(s):
    """JSON with one skeleton node and one clump per line (a file a person can read and edit)."""
    rows = []
    for k, v in s.items():
        if k.startswith("_"):
            continue
        if k in ("skeleton", "clumps"):
            rows.append(f' "{k}": [\n' + ",\n".join("  " + json.dumps(x) for x in v) + "\n ]")
        else:
            rows.append(f' "{k}": ' + json.dumps(v))
    return "{\n" + ",\n".join(rows) + "\n}\n"


def arrays(s):
    """The skeleton as arrays, parents before children: (pos, parent index, radius)."""
    sk = s["skeleton"]
    ids = {n["id"]: i for i, n in enumerate(sk)}
    parent = np.array([ids.get(n["parent"], -1) for n in sk])
    # order: breadth first from the root
    children = [[] for _ in sk]
    root = 0
    for i, p in enumerate(parent):
        if p < 0:
            root = i
        else:
            children[p].append(i)
    order, q = [], [root]
    while q:
        i = q.pop(0)
        order.append(i)
        q += children[i]
    if len(order) != len(sk):
        raise ValueError("the skeleton is not one tree")
    new = {old: k for k, old in enumerate(order)}
    pos = np.array([sk[i]["pos"] for i in order], float)
    rad = np.array([sk[i]["radius"] for i in order], float)
    par = np.array([new[parent[i]] if parent[i] >= 0 else -1 for i in order])
    return pos, par, rad
