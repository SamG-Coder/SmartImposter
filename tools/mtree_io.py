"""Read and write `.mtree` species packs (src/asset.rs): meshes (positions, normals, uvs, indices,
a material byte per triangle) and plants (a box, parts = mesh index + 3x4 transform, row major)."""
import struct

import numpy as np


def read(path):
    d = open(path, "rb").read()
    p = 0

    def u32():
        nonlocal p
        v = struct.unpack_from("<I", d, p)[0]
        p += 4
        return v

    def arr(dtype, n):
        nonlocal p
        a = np.frombuffer(d, dtype, n, p)
        p += a.nbytes
        return a

    def string():
        nonlocal p
        n = u32()
        s = d[p:p + n].decode("utf8", "replace")
        p += n
        return s

    assert d[:4] == b"MTRE", path
    p = 4
    version = u32()
    assert version in (1, 2), version
    meshes = []
    for _ in range(u32()):
        name = string()
        v, t = u32(), u32()
        pos = arr("<f4", v * 3).reshape(v, 3)
        nrm = arr("<f4", v * 3).reshape(v, 3)
        uv = arr("<f4", v * 2).reshape(v, 2) if version >= 2 else np.zeros((v, 2), "<f4")
        idx = arr("<u4", t * 3).reshape(t, 3)
        mat = arr("u1", -(-t // 4) * 4)[:t]
        meshes.append(dict(name=name, pos=pos, nrm=nrm, uv=uv, idx=idx, mat=mat))
    trees = []
    for _ in range(u32()):
        name = string()
        box = arr("<f4", 6)
        parts = []
        for _ in range(u32()):
            mesh = u32()
            parts.append((mesh, arr("<f4", 12).reshape(3, 4)))
        trees.append(dict(name=name, box=box.copy(), parts=parts))
    return meshes, trees


def write(path, meshes, trees):
    out = [b"MTRE", struct.pack("<II", 2, len(meshes))]

    def string(s):
        b = s.encode("utf8")
        out.append(struct.pack("<I", len(b)) + b)

    for m in meshes:
        string(m["name"])
        v, t = len(m["pos"]), len(m["idx"])
        out.append(struct.pack("<II", v, t))
        out.append(np.ascontiguousarray(m["pos"], "<f4").tobytes())
        out.append(np.ascontiguousarray(m["nrm"], "<f4").tobytes())
        out.append(np.ascontiguousarray(m["uv"], "<f4").tobytes())
        out.append(np.ascontiguousarray(m["idx"], "<u4").tobytes())
        mat = np.zeros(-(-t // 4) * 4, "u1")
        mat[:t] = m["mat"]
        out.append(mat.tobytes())
    out.append(struct.pack("<I", len(trees)))
    for tr in trees:
        string(tr["name"])
        out.append(np.asarray(tr["box"], "<f4").tobytes())
        out.append(struct.pack("<I", len(tr["parts"])))
        for mesh, xf in tr["parts"]:
            out.append(struct.pack("<I", mesh) + np.ascontiguousarray(xf, "<f4").tobytes())
    with open(path, "wb") as f:
        for b in out:
            f.write(b)
