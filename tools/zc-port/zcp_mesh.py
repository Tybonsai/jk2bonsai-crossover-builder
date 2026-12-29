"""Read .mesh files written by export-mesh, and the JK2 _humanoid skeleton."""
import struct
import zipfile

import numpy as np

from zcp_common import ASSETS0

MAGIC = 0x3248534D


class Reader:
    def __init__(self, data):
        self.data = data
        self.at = 0

    def take(self, fmt):
        values = struct.unpack_from(fmt, self.data, self.at)
        self.at += struct.calcsize(fmt)
        return values

    def i32(self):
        return self.take("<i")[0]

    def string(self):
        length = 0
        shift = 0
        while True:
            byte = self.data[self.at]
            self.at += 1
            length |= (byte & 0x7F) << shift
            shift += 7
            if byte < 0x80:
                break
        text = self.data[self.at : self.at + length].decode("utf-8")
        self.at += length
        return text


def quat_to_matrix(x, y, z, w):
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def read_mesh(path):
    """{bones: [(name, parent, pose10)], slots: [(name, import)], lods: [...]}"""
    r = Reader(path.read_bytes())
    if r.i32() != MAGIC:
        raise SystemExit(f"{path}: not an export-mesh file (rerun the export stage)")
    bones = []
    for _ in range(r.i32()):
        name = r.string()
        parent = r.i32()
        pose = r.take("<10d")
        bones.append((name, parent, pose))
    count = r.i32()
    names = [r.string() for _ in range(count)]
    imports = [r.i32() for _ in range(count)]
    lods = []
    for _ in range(r.i32()):
        nverts, nindices, nsections = r.take("<3i")
        sections = []
        for _s in range(nsections):
            mat, base_index, tris, base_vert, num_verts, nbones = r.take("<6i")
            bone_map = r.take(f"<{nbones}i")
            sections.append((mat, base_index, tris, base_vert, num_verts, bone_map))
        pos = np.zeros((nverts, 3))
        nrm = np.zeros((nverts, 3))
        uv = np.zeros((nverts, 2))
        infl = []
        for v in range(nverts):
            vals = r.take("<8f")
            pos[v] = vals[0:3]
            nrm[v] = vals[3:6]
            uv[v] = vals[6:8]
            n = r.i32()
            wide = r.take("<?")[0]
            pairs = r.take(f"<{n * 2}H")
            infl.append((pairs[0::2], pairs[1::2], wide))
        indices = np.array(r.take(f"<{nindices}i"), dtype=np.int64)
        lods.append({"pos": pos, "nrm": nrm, "uv": uv, "infl": infl, "indices": indices, "sections": sections})
    return {"bones": bones, "slots": list(zip(names, imports)), "lods": lods}


def world_pose(bones):
    """World 4x4 bind matrices for the reference skeleton, in Unreal space."""
    out = []
    for _name, parent, pose in bones:
        local = np.eye(4)
        local[:3, :3] = quat_to_matrix(*pose[:4]) @ np.diag(pose[7:10])
        local[:3, 3] = pose[4:7]
        out.append(local if parent < 0 else out[parent] @ local)
    return out


def section_map_per_vertex(lod):
    maps = [None] * len(lod["pos"])
    for _mat, _bi, _tris, base_vert, num_verts, bone_map in lod["sections"]:
        for v in range(base_vert, base_vert + num_verts):
            maps[v] = bone_map
    return maps


def cstr(buf, offset, size=64):
    return buf[offset : offset + size].split(b"\0", 1)[0].decode("latin1")


def load_jk_skeleton():
    """[(name, parent, world4x4)] from the stock _humanoid.gla base pose."""
    with zipfile.ZipFile(ASSETS0) as zipped:
        gla = zipped.read("models/players/_humanoid/_humanoid.gla")
    num_bones = struct.unpack_from("<i", gla, 84)[0]
    bones = []
    for i in range(num_bones):
        skel = 100 + struct.unpack_from("<i", gla, 100 + i * 4)[0]
        name = cstr(gla, skel)
        parent = struct.unpack_from("<i", gla, skel + 68)[0]
        mat = struct.unpack_from("<12f", gla, skel + 72)
        world = np.eye(4)
        world[:3, :] = np.array(mat).reshape(3, 4)
        bones.append((name, parent, world))
    return bones
