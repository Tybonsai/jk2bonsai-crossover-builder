"""Read Starfield's skeletons (.rig) and animation clips (.af).

    python tools/sf-anim/sf_anim.py rig                         # the human skeleton
    python tools/sf-anim/sf_anim.py clip <name> ...             # frames, tracks of clips (melee/unarmed/...)

Written from the layout in Calaverah's CALUMI.Animation (LGPLv3, C++: SFBGS_SkeletonRig.cpp,
SFBGS_Animation.cpp, SFBGS_AnimationEntries.cpp; read, not copied), and checked against the game's
files: a rig's size field is its length, and a clip's blocks end exactly at its end.

.rig: an 80-byte header (version 5, file size, header size 0x50, bone map offset, three equal
u64, low and high translation precision (floats), bone count, animated bone count, 16 bytes),
96 bytes per bone (local rotation WXYZ, global rotation WXYZ, position xyz, type, name offset
(u64), parent index, twist driver, ..., mirror bone), a 314-byte bone map, then the names.

.af: a 64-byte header (8 bytes magic, root rotation WXYZ, root translation, flags (byte 0: bit 1
counters are u16, bit 2 key frame indices are u16), version 5, bone count, frame count, index
atlas count, suffix count, preamble length, three floats). Then the preamble (if its length is not
0), the suffix floats, the index atlas (u8 run lengths: empty blocks and data blocks alternately),
the data blocks and the suffix blocks. Every value is aligned to its own size, one by one. A block:
six counters (rotations, rotation prefixes, translations, translation prefixes, scalars,
priorities), the key frame indices of each, then rotation entries (3 x i8), rotation prefixes
(4 bytes: three 7-bit signed numbers each with a flag in its top bit, a 6-bit run count and the
dropped component), translation entries (3 x i8), translation prefixes (3 x i16 and a u16 count),
scalars (i16 / 5000), priorities (u8). A rotation's three kept components are
LOW * prefix + HIGH * entry * (8 if the prefix's flag), LOW = sqrt(0.5)/64, HIGH = sqrt(0.5)/16384,
the dropped one positive; a rotation prefix covers count + 1 keys. A translation is prefix *
rig low precision + entry * rig high precision; a translation prefix covers count keys. Between
key frames the values are interpolated (rotations nlerp, translations lerp); before the first and
after the last they are held. Block i is bone i of the rig.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jk2paths  # noqa: E402  (.local: the tools' outputs, mods, deps and the game folder)
import math
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sf_ba2  # noqa: E402

ARCHIVE = "Starfield - Animations.ba2"
RIG = "meshes/actors/human/characterassets/skeleton.rig"
ANIMS = "meshes/actors/human/animations/"
LOW = math.sqrt(0.5) / 64
HIGH = math.sqrt(0.5) / 16384
OUT = jk2paths.out("sf-anim")
_archive = None


def archive():
    global _archive
    if _archive is None:
        _archive = sf_ba2.Archive(sf_ba2.DATA / ARCHIVE)
    return _archive


class Rig:
    def __init__(self, data):
        version, size, header, _e, map_at = struct.unpack_from("<iIIII", data, 0)
        if version != 5 or size != len(data):
            raise ValueError(f"rig version {version}, size {size} of {len(data)}")
        self.low, self.high = struct.unpack_from("<ff", data, 48)
        count, self.animated_count = struct.unpack_from("<HH", data, 56)
        self.names, self.parents, self.local_q, self.global_q, self.pos = [], [], [], [], []
        for i in range(count):
            at = 80 + 96 * i
            lw, lx, ly, lz, gw, gx, gy, gz, px, py, pz = struct.unpack_from("<11f", data, at)
            name_at, = struct.unpack_from("<Q", data, at + 48)
            parent, = struct.unpack_from("<i", data, at + 56)
            name = data[name_at:data.index(b"\0", name_at)].decode("latin1")
            self.names.append(name)
            self.parents.append(parent)
            self.local_q.append((lx, ly, lz, lw))
            self.global_q.append((gx, gy, gz, gw))
            self.pos.append((px, py, pz))
        self.local_q, self.global_q, self.pos = map(np.array, (self.local_q, self.global_q, self.pos))
        self.index = {n: i for i, n in enumerate(self.names)}


def load_rig(path=RIG):
    return Rig(archive().read(path))


class _Reader:
    def __init__(self, data, at):
        self.d, self.at = data, at

    def take(self, fmt, align=True):
        size = struct.calcsize("<" + fmt)
        if align and self.at % size:
            self.at += size - self.at % size
        v = struct.unpack_from("<" + fmt, self.d, self.at)
        self.at += size
        return v[0] if len(v) == 1 else v

    def align(self, n):
        if self.at % n:
            self.at += n - self.at % n


class Clip:
    """A clip's keys per bone: rotations {bone: (frames, quats xyzw)}, translations {bone: (frames, xyz)}."""

    def __init__(self, name, data, rig):
        self.name = name
        (flags,) = struct.unpack_from("<B", data, 36)
        version, bones, frames, atlas_count, fill, preamble = struct.unpack_from("<hHHHHH", data, 40)
        if version != 5:
            raise ValueError(f"{name}: version {version}")
        self.frames, self.bones = frames, bones
        self.root_q = struct.unpack_from("<4f", data, 8)
        self.root_t = struct.unpack_from("<3f", data, 24)
        csize = "H" if flags & 2 else "B"
        ksize = "H" if flags & 4 else "B"
        r = _Reader(data, 64)
        if preamble > 0:
            for _ in range(r.take("I")):
                n = r.take("H")
                for _ in range(2 * n + frames):
                    r.take("f")
                for _ in range(n):
                    r.take("h")
                for _ in range(n):
                    r.take("b")
        for _ in range(fill):
            r.take("f")
        r.align(4)
        atlas = [r.take("B") for _ in range(atlas_count)]
        blocks = []
        index = 0
        for j, run in enumerate(atlas):
            for _ in range(run):
                blocks.append(self._block(r, csize, ksize, rig) if j % 2 else None)
        suffix = [self._block(r, csize, ksize, rig) for _ in range(fill)]
        if r.at != len(data):
            raise ValueError(f"{name}: the blocks end at {r.at} of {len(data)}")
        self.blocks = blocks
        self.suffix = suffix

    def _block(self, r, csize, ksize, rig):
        nrot, nrotp, ntr, ntrp, nsc, npr = (r.take(csize) for _ in range(6))
        rot_k = [r.take(ksize) for _ in range(nrot)]
        tr_k = [r.take(ksize) for _ in range(ntr)]
        sc_k = [r.take(ksize) for _ in range(nsc)]
        pr_k = [r.take(ksize) for _ in range(npr)]
        rot_e = [(r.take("b"), r.take("b"), r.take("b")) for _ in range(nrot)]
        rot_p = [r.take("4B", align=False) if True else None for _ in range(nrotp)]
        tr_e = [(r.take("b"), r.take("b"), r.take("b")) for _ in range(ntr)]
        tr_p = []
        for _ in range(ntrp):
            tr_p.append((r.take("h"), r.take("h"), r.take("h"), r.take("H")))
        scal = [r.take("h") / 5000.0 for _ in range(nsc)]
        prio = [r.take("B") for _ in range(npr)]
        # rotations: prefixes cover count + 1 keys
        quats = []
        unfolded = []
        for b0, b1, b2, b3 in rot_p:
            unfolded += [(b0, b1, b2, b3)] * ((b3 & 0x3F) + 1)
        for (s1, s2, s3), (b0, b1, b2, b3) in zip(rot_e, unfolded):
            def part(byte, s):
                lo = byte & 0x7F
                lo = lo - 128 if lo & 0x40 else lo
                return LOW * lo + HIGH * s * (8 if byte & 0x80 else 1)
            c1, c2, c3 = part(b0, s1), part(b1, s2), part(b2, s3)
            c4 = math.sqrt(max(0.0, 1.0 - c1 * c1 - c2 * c2 - c3 * c3))
            m = (b3 >> 6) & 3
            quats.append([(c4, c1, c2, c3), (c1, c4, c2, c3), (c1, c2, c4, c3), (c1, c2, c3, c4)][m])
        # translations: prefixes cover count keys
        trans = []
        tunf = []
        for px, py, pz, n in tr_p:
            tunf += [(px, py, pz)] * n
        for (sx, sy, sz), (px, py, pz) in zip(tr_e, tunf):
            trans.append((px * rig.low + sx * rig.high, py * rig.low + sy * rig.high, pz * rig.low + sz * rig.high))
        return {"rot": (np.array(rot_k, int), np.array(quats).reshape(-1, 4)), "raw": (rot_e, unfolded),
                "tr": (np.array(tr_k, int), np.array(trans).reshape(-1, 3)),
                "scalar": (sc_k, scal), "priority": (pr_k, prio),
                "counts": (nrot, len(unfolded), ntr, len(tunf))}


def sample(keys, values, frames, quat=False):
    """Values at every frame: interpolated between key frames, held outside them."""
    out = np.empty((frames, values.shape[1]))
    for f in range(frames):
        k = np.searchsorted(keys, f, side="right") - 1
        if k < 0:
            out[f] = values[0]
        elif k >= len(keys) - 1:
            out[f] = values[-1]
        else:
            a, b = keys[k], keys[k + 1]
            t = (f - a) / max(b - a, 1)
            va, vb = values[k], values[k + 1]
            if quat and np.dot(va, vb) < 0:
                vb = -vb
            out[f] = va + (vb - va) * t
    if quat:
        out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


def read_clip(name, rig=None):
    rig = rig or load_rig()
    path = name if name.startswith("meshes/") else ANIMS + name
    if not path.endswith(".af"):
        path += ".af"
    return Clip(path, archive().read(path), rig)


def main():
    rig = load_rig()
    if sys.argv[1] == "rig":
        print(len(rig.names), "bones; precision", rig.low, rig.high)
        for i, n in enumerate(rig.names[:90]):
            p = rig.parents[i]
            print(f"  {i:3d} {n:28s} parent {rig.names[p] if p >= 0 else '-':24s} at {np.round(rig.pos[i], 3)}")
    elif sys.argv[1] == "clip":
        for name in sys.argv[2:]:
            c = read_clip(name, rig)
            used = [i for i, b in enumerate(c.blocks) if b and (b["counts"][0] or b["counts"][2])]
            bad = [i for i, b in enumerate(c.blocks) if b and (b["counts"][0] != b["counts"][1] or b["counts"][2] != b["counts"][3])]
            print(f"{c.name}: {c.frames} frames, {c.bones} bones, {len(used)} with keys; prefix/entry count mismatches {bad[:8]}")


if __name__ == "__main__":
    main()
