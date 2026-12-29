"""Read, decode, extend and write Ghoul2 GLA (v6) skeletal animation files.

Frame semantics (CODE-mp/renderer/tr_ghoul2.cpp, matcomp.c):
    skin[root]  = F[root]
    skin[child] = skin[parent] @ F[child]          (3x4 matrices, row-major, translation in column 3)
    world[i]    = skin[i] @ BasePoseMat[i]         (model-space bone transform)
    F is stored as 14 bytes: (w,x,y,z) as (q + 2) * 16383, translation as (t + 512) * 64.
"""
import struct

import numpy as np

HEADER = struct.Struct("<4si64sfiiiiii")


class Gla:
    def __init__(self, data):
        (ident, version, name, self.scale, self.num_frames, ofs_frames, self.num_bones,
         ofs_pool, ofs_skel, ofs_end) = HEADER.unpack_from(data, 0)
        if ident != b"2LGA" or version != 6:
            raise ValueError("not a v6 GLA")
        self.name = name.split(b"\0")[0].decode()
        if ofs_skel != HEADER.size + 4 * self.num_bones or ofs_frames < ofs_skel:
            raise ValueError("unexpected GLA section order")
        self.skel_blob = data[HEADER.size:ofs_frames]  # bone offset table + mdxaSkel_t records
        self.bones, self.parents, self.base, self.base_inv = [], [], [], []
        for i in range(self.num_bones):
            off = HEADER.size + struct.unpack_from("<i", data, HEADER.size + 4 * i)[0]
            self.bones.append(data[off:off + 64].split(b"\0")[0].decode())
            _flags, parent = struct.unpack_from("<Ii", data, off + 64)
            self.parents.append(parent)
            self.base.append(_to44(struct.unpack_from("<12f", data, off + 72)))
            self.base_inv.append(_to44(struct.unpack_from("<12f", data, off + 120)))
        self.base = np.array(self.base)
        self.base_inv = np.array(self.base_inv)
        self.order = []
        pending = list(range(self.num_bones))
        while pending:  # parents first; face bones reference "face", which has a higher index
            for i in list(pending):
                if self.parents[i] < 0 or self.parents[i] in self.order:
                    self.order.append(i)
                    pending.remove(i)
        n = self.num_frames * self.num_bones
        raw = np.frombuffer(data, np.uint8, n * 3, ofs_frames).reshape(n, 3).astype(np.uint32)
        self.index = (raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)).reshape(self.num_frames, self.num_bones)
        pool_bytes = data[ofs_pool:ofs_end]
        self.pool = np.frombuffer(pool_bytes, "<u2", len(pool_bytes) // 2).reshape(-1, 7)
        self.ofs_skel = ofs_skel

    def bone(self, name):
        return self.bones.index(name)

    # -- decoding -----------------------------------------------------------------------
    def frame_rel(self, frame):
        """(bones, 4, 4) F matrices for a frame."""
        return np.array([decompress(self.pool[i]) for i in self.index[frame]])

    def skin(self, frame):
        return self.skin_from_rel(self.frame_rel(frame))

    def world(self, frame):
        return self.skin(frame) @ self.base

    # -- encoding -----------------------------------------------------------------------
    def rel_from_world(self, world):
        return self.rel_from_skin(world @ self.base_inv)

    def rel_from_skin(self, skin):
        rel = np.zeros_like(skin)
        for i, p in enumerate(self.parents):
            rel[i] = skin[i] if p < 0 else np.linalg.inv(skin[p]) @ skin[i]
        return rel

    def skin_from_rel(self, rel):
        out = np.zeros_like(rel)
        for i in self.order:
            p = self.parents[i]
            out[i] = rel[i] if p < 0 else out[p] @ rel[i]
        return out

    def blend(self, skin_a, skin_b, t):
        """Per-bone blend in parent-relative space (as Ghoul2 does between frames); t=0 gives a, t=1 gives b."""
        from scipy.spatial.transform import Rotation
        ra, rb = self.rel_from_skin(skin_a), self.rel_from_skin(skin_b)
        qa, qb = Rotation.from_matrix(ra[:, :3, :3]), Rotation.from_matrix(rb[:, :3, :3])
        rel = np.repeat(np.eye(4)[None], len(ra), 0)
        rel[:, :3, :3] = (qa * Rotation.from_rotvec((qa.inv() * qb).as_rotvec() * t)).as_matrix()
        rel[:, :3, 3] = ra[:, :3, 3] * (1 - t) + rb[:, :3, 3] * t
        return self.skin_from_rel(rel)

    def append_frames(self, worlds):
        """Append frames given model-space bone matrices (frames, bones, 4, 4). Returns first new frame."""
        first = self.num_frames
        lookup = {}
        pool = [self.pool]
        rows = []
        next_index = len(self.pool)
        for world in worlds:
            row = []
            for rel in self.rel_from_world(world):
                key = compress(rel).tobytes()
                if key not in lookup:
                    lookup[key] = next_index
                    pool.append(np.frombuffer(key, "<u2").reshape(1, 7))
                    next_index += 1
                row.append(lookup[key])
            rows.append(row)
        if next_index > 0xFFFFFF:
            raise ValueError("compressed bone pool exceeds 24-bit indices")
        self.pool = np.concatenate(pool)
        self.index = np.concatenate([self.index, np.array(rows, np.uint32)])
        self.num_frames = len(self.index)
        return first

    def write(self):
        idx = self.index.reshape(-1)
        frames = np.stack([idx & 0xFF, (idx >> 8) & 0xFF, (idx >> 16) & 0xFF], 1).astype(np.uint8).tobytes()
        frames += b"\0" * ((-len(frames)) % 4)
        ofs_frames = HEADER.size + len(self.skel_blob)
        ofs_pool = ofs_frames + len(frames)
        pool = self.pool.astype("<u2").tobytes()
        ofs_end = ofs_pool + len(pool)
        head = HEADER.pack(b"2LGA", 6, self.name.encode().ljust(64, b"\0"), self.scale, self.num_frames,
                           ofs_frames, self.num_bones, ofs_pool, self.ofs_skel, ofs_end)
        return head + self.skel_blob + frames + pool


def _to44(m12):
    m = np.eye(4)
    m[:3, :] = np.array(m12).reshape(3, 4)
    return m


def decompress(c):
    w, x, y, z = (c[:4].astype(np.float64) / 16383.0) - 2.0
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, 3] = c[4:7].astype(np.float64) / 64.0 - 512.0
    return m


def compress(m):
    q = mat_to_quat_wxyz(m[:3, :3])
    if q[0] < 0:
        q = -q
    out = np.empty(7, np.uint16)
    out[:4] = np.clip(np.round((q + 2.0) * 16383.0), 0, 65535)
    out[4:] = np.clip(np.round((m[:3, 3] + 512.0) * 64.0), 0, 65535)
    return out


def mat_to_quat_wxyz(r):
    u, _, vt = np.linalg.svd(r)
    r = u @ vt
    t = np.trace(r)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2
        q = [0.0] * 4
        q[0] = (r[k, j] - r[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (r[j, i] + r[i, j]) / s
        q[1 + k] = (r[k, i] + r[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def read_animation_cfg(text):
    """[(name, first, count, loop, fps)] in file order, comments dropped."""
    out = []
    for line in text.splitlines():
        line = line.split("//")[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 5:
            out.append((parts[0], int(parts[1]), int(parts[2]), int(parts[3]), float(parts[4])))
    return out
