"""Vectorised Ghoul2 GLA helpers: find the effective stock GLA, decode frames, compress, write.

Complements jk2_gla.py (the per-frame codec). A GLA is: 100-byte header, bone offset table,
mdxaSkel_t records (name[64], flags, parent, BasePoseMat 3x4, BasePoseMatInv 3x4, child list),
3-byte pool indices per frame and bone, then the pool of 14-byte compressed bone matrices.
"""
import re
import struct
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation

import jk2_gla

GLA_PATH = "models/players/_humanoid/_humanoid.gla"
CFG_PATH = "models/players/_humanoid/animation.cfg"


def effective(base, skip=()):
    """(Gla, animation.cfg text, pk3 name) from the highest-precedence pk3 in `base` that has the GLA."""
    for pk3 in sorted(base.glob("*.pk3"), key=lambda p: p.name.casefold(), reverse=True):
        if pk3.name in skip:
            continue
        with zipfile.ZipFile(pk3) as z:
            names = set(z.namelist())
            if GLA_PATH in names and CFG_PATH in names:
                return jk2_gla.Gla(z.read(GLA_PATH)), z.read(CFG_PATH).decode("latin1"), pk3.name
    raise SystemExit(f"no {GLA_PATH} with animation.cfg in {base}")


def set_cfg(text, name, first, count, loop, fps):
    """Rewrite one animation.cfg entry, keeping the rest of the file byte for byte."""
    pattern = re.compile(rf"^({re.escape(name)}[ \t]+)\S+([ \t]+)\S+([ \t]+)\S+([ \t]+)\S+", re.M)
    text, n = pattern.subn(lambda m: f"{m[1]}{first}{m[2]}{count}{m[3]}{loop}{m[4]}{fps}", text)
    if n != 1:
        raise SystemExit(f"animation.cfg: expected one entry for {name}, found {n}")
    return text


def pool_matrices(pool):
    """(P, 7) uint16 -> (P, 4, 4)."""
    q = pool[:, :4].astype(np.float64) / 16383.0 - 2.0
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    m = np.zeros((len(pool), 4, 4))
    m[:, 0, 0] = 1 - 2 * (y * y + z * z)
    m[:, 0, 1] = 2 * (x * y - w * z)
    m[:, 0, 2] = 2 * (x * z + w * y)
    m[:, 1, 0] = 2 * (x * y + w * z)
    m[:, 1, 1] = 1 - 2 * (x * x + z * z)
    m[:, 1, 2] = 2 * (y * z - w * x)
    m[:, 2, 0] = 2 * (x * z - w * y)
    m[:, 2, 1] = 2 * (y * z + w * x)
    m[:, 2, 2] = 1 - 2 * (x * x + y * y)
    m[:, :3, 3] = pool[:, 4:7].astype(np.float64) / 64.0 - 512.0
    m[:, 3, 3] = 1
    return m


class Frames:
    """Decodes skin matrices of a Gla for ranges of frames."""

    def __init__(self, gla):
        self.gla = gla
        self.mats = pool_matrices(gla.pool)

    def skin(self, first, count):
        rel = self.mats[self.gla.index[first:first + count]]          # (F, bones, 4, 4)
        out = np.zeros_like(rel)
        for i in self.gla.order:
            p = self.gla.parents[i]
            out[:, i] = rel[:, i] if p < 0 else out[:, p] @ rel[:, i]
        return out


def rel_from_skin(skin, parents):
    rel = np.zeros_like(skin)
    for i, p in enumerate(parents):
        rel[:, i] = skin[:, i] if p < 0 else np.linalg.inv(skin[:, p]) @ skin[:, i]
    return rel


def compress(rel):
    """(F, N, 4, 4) parent-relative matrices -> (F, N, 7) uint16."""
    shape = rel.shape[:2]
    flat = rel.reshape(-1, 4, 4)
    q = Rotation.from_matrix(flat[:, :3, :3]).as_quat()               # x, y, z, w
    q[q[:, 3] < 0] *= -1
    out = np.empty((len(flat), 7), np.uint16)
    out[:, 0] = np.clip(np.round((q[:, 3] + 2.0) * 16383.0), 0, 65535)
    out[:, 1:4] = np.clip(np.round((q[:, :3] + 2.0) * 16383.0), 0, 65535)
    t = flat[:, :3, 3]
    if np.abs(t).max() >= 511.9:
        raise SystemExit(f"bone translation {np.abs(t).max():.1f} exceeds the GLA range of +-512")
    out[:, 4:] = np.round((t + 512.0) * 64.0)
    return out.reshape(shape + (7,))


ALWAYS_XFORM = 1     # G2BONEFLAG_ALWAYSXFORM


def write(name, bones, parents, base, comp, scale=1.0, always=("Motion",)):
    """Build a GLA from bone names/parents/base matrices and (F, N, 7) compressed frames.

    The renderer only transforms bones that a drawn surface references, unless a bone has
    G2BONEFLAG_ALWAYSXFORM. `always` names the bones that game code reads without any surface using
    them: cgame takes the Motion bone's facing every frame to counter-rotate the spine, and with a
    stale matrix it folds the torso over (the stock GLA flags Motion and face for this reason)."""
    n = len(bones)
    pool, inverse = np.unique(comp.reshape(-1, 7), axis=0, return_inverse=True)
    if len(pool) > 0xFFFFFF:
        raise SystemExit("compressed bone pool exceeds 24-bit indices")
    idx = inverse.astype(np.uint32)
    frames = np.stack([idx & 0xFF, (idx >> 8) & 0xFF, (idx >> 16) & 0xFF], 1).astype(np.uint8).tobytes()
    frames += b"\0" * ((-len(frames)) % 4)
    records, offsets, at = [], [], 4 * n
    base_inv = np.linalg.inv(base)
    for i in range(n):
        children = [c for c in range(n) if parents[c] == i]
        rec = struct.pack("<64sIi", bones[i].encode("latin1"), ALWAYS_XFORM if bones[i] in always else 0, parents[i])
        rec += base[i][:3].astype("<f4").tobytes() + base_inv[i][:3].astype("<f4").tobytes()
        rec += struct.pack(f"<i{len(children)}i", len(children), *children)
        offsets.append(at)
        records.append(rec)
        at += len(rec)
    skel = struct.pack(f"<{n}i", *offsets) + b"".join(records)
    ofs_skel = jk2_gla.HEADER.size + 4 * n
    ofs_frames = jk2_gla.HEADER.size + len(skel)
    ofs_pool = ofs_frames + len(frames)
    blob = pool.astype("<u2").tobytes()
    head = jk2_gla.HEADER.pack(b"2LGA", 6, name.encode().ljust(64, b"\0"), scale, comp.shape[0], ofs_frames, n,
                               ofs_pool, ofs_skel, ofs_pool + len(blob))
    return head + skel + frames + blob


def stick_figure(panels, path, size=360, views=("front", "side")):
    """Debug render. panels: [(title, positions (N, 3), parents)], drawn front (-Y view) and side."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (size * len(panels), size * len(views)), (24, 26, 30))
    d = ImageDraw.Draw(img)
    for col, (title, pos, parents) in enumerate(panels):
        for row, view in enumerate(views):
            ox, oy = col * size + size / 2, row * size + size - 20
            k = (size - 50) / 70.0
            pts = [(ox + (p[0] if view == "front" else -p[1]) * k, oy - p[2] * k) for p in pos]
            d.line((col * size + 10, oy, col * size + size - 10, oy), fill=(70, 70, 70))
            for i, par in enumerate(parents):
                if par >= 0:
                    d.line(pts[par] + pts[i], fill=(120, 200, 255), width=1)
            for x, y in pts:
                d.ellipse((x - 1.5, y - 1.5, x + 1.5, y + 1.5), fill=(255, 220, 120))
            d.text((col * size + 6, row * size + 4), f"{title} {view}", fill=(230, 230, 230))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
