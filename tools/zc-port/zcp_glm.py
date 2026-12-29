"""Ghoul2 GLM (mdxm v6) reading and writing for JK2 player models."""
import struct
import zipfile

import numpy as np

from zcp_common import ASSETS0

MAX_VERTS = 990     # SHADER_MAX_VERTEXES is 1000
MAX_TRIS = 1990     # SHADER_MAX_INDEXES is 6000
MAX_BONES = 32      # 5-bit bone index per weight
# skin_t::surfaces is MD3_MAX_SURFACES/2, which expands to 32 + 32/2 = 48, and
# RE_RegisterIndividualSkin writes past it without a bounds check.
MAX_SKIN_SURFACES = 48


def cstr(buf, offset, size=64):
    return buf[offset : offset + size].split(b"\0", 1)[0].decode("latin1")


def read_glm(glm):
    _ident, _version = struct.unpack_from("<ii", glm, 0)
    _anim_index, num_bones, num_lods, ofs_lods, num_surfs, _ofs_surf, _ofs_end = struct.unpack_from("<7i", glm, 136)
    hierarchy = []
    for i in range(num_surfs):
        pos = 164 + struct.unpack_from("<i", glm, 164 + i * 4)[0]
        name = cstr(glm, pos)
        flags = struct.unpack_from("<I", glm, pos + 64)[0]
        shader = cstr(glm, pos + 68)
        _shader_index, parent, nchildren = struct.unpack_from("<3i", glm, pos + 132)
        hierarchy.append({"name": name, "flags": flags, "shader": shader, "parent": parent})
    lods = []
    lod = ofs_lods
    for _ in range(num_lods):
        lod_end = struct.unpack_from("<i", glm, lod)[0]
        table = lod + 4
        surfaces = []
        for i in range(num_surfs):
            surf = table + struct.unpack_from("<i", glm, table + i * 4)[0]
            (_id, _index, _back, nverts, ofs_verts, ntris, ofs_tris, nbones, ofs_bones, _end) = struct.unpack_from("<10i", glm, surf)
            bones = struct.unpack_from(f"<{nbones}i", glm, surf + ofs_bones)
            tris = np.array(struct.unpack_from(f"<{ntris * 3}i", glm, surf + ofs_tris)).reshape(-1, 3)
            normals = np.zeros((nverts, 3))
            positions = np.zeros((nverts, 3))
            weights = []
            for v in range(nverts):
                vals = struct.unpack_from("<6fI4B", glm, surf + ofs_verts + v * 32)
                normals[v] = vals[0:3]
                positions[v] = vals[3:6]
                packed = vals[6]
                raw = vals[7:11]
                count = (packed >> 30) + 1
                total = 0.0
                pairs = []
                for k in range(count):
                    bone = bones[(packed >> (5 * k)) & 31]
                    if k == count - 1:
                        weight = 1.0 - total
                    else:
                        weight = (raw[k] | (((packed >> (20 + 2 * k)) & 3) << 8)) / 1023.0
                        total += weight
                    pairs.append((bone, weight))
                weights.append(pairs)
            uvs = np.array(struct.unpack_from(f"<{nverts * 2}f", glm, surf + ofs_verts + nverts * 32)).reshape(-1, 2)
            surfaces.append({"bones": bones, "tris": tris, "normals": normals, "positions": positions,
                             "weights": weights, "uvs": uvs})
        lods.append(surfaces)
        lod += lod_end
    return {"num_bones": num_bones, "hierarchy": hierarchy, "lods": lods}


def _fits(verts, tris, bones):
    return verts <= MAX_VERTS and tris <= MAX_TRIS and bones <= MAX_BONES


def greedy_pieces(pos, weights, tris):
    """Fill surfaces in (dominant bone, height) order up to the Ghoul2 limits."""
    if len(tris) == 0:
        return []
    dominant = np.array([weights[t[0]][0][0] for t in tris])
    centroid = pos[tris].mean(axis=1)
    order = np.lexsort((centroid[:, 2], dominant))
    pieces, current, verts, bones = [], [], set(), set()
    for t in order:
        tv = set(int(v) for v in tris[t])
        tb = {b for v in tv for b, _w in weights[v]}
        if current and not _fits(len(verts | tv), len(current) + 1, len(bones | tb)):
            pieces.append(np.array(current))
            current, verts, bones = [], set(), set()
        current.append(t)
        verts |= tv
        bones |= tb
    pieces.append(np.array(current))
    return pieces


def split_to(pieces, count):
    """Split the largest pieces in half until there are `count` (halves always still fit)."""
    pieces = list(pieces)
    while len(pieces) < count:
        big = max(range(len(pieces)), key=lambda i: len(pieces[i]))
        if len(pieces[big]) < 2:
            raise SystemExit("cannot split surface further")
        piece = pieces.pop(big)
        half = len(piece) // 2
        pieces[big:big] = [piece[:half], piece[half:]]
    return pieces


def plan_surfaces(levels):
    """levels[lod] = (pos, nrm, uv, weights, tris) of one group -> per-LOD list of tri index arrays."""
    greedy = [greedy_pieces(level[0], level[3], level[4]) for level in levels]
    count = max(len(p) for p in greedy)
    return [split_to(p, count) for p in greedy], count


def surface_record(pos, nrm, uv, weights, tris):
    used = np.unique(tris)
    remap = np.full(int(used.max()) + 1 if len(used) else 1, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    bones = sorted({b for v in used for b, _w in weights[v]})
    bone_remap = {b: i for i, b in enumerate(bones)}
    return {
        "pos": pos[used],
        "nrm": nrm[used],
        "uv": uv[used],
        "weights": [[(bone_remap[b], w) for b, w in weights[v]] for v in used],
        "bones": bones,
        "tris": remap[tris] if len(tris) else tris,
    }


def pack_vertex(normal, position, influences):
    count = max(1, min(4, len(influences)))
    influences = influences[:count]
    packed = (count - 1) << 30
    raw = bytearray(4)
    stored = influences[:-1]
    quants = [max(0, min(1023, int(round(w * 1023)))) for _b, w in stored]
    if quants and sum(quants) > 1023:
        factor = 1023 / sum(quants)
        quants = [int(q * factor) for q in quants]
    for i, ((bone, _w), q) in enumerate(zip(stored, quants)):
        packed |= (bone & 31) << (5 * i)
        raw[i] = q & 0xFF
        packed |= ((q >> 8) & 3) << (20 + 2 * i)
    packed |= (influences[-1][0] & 31) << (5 * (count - 1))
    return struct.pack("<3f3fI4s", *normal, *position, packed, bytes(raw))


def surface_blob(index, rec, header_pos):
    verts = b"".join(pack_vertex(rec["nrm"][i], rec["pos"][i], rec["weights"][i]) for i in range(len(rec["pos"])))
    uvs = b"".join(struct.pack("<2f", *uv) for uv in rec["uv"])
    tris = b"".join(struct.pack("<3i", *map(int, t)) for t in rec["tris"])
    bones = b"".join(struct.pack("<i", b) for b in rec["bones"])
    ofs_bones = 40
    ofs_tris = ofs_bones + len(bones)
    ofs_verts = ofs_tris + len(tris)
    ofs_end = ofs_verts + len(verts) + len(uvs)
    header = struct.pack(
        "<10i", 0, index, -header_pos, len(rec["pos"]), ofs_verts, len(rec["tris"]), ofs_tris,
        len(rec["bones"]), ofs_bones, ofs_end,
    )
    return header + bones + tris + verts + uvs


def write_glm(model_dir, names, flags, shaders, lods):
    """Surface 0 is the root; every other surface is its child."""
    num = len(names)
    chunks = []
    offsets = []
    cursor = 164 + num * 4
    for i in range(num):
        children = list(range(1, num)) if i == 0 else []
        offsets.append(cursor - 164)
        record = struct.pack(
            "<64sI64siii", names[i].encode(), flags[i], shaders[i].encode(), 0, -1 if i == 0 else 0, len(children)
        ) + struct.pack(f"<{len(children)}i", *children)
        chunks.append(record)
        cursor += len(record)
    hierarchy = b"".join(chunks)
    lod_start = 164 + num * 4 + len(hierarchy)
    lod_blobs = []
    at = lod_start
    for records in lods:
        table = num * 4
        blobs = []
        running = at + 4 + table
        for i, rec in enumerate(records):
            blob = surface_blob(i, rec, running)
            blobs.append(blob)
            running += len(blob)
        rel = []
        cur = table
        for blob in blobs:
            rel.append(cur)
            cur += len(blob)
        body = b"".join(blobs)
        lod = struct.pack("<i", 4 + table + len(body)) + struct.pack(f"<{num}i", *rel) + body
        lod_blobs.append(lod)
        at += len(lod)
    header = struct.pack(
        "<ii64s64siiiiiii", struct.unpack("<i", b"2LGM")[0], 6, f"{model_dir}/model.glm".encode(),
        b"models/players/_humanoid/_humanoid", 0, 72, len(lods), lod_start, num, 164 + num * 4, at,
    )
    blob = header + struct.pack(f"<{num}i", *offsets) + hierarchy + b"".join(lod_blobs)
    if len(blob) != at:
        raise SystemExit(f"size {len(blob)} != {at}")
    return blob


def stock_tags(source="stormtrooper"):
    """Bolt tag surfaces (*r_hand etc.) plus sounds.cfg / animsounds.cfg from a stock model."""
    with zipfile.ZipFile(ASSETS0) as z:
        stock = read_glm(z.read(f"models/players/{source}/model.glm"))
        extra = {name: z.read(f"models/players/{source}/{name}") for name in ("sounds.cfg", "animsounds.cfg")}
    tags = []
    for i, h in enumerate(stock["hierarchy"]):
        if h["name"].startswith("*"):
            s = stock["lods"][0][i]
            bones = sorted({b for w in s["weights"] for b, _x in w})
            remap = {b: k for k, b in enumerate(bones)}
            tags.append((h["name"], {
                "pos": s["positions"], "nrm": s["normals"], "uv": s["uvs"],
                "weights": [[(remap[b], x) for b, x in w] for w in s["weights"]],
                "bones": bones, "tris": s["tris"],
            }))
    return tags, extra
