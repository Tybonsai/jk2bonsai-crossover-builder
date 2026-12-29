"""Pose a Zero Company HAA-skeleton mesh onto the JK2 _humanoid base pose.

Each anchored Zero Company bone is moved onto its JK2 joint and rotated so its
segment points at the next anchor (linear blend skinning with the original
weights). Unanchored bones ride along with their nearest anchored ancestor,
stretched along that anchor's axis. Weights are then remapped to JK2 bones.
"""
import numpy as np

from zcp_mesh import section_map_per_vertex, world_pose

# Unreal is left handed (X right, Y forward, Z up for HAA meshes); JK2's base
# pose faces -Y with the character's left on +X.
BASIS = np.diag([1.0, -1.0, 1.0])
REQUIRED = ("root", "pelvis", "neck_01", "head", "foot_l", "foot_r")
# Imported collars and pauldrons rise through the helmet. Stock meshes keep a narrow
# neck inside the helmet and the wide armor at the brim. The neck column (small
# radius) and everything below the hips stay put, so the head and the belt stay attached.
NECK_RADIUS = 2.3
SHOULDER_RADIUS = 4.1
HEAD_AXIS_Y = 0.4


def default_maps():
    # The JK2 spine joints are spaced very differently from Zero Company's, so
    # the spine is spread between pelvis and neck instead of pinned per joint;
    # pinning squashes the chest armor and stretches the belly.
    anchors = {"root": "model_root", "pelvis": "pelvis", "neck_01": "cervical", "head": "cranium"}
    aim = {"pelvis": "neck_01", "neck_01": "head"}
    weight_map = {
        "spine_01": "lower_lumbar",
        "spine_02": "upper_lumbar",
        "spine_03": "thoracic",
        "spine_04": "thoracic",
        "spine_05": "thoracic",
        "neck_02": "cervical",
    }
    for s in ("l", "r"):
        anchors.update({
            f"clavicle_{s}": f"{s}clavical",
            f"upperarm_{s}": f"{s}humerus",
            f"lowerarm_{s}": f"{s}radius",
            f"hand_{s}": f"{s}hand",
            f"thigh_{s}": f"{s}femurYZ",
            f"calf_{s}": f"{s}tibia",
            f"foot_{s}": f"{s}talus",
            f"ball_{s}": f"{s}tarsal",
        })
        aim.update({
            f"clavicle_{s}": f"upperarm_{s}",
            f"upperarm_{s}": f"lowerarm_{s}",
            f"lowerarm_{s}": f"hand_{s}",
            f"hand_{s}": f"middle_01_{s}",
            f"thigh_{s}": f"calf_{s}",
            f"calf_{s}": f"foot_{s}",
            f"foot_{s}": f"ball_{s}",
        })
        weight_map.update({
            f"upperarm_twist_01_{s}": f"{s}humerus",
            f"upperarm_twist_02_{s}": f"{s}humerusX",
            f"lowerarm_twist_02_{s}": f"{s}radius",
            f"lowerarm_twist_01_{s}": f"{s}radiusX",
            f"thigh_twist_01_{s}": f"{s}femurYZ",
            f"thigh_twist_02_{s}": f"{s}femurX",
            f"calf_twist_01_{s}": f"{s}tibia",
            f"calf_twist_02_{s}": f"{s}tibia",
        })
        for digit, finger in enumerate(("thumb", "index", "middle", "ring", "pinky"), start=1):
            for joint in (1, 2, 3):
                anchors[f"{finger}_0{joint}_{s}"] = f"{s}_d{digit}_j{joint}"
                if joint < 3:
                    aim[f"{finger}_0{joint}_{s}"] = f"{finger}_0{joint + 1}_{s}"
    return anchors, aim, weight_map


def rotation_between(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.9999:
        raise SystemExit("opposite bone directions")
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def skeleton_scale(zc_bones, jk_bones):
    index = {b[0]: i for i, b in enumerate(zc_bones)}
    missing = [n for n in REQUIRED if n not in index]
    if missing:
        raise SystemExit(f"skeleton is not an HAA humanoid, missing {missing}")
    jk_pos = {name: world[:3, 3] for name, _p, world in jk_bones}
    raw = np.array([BASIS @ w[:3, 3] for w in world_pose(zc_bones)])
    zc_height = raw[index["head"], 2] - min(raw[index["foot_l"], 2], raw[index["foot_r"], 2])
    jk_height = jk_pos["cranium"][2] - min(jk_pos["ltalus"][2], jk_pos["rtalus"][2])
    return jk_height / zc_height


def build_pose(zc_bones, jk_bones, scale, overrides=None):
    """Per Zero Company bone: rotation R and translation t so p' = R p + t, plus JK weight bone."""
    anchors, aim, weight_map = default_maps()
    overrides = overrides or {}
    anchors.update(overrides.get("anchors", {}))
    aim.update(overrides.get("aim", {}))
    weight_map.update(overrides.get("weight_map", {}))
    names = [b[0] for b in zc_bones]
    parents = [b[1] for b in zc_bones]
    index = {n: i for i, n in enumerate(names)}
    anchors = {k: v for k, v in anchors.items() if k in index}
    aim = {k: v for k, v in aim.items() if k in anchors and v in anchors}
    jk_pos = {name: world[:3, 3] for name, _p, world in jk_bones}
    src = np.array([BASIS @ w[:3, 3] for w in world_pose(zc_bones)]) * scale
    n = len(names)
    rot = [None] * n
    target = [None] * n
    stretch = [1.0] * n
    axis = [np.zeros(3)] * n
    anchor_of = [None] * n
    for i, name in enumerate(names):
        parent = parents[i]
        up = anchor_of[parent] if parent >= 0 else None
        if name in anchors:
            anchor_of[i] = i
            target[i] = jk_pos[anchors[name]]
            child = aim.get(name)
            if child:
                c = index[child]
                tc = jk_pos[anchors[child]]
                rot[i] = rotation_between(src[c] - src[i], tc - target[i])
                stretch[i] = np.linalg.norm(tc - target[i]) / np.linalg.norm(src[c] - src[i])
                axis[i] = (src[c] - src[i]) / np.linalg.norm(src[c] - src[i])
            else:
                rot[i] = rot[up] if up is not None else np.eye(3)
        else:
            a = up if up is not None else index["root"]
            anchor_of[i] = a
            d = src[i] - src[a]
            axial = np.dot(d, axis[a]) * axis[a]
            rot[i] = rot[a]
            target[i] = target[a] + rot[a] @ (d + (stretch[a] - 1.0) * axial)
    trans = [target[i] - rot[i] @ src[i] for i in range(n)]
    jk_index = {name: i for i, (name, _p, _w) in enumerate(jk_bones)}

    def jk_of(bone):
        # Nearest self-or-ancestor with an explicit mapping (pack straps under
        # spine_05 follow the chest, not the pelvis).
        while bone >= 0:
            name = names[bone]
            if name in weight_map:
                return jk_index[weight_map[name]]
            if name in anchors:
                jk = anchors[name]
                return jk_index["pelvis" if jk == "model_root" else jk]
            bone = parents[bone]
        return jk_index["pelvis"]

    weight_bone = [jk_of(i) for i in range(n)]
    report = {k: round(stretch[index[k]], 2) for k in ("pelvis", "upperarm_l", "lowerarm_l", "thigh_l", "calf_l", "neck_01") if k in index}
    return np.array(rot), np.array(trans), weight_bone, report


def pose_lod(lod, scale, rot, trans, weight_bone):
    """Returns posed (pos, nrm, uv, weights[[(jk bone, w)]], tris, material per tri)."""
    maps = section_map_per_vertex(lod)
    n = len(lod["pos"])
    src = (lod["pos"] @ BASIS.T) * scale
    nrm = lod["nrm"] @ BASIS.T
    out_pos = np.zeros((n, 3))
    out_nrm = np.zeros((n, 3))
    out_w = []
    for v in range(n):
        bones, weights, _wide = lod["infl"][v]
        total = float(sum(weights)) or 1.0
        merged = {}
        for b, w in zip(bones, weights):
            if w == 0:
                continue
            zc = maps[v][b]
            w = w / total
            out_pos[v] += w * (rot[zc] @ src[v] + trans[zc])
            out_nrm[v] += w * (rot[zc] @ nrm[v])
            jk = weight_bone[zc]
            merged[jk] = merged.get(jk, 0.0) + w
        if not merged:
            out_pos[v] = src[v]
            merged = {weight_bone[0]: 1.0}
        ranked = sorted(merged.items(), key=lambda item: -item[1])[:4]
        s = sum(w for _b, w in ranked)
        out_w.append([(b, w / s) for b, w in ranked])
    lengths = np.linalg.norm(out_nrm, axis=1, keepdims=True)
    out_nrm = out_nrm / np.where(lengths > 1e-8, lengths, 1.0)
    tris = lod["indices"].reshape(-1, 3)
    mats = np.zeros(len(tris), dtype=np.int64)
    for mat, base_index, ntris, *_rest in lod["sections"]:
        mats[base_index // 3 : base_index // 3 + ntris] = mat
    return out_pos, out_nrm, lod["uv"].copy(), out_w, tris, mats


def _xy_radius(pos):
    return np.hypot(pos[:, 0], pos[:, 1] - HEAD_AXIS_Y)


def lower_collar(pos, z_pin, z_top, drop):
    """Drop wide collar and shoulder verts. Narrow neck verts and the waist stay."""
    if drop <= 0 or len(pos) == 0:
        return pos
    out = pos.copy()
    span = max(float(z_top - z_pin), 1.0)
    height = np.clip((out[:, 2] - z_pin) / span, 0.0, 1.0)
    width = np.clip((_xy_radius(out) - NECK_RADIUS) / (SHOULDER_RADIUS - NECK_RADIUS), 0.0, 1.0)
    out[:, 2] -= drop * width * height
    return out


def _stack(parts):
    parts = [p for p in parts if len(p)]
    return np.vstack(parts) if parts else np.zeros((0, 3))


def _helmet_pokes(body, head):
    """Body verts above the helmet brim that sit outside the shell."""
    if len(body) == 0 or len(head) == 0:
        return 0
    radius = _xy_radius(head)
    shell = radius > 3.2
    if int(shell.sum()) < 30:
        return 0
    z0 = float(np.percentile(head[shell, 2], 2))
    chosen = body[body[:, 2] >= z0]
    if len(chosen) == 0:
        return 0
    bad = 0
    for z in np.arange(z0, float(head[:, 2].max()) + 0.01, 1.0):
        band = head[(head[:, 2] >= z) & (head[:, 2] < z + 1.0) & (radius > 2.5)]
        if len(band) < 15:
            continue
        limit = float(np.percentile(_xy_radius(band), 90))
        piece = chosen[(chosen[:, 2] >= z) & (chosen[:, 2] < z + 1.0)]
        if len(piece):
            bad += int(np.sum(_xy_radius(piece) > limit + 0.3))
    return bad


def _bare_neck(head):
    """A head mesh that includes the neck, rather than a helmet that ends at the brim."""
    radius = _xy_radius(head)
    shell = head[radius > 3.2]
    if len(shell) < 30:
        return True
    brim = float(np.percentile(shell[:, 2], 5))
    return float(head[:, 2].min()) < brim - 2.5


def collar_settle(torso, legs, head, pack=None):
    """(z_pin, z_top, drop) so the wide collar meets the helmet brim, or a bare chin.

    The hips are the anchor: the belt is not moved, and the shift grows toward the shoulders.
    """
    body = _stack([torso, pack if pack is not None else np.zeros((0, 3))])
    if len(body) == 0 or len(head) == 0:
        return 0.0, 1.0, 0.0
    hip = legs[(_xy_radius(legs) < 9.0) & (legs[:, 2] > 28.0)] if len(legs) else body
    z_pin = float(np.percentile(hip[:, 2], 90)) if len(hip) else float(np.percentile(body[:, 2], 20))
    z_top = float(np.percentile(body[:, 2], 99.5))
    if z_top <= z_pin + 1.0:
        return z_pin, z_pin + 1.0, 0.0

    def moved(drop):
        return lower_collar(body, z_pin, z_top, drop)

    if _bare_neck(head):
        radius = _xy_radius(head)
        shell = head[radius > 3.2]
        brim = float(np.percentile(shell[:, 2], 5)) if len(shell) else float(np.percentile(head[:, 2], 30))
        # Chin height, ignoring the neck tube that hangs inside the shirt.
        # Kyle's collar sits about 1.6 below his chin; the neck skin still
        # covers that, so the shirt does not pull away from the head.
        front = head[(head[:, 1] < -1.0) & (head[:, 2] > brim)]
        target = float(np.percentile(front[:, 2], 5) - 1.6) if len(front) >= 30 else brim - 0.5

        def wide_top(drop):
            piece = moved(drop)
            wide = piece[_xy_radius(piece) > 4.0]
            return float(wide[:, 2].max()) if len(wide) else float(piece[:, 2].max())

        if wide_top(0.0) <= target:
            return z_pin, z_top, 0.0
        lo, hi = 0.0, 3.5
        for _ in range(14):
            mid = (lo + hi) / 2
            if wide_top(mid) <= target:
                hi = mid
            else:
                lo = mid
        return z_pin, z_top, hi

    if _helmet_pokes(body, head) == 0:
        return z_pin, z_top, 0.0
    lo, hi = 0.0, 3.5
    for _ in range(14):
        mid = (lo + hi) / 2
        if _helmet_pokes(moved(mid), head) == 0:
            hi = mid
        else:
            lo = mid
    return z_pin, z_top, hi


def weld(pos, nrm, uv, weights, tris):
    """Merge vertices with identical position, normal, and UV (Unreal splits them for tangents)."""
    key = np.hstack([np.round(pos, 4), np.round(nrm, 3), np.round(uv, 5)])
    _u, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    return pos[first], nrm[first], uv[first], [weights[i] for i in first], inverse[tris]


def fix_winding(pos, nrm, tris):
    """Stock JK2 models wind triangles against their vertex normals."""
    if len(tris) == 0:
        return tris
    face = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    dots = np.einsum("ij,ij->i", face, nrm[tris[:, 0]] + nrm[tris[:, 1]] + nrm[tris[:, 2]])
    if np.mean(dots > 0) > 0.5:
        tris = tris[:, [0, 2, 1]]
    return tris
