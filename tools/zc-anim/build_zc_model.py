"""Build a Zero Company character as a JK2 player model on the hybrid skeleton (native skinning).

    python tools/zc-anim/build_zc_model.py <character>|--all [--name <model>] [--install]

<character> is a tools/zc-port/characters/<character>.json config; the extract, export and textures
stages of tools/zc-port/zcp_port.py are run first when their outputs are missing. Unlike
zcp_port.py build, the mesh is not re-posed onto JK2's skeleton: vertices keep their Zero Company
bind pose (scaled and mirrored into JK2 space) and their own skin weights, bound to
the hybrid models/players/_humanoid/_humanoid.gla (build_zc_humanoid.py). Differences from that build:

- Weights: each mesh bone maps to the hybrid bone of the same Zero Company name; bones the hybrid
  does not carry (corrective and armour-pad helpers, the face rig) fold onto their nearest
  ancestor that it does. The 4 strongest influences are kept.
- Bind: vertices stay where they are in Zero Company. Only a part mesh whose whole reference pose
  is offset from the skeleton's is moved, rigidly as one piece (see bone_binding).
- Bolt tags (*r_hand, *l_hand, ...) are the stock model's tag triangles, moved rigidly with the
  hybrid bone that carries their JK2 bone.
- No collar settle or limb stretching: nothing is re-proportioned.
The model keeps the character's own name (models/players/<character>), so in the mod folder it
replaces an earlier zc-port build of the same character in base/. That matters: the zc-port build
squeezes the mesh to JK2's proportions (shorter neck, longer torso), and on the Zero Company
skeleton it would be stretched back with a long, torn neck. rerig_jk2_models.py therefore skips
every model that has a character config here. The build prints how far any vertex was moved from
its Zero Company position (the bind-pose fidelity): the model is the Zero Company mesh as shipped.
The pk3 goes to out/models/ and, with --install, to <GameData>/<fs_game>/ (default zcmv).
"""
import argparse
import json
import re
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "zc-port"))
import jk2paths  # noqa: E402
import zca_hybrid  # noqa: E402
import zcp_port  # noqa: E402
from zcp_common import char_dir, load_config  # noqa: E402
from zcp_glm import MAX_SKIN_SURFACES, plan_surfaces, stock_tags, surface_record, write_glm  # noqa: E402
from zcp_mesh import read_mesh, section_map_per_vertex, world_pose  # noqa: E402
from zcp_retarget import fix_winding, weld  # noqa: E402

OUT = jk2paths.out("zc-anim") / "models"
GLA_NAME = b"models/players/_humanoid/_zchumanoid"     # beside the stock skeleton: tools/mods/build_skeletons.py
BIND_TOLERANCE = 0.02       # JK units; below this a mesh bone's bind counts as the skeleton's


CORE_BONE = re.compile(r"^(root|pelvis|spine_0\d|neck_0\d|head|clavicle_[lr]|upperarm_[lr]|lowerarm_[lr]|hand_[lr]|"
                       r"(thumb|index|middle|ring|pinky)_0\d_[lr]|thigh_[lr]|calf_[lr]|foot_[lr]|ball_[lr])$", re.I)


def bone_binding(mesh, hybrid, anchors=("root", "pelvis"), per_bone=False):
    """Per mesh bone: hybrid bone index, and the re-bind matrix (None when the mesh is left as it is).

    A part mesh whose whole reference pose is offset from the skeleton's (its root differs: a helmet
    built 0.5 cm off) is moved rigidly as one piece, which is what following the body's pose does in
    Zero Company. Differences of single bones are NOT applied: they are helper bones (armour and
    muscle supports) whose reference pose in one mesh can be far from the skeleton's (42 cm on
    Captain Rex's legs), and moving their vertices there would deform a mesh that is whole in Zero
    Company. Left alone, those vertices keep their Zero Company positions in the bind pose and take
    the helper bone's motion as a delta. Returns (targets, rebinds, largest single-bone difference).

    anchors: the bone the rigid move is worked out from. A head made for another body (Tel'rea's, on
    the short female body, a head lower) is anchored on "head": moved as one piece onto ours.

    per_bone: a part made for another body (the female body's outfits) is fitted to ours bone by bone:
    every vertex moves with its core bones (spine, limbs, fingers, neck, head) from their pose in that
    body to ours, so the female torso meets our necks and heads and its limbs our joints. Helper bones
    take their nearest core ancestor's move (their own poses can be far off, as above)."""
    names = [b[0] for b in mesh["bones"]]
    parents = [b[1] for b in mesh["bones"]]
    world = world_pose(mesh["bones"])
    index = {n: i for i, n in enumerate(hybrid.zc_names) if n}
    whole = None
    for anchor in anchors:
        if anchor in names and anchor in index:
            fix = hybrid.zc_bind[index[anchor]] @ np.linalg.inv(hybrid.convert(world[names.index(anchor)]))
            if max(np.abs(fix[:3, 3]).max(), np.abs(fix[:3, :3] - np.eye(3)).max() * 20) > BIND_TOLERANCE:
                whole = fix
            break
    target, worst, fixes = [], 0.0, []
    for i, name in enumerate(names):
        j = i
        while j >= 0 and names[j] not in index:
            j = parents[j]
        h = index[names[j]] if j >= 0 else hybrid.pelvis
        target.append(h)
        if j >= 0:
            own = hybrid.convert(world[j]) if whole is None else whole @ hybrid.convert(world[j])
            fix = hybrid.zc_bind[h] @ np.linalg.inv(own)
            worst = max(worst, np.abs(fix[:3, 3]).max(), np.abs(fix[:3, :3] - np.eye(3)).max() * 20)
        if per_bone:
            c = i
            while c >= 0 and not (CORE_BONE.match(names[c]) and names[c] in index):
                c = parents[c]
            if c < 0:
                fixes.append(whole)
            else:
                own = hybrid.convert(world[c]) if whole is None else whole @ hybrid.convert(world[c])
                core = hybrid.zc_bind[index[names[c]]] @ np.linalg.inv(own)
                fixes.append(core if whole is None else core @ whole)
    return target, fixes if per_bone else [whole] * len(names), worst


def native_lod(lod, hybrid, target, rebind):
    """(pos, nrm, uv, weights[[(hybrid bone, w)]], tris, material per tri) in JK2 space."""
    maps = section_map_per_vertex(lod)
    basis = zca_hybrid.BASIS
    src = (lod["pos"] @ basis.T) * hybrid.scale
    nrm = lod["nrm"] @ basis.T
    pos = src.copy()
    out_nrm = nrm.copy()
    weights = []
    moving = any(r is not None for r in rebind)
    for v in range(len(src)):
        bones, ws, _wide = lod["infl"][v]
        total = float(sum(ws)) or 1.0
        merged = {}
        p = np.zeros(3)
        n = np.zeros(3)
        for b, w in zip(bones, ws):
            if w == 0:
                continue
            zc = maps[v][b]
            w = w / total
            merged[target[zc]] = merged.get(target[zc], 0.0) + w
            if moving:
                r = rebind[zc]
                p += w * (src[v] if r is None else r[:3, :3] @ src[v] + r[:3, 3])
                n += w * (nrm[v] if r is None else r[:3, :3] @ nrm[v])
        if not merged:
            merged = {hybrid.pelvis: 1.0}
        elif moving:
            pos[v], out_nrm[v] = p, n
        ranked = sorted(merged.items(), key=lambda item: -item[1])[:4]
        s = sum(w for _b, w in ranked)
        weights.append([(b, w / s) for b, w in ranked])
    lengths = np.linalg.norm(out_nrm, axis=1, keepdims=True)
    out_nrm = out_nrm / np.where(lengths > 1e-8, lengths, 1.0)
    tris = lod["indices"].reshape(-1, 3)
    mats = np.zeros(len(tris), dtype=np.int64)
    for mat, base_index, ntris, *_rest in lod["sections"]:
        mats[base_index // 3: base_index // 3 + ntris] = mat
    return pos, out_nrm, lod["uv"].copy(), weights, tris, mats


def hybrid_tags(hybrid, source):
    """The stock model's bolt tags, carried onto the hybrid bones."""
    tags, extra = stock_tags(source)
    jk = hybrid.jk
    out = []
    for name, rec in tags:
        pos = np.zeros_like(rec["pos"])
        bones, weights = [], []
        for v, infl in enumerate(rec["weights"]):
            stock_bone = rec["bones"][infl[0][0]]              # tags are rigid: the first influence
            h = hybrid.jk_to_hybrid_bone(jk.bones[stock_bone])
            move = hybrid.base[h] @ np.linalg.inv(jk.base[stock_bone])
            pos[v] = move[:3, :3] @ rec["pos"][v] + move[:3, 3]
            if h not in bones:
                bones.append(h)
            weights.append([(bones.index(h), 1.0)])
        out.append((name, {"pos": pos, "nrm": rec["nrm"], "uv": rec["uv"], "weights": weights,
                           "bones": bones, "tris": rec["tris"]}))
    return out, extra


def build(config, name, hybrid):
    source = config["name"]
    work = char_dir(source)
    manifest = zcp_port.load_manifest(config)
    groups = manifest.get("groups")
    if groups is None:
        raise SystemExit("textures stage has not run")
    model_dir = f"models/players/{name}"
    meshes = {stem: read_mesh(work / "mesh" / f"{stem}.mesh") for stem in manifest["meshes"]}
    bindings = {}
    for stem, mesh in meshes.items():
        target, rebind, worst = bone_binding(mesh, hybrid)
        folded = sum(1 for i, b in enumerate(mesh["bones"]) if hybrid.zc_names[target[i]] != b[0])
        print(f"  {stem}: {len(mesh['bones'])} bones, {folded} folded onto an ancestor,"
              f" {'moved as one piece' if rebind[0] is not None else 'not moved'}"
              f" (largest single-bone bind difference {worst:.3f}, left alone)")
        bindings[stem] = (target, rebind)
    moved = 0.0                                                 # bind-pose fidelity, LOD 0
    for stem, mesh in meshes.items():
        lod = mesh["lods"][0]
        pos = native_lod(lod, hybrid, *bindings[stem])[0]
        moved = max(moved, float(np.abs(pos - (lod["pos"] @ zca_hybrid.BASIS.T) * hybrid.scale).max()))
    print(f"  bind pose: no vertex is more than {moved:.3f} JK units ({moved / hybrid.scale:.2f} cm) from its"
          f" Zero Company position")
    plan = zcp_port.choose_lods(config, manifest)
    attempt = 0
    while True:
        levels = []
        for lods in plan:
            level = {}
            for stem, mesh in meshes.items():
                pos, nrm, uv, weights, tris, mats = native_lod(mesh["lods"][lods[stem]], hybrid, *bindings[stem])
                pos, nrm, uv, weights, tris = weld(pos, nrm, uv, weights, tris)
                tris = fix_winding(pos, nrm, tris)
                slots = manifest["meshes"][stem]["slots"]
                for m in np.unique(mats):
                    material = slots[m] if m < len(slots) else slots[0]
                    if material not in groups:
                        continue
                    group = groups[material]
                    sel = tris[mats == m]
                    if group in level:
                        p0, n0, u0, w0, t0 = level[group]
                        level[group] = (np.vstack([p0, pos]), np.vstack([n0, nrm]), np.vstack([u0, uv]),
                                        w0 + weights, np.vstack([t0, sel + len(p0)]))
                    else:
                        level[group] = (pos, nrm, uv, weights, sel)
            levels.append(level)
        surfaces = []
        for group in groups.values():
            if group not in levels[0]:
                continue
            donor = levels[0][group]
            for level in levels[1:]:
                if group in level:
                    donor = level[group]
                else:
                    level[group] = donor
            per_lod, count = plan_surfaces([lv[group] for lv in levels])
            surfaces.append((group, count, per_lod))
        total = sum(c for _g, c, _p in surfaces)
        print("  surfaces:", {g: c for g, c, _p in surfaces}, "total", total)
        if total <= MAX_SKIN_SURFACES - 1 or "lod_plan" in config:
            break
        attempt += 1
        stems = [s for s in meshes if plan[0][s] < len(meshes[s]["lods"]) - 1]
        if not stems or attempt > 10:
            raise SystemExit(f"{total} surfaces exceeds the {MAX_SKIN_SURFACES} skin limit")
        biggest = max(stems, key=lambda s: len(meshes[s]["lods"][plan[0][s]]["pos"]))
        plan[0][biggest] += 1
    if total > MAX_SKIN_SURFACES:
        raise SystemExit(f"{total} surfaces exceeds the {MAX_SKIN_SURFACES} skin limit")
    lod_verts = [sum(len(np.unique(v[4])) for v in level.values()) for level in levels]
    if lod_verts[min(2, len(levels) - 1)] > zcp_port.TRACE_LOD_VERT_LIMIT:
        print(f"  WARNING: LOD 2 has {lod_verts[-1]} verts; saber traces may overflow the Ghoul2 miniheap")
    tags, extra = hybrid_tags(hybrid, config.get("tags_from", "stormtrooper"))
    names, flags, shaders = [], [], []
    lods = [[] for _ in levels]
    for group, count, per_lod in surfaces:
        for k in range(count):
            surf = f"{group}_{k}"
            names.append(surf)
            flags.append(0)
            shaders.append(f"{model_dir}/{surf}")
            for li, pieces in enumerate(per_lod):
                pos, nrm, uv, weights, tris = levels[li][group]
                lods[li].append(surface_record(pos, nrm, uv, weights, tris[pieces[k]]))
    for tag, rec in tags:
        names.append(tag)
        flags.append(1)
        shaders.append("[nomaterial]")
        for level in lods:
            level.append(rec)
    np.savez_compressed(work / "posed_lod0.npz", **{                 # for zcp_port's stand-in icon render
        f"{g}_{key}": levels[0][g][i] for g in levels[0] for i, key in ((0, "pos"), (1, "nrm"), (2, "uv"), (4, "tris"))
    })
    glm = bytearray(write_glm(model_dir, names, flags, shaders, lods))
    glm[72:136] = GLA_NAME.ljust(64, b"\0")                    # mdxmHeader_t.animName
    struct.pack_into("<i", glm, 140, len(hybrid.names))        # numBones
    shader_text, skin = [], []
    for surf, flag in zip(names, flags):
        if flag:
            continue
        group = surf.rsplit("_", 1)[0]
        shader_text.append(f"{model_dir}/{surf}\n{{\n\t{{\n\t\tmap {model_dir}/{group}\n\t\trgbGen lightingDiffuse\n\t}}\n}}\n")
        skin.append(f"{surf},{model_dir}/{surf}")
    skin_text = "\n".join(skin) + "\n"
    final = work / "final"
    icon = Path(config["icon"]) if config.get("icon") else final / "icon.jpg"
    if not icon.exists():
        zcp_port.stage_preview(config)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"zcm_{name}.pk3"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for folder in ("models/", "models/players/", f"{model_dir}/", "shaders/"):
            z.writestr(zipfile.ZipInfo(folder), b"")
        z.writestr(f"{model_dir}/model.glm", bytes(glm))
        for skin_name in ("default", "red", "blue"):
            z.writestr(f"{model_dir}/model_{skin_name}.skin", skin_text)
        z.writestr(f"shaders/{name}.shader", "\n".join(shader_text))
        for group, _c, _p in surfaces:
            z.write(final / f"{group}.jpg", f"{model_dir}/{group}.jpg")
        for skin_name in ("default", "red", "blue"):
            z.write(icon, f"{model_dir}/icon_{skin_name}.jpg")
        for fname, data in extra.items():
            z.writestr(f"{model_dir}/{fname}", data)
    record = {"model": name, "source": source, "pk3": str(out), "surfaces": len(skin), "tags": len(tags),
              "lod_verts": lod_verts, "bones": len(hybrid.names), "max_vertex_move": moved}
    (OUT / f"{name}.json").write_text(json.dumps(record, indent=1))
    print(f"  wrote {out}: {len(skin)} surfaces + {len(tags)} tags, LOD verts {lod_verts}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("character", nargs="?")
    ap.add_argument("--all", action="store_true", help="every tools/zc-port/characters/*.json")
    ap.add_argument("--name", help="player model folder name (default: the character's name)")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--fs-game", default="zcmv")
    args = ap.parse_args()
    if args.all:
        for path in sorted((HERE.parent / "zc-port" / "characters").glob("*.json")):
            subprocess.run([sys.executable, __file__, path.stem] + (["--install", "--fs-game", args.fs_game]
                                                                    if args.install else []), check=True)
        return
    if not args.character:
        ap.error("give a character or --all")
    config = load_config(args.character)
    name = args.name or config["name"]
    manifest = zcp_port.manifest_path(config)
    if not manifest.exists() or "groups" not in json.loads(manifest.read_text()):
        subprocess.run([sys.executable, str(HERE.parent / "zc-port" / "zcp_port.py"), args.character,
                        "extract", "export", "textures"], check=True)
    print(f"{config['name']} -> models/players/{name} on the hybrid skeleton")
    pk3 = build(config, name, zca_hybrid.load())
    if args.install:
        dest = jk2paths.GAMEDATA / args.fs_game / pk3.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pk3, dest)
        print("  installed", dest)


if __name__ == "__main__":
    main()
