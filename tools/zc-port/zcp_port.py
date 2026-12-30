"""Port a Zero Company character into JK2 multiplayer as a selectable player model.

    python tools/zc-port/zcp_port.py <character> [stage ...]

<character> is tools/zc-port/characters/<character>.json (or a path to one).
Stages run in order; default is all of: extract export textures build preview.
"""
import json
import math
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zcp_common import (  # noqa: E402
    EXPORTER, FLAT_COLOURS, ROOT, Paks, char_dir, imported_packages, load_config, material_params, names_of, pk3_for,
    resolve_import, texture_role,
)
from zcp_glm import MAX_SKIN_SURFACES, plan_surfaces, stock_tags, surface_record, write_glm  # noqa: E402
from zcp_mesh import load_jk_skeleton, read_mesh  # noqa: E402
from zcp_retarget import build_pose, collar_settle, fix_winding, lower_collar, pose_lod, skeleton_scale, weld  # noqa: E402
from zcp_textures import composite, decode_texture  # noqa: E402

STAGES = ("extract", "export", "textures", "build", "preview")
LOD0_VERT_BUDGET = 38000
SURFACE_BUDGET = MAX_SKIN_SURFACES - 2
# Ghoul2 traces (saber hits) transform LOD 2 into a 256 KB miniheap at 20 bytes/vertex.
TRACE_LOD_VERT_LIMIT = 12500


def basename(package):
    return package.rsplit("/", 1)[-1]


def short_group(material, taken):
    """MI_CaptainRex_LEGS_ADD -> captainrex_legs_add (texture and surface name stem)."""
    stem = material[3:] if material.upper().startswith("MI_") else material
    group = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in stem.lower()) or "mat"
    candidate, n = group, 2
    while candidate in taken:
        candidate, n = f"{group}{n}", n + 1
    return candidate


def manifest_path(config):
    return char_dir(config["name"]) / "manifest.json"


def load_manifest(config):
    path = manifest_path(config)
    if not path.exists():
        raise SystemExit("run the extract stage first")
    return json.loads(path.read_text())


# ---------------------------------------------------------------- extract

def stage_extract(config, textures=True):
    """The meshes and materials, and what they use. textures: their textures too (else only named in the
    manifest: fetch_textures brings them when they are needed)."""
    work = char_dir(config["name"])
    raw = work / "raw"
    paks = Paks()
    wanted = {}                                                 # textures left for later: name -> package
    manifest = {"meshes": {}, "materials": {}}

    def material(package, depth=0):
        name = basename(package)
        if name in manifest["materials"] or depth > 6:
            return
        path = paks.extract(package, raw)
        data = path.read_bytes()
        scalars, vectors = material_params(data)
        maps, parent = {}, None
        for imp in imported_packages(data):
            leaf = basename(imp)
            if leaf.startswith("T_"):
                role = texture_role(leaf)
                if role and role not in maps:
                    if textures:
                        paks.extract(imp, raw)
                    else:
                        wanted[leaf] = imp
                    maps[role] = leaf
            elif leaf.startswith("MI_"):
                parent = leaf
                material(imp, depth + 1)
        if parent:
            inherited = manifest["materials"][parent]
            maps = {**inherited["textures"], **maps}
            scalars = {**inherited["scalars"], **scalars}
            vectors = {**inherited["vectors"], **vectors}
        manifest["materials"][name] = {"textures": maps, "scalars": scalars, "vectors": vectors, "parent": parent}
        print(f"  {name}: textures {maps}" + (f" (parent {parent})" if parent else ""))

    for mesh in config["meshes"]:
        path = paks.extract(mesh, raw)
        data = path.read_bytes()
        mats = [p for p in imported_packages(data) if basename(p).startswith("MI_")]
        # Slots whose material is assigned at runtime keep only the slot name (e.g. MI_Gra001_PACK1).
        for slot in names_of(data):
            if slot.startswith("MI_") and slot not in [basename(m) for m in mats]:
                try:
                    paks.lookup(slot)
                except SystemExit:
                    continue
                mats.append(slot)
        manifest["meshes"][path.stem] = {"uasset": str(path.relative_to(work))}
        print(f"{path.stem}: materials {[basename(m) for m in mats]}")
        for m in mats:
            material(m)
    if wanted:
        manifest["wanted"] = wanted
    manifest_path(config).write_text(json.dumps(manifest, indent=1))


def fetch_textures(config):
    """The textures stage_extract left out (textures=False)."""
    raw, paks = char_dir(config["name"]) / "raw", Paks()
    for package in load_manifest(config).get("wanted", {}).values():
        paks.extract(package, raw)


# ---------------------------------------------------------------- export

def stage_export(config):
    work = char_dir(config["name"])
    manifest = load_manifest(config)
    inputs = [str(work / info["uasset"]) for info in manifest["meshes"].values()]
    built = os.environ.get("JK2MODS_MESH_EXPORTER")
    cmd = [built] if built else ["dotnet", "run", "--project", str(EXPORTER), "--"]
    cmd += [str(work / "mesh"), *inputs]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    lines = [l for l in result.stdout.splitlines() if not l.startswith(("FAssetArchive", "  SK_"))]
    print("\n".join(lines))
    if result.returncode:
        print(result.stderr[-2000:])
        raise SystemExit("export failed")
    for stem, info in manifest["meshes"].items():
        mesh = read_mesh(work / "mesh" / f"{stem}.mesh")
        data = (work / info["uasset"]).read_bytes()
        info["slots"] = [basename(resolve_import(data, imp) or name) for name, imp in mesh["slots"]]
        info["lod_verts"] = [
            len(np.unique(np.hstack([np.round(l["pos"], 4), np.round(l["nrm"], 3), np.round(l["uv"], 5)]), axis=0))
            for l in mesh["lods"]
        ]
    manifest_path(config).write_text(json.dumps(manifest, indent=1))


# ---------------------------------------------------------------- textures

def flat_colour(info):
    """The colour (linear) of a material without a base colour texture: its own colour parameter (a
    plain colour material's Color, glass's Base Color); glass and liquids, which Unreal draws see-
    through over what is behind them, as dark glass in their transmittance or scattering colour (they
    are opaque here: a visor in the default mid grey read as a white patch on the helmet); else
    mid grey, as before (teeth)."""
    vectors = info.get("vectors", {})
    glass = [vectors[name] for name in ("Base Color", "Transmittance Color", "Scattering", "Fresnel Color", "Absorption")
             if name in vectors and max(vectors[name][:3]) > 0]
    if glass and any(name in vectors for name in ("Transmittance Color", "Fresnel Color", "Scattering", "Absorption")):
        # (its Base Color too: the Umbaran visor's is a bright sky blue, which opaque was an egg over the face)
        peak = max(glass[0][:3])
        return [0.02 + 0.06 * min(max(c / peak, 0.0), 1.0) for c in glass[0][:3]]
    for name in ("Color", "Base Color"):
        if name in vectors and max(vectors[name][:3]) > 0:
            return [min(max(c, 0.0), 1.0) for c in vectors[name][:3]]
    return [0.5, 0.5, 0.5]


def refresh_materials(config):
    """Read every material's parameters again from the extracted assets (after a change to the reader),
    without extracting or exporting anything; returns the materials whose values changed."""
    work = char_dir(config["name"])
    manifest = load_manifest(config)
    changed, done = [], set()

    def refresh(name):
        if name in done or name not in manifest["materials"]:
            return
        done.add(name)
        info = manifest["materials"][name]
        if info.get("parent"):
            refresh(info["parent"])
        path = work / "raw" / f"{name}.uasset"
        if not path.exists():
            return
        scalars, vectors = material_params(path.read_bytes())
        inherited = manifest["materials"].get(info.get("parent") or "", {})
        scalars = {**inherited.get("scalars", {}), **scalars}
        vectors = {**inherited.get("vectors", {}), **vectors}
        def baked(values):                      # what the textures are baked from: the tint colours
            return {k: v for k, v in values.items() if k.startswith("Color") or k in FLAT_COLOURS}
        if baked(scalars) != baked(info["scalars"]) or baked(vectors) != baked(info["vectors"]):
            changed.append(name)
        if scalars != info["scalars"] or vectors != info["vectors"]:
            info["scalars"], info["vectors"] = scalars, vectors

    before = json.dumps(manifest["materials"], sort_keys=True)
    for name in list(manifest["materials"]):
        refresh(name)
    if json.dumps(manifest["materials"], sort_keys=True) != before:
        manifest_path(config).write_text(json.dumps(manifest, indent=1))
    return changed

def material_groups(config, manifest):
    """{material: group} of the materials the meshes wear: a group is a texture's and a surface's name."""
    used = dict.fromkeys(slot for info in manifest["meshes"].values() for slot in info.get("slots", []))
    groups = {}
    for mat in used:
        if mat in set(config.get("skip_materials", [])):
            continue
        if mat not in manifest["materials"] and not config.get("keep_unresolved"):
            # Not cooked into the game (e.g. Rex's pack slot MI_Gra001_PACK1): nothing renders it there either.
            print(f"{mat}: material not found in the paks; skipping its sections (keep_unresolved to keep them flat)")
            continue
        groups[mat] = short_group(mat, set(groups.values()))
    return groups


def stage_groups(config):
    """The manifest's groups without baking a texture: what another kit's parts need to know of this one."""
    manifest = load_manifest(config)
    manifest["groups"] = material_groups(config, manifest)
    manifest_path(config).write_text(json.dumps(manifest, indent=1))


def stage_textures(config):
    work = char_dir(config["name"])
    manifest = load_manifest(config)
    png = work / "png"
    final = work / "final"
    png.mkdir(exist_ok=True)
    final.mkdir(exist_ok=True)
    for stale in final.glob("*"):
        if stale.name != "icon.jpg":
            stale.unlink()
    groups = material_groups(config, manifest)
    sizes = config.get("texture_sizes", {})
    # textures deleted once the kit is built (zc_parts.tidy) are not worth the time compressing takes
    packed = {"compress_level": 0} if config.get("temporary") else {}
    for mat, group in groups.items():
        info = manifest["materials"].get(mat, {"textures": {}, "scalars": {}, "vectors": {}})
        decoded = {}
        for role in ("D", "TINT", "N"):
            stem = info["textures"].get(role)
            if not stem:
                continue
            out = png / f"{stem}.png"
            if not out.exists():
                image, tinfo = decode_texture(work / "raw" / f"{stem}.uasset")
                Image.fromarray(image, "RGBA").save(out, **packed)
                print(f"  decoded {stem} {tinfo['format']} {tinfo['width']}x{tinfo['height']}"
                      + ("" if tinfo["virtual"] else " (regular)"))
            decoded[role] = out
        override = config.get("colors", {}).get(mat, {})
        colors = []
        for k in range(1, 5):
            key = f"Color 0{k}"
            vec = override.get(key, info["vectors"].get(key))
            intensity = info["scalars"].get(f"{key} Intensity", 1.0)
            colors.append(None if vec is None or intensity == 0 else [c * intensity for c in vec[:3]])
        if "D" not in decoded:
            flat = colors[0] or flat_colour(info)
            size = sizes.get(group, 256)
            rgb = (np.clip(np.array(flat) ** (1 / 2.2), 0, 1) * 255).astype(np.uint8)
            Image.new("RGB", (size, size), tuple(int(c) for c in rgb)).save(final / f"{group}.jpg", quality=92)
            print(f"{mat} -> {group}.jpg flat {flat} (no base color texture)")
            continue
        native = Image.open(decoded["D"]).size[0]
        size = sizes.get(group, min(native, config.get("max_texture_size", 2048)))
        image = composite(decoded["D"], decoded.get("TINT"), decoded.get("N"), colors, size)
        image.save(final / f"{group}.jpg", quality=92)
        if not config.get("temporary"):
            image.resize((512, 512), Image.LANCZOS).save(final / f"{group}_preview.png")
        print(f"{mat} -> {group}.jpg {size} colors {[None if c is None else [round(x, 3) for x in c] for c in colors]}")
    manifest["groups"] = groups
    manifest_path(config).write_text(json.dumps(manifest, indent=1))


# ---------------------------------------------------------------- build

def choose_lods(config, manifest):
    """Per mesh, Unreal LOD index for Ghoul2 LOD 0/1/2."""
    if "lod_plan" in config:
        return config["lod_plan"]
    meshes = {stem: info["lod_verts"] for stem, info in manifest["meshes"].items()}
    last = {stem: len(v) - 1 for stem, v in meshes.items()}
    lod0 = {stem: 0 for stem in meshes}
    keep = config.get("keep_lod0", ["HELM"])

    def estimate():
        verts = sum(meshes[s][lod0[s]] for s in meshes)
        surfaces = sum(math.ceil(meshes[s][lod0[s]] * 1.12 / 990) + len(manifest["meshes"][s]["slots"]) - 1 for s in meshes)
        return verts, surfaces

    while True:
        verts, surfaces = estimate()
        if verts <= LOD0_VERT_BUDGET and surfaces <= SURFACE_BUDGET:
            break
        candidates = [s for s in meshes if lod0[s] < last[s] and not any(k in s for k in keep)] or \
                     [s for s in meshes if lod0[s] < last[s]]
        if not candidates:
            raise SystemExit("cannot fit the surface budget even at the lowest LODs")
        biggest = max(candidates, key=lambda s: meshes[s][lod0[s]])
        lod0[biggest] += 1
    lod1 = {s: min(max(lod0[s] + 1, 2), last[s]) for s in meshes}
    lod2 = {s: last[s] for s in meshes}
    return [lod0, lod1, lod2]


def mesh_part(stem):
    """Which body region a Zero Company mesh stem belongs to."""
    name = stem.upper()
    if "TORS" in name:
        return "torso"
    if "ARMS" in name:
        return "arms"
    if "PACK" in name:
        return "pack"
    if "LEGS" in name or "BOOT" in name:
        return "legs"
    if "HELM" in name or "HEAD" in name:
        return "head"
    return ""


def _cat(chunks):
    chunks = [c for c in chunks if len(c)]
    return np.vstack(chunks) if chunks else np.zeros((0, 3))


def stage_build(config):
    name = config["name"]
    work = char_dir(name)
    manifest = load_manifest(config)
    groups = manifest.get("groups")
    if groups is None:
        raise SystemExit("run the textures stage first")
    model_dir = f"models/players/{name}"
    jk_bones = load_jk_skeleton()
    meshes = {stem: read_mesh(work / "mesh" / f"{stem}.mesh") for stem in manifest["meshes"]}
    reference = config.get("reference") or max(meshes, key=lambda s: len(meshes[s]["bones"]))
    scale = skeleton_scale(meshes[reference]["bones"], jk_bones)
    # Part meshes often carry a reduced skeleton (arms without neck, boots with
    # legs only); pose the full reference skeleton once and map bones by name so
    # every part moves identically.
    ref_bones = meshes[reference]["bones"]
    ref_rot, ref_trans, ref_wb, report = build_pose(ref_bones, jk_bones, scale, config.get("retarget"))
    ref_index = {b[0]: i for i, b in enumerate(ref_bones)}
    print(f"pose from {reference}: scale {scale:.4f} stretch {report}")
    poses = {}
    for stem, mesh in meshes.items():
        key = tuple(b[0] for b in mesh["bones"])
        if key in poses:
            continue
        own = None
        rot, trans, wb = [], [], []
        for i, bone in enumerate(mesh["bones"]):
            j = ref_index.get(bone[0])
            if j is None:
                own = own or build_pose(mesh["bones"], jk_bones, scale, config.get("retarget"))
                rot.append(own[0][i]), trans.append(own[1][i]), wb.append(own[2][i])
            else:
                rot.append(ref_rot[j]), trans.append(ref_trans[j]), wb.append(ref_wb[j])
        poses[key] = (np.array(rot), np.array(trans), wb, None)
        if own:
            print(f"  {stem}: {sum(1 for b in mesh['bones'] if b[0] not in ref_index)} bones not in {reference}")
    plan = choose_lods(config, manifest)
    attempt = 0
    while True:
        print("LOD plan:", [{s.split("_")[-1]: lods[s] for s in lods} for lods in plan])
        # levels[g2 lod][group] = (pos, nrm, uv, weights, tris)
        levels = []
        collar = None
        for lods in plan:
            level = {}
            posed = []
            gathered = {"torso": [], "legs": [], "head": [], "pack": []}
            for stem, mesh in meshes.items():
                rot, trans, weight_bone, _r = poses[tuple(b[0] for b in mesh["bones"])]
                pos, nrm, uv, weights, tris, mats = pose_lod(mesh["lods"][lods[stem]], scale, rot, trans, weight_bone)
                part = mesh_part(stem)
                posed.append((part, pos, nrm, uv, weights, tris, mats, stem))
                if part in gathered:
                    gathered[part].append(pos)
            if collar is None:
                # One drop for every LOD, measured on the mesh the player sees up close.
                collar = collar_settle(_cat(gathered["torso"]), _cat(gathered["legs"]),
                                       _cat(gathered["head"]), _cat(gathered["pack"]))
                print(f"collar pin {collar[0]:.2f} top {collar[1]:.2f} drop {collar[2]:.2f}")
            for part, pos, nrm, uv, weights, tris, mats, stem in posed:
                if part in ("torso", "arms", "pack"):
                    pos = lower_collar(pos, *collar)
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
                        # Same material on two meshes: concatenate vertex streams.
                        p0, n0, u0, w0, t0 = level[group]
                        level[group] = (np.vstack([p0, pos]), np.vstack([n0, nrm]), np.vstack([u0, uv]),
                                        w0 + weights, np.vstack([t0, sel + len(p0)]))
                    else:
                        level[group] = (pos, nrm, uv, weights, sel)
            levels.append(level)
        surfaces = []
        for group in groups.values():
            # A coarse Unreal LOD can drop a section, such as the holster stock.
            # Ghoul2 needs that surface on every LOD, so reuse the last mesh that had it.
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
        print("surfaces:", {g: c for g, c, _p in surfaces}, "total", total)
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
    for i, level in enumerate(levels):
        print(f"G2 LOD {i}: verts {lod_verts[i]} tris {sum(len(v[4]) for v in level.values())}")
    trace_verts = lod_verts[min(2, len(levels) - 1)]
    if trace_verts > TRACE_LOD_VERT_LIMIT:
        print(f"WARNING: LOD 2 has {trace_verts} verts; saber traces may overflow the Ghoul2 miniheap")
    tags, extra = stock_tags(config.get("tags_from", "stormtrooper"))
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
    glm = write_glm(model_dir, names, flags, shaders, lods)
    np.savez_compressed(work / "posed_lod0.npz", **{
        f"{g}_{key}": levels[0][g][i] for g in levels[0] for i, key in ((0, "pos"), (1, "nrm"), (2, "uv"), (4, "tris"))
    })
    shader_text, skin = [], []
    for surf, flag in zip(names, flags):
        if flag:
            continue
        group = surf.rsplit("_", 1)[0]
        shader_text.append(f"{model_dir}/{surf}\n{{\n\t{{\n\t\tmap {model_dir}/{group}\n\t\trgbGen lightingDiffuse\n\t}}\n}}\n")
        skin.append(f"{surf},{model_dir}/{surf}")
    skin_text = "\n".join(skin) + "\n"
    out = pk3_for(name, create=True)
    final = work / "final"
    icon = Path(config["icon"]) if config.get("icon") else final / "icon.jpg"
    if not icon.exists():
        stage_preview(config)  # rendered stand-in; zcp_test.py <name> icon replaces it with an in-game crop
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        # The UI finds player folders through explicit directory entries.
        for folder in ("models/", "models/players/", f"{model_dir}/", "shaders/"):
            z.writestr(zipfile.ZipInfo(folder), b"")
        z.writestr(f"{model_dir}/model.glm", glm)
        for skin_name in ("default", "red", "blue"):
            z.writestr(f"{model_dir}/model_{skin_name}.skin", skin_text)
        z.writestr(f"shaders/{name}.shader", "\n".join(shader_text))
        for group, _c, _p in surfaces:
            z.write(final / f"{group}.jpg", f"{model_dir}/{group}.jpg")
        # Team games only list skins that have their own red/blue icon.
        for skin_name in ("default", "red", "blue"):
            z.write(icon, f"{model_dir}/icon_{skin_name}.jpg")
        for fname, data in extra.items():
            z.writestr(f"{model_dir}/{fname}", data)
    manifest["build"] = {"pk3": str(out), "surfaces": len(skin), "tags": len(tags), "lod_plan": plan,
                         "lod_verts": lod_verts}
    manifest_path(config).write_text(json.dumps(manifest, indent=1))
    print("wrote", out, "glm", len(glm), "surfaces", len(skin), "+", len(tags), "tags")


# ---------------------------------------------------------------- preview / icon

def render(work, groups, view, size=900, joints=True):
    data = np.load(work / "posed_lod0.npz")
    final = work / "final"
    textures = {g: np.asarray(Image.open(final / f"{g}.jpg").convert("RGB")) for g in groups if f"{g}_pos" in data}
    angle = {"front": 0.0, "side": 90.0, "back": 180.0, "three": 35.0}[view]
    a = np.radians(angle)
    # Camera looks along +Y at the model (the model faces -Y), rotated about Z.
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    light = np.array([0.4, -0.7, 0.6])
    light /= np.linalg.norm(light)
    polys = []
    for g, tex in textures.items():
        pos = data[f"{g}_pos"] @ rot.T
        nrm = data[f"{g}_nrm"] @ rot.T
        uv = data[f"{g}_uv"]
        tris = data[f"{g}_tris"]
        h, w = tex.shape[:2]
        n = nrm[tris].mean(axis=1)
        c = uv[tris].mean(axis=1)
        xs = np.clip((c[:, 0] % 1.0 * w).astype(int), 0, w - 1)
        ys = np.clip((c[:, 1] % 1.0 * h).astype(int), 0, h - 1)
        shade = 0.35 + 0.65 * np.clip((n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)) @ light, 0, None)
        colors = np.minimum(255, tex[ys, xs] * shade[:, None]).astype(int)
        depth = pos[tris][:, :, 1].mean(axis=1)
        for t in np.nonzero(n[:, 1] <= 0.2)[0]:
            polys.append((depth[t], pos[tris[t]][:, [0, 2]], tuple(colors[t])))
    polys.sort(key=lambda item: -item[0])
    from PIL import ImageDraw
    image = Image.new("RGB", (size, size), (40, 44, 52))
    draw = ImageDraw.Draw(image)
    scale = size / 75.0

    def project(xz):
        return [(size / 2 + x * scale, size - 20 - z * scale) for x, z in xz]

    for _d, xz, color in polys:
        draw.polygon(project(xz), fill=color)
    if joints:
        for _name, _parent, world in load_jk_skeleton():
            q = rot @ world[:3, 3]
            (x, y), = project([(q[0], q[2])])
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=(255, 40, 40))
    return image, project


def stage_preview(config):
    work = char_dir(config["name"])
    manifest = load_manifest(config)
    groups = list(manifest["groups"].values())
    sheet = Image.new("RGB", (900 * 4, 900))
    for i, view in enumerate(("front", "side", "back", "three")):
        image, _p = render(work, groups, view)
        sheet.paste(image, (900 * i, 0))
    sheet.save(work / "preview.png")
    # Icon: 3/4 view, head and shoulders, 256x256 like the stock icons.
    big, project = render(work, groups, "three", size=1800, joints=False)
    jk = {n: w[:3, 3] for n, _p, w in load_jk_skeleton()}
    a = np.radians(35.0)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    head = rot @ jk["cranium"]
    (cx, cy), = project([(head[0], head[2] - 3.0)])
    half = 1800 / 75.0 * 11.0
    icon = big.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))).resize((256, 256), Image.LANCZOS)
    icon.save(work / "final" / "icon.jpg", quality=92)
    print("wrote", work / "preview.png", "and", work / "final" / "icon.jpg")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    config = load_config(sys.argv[1])
    stages = sys.argv[2:] or list(STAGES)
    for stage in stages:
        if stage not in STAGES:
            raise SystemExit(f"unknown stage {stage}; choose from {STAGES}")
        print(f"== {stage} ({config['name']})")
        globals()[f"stage_{stage}"](config)


if __name__ == "__main__":
    main()
