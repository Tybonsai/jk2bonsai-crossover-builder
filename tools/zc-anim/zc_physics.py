"""Cloth and hair physics for the character creator's parts, from Zero Company's own.

    python tools/zc-anim/zc_physics.py survey                  # which parts have physics, and what kind
    python tools/zc-anim/zc_physics.py show <id>               # one part's system: particles, colliders
    python tools/zc-anim/zc_physics.py apply [--only <id,...>] [--jobs <n>] # add the systems to the built parts (out/parts)

Zero Company moves cloth and hair two ways, and a part has physics here exactly when it has it there:

* Bone chains (Unreal's RigidBody animation node). A ponytail, a braid, a lekku is a chain of bones
  of the mesh's own (ponytail_01..03, Lekku_01_l..08_l) that the hybrid skeleton does not have. The
  part's post-process animation blueprint (ABP_*_PostProcess, ANIM_*_PostProcess) runs a RigidBody
  node over the physics asset it names (OverridePhysicsAsset; or the mesh's own): the asset's bodies
  on those bones are simulated, its bodies on skeleton bones (head, neck, spine, upper arms) are
  kinematic and the chain collides with them. Without physics their vertices fold onto the nearest
  skeleton bone (build_zc_model.native_lod) and move rigidly with the head.
* Chaos cloth. The mesh carries a clothing asset (<name>_Clothing): a simulation mesh, coarser than
  the render mesh, with a painted MaxDistance map (how far each point may move from where skinning
  puts it; 0 pins it) and its config (ChaosClothConfig: Unreal's defaults in every part but Hawks'
  jacket, whose settings are not read). The render vertices follow the simulation mesh. The physics
  asset's bodies (pelvis, thighs, spine) are what it collides with. Chaos' long range attachments
  (tethers, on by default) keep each free point within its rest distance, along the cloth, of the
  nearest pinned one: they hold the shape where the max distance does not (100 cm all over Hawks'
  jacket; without them it fell away from the body, 33 units in game).

Both become one particle system per part (the layout is in src/renderer/tr_clothphys.cpp), written into the
part's model: each surface of the .glm whose vertices move with it gets, after its texture
coordinates and inside its size, a block with the system and per vertex up to four (output, weight)
pairs. The engine (src/renderer/tr_clothphys.cpp) skins every vertex as before and, with r_clothPhysics 1,
adds the weighted difference between each output's simulated and animated transform. A chain's
outputs are its bones (a joint particle and the particle it aims at); cloth's are its particles
(a translation). With r_clothPhysics 0 nothing is added: the part is drawn exactly as without it. The
join of a created character copies surfaces whole (char_composite.cpp), so the blocks come along.

Bodies' shapes and the constraints' limits are in properties this tool cannot read without type
mappings (unversioned), so colliders are capsules along the body bones with the radii of the average
male body (COLLIDER), a chain link may turn CHAIN["cone"] degrees from its animated direction, and
the RigidBody nodes' settings (simulation space, velocity scales) are taken as CHAIN's.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jk2paths  # noqa: E402  (.local: the tools' outputs, mods, deps and the game folder)
import argparse
import json
import re
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "zc-port"))
import build_zc_model as bzm  # noqa: E402
import zca_hybrid  # noqa: E402
from zcp_common import Paks, imported_packages, names_of  # noqa: E402
from zcp_mesh import world_pose  # noqa: E402

PARTS = jk2paths.out("zc-anim") / "parts"
CACHE = jk2paths.out("zc-anim") / "physics"

# physics assets that are the whole body's (ragdoll, facial rig): not a part's own
GENERIC = re.compile(r"/(PHYS_HAA_Male|PHYS_HAAM_01|PHYS_HAAF_01|PA_HAA_Mando_Head_\w+|PHYS_HAAM_HawksB_TORS_unused)$", re.I)
PHYS = re.compile(r"/(PHYS_\w+|\w+_PhysicsAsset|\w+_Physics)$", re.I)
ABP = re.compile(r"/(ABP_\w+|ANIM_\w+_PostProcess|\w+_PPABP|PPABP_\w+)$", re.I)

GRAVITY = 980.665            # cm/s^2
CHAIN = {"damping": 0.08, "inertia": 0.25, "stiffness": 0.02, "thickness": 1.5, "iterations": 4, "cone": 40.0, "turn": 0.25}
# (measured with zc_physics_sim.py: walks, runs, strafes, sharp turns, stops, jumps and saber swings)
# a chain's thickness is its hair's own: the 75th percentile of its vertices' distance from the bones
# they follow (a wavy ponytail 6.8 cm, braids 2 to 3.5; 1.5 cm for all, it went 23 % under the skin)
CHAIN_THICKNESS = 75
CHAIN_THICKNESS_MAX = 7.0    # cm: short curls spread round one short bone measured 14 to 16 and turned over
CHAIN_REACH = 4.0            # cm a chain joint may swing from its animated place, per link from its root
# Chaos cloth's defaults (ChaosClothConfig left as it is in every part): damping 0.01, linear velocity
# scale 0.75 (the share of the character's own motion the cloth feels), collision thickness 1 cm
CLOTH = {"damping": 0.08, "inertia": 0.75, "stiffness": 0.0, "thickness": 12.0, "iterations": 4, "cone": 180.0, "turn": 0.3}
# (calm cloth, from Slg002 E's apron, for every cloth piece: no pull toward the animated shape, damping
# 0.08 of the swing about the body only, a 12 cm margin; with the engine's cloth defaults, relative
# damping, a 150 units a second speed limit, soft corrections, smoothing between steps (tr_clothphys.cpp).
# Measured over the 21 kits' cloth with the game's frames: under the skin, median 11.4 % to 6.8 %, 7 of
# them within 5 % (none before); Hawks' jackets fold without the pull and keep it: physics_settings/)
# stiffness: a pull toward the animated shape each step (Chaos' anim drive; 0 before): Hawks' jacket,
# free to move 100 cm, folded over in 41 % of its triangles in a saber swing, 6 % with it. turn: the
# share of the model's own turn the cloth feels (its travel is still felt by `inertia`): the legs turn
# 45 degrees in one frame onto a diagonal, and at 0.75 a coat swung round and folded (10 %; 5 % at 0.3)
# colliders: a tapered capsule from the bone's joint (radius at the joint, cm) to its child's (radius
# there); the head a sphere above its joint. Fitted to the bare body (Hum_B00 torso, arms, legs, boots,
# Human 00's head): the median distance of the skin following each bone (its twist bones with it)
# from the bone, near either end (zc_physics_sim.py fit). The guesses before were 1 to 4 cm inside the
# skin at the chest, the collarbones and the thighs' tops, so cloth lay on capsules under the skin.
# The chest's and collarbones' capsules narrow to the neck's size toward it: their skin is the
# shoulders', beside it, and a fat capsule there pushed hair off the nape.
COLLIDER = {"pelvis": (13.1, 14.5, "spine_01"), "spine_01": (10.2, 12.3, "spine_02"),
            "spine_02": (13.9, 15.6, "spine_03"), "spine_03": (14.5, 13.3, "spine_04"),
            "spine_04": (13.3, 13.3, "spine_05"), "spine_05": (15.0, 7.0, "neck_01"),
            "neck_01": (6.3, 6.0, "neck_02"), "neck_02": (6.0, 6.0, "head"), "head": (8.5, 8.5, None),
            "clavicle_l": (7.0, 8.0, "upperarm_l"), "clavicle_r": (7.0, 8.0, "upperarm_r"),
            "upperarm_l": (6.3, 6.0, "lowerarm_l"), "upperarm_r": (6.3, 6.0, "lowerarm_r"),
            "lowerarm_l": (4.4, 4.0, "hand_l"), "lowerarm_r": (4.4, 4.0, "hand_r"),
            "thigh_l": (9.3, 7.1, "calf_l"), "thigh_r": (9.3, 7.1, "calf_r"),
            "calf_l": (5.4, 3.8, "foot_l"), "calf_r": (5.4, 3.8, "foot_r")}
HEAD_SPHERE_UP = 9.0         # cm above the head joint: the middle of the skull
# the body a slot's cloth or hair can reach, collided with whatever bones the part's own mesh has (a coat's
# mesh has no calves, but its tails swing past them; a ponytail's none of the back it hangs down)
_SPINE = ["pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05"]
_ARMS = ["clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r"]
_LEGS = ["thigh_l", "thigh_r", "calf_l", "calf_r"]
_HEAD = ["head", "neck_01", "neck_02", "spine_03", "spine_04", "spine_05"] + _ARMS
REGION = {"tors": _SPINE + _ARMS + _LEGS, "pack": _SPINE + _ARMS + _LEGS, "legs": ["pelvis"] + _LEGS,
          "boot": _LEGS, "arms": _ARMS + ["lowerarm_l", "lowerarm_r", "spine_04", "spine_05"],
          "hair": _HEAD, "feat": _HEAD, "helm": _HEAD, "head": _HEAD, "beard": ["head", "neck_01", "neck_02", "spine_05"] + _ARMS}
# backstop (Chaos cloth's): a free particle may go no further than this (cm) under its animated place,
# along its outward normal there. The outfit as animated lies outside the body, so this keeps cloth and
# hair off the body wherever the body is under them, whatever the capsules make of it
BACKSTOP = 1.0
# where clipping persists, a part's particles may go less far from their animated places: per kit and slot
# ("<kit>/<slot>": {"reach": share of the max distance kept}), chosen by zc_physics_sim.py tune
TUNE_FILE = HERE / "physics_tune.json"


def tune_of(part):
    if not hasattr(tune_of, "table"):
        tune_of.table = json.loads(TUNE_FILE.read_text()) if TUNE_FILE.exists() else {}
    return tune_of.table.get(f"{part.get('kit')}/{part['slot']}", {})
# a part whose physics asset is the whole body's (Bob Straight, Visser's coat): the bodies its slot meets
DEFAULT_BODIES = {"hair": ["head", "neck_01", "spine_05"], "feat": ["head", "neck_01", "spine_05"],
                  "helm": ["head", "neck_01", "spine_05"], "head": ["head", "neck_01", "spine_05"],
                  "beard": ["head", "neck_01"], "tors": ["pelvis", "spine_01", "spine_02", "spine_03", "thigh_l", "thigh_r"],
                  "legs": ["pelvis", "thigh_l", "thigh_r", "calf_l", "calf_r"], "pack": ["spine_03", "spine_04", "spine_05"]}
MAX_PARTICLES = 2000         # (one clothing export of Slg002 B reads as 9766: not a simulation mesh to run per frame)
CLOTH_REACH = 3.0            # cm: a render vertex this close to the simulation mesh follows it
BEND = 0.35                  # stiffness of the bending links (across two triangles) against the edges' 1


def _paks():
    if not hasattr(_paks, "p"):
        _paks.p = Paks()
    return _paks.p


def _package(path):
    key = path.lower().lstrip("/")
    if key.startswith("game/game/"):
        key = key[len("game/"):]
    try:
        k, entry = _paks().lookup(key)
    except SystemExit:
        return None
    pak, chunk, original = entry[".uasset"]
    return _paks().read(pak, chunk, original + ".uasset")


def _exports(data):
    names = names_of(data)
    (_v, hsize, _n0, _n1, _flags, _cooked, _hashes, _imp, exp, bundles) = struct.unpack_from("<10i", data, 0)
    out = []
    for at in range(exp, bundles, 72):
        off, size = struct.unpack_from("<QQ", data, at)
        name_i, name_n = struct.unpack_from("<II", data, at + 16)
        out.append((names[name_i & 0x3FFFFFFF] + (f"_{name_n - 1}" if name_n else ""), hsize + off, size))
    return out


def sources(mesh_key):
    """(physics asset names, ABP names, clothing exports [(name, bytes)]) of a part's mesh."""
    data = _package(mesh_key)
    if data is None:
        return [], [], []
    imports = imported_packages(data)
    abps = [i for i in imports if ABP.search(i)]
    phys = [i for i in imports if PHYS.search(i) and not GENERIC.search(i)]
    for abp in abps:                                    # the RigidBody node's OverridePhysicsAsset
        sub = _package(abp)
        if sub is not None:
            phys += [i for i in imported_packages(sub) if PHYS.search(i) and not GENERIC.search(i) and i not in phys]
    # a clothing asset is any other sizeable export of the mesh's package (Coi001_TORS_Clothing,
    # Hawks_Jacket_Sim_0): cloth_mesh tells by what is in it
    exports = _exports(data)
    cloth = [(n, data[s:s + z]) for n, s, z in exports[:-1]
             if z > 2000 and not re.match(r"(ChaosCloth\w*Config|AnimCurveMetaData|SkeletalMeshLODSettings)", n)]
    return phys, abps, cloth


def cloth_inertia(mesh_key):
    """The share of the character's own motion its cloth feels: Chaos' LinearVelocityScale, 0.75 unless
    the mesh's ChaosClothConfig sets it. Its properties are unversioned; the only vector of doubles in
    it is that one (three equal values at the end: 0.2625 in Hawks' jacket), so it is read by shape."""
    data = _package(mesh_key)
    if data is None:
        return CLOTH["inertia"]
    for name, start, size in _exports(data):
        if not name.startswith("ChaosClothConfig") or size < 24:
            continue
        blob = data[start:start + size]
        for at in range(size - 24, -1, -1):
            v = struct.unpack_from("<3d", blob, at)
            if v[0] == v[1] == v[2] and 0.0 <= v[0] <= 1.0 and v[0] != 0.0:
                return float(v[0])
    return CLOTH["inertia"]


def body_bones(phys, mesh_names):
    """Bones that have a body in any of the physics assets (the names in their name maps that are bones)."""
    out = []
    for asset in phys:
        data = _package(asset)
        if data is None:
            continue
        for n in names_of(data):
            if n in mesh_names and n not in out:
                out.append(n)
    return out


def cloth_mesh(blob):
    """The first simulation mesh in a Chaos clothing export: (positions (N,3) cm, triangles (T,3), max
    distance (N,) cm). Found by shape: N positions, N unit normals, 3T indices below N, and the weight map
    stored under key 1 (EWeightMapTargetCommon::MaxDistance)."""
    for at in range(0, len(blob) - 8):
        n = struct.unpack_from("<i", blob, at)[0]
        if not 16 <= n <= 30000 or at + 4 + n * 12 > len(blob):
            continue
        normals = np.frombuffer(blob, "<f4", n * 3, at + 4).reshape(n, 3)
        if not np.all(np.isfinite(normals)) or np.abs(normals).max() > 1.01:
            continue
        if np.mean(np.abs(np.linalg.norm(normals, axis=1) - 1) < 1e-3) < 0.98:
            continue
        pos_at = at - 4 - n * 12
        if pos_at < 0 or struct.unpack_from("<i", blob, pos_at)[0] != n:
            continue
        pos = np.frombuffer(blob, "<f4", n * 3, pos_at + 4).reshape(n, 3).astype(np.float64)
        cur = at + 4 + n * 12
        tris = maxd = None
        for k in range(cur, min(len(blob) - 8, cur + 400000)):
            m = struct.unpack_from("<i", blob, k)[0]
            if tris is None and m > 0 and m % 3 == 0 and m != n and k + 4 + 4 * m <= len(blob):
                ii = np.frombuffer(blob, "<u4", m, k + 4)
                if ii.max() < n and len(np.unique(ii)) >= n * 0.9:
                    tris = ii.reshape(-1, 3).astype(np.int64)
                    continue
            if tris is not None and m == n and k >= 6 and struct.unpack_from("<I", blob, k - 6)[0] == 1:
                f = np.frombuffer(blob, "<f4", n, k + 4)
                if np.all(np.isfinite(f)) and f.min() >= -0.01 and f.max() < 1000:      # (painted: -0.0006 occurs)
                    maxd = np.clip(f.astype(np.float64), 0.0, None)
                    break
        if tris is not None and maxd is not None:
            return pos, tris, maxd
    return None


class System:
    """One part's particle system, in JK units and the hybrid's bind space."""

    def __init__(self, kind, key):
        self.kind, self.key = kind, key
        self.bind, self.parent, self.pinned, self.skin, self.maxd = [], [], [], [], []
        self.normal, self.backstop = [], []          # (version 3) per particle, bind space; -1: none
        self.edges, self.outputs, self.colliders, self.tethers = [], [], [], []
        self.params = dict(CHAIN if kind == 1 else CLOTH)

    def particle(self, bind, skin, parent=-1, pinned=False, maxd=1e6):
        self.bind.append(np.asarray(bind, float))
        self.skin.append(skin)
        self.parent.append(parent)
        self.pinned.append(pinned)
        self.maxd.append(maxd)
        self.normal.append(np.zeros(3))
        self.backstop.append(-1.0)
        return len(self.bind) - 1

    def blob(self, scale):
        p = self.params
        out = bytearray(b"CLPS")
        out += struct.pack("<ii", 3, self.kind)
        out += self.key.encode()[:15].ljust(16, b"\0")
        out += struct.pack("<8f", GRAVITY * scale, p["damping"], p["inertia"], p["stiffness"], p["thickness"] * scale,
                           p["iterations"], np.radians(p["cone"]), min(p.get("turn", 1.0), p["inertia"] or 0.0))
        out += struct.pack("<i", len(self.bind))
        for b, par, pin, skin, md, nrm, back in zip(self.bind, self.parent, self.pinned, self.skin, self.maxd,
                                                     self.normal, self.backstop):
            bones = [s[0] for s in skin][:4] + [-1] * (4 - min(4, len(skin)))
            ws = [s[1] for s in skin][:4] + [0.0] * (4 - min(4, len(skin)))
            out += struct.pack("<3fhh4h4ff", *b, par, 1 if pin else 0, *bones, *ws, min(md, 1e6))
            out += struct.pack("<3ff", *nrm, back * scale if back >= 0 else -1.0)      # (version 3)
        out += struct.pack("<i", len(self.edges))
        for a, b, rest, k in self.edges:
            out += struct.pack("<HHff", a, b, rest, k)
        out += struct.pack("<i", len(self.outputs))
        for kind, origin, aim, anchor in self.outputs:
            out += struct.pack("<4h", kind, origin, aim, anchor)
        out += struct.pack("<i", len(self.colliders))
        for bone, a, b, r, rb in self.colliders:
            out += struct.pack("<hh3f3fff", bone, 0, *a, *b, r, rb)             # (version 3: a radius at each end)
        out += struct.pack("<i", len(self.tethers))                 # (version 2)
        for i, a, rest in self.tethers:
            out += struct.pack("<HHf", i, a, rest)
        while len(out) % 4:
            out += b"\0"
        return bytes(out)


def _jk(world_cm, hybrid, rebind):
    """A Zero Company bind matrix (cm) in the hybrid's space, re-bound as its vertices are."""
    m = hybrid.convert(world_cm)
    return m if rebind is None else rebind @ m


def colliders(system, bodies, hybrid):
    """Capsules on the skeleton bones the physics assets have bodies on, along the skeleton's own bind
    pose (a torso's mesh has no leg bones, a head's no arms)."""
    index = {n: i for i, n in enumerate(hybrid.zc_names) if n}
    for name in bodies:
        if name not in COLLIDER or name not in index or any(c[0] == index[name] for c in system.colliders):
            continue
        radius, end_radius, child = COLLIDER[name]
        a = hybrid.zc_bind[index[name]][:3, 3].copy()
        if child and child in index:
            b = hybrid.zc_bind[index[child]][:3, 3].copy()
        elif name == "head":
            a = a + np.array([0.0, 0.0, HEAD_SPHERE_UP * hybrid.scale])
            b = a
        else:
            continue
        system.colliders.append((index[name], a, b, radius * hybrid.scale, end_radius * hybrid.scale))


def nearest_on_colliders(system, p):
    """The point on the nearest collider's axis to p (bind space), or None without colliders."""
    best, at = np.inf, None
    for _bone, a, b, ra, rb in system.colliders:
        ab = b - a
        l2 = float(ab @ ab)
        t = float(np.clip((p - a) @ ab / l2, 0, 1)) if l2 > 1e-9 else 0.0
        q = a + t * ab
        d = float(np.linalg.norm(p - q)) - (ra + (rb - ra) * t)
        if d < best:
            best, at = d, q
    return at


def backstops(system, scale):
    """Each free particle's outward direction (bind space) and backstop: cloth's from its simulation
    mesh's normal, turned away from the body (the nearest collider's axis); a chain joint's straight
    away from it."""
    bind = np.array(system.bind)
    normals = np.zeros_like(bind)
    tris = getattr(system, "tris", None)
    if tris is not None and len(tris):
        face = np.cross(bind[tris[:, 1]] - bind[tris[:, 0]], bind[tris[:, 2]] - bind[tris[:, 0]])
        for k in range(3):
            np.add.at(normals, tris[:, k], face)
    for i in range(len(bind)):
        if system.pinned[i]:
            continue
        q = nearest_on_colliders(system, bind[i])
        if q is None:
            continue
        away = bind[i] - q
        if np.linalg.norm(away) < 1e-6:
            continue
        away /= np.linalg.norm(away)
        n = normals[i]
        if np.linalg.norm(n) > 1e-9:
            n = n / np.linalg.norm(n)
            n = n if n @ away >= 0 else -n
        else:
            n = away
        system.normal[i] = n
        system.backstop[i] = BACKSTOP


def chain_system(part, mesh, hybrid, bodies):
    """The bone-chain system of a part (None when no body is on a bone of its own), and per Zero Company
    bone the output that carries its vertices (or -1)."""
    names = [b[0] for b in mesh["bones"]]
    parents = [b[1] for b in mesh["bones"]]
    index = {n: i for i, n in enumerate(hybrid.zc_names) if n}
    simulated = [n for n in bodies if n not in index]
    if not simulated:
        return None, None
    target, rebind, _worst = bzm.bone_binding(mesh, hybrid, per_bone=part.get("body") == "f")
    world = world_pose(mesh["bones"])
    system = System(1, f"{part['id']}c")
    joint = {}
    owner = [-1] * len(names)                       # per bone: the output its vertices follow
    sim = {names.index(n) for n in simulated}
    order = sorted(sim, key=lambda i: (sum(1 for _ in _ancestors(i, parents)), i))
    for i in order:
        par = parents[i]
        anchor = target[i]
        if par not in joint:                        # its parent is not simulated: the joint is pinned there
            joint[par] = system.particle(_jk(world[par], hybrid, rebind[par])[:3, 3], [(anchor, 1.0)], pinned=True)
        joint[i] = system.particle(_jk(world[i], hybrid, rebind[i])[:3, 3], [(anchor, 1.0)], parent=joint[par])
    # every simulated bone is an output: it turns about its own joint, aiming at its child's joint; one
    # without a simulated child aims at a tip past the end of its vertices
    lod = mesh["lods"][0]
    from zcp_mesh import section_map_per_vertex
    maps = section_map_per_vertex(lod)
    src = (lod["pos"] @ zca_hybrid.BASIS.T) * hybrid.scale
    heavy = {}
    for v in range(len(src)):
        bones, ws, _wide = lod["infl"][v]
        if len(ws) and max(ws) > 0:
            k = int(np.argmax(ws))
            heavy.setdefault(maps[v][bones[k]], []).append(v)
    out_of = {}
    for i in order:
        kids = [c for c in order if parents[c] == i]
        if kids:
            aim = joint[kids[0]]
        else:
            j = system.bind[joint[i]]
            back = system.bind[joint[parents[i]]] if parents[i] in joint else j - np.array([0, 0, 1.0])
            d = j - back
            d /= max(np.linalg.norm(d), 1e-6)
            mine = [v for b in _descendants(i, parents) for v in heavy.get(b, [])]
            reach = max([float((src[v] - j) @ d) for v in mine] + [np.linalg.norm(j - back)])
            aim = system.particle(j + d * reach, [(target[i], 1.0)], parent=joint[i])
        out_of[i] = len(system.outputs)
        system.outputs.append((1, joint[i], aim, target[i]))
    for p, par in enumerate(system.parent):
        if par >= 0:
            system.edges.append((par, p, float(np.linalg.norm(system.bind[p] - system.bind[par])), 1.0))
    for p in range(len(system.bind)):                # how far each joint may swing from its animated place
        if not system.pinned[p]:
            system.maxd[p] = CHAIN_REACH * hybrid.scale * len(list(_ancestors(p, system.parent)))
    for i in range(len(names)):                     # a bone without a body rides with its simulated ancestor
        j = i
        while j >= 0 and names[j] not in index:
            if j in out_of:
                owner[i] = out_of[j]
                break
            j = parents[j]
    # its thickness: how far its hair is from the bone it follows (each output's own vertices)
    spread = []
    for o, (_kind, origin, aim, _anchor) in enumerate(system.outputs):
        a, b = system.bind[origin], system.bind[aim]
        ab = b - a
        l2 = float(ab @ ab)
        for v in [v for d in range(len(names)) if owner[d] == o for v in heavy.get(d, [])]:
            t = float(np.clip((src[v] - a) @ ab / l2, 0, 1)) if l2 > 1e-9 else 0.0
            spread.append(float(np.linalg.norm(src[v] - (a + t * ab))))
    if spread:
        system.params["thickness"] = min(CHAIN_THICKNESS_MAX, max(CHAIN["thickness"], float(np.percentile(spread, CHAIN_THICKNESS)) / hybrid.scale))
    colliders(system, bodies, hybrid)
    return system, owner


def _ancestors(i, parents):
    while parents[i] >= 0:
        i = parents[i]
        yield i


def _descendants(i, parents):
    out = [i]
    for c in range(len(parents)):
        j = c
        while j >= 0 and j != i:
            j = parents[j]
        if j == i and c != i:
            out.append(c)
    return out


def tethers(sim, edges, pinned):
    """Chaos cloth's long range attachments (on by default, tether stiffness 1, scale 1): each free
    particle stays within its rest distance along the cloth (the shortest path over its edges) of the
    pinned particle nearest it that way. They are what holds a cloth's shape where its max distance
    does not (Hawks' jacket: 100 cm wherever it is free). [(particle, anchor, rest)]"""
    import heapq
    n = len(sim)
    links = [[] for _ in range(n)]
    for (x, y) in edges:
        d = float(np.linalg.norm(sim[x] - sim[y]))
        links[x].append((y, d))
        links[y].append((x, d))
    best = [np.inf] * n
    anchor = [-1] * n
    heap = []
    for i in range(n):
        if pinned[i]:
            best[i], anchor[i] = 0.0, i
            heap.append((0.0, i))
    heapq.heapify(heap)
    while heap:
        d, i = heapq.heappop(heap)
        if d > best[i]:
            continue
        for j, w in links[i]:
            if d + w < best[j]:
                best[j], anchor[j] = d + w, anchor[i]
                heapq.heappush(heap, (d + w, j))
    # a piece with no path to a pinned particle (a flap of Hawks' jacket that is a mesh of its own):
    # tied to the pinned particle nearest it in a straight line, or it hangs at its max distance
    fixed = [i for i in range(n) if pinned[i]]
    for i in range(n):
        if not pinned[i] and anchor[i] < 0 and fixed:
            d = np.linalg.norm(sim[fixed] - sim[i], axis=1)
            k = int(np.argmin(d))
            anchor[i], best[i] = fixed[k], float(d[k])
    return [(i, anchor[i], best[i]) for i in range(n) if not pinned[i] and anchor[i] >= 0]


def cloth_system(part, mesh, hybrid, clothing, bodies, number):
    """A Chaos cloth system from one clothing export (None if its simulation mesh is not found)."""
    found = cloth_mesh(clothing)
    if found is None:
        return None
    pos_cm, tris, maxd = found
    if len(pos_cm) > MAX_PARTICLES or not (maxd > 0).any():
        return None
    target, rebind, _worst = bzm.bone_binding(mesh, hybrid, per_bone=part.get("body") == "f")
    lod = mesh["lods"][0]
    render, _n, _uv, weights, _t, _m = bzm.native_lod(lod, hybrid, target, rebind)
    plain = (lod["pos"] @ zca_hybrid.BASIS.T) * hybrid.scale
    sim = (pos_cm @ zca_hybrid.BASIS.T) * hybrid.scale
    # each simulation vertex: moved as its nearest render vertex was (a re-bind), skinned as it is
    from scipy.spatial import cKDTree
    near = cKDTree(plain).query(sim)[1]
    sim = sim + (render[near] - plain[near])
    system = System(2, f"{part['id']}{number}")
    for v in range(len(sim)):
        d = float(maxd[v]) * hybrid.scale
        system.particle(sim[v], weights[near[v]], pinned=d < 0.05 * hybrid.scale, maxd=d)
    edges = {}
    for a, b, c in tris:
        for x, y in ((a, b), (b, c), (c, a)):
            edges.setdefault((min(x, y), max(x, y)), []).append(int({a, b, c}.difference((x, y)).pop()))
    for (x, y), opposite in edges.items():
        system.edges.append((x, y, float(np.linalg.norm(sim[x] - sim[y])), 1.0))
        if len(opposite) == 2:
            o, q = opposite
            system.edges.append((o, q, float(np.linalg.norm(sim[o] - sim[q])), BEND))
    system.outputs = [(0, v, v, 0) for v in range(len(sim))]
    system.tris = tris
    system.tethers = tethers(sim, edges, system.pinned)
    colliders(system, bodies, hybrid)
    return system


def systems_of(part, hybrid, mesh=None):
    """[(system, how its vertices take it)] of a part: a chain's per-bone owners, or a cloth's mesh."""
    import zc_parts
    if mesh is None:
        mesh, _slots, _manifest = zc_parts._mesh_of(part)
    names = [b[0] for b in mesh["bones"]]
    phys, abps, clothing = sources(part["mesh"])
    bodies = body_bones(phys, set(names))
    index = {n for n in hybrid.zc_names if n}
    if not any(b in index for b in bodies):
        bodies = bodies + DEFAULT_BODIES.get(part["slot"], [])
    out = []
    share = float(tune_of(part).get("reach", 1.0))
    reach = bodies + [b for b in REGION.get(part["slot"], []) if b not in bodies]
    system, owner = chain_system(part, mesh, hybrid, reach)
    if system is not None:
        backstops(system, hybrid.scale)
        system.maxd = [m if pin else m * share for m, pin in zip(system.maxd, system.pinned)]
        out.append((system, owner))
    inertia = cloth_inertia(part["mesh"]) if clothing else None
    for k, (_name, blob) in enumerate(clothing):
        cloth = cloth_system(part, mesh, hybrid, blob, reach, k)
        if cloth is not None:
            cloth.params["inertia"] = inertia
            backstops(cloth, hybrid.scale)
            cloth.maxd = [m if pin else m * share for m, pin in zip(cloth.maxd, cloth.pinned)]
            out.append((cloth, None))
    return out


def chain_vertices(owner, mesh, hybrid, female=False):
    """(a search tree of the mesh's vertices of all LODs in bind pose, each one's up to 4 (output, weight) of
    the chain bones it moves with): what chain_records reads, the same for every surface of a part."""
    from scipy.spatial import cKDTree
    from zcp_mesh import section_map_per_vertex
    target, rebind, _worst = bzm.bone_binding(mesh, hybrid, per_bone=female)
    pts, recs = [], []
    for lod in mesh["lods"]:
        pos = bzm.native_lod(lod, hybrid, target, rebind)[0]
        maps = section_map_per_vertex(lod)
        for v in range(len(pos)):
            bones, ws, _wide = lod["infl"][v]
            total = float(sum(ws)) or 1.0
            acc = {}
            for b, w in zip(bones, ws):
                o = owner[maps[v][b]]
                if w and o >= 0:
                    acc[o] = acc.get(o, 0.0) + w / total
            pts.append(pos[v])
            recs.append(sorted(acc.items(), key=lambda kv: -kv[1])[:4])
    return cKDTree(np.array(pts)), recs


def chain_records(system, owner, mesh, hybrid, positions, female=False, vertices=None):
    """Per GLM vertex (bind positions): up to 4 (output, weight) of the chain bones it moves with, from
    the Zero Company vertex nearest it (any of the mesh's LODs)."""
    tree, recs = vertices or chain_vertices(owner, mesh, hybrid, female)
    _d, near = tree.query(positions)
    return [recs[i] for i in near]


def cloth_records(system, positions, scale):
    """Per GLM vertex: the three particles of the simulation triangle it lies on (barycentric), if it
    is within CLOTH_REACH of it."""
    sim = np.array(system.bind)
    tris = system.tris
    a, b, c = sim[tris[:, 0]], sim[tris[:, 1]], sim[tris[:, 2]]
    reach = CLOTH_REACH * scale
    out = []
    for p in positions:
        bary, dist = _closest(p, a, b, c)
        t = int(np.argmin(dist))
        if dist[t] > reach:
            out.append([])
            continue
        w = np.clip(bary[t], 0, None)
        w = w / max(w.sum(), 1e-9)
        out.append([(int(tris[t, k]), float(w[k])) for k in range(3) if w[k] > 1e-4])
    return out


def _closest(p, a, b, c):
    """Barycentric coordinates of the closest points to p on triangles (a, b, c), and the distances."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    v, w = vb / denom, vc / denom
    bary = np.stack([1 - v - w, v, w], axis=1)
    # clamp to the triangle: project onto it then fall back to edges by clipping and renormalising
    bary = np.clip(bary, 0, None)
    bary /= np.maximum(bary.sum(1, keepdims=True), 1e-12)
    q = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:3] * c
    return bary, np.linalg.norm(q - p, axis=1)


# ---------------------------------------------------------------- the blocks in a .glm

def vertex_table(records):
    out = bytearray(struct.pack("<i", len(records)))
    for rec in records:
        rec = list(rec)[:4]
        total = sum(w for _o, w in rec) or 1.0
        cells = [(o, int(round(min(1.0, w) * 65535))) for o, w in rec] + [(0xFFFF, 0)] * (4 - len(rec))
        for o, q in cells:
            out += struct.pack("<HH", o, q)
    return bytes(out)


def block(system_blob, records):
    body = struct.pack("<i", len(system_blob)) + system_blob + vertex_table(records)
    return b"CLPH" + struct.pack("<i", 1) + body


def _surface_bare_end(glm, surf):
    (_id, _index, _back, nverts, ofs_verts, _ntris, _ofs_tris, _nbones, _ofs_bones, _end) = struct.unpack_from("<10i", glm, surf)
    return ofs_verts + nverts * 40


def rewrite(glm, blocks):
    """The .glm with blocks[lod][surface] (bytes or None) set as the surfaces' physics (an old one is
    replaced)."""
    num_lods, ofs_lods, num_surfs = struct.unpack_from("<iii", glm, 144)
    head = bytearray(glm[:ofs_lods])
    out = bytearray()
    lod = ofs_lods
    for l in range(num_lods):
        size = struct.unpack_from("<i", glm, lod)[0]
        table = lod + 4
        surfaces = []
        for i in range(num_surfs):
            surf = table + struct.unpack_from("<i", glm, table + i * 4)[0]
            bare = _surface_bare_end(glm, surf)
            data = bytearray(glm[surf:surf + bare])
            extra = blocks[l][i] if l < len(blocks) and i < len(blocks[l]) else None
            if extra:
                data += extra
            struct.pack_into("<i", data, 36, len(data))
            surfaces.append(data)
        start = len(head) + len(out)
        rel, cur = [], num_surfs * 4
        for data in surfaces:
            rel.append(cur)
            cur += len(data)
        body = bytearray(struct.pack("<i", 4 + cur) + struct.pack(f"<{num_surfs}i", *rel))
        at = start + 4 + num_surfs * 4
        for data in surfaces:
            struct.pack_into("<i", data, 8, -at)            # ofsHeader: back to the file's start
            body += data
            at += len(data)
        out += body
        lod += size
    blob = head + out
    struct.pack_into("<i", blob, 160, len(blob))           # ofsEnd
    return bytes(blob)


def glm_positions(glm):
    """Per LOD, per surface: the vertices' bind positions."""
    num_lods, ofs_lods, num_surfs = struct.unpack_from("<iii", glm, 144)
    out = []
    lod = ofs_lods
    for _ in range(num_lods):
        size = struct.unpack_from("<i", glm, lod)[0]
        table = lod + 4
        level = []
        for i in range(num_surfs):
            surf = table + struct.unpack_from("<i", glm, table + i * 4)[0]
            nverts, ofs_verts = struct.unpack_from("<ii", glm, surf + 12)
            raw = np.frombuffer(glm, np.uint8, nverts * 32, surf + ofs_verts).reshape(nverts, 32)
            level.append(np.frombuffer(raw[:, 12:24].tobytes(), "<f4").reshape(nverts, 3).astype(np.float64))
        out.append(level)
        lod += size
    return out


def apply_part(part, hybrid, female=False):
    """Writes the physics blocks into one built part's .glm (or its _f.glm). Returns a summary or None."""
    name = f"{part['id']}_f.glm" if female else f"{part['id']}.glm"
    path = PARTS / part["id"] / name
    if not path.exists():
        return None
    import zc_parts
    if female:
        if not part.get("female"):
            return None
        sub = dict(part, mesh=part["female"], body="f")
        mesh, _s, _m = zc_parts._mesh_of(sub)
        found = systems_of(sub, hybrid, mesh)
    else:
        mesh, _s, _m = zc_parts._mesh_of(part)
        found = systems_of(part, hybrid, mesh)
    glm = path.read_bytes()
    positions = glm_positions(glm)
    blocks = [[None] * len(level) for level in positions]
    moving = 0
    for system, owner in found:
        sblob = system.blob(hybrid.scale)
        vertices = chain_vertices(owner, mesh, hybrid, female) if system.kind == 1 else None
        for l, level in enumerate(positions):
            for s, pos in enumerate(level):
                recs = chain_records(system, owner, mesh, hybrid, pos, female, vertices) if system.kind == 1 \
                    else cloth_records(system, pos, hybrid.scale)
                if not any(recs):
                    continue
                if blocks[l][s] is not None:
                    continue                            # (one system per surface: the first found)
                blocks[l][s] = block(sblob, recs)
                if l == 0:
                    moving += sum(1 for r in recs if r)
    if not found:
        return None
    path.write_bytes(rewrite(glm, blocks))
    return {"id": part["id"], "file": name, "systems": [(s.kind, len(s.bind), len(s.outputs), len(s.colliders)) for s, _o in found],
            "moving": moving}


def load_parts():
    data = json.loads((HERE / "parts.json").read_text())
    return data["parts"] if isinstance(data, dict) else data


def survey(args):
    hybrid = zca_hybrid.load()
    for part in load_parts():
        if args.only and part["id"] not in args.only:
            continue
        phys, abps, clothing = sources(part["mesh"])
        if not phys and not clothing:
            continue
        try:
            found = systems_of(part, hybrid)
        except (OSError, StopIteration, KeyError) as error:
            print(f"{part['id']} {part['slot']} {part.get('label')}: {error}")
            continue
        if found:
            print(f"{part['id']} {part['slot']:5s} {part.get('label')}: " + "; ".join(
                f"{'chain' if s.kind == 1 else 'cloth'} {len(s.bind)} particles, {len(s.outputs)} outputs, "
                f"{len(s.colliders)} colliders" for s, _o in found))


def show(args):
    hybrid = zca_hybrid.load()
    part = next(p for p in load_parts() if p["id"] == args.id)
    print(sources(part["mesh"])[:2])
    for system, owner in systems_of(part, hybrid):
        print("kind", system.kind, "key", system.key, "params", system.params)
        for i, (b, par, pin, md) in enumerate(zip(system.bind, system.parent, system.pinned, system.maxd)):
            if i < 40:
                print(f"  p{i}: {np.round(b, 2)} parent {par} {'pinned' if pin else ''} maxd {md:.2f}")
        print("  outputs", system.outputs[:20])
        print("  colliders", [(hybrid.names[c[0]], round(c[3], 2), round(c[4], 2)) for c in system.colliders])


HYBRID = None                        # (apply_both's)


def apply_both(part):
    """A part's model and its female version: (how many have physics now, what to say about them)."""
    phys, _abps, clothing = sources(part["mesh"])
    if not phys and not clothing:
        return 0, []
    global HYBRID
    if HYBRID is None:                                          # (once in each process)
        HYBRID = zca_hybrid.load()
    done, lines = 0, []
    for female in (False, True):
        try:
            summary = apply_part(part, HYBRID, female)
        except (OSError, StopIteration, KeyError) as error:
            lines.append(f"  {part['id']}{'_f' if female else ''}: {error}")
            continue
        if summary:
            done += 1
            lines.append(f"  {summary['file']}: {summary['systems']}, {summary['moving']} vertices move (finest level)")
    return done, lines


def apply(args):
    """Each part writes only its own files, so they are shared out over --jobs processes."""
    parts = [p for p in load_parts() if not args.only or p["id"] in args.only]
    done = 0
    with ProcessPoolExecutor(args.jobs) if args.jobs > 1 else nullcontext() as pool:
        for count, lines in (pool.map if pool else map)(apply_both, parts):
            done += count
            for line in lines:
                print(line, flush=True)
    print(f"{done} part models have physics")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("survey")
    s.add_argument("--only", type=lambda t: t.split(","))
    s.set_defaults(fn=survey)
    s = sub.add_parser("show")
    s.add_argument("id")
    s.set_defaults(fn=show)
    s = sub.add_parser("apply")
    s.add_argument("--only", type=lambda t: t.split(","))
    s.add_argument("--jobs", type=int, default=1, help="how many parts at a time, each in a process of its own")
    s.set_defaults(fn=apply)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
