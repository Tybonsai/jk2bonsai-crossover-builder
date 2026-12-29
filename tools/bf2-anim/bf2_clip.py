"""Battlefront II animation clips as per-frame joint transforms.

    python bf2_clip.py find "Luke.*Run"          # clip names in the common bank
    python bf2_clip.py info C_Luke_Stand_Run_Fwd_04
    python bf2_clip.py figure L_Luke_Stand_Idle_01 C_Luke_Stand_Run_Fwd_04   # stick figures (out/figures)

How a clip is stored (sharedbundleanimation_common, read by bf2_ant):

  ClipControllerAsset   name, FPS, Anim -> an animation asset by its 64-bit key
  animation asset       Raw, Dct, Frame or Vbr codec; ChannelToDofAsset -> DofIds: one 32-bit dof id
                        per channel, quaternions first, then vectors, then floats
  RigAsset              (Walrus_HM_Rig, the human) DofIds beside its layouts' slots, which name them
                        ("Hips.q", "Hips.t"), default values per dof (the rest pose), and the skeleton

Codecs:
  Raw     Data: per key, the animated quaternions (4 floats), vectors (4 floats, w unused), floats;
          ConstData: the constant ones the same way; ChannelIndices: per channel its place in
          [animated..., constant...]
  Dct     8-key blocks of quantised DCT coefficients per dof (after marv7000's AssetBankPlugin)
  Frame   one pose
  Vbr     not decoded (659 of 9,550 animations in the bank)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jk2paths  # noqa: E402  (.local: the tools' outputs, mods, deps and the game folder)
import pickle
import re
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bf2_ant  # noqa: E402
import bf2_fs  # noqa: E402
import bf2_names  # noqa: E402

RIG = "Walrus_HM_Rig"
TYPE_QUAT, TYPE_VEC = 14, 2049856663
_state = {}


def bank():
    if "bank" not in _state:
        path = jk2paths.out("bf2-anim") / "banks" / (bf2_names.COMMON.rsplit("/", 1)[-1] + ".bank")
        if not path.exists():
            fs = bf2_fs.FileSystem()
            bf2_ant.load_bank(fs, bf2_fs.index(fs), bf2_names.COMMON)
        _state["bank"] = bf2_ant.Bank(path.read_bytes())
    return _state["bank"]


def tables():
    """{"keys": {asset key: index}, "clips": {clip name: index}, "kinds": {index: class}}, cached."""
    if "tables" not in _state:
        cache = jk2paths.out("bf2-anim") / "names" / "common_tables.pickle"
        if cache.exists():
            _state["tables"] = pickle.loads(cache.read_bytes())
        else:
            b, keys, clips = bank(), {}, {}
            for i in range(len(b.assets)):
                v = b.read(i)
                key = v.get("__key")
                if isinstance(key, dict):
                    keys[key["Data1"]] = i
                if v["__class"] == "ClipControllerAsset":
                    clips.setdefault(v["__name"], i)
            _state["tables"] = {"keys": keys, "clips": clips}
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps(_state["tables"]))
    return _state["tables"]


def by_key(ref):
    return bank().read(tables()["keys"][ref["Data1"]])


class Rig:
    """The human rig: joints (names, parents), dof id -> (joint, "q" or "t"), rest pose per joint."""
    def __init__(self, name=RIG):
        b = bank()
        cache = jk2paths.out("bf2-anim") / "names" / f"rig_{name}.pickle"
        if cache.exists():
            self.__dict__.update(pickle.loads(cache.read_bytes()))
            return
        rig = next(v for v in (b.read(i) for i in range(len(b.assets)) if b.kind(i) == "RigAsset") if v["__name"] == name)
        skeleton = by_key(rig["Skeleton"])
        self.joints = [j["JointName"] for j in skeleton["Joints"]]
        self.parents = [j["ParentIndex"] for j in skeleton["Joints"]]
        self.dofs = {}
        for start, ref in zip(rig["DofSetIdIndices"], rig["RigDofSets"]):
            for n, slot in enumerate(by_key(ref).get("Slots") or []):
                self.dofs[rig["DofIds"][start + n]] = slot["Name"]
        self.rest_q = {d["DofId"]: [d["Value"][k] for k in "xyzw"] for d in rig["DefaultVector4Values"]}
        self.rest_t = {d["DofId"]: [d["Value"][k] for k in "xyz"] for d in rig["DefaultVector3Values"]}
        cache.write_bytes(pickle.dumps(self.__dict__))

    def rest(self):
        """(joints, 7): quaternion xyzw and translation of every joint at rest (identity where the rig
        has no default)."""
        by_name = {v: k for k, v in self.dofs.items()}
        out = np.tile([0.0, 0, 0, 1, 0, 0, 0], (len(self.joints), 1))
        for j, name in enumerate(self.joints):
            q, t = by_name.get(name + ".q"), by_name.get(name + ".t")
            if q in self.rest_q:
                out[j, :4] = self.rest_q[q]
            if t in self.rest_t:
                out[j, 4:] = self.rest_t[t]
        return out


def rig():
    if "rig" not in _state:
        _state["rig"] = Rig()
    return _state["rig"]


# ---------------------------------------------------------------- codecs

def decode_raw(a):
    """(keys, channels, 4) of a RawAnimationAsset, channels in dof order."""
    nq, nv, nf = a["QuatCount"], a["Vec3Count"], a["FloatCount"]
    cq, cv, cf = a.get("ConstQuatCount", 0), a.get("ConstVec3Count", 0), a.get("ConstFloatCount", 0)
    keys = len(a["KeyTimes"])
    stride = 4 * (nq + nv) + nf + (-nf) % 4            # (the floats are padded to whole groups of four)
    data = np.asarray(a["Data"], np.float64).reshape(keys, stride)
    const = np.asarray(a.get("ConstData") or [], np.float64)
    animated, total = nq + nv + nf, nq + nv + nf + cq + cv + cf
    out = np.zeros((keys, total, 4))
    order = a.get("ChannelIndices") or list(range(total))
    for channel, slot in enumerate(order):
        if slot < nq + nv:
            out[:, channel] = data[:, 4 * slot:4 * slot + 4]
        elif slot < animated:
            out[:, channel, 0] = data[:, 4 * (nq + nv) + slot - nq - nv]
        elif slot < animated + cq + cv:
            at = 4 * (slot - animated)
            out[:, channel] = const[at:at + 4]
        else:
            out[:, channel, 0] = const[4 * (cq + cv) + slot - animated - cq - cv]
    return out


DCT = np.array([
    [0.250000, 0.490393, 0.461940, 0.415735, 0.353553, 0.277785, 0.191342, 0.097545],
    [0.250000, 0.415735, 0.191342, -0.097545, -0.353553, -0.490393, -0.461940, -0.277785],
    [0.250000, 0.277785, -0.191342, -0.490393, -0.353553, 0.097545, 0.461940, 0.415735],
    [0.250000, 0.097545, -0.461940, -0.277785, 0.353553, 0.415735, -0.191342, -0.490393],
    [0.250000, -0.097545, -0.461940, 0.277785, 0.353553, -0.415735, -0.191342, 0.490393],
    [0.250000, -0.277785, -0.191342, 0.490393, -0.353553, -0.097545, 0.461940, -0.415735],
    [0.250000, -0.415735, 0.191342, 0.097545, -0.353553, 0.490393, -0.461940, 0.277785],
    [0.250000, -0.490393, 0.461940, -0.415735, 0.353554, -0.277785, 0.191342, -0.097545]])


class Bits:
    """Most significant bit first."""
    def __init__(self, data):
        self.value = int.from_bytes(bytes(data), "big")
        self.left = 8 * len(data)

    def signed(self, n):
        if n == 0:
            return 0
        if n > self.left:
            raise ValueError("DCT data ends early")
        self.left -= n
        v = (self.value >> self.left) & ((1 << n) - 1)
        return v - (1 << n) if v >> (n - 1) else v


def decode_dct(a):
    """(keys, dofs, 4) of a DctAnimationAsset: per dof and block of 8 keys up to 8 coefficients of four
    components, each with its own bit count (15: the catch-all count); the first is added to the dof's
    DeltaBase and, in the first block, is that base alone."""
    dofs = a["NumQuats"] + a["NumVec3"] + a["NumFloatVec"]
    keys = a["NumKeys"]
    catch = a["CatchAllBitCount"]
    counts = [(b >> 4) & 0xF for b in a["DofTableDescBytes"][:dofs]]
    widths, at = [], 0
    for n in counts:
        widths.append([[(v >> s) & 0xF for s in (12, 8, 4, 0)] for v in a["BitsPerSubblock"][at:at + n]])
        at += n
    base = np.stack([a["DeltaBaseX"], a["DeltaBaseY"], a["DeltaBaseZ"], a["DeltaBaseW"]], axis=1)[:dofs].astype(np.float64)
    bits = Bits(a["Data"])
    blocks = (keys + 7) // 8
    coeff = np.zeros((blocks, dofs, 8, 4))
    for block in range(blocks):
        for d in range(dofs):
            subs = widths[d][1:] if block == 0 else widths[d]
            first = 1 if block == 0 else 0
            for k, w in enumerate(subs):
                coeff[block, d, first + k] = [bits.signed(catch if x == 0xF else x) for x in w]
            coeff[block, d, 0] += base[d]
    mult = (a["QuantizeMultSubblock"] * 0.1 * np.arange(8) + 1.0) / a["QuantizeMultBlock"]
    out = np.zeros((keys, dofs, 4))
    for key in range(keys):
        out[key] = np.einsum("dic,i->dc", coeff[key // 8], DCT[key % 8] * mult)
    return out


def decode_frame(a):
    n = a["QuatCount"] + a["Vec3Count"]
    data = np.asarray(a["Data"], np.float64)
    out = np.zeros((1, n + a["FloatCount"], 4))
    out[0, :n] = data[:4 * n].reshape(n, 4)
    out[0, n:, 0] = data[4 * n:4 * n + a["FloatCount"]]
    return out


class Clip:
    """A clip on the human rig: local (frames, joints, 7) quaternion xyzw + translation (metres),
    evenly spaced at `fps`; `animated`: the joints it has channels for."""
    def __init__(self, name):
        if "+" in name:                                         # a pose or clip with additive clips on top
            self._layered(name)
            return
        if "@" in name:                                         # one frame of a clip, as a pose
            source, frame = name.rsplit("@", 1)
            self.__init__(source)
            self.name, self.local = name, self.local[int(frame):int(frame) + 1].copy()
            return
        t = tables()
        if name not in t["clips"]:
            raise SystemExit(f"no Battlefront II clip named {name}")
        controller = bank().read(t["clips"][name])
        anim = by_key(controller["Anim"])
        self.name, self.fps, self.codec = name, controller["FPS"], anim["__class"]
        self.additive = bool(anim.get("Additive"))
        if self.codec == "RawAnimationAsset":
            values, times = decode_raw(anim), anim["KeyTimes"]
        elif self.codec == "DctAnimationAsset":
            values, times = decode_dct(anim), anim["KeyTimes"]
        elif self.codec == "FrameAnimationAsset":
            values, times = decode_frame(anim), [0]
        else:
            raise SystemExit(f"{name}: codec {self.codec} is not decoded")
        ids = by_key(anim["ChannelToDofAsset"])["DofIds"]
        r = rig()
        frames = int(times[-1]) + 1
        self.local = np.repeat(r.rest()[None], frames, 0)
        if self.additive:                                       # differences: no turn, no shift where it has no channel
            self.local[:] = (0, 0, 0, 1, 0, 0, 0)
        joint = {n: i for i, n in enumerate(r.joints)}
        self.animated, self.unknown = set(), []
        at = np.arange(frames)
        times = np.asarray(times, np.float64)
        for channel, dof in enumerate(ids[:values.shape[1]]):
            slot = r.dofs.get(dof)
            if slot is None or slot.rsplit(".", 1)[0] not in joint:
                self.unknown.append(slot or dof)
                continue
            j, kind = joint[slot.rsplit(".", 1)[0]], slot.rsplit(".", 1)[1]
            v = values[:, channel]
            if kind == "q":
                v = _same_side(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9))
                q = np.stack([np.interp(at, times, v[:, c]) for c in range(4)], axis=1)
                self.local[:, j, :4] = q / np.linalg.norm(q, axis=1, keepdims=True)
                self.animated.add(j)
            elif kind == "t":
                self.local[:, j, 4:] = np.stack([np.interp(at, times, v[:, c]) for c in range(3)], axis=1)
                self.animated.add(j)

    ORDER = "local"          # how an additive rotation meets the pose: "local" = pose * difference

    def _layered(self, name):
        """"<base>+<additive>[+<additive>]" (a base "<clip>@<frame>" is that frame held): Battlefront II
        keeps its gun stances as held poses
        (P_ clips) and puts breathing, recoil and aim offsets on top as additive clips, whose channels
        are differences per joint: the rotation after the pose's, the translation added. The result
        is as long as the first additive clip; the base and further layers repeat under it."""
        parts = [Clip(p) for p in name.split("+")]
        base, layers = parts[0], parts[1:]
        if base.additive or not all(c.additive for c in layers):
            raise SystemExit(f"{name}: expected <clip>+<additive clip>...")
        frames = layers[0].frames
        self.name, self.fps, self.codec, self.additive = name, layers[0].fps, base.codec, False
        self.local = base.local[np.arange(frames) % base.frames].copy()
        self.animated, self.unknown = set(base.animated), list(base.unknown)
        for c in layers:
            add = c.local[np.arange(frames) % c.frames]
            a, b = (self.local[..., :4], add[..., :4]) if self.ORDER == "local" else (add[..., :4], self.local[..., :4])
            self.local[..., :4] = _mul(a, b)
            self.local[..., 4:] += add[..., 4:]
            self.animated |= c.animated

    @property
    def frames(self):
        return len(self.local)


def _mul(a, b):
    """Quaternion product a * b (xyzw): b's rotation first."""
    ax, ay, az, aw = (a[..., i] for i in range(4))
    bx, by, bz, bw = (b[..., i] for i in range(4))
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def _same_side(q):
    """Flip quaternions so neighbours are on the same hemisphere (for interpolation between keys)."""
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def world(local, parents):
    """(frames, joints, 4, 4) world matrices from (frames, joints, 7) locals."""
    x, y, z, w = (local[..., i] for i in range(4))
    m = np.zeros(local.shape[:-1] + (4, 4))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    m[..., :3, 3] = local[..., 4:7]
    m[..., 3, 3] = 1
    out = np.empty_like(m)
    for i, p in enumerate(parents):
        out[..., i, :, :] = m[..., i, :, :] if p < 0 else out[..., p, :, :] @ m[..., i, :, :]
    return out


def figure(clips, path, poses=5):
    """Stick figures (front and side) of some poses of each clip: a first look at a decode."""
    from PIL import Image, ImageDraw
    r = rig()
    size = 200
    sheet = Image.new("RGB", (size * 2 * poses, size * len(clips)), (20, 24, 30))
    draw = ImageDraw.Draw(sheet)
    for row, clip in enumerate(clips):
        w = world(clip.local, r.parents)[..., :3, 3]
        for k in range(poses):
            f = round(k * (clip.frames - 1) / max(poses - 1, 1))
            p = w[f]
            for view, (a, b) in enumerate(((0, 1), (2, 1))):       # front (x, y up), side (z, y up)
                ox, oy = size * (2 * k + view) + size / 2, size * row + size * 0.92
                for j, parent in enumerate(r.parents):
                    if parent > 0 and np.linalg.norm(p[j] - p[parent]) < 0.8:
                        draw.line([ox + p[parent][a] * 90, oy - p[parent][b] * 90, ox + p[j][a] * 90, oy - p[j][b] * 90],
                                  fill=(200, 220, 255) if view == 0 else (255, 210, 160))
        draw.text((4, size * row + 4), f"{clip.name} [{clip.codec[:3]}] {clip.frames}f", fill=(255, 255, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "find":
        rx = re.compile(args[0], re.I)
        for name in sorted(n for n in tables()["clips"] if rx.search(n)):
            print(name)
    elif cmd == "info":
        r = rig()
        print(len(r.joints), "joints; root chain:", r.joints[:8])
        for name in args:
            c = Clip(name)
            w = world(c.local, r.parents)
            hips = r.joints.index("Hips")
            print(f"{name}: {c.codec}, {c.frames} frames at {c.fps} fps, additive {c.additive}, {len(c.animated)} joints animated,"
                  f" {len(c.unknown)} channels without a joint {c.unknown[:6]}")
            print("   hips first/last", np.round(w[0, hips, :3, 3], 3), np.round(w[-1, hips, :3, 3], 3),
                  "height span", np.round(np.ptp(w[:, :, 1, 3]), 2))
    elif cmd == "figure":
        figure([Clip(n) for n in args], jk2paths.out("bf2-anim") / "figures" / "figure.png")
        print(jk2paths.out("bf2-anim") / "figures" / "figure.png")
