"""Starfield's human rig and clips presented in Battlefront II's terms, for bf2_retarget.Retarget
(as tools/js-anim/js_bf2.py does Jedi: Survivor's).

Starfield (sf_anim.py): metres, Z up, the character faces +Y, its left is -X. A clip's rotation
for a bone is a turn applied in the bone's own frame to its rest rotation (rest * clip), its
translation is added to its rest position: so a walk stands up with its feet planted (0.1 m/s
under a planted foot; the other order slid them at 1 to 4 m/s). Battlefront II's space: metres,
Y up, facing +Z, left +X: (x, y, z) here = (-x, z, y) there (A).

The clips travel: Root carries the walk forward (its own keys, a straight line). It plays
Battlefront II's path joint (AITrajectory), so the retarget takes the body relative to it.

Starfield's fingers have no metacarpals but the little finger's (L_Cup); the retarget's hand
needs one per finger: those are added as joints at the wrist (a metacarpal from the wrist to the
knuckle).

"#mirror" after a name plays a clip mirrored left for right (the forward-right jog, which Starfield
makes from the forward-left one at run time): each bone's turn from its rest pose, in the
character's space, is reflected across its middle plane and given to its twin (L_ <-> R_).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "bf2-anim"))
import sf_anim  # noqa: E402

A = np.array([[-1.0, 0, 0], [0, 0, 1], [0, 1, 0]])          # Starfield -> Battlefront II axes
MIRROR = np.diag([-1.0, 1.0, 1.0])                          # left for right, in Starfield's space
FPS = 30.0                                                  # (no rate in the file: a walk travels 1.45 m/s at it)

SF_TO_BF2 = {"Root": "AITrajectory", "C_Hips": "Hips", "C_Spine": "Spine", "C_Spine2": "Spine1", "C_Chest": "Spine2",
             "C_Neck": "Neck", "C_Neck1": "Neck1", "C_Head": "Head"}
for _s, _side in (("L", "Left"), ("R", "Right")):
    SF_TO_BF2.update({f"{_s}_Clavicle": f"{_side}Shoulder", f"{_s}_Biceps": f"{_side}Arm", f"{_s}_Forearm": f"{_side}ForeArm",
                      f"{_s}_Wrist": f"{_side}Hand", f"{_s}_Thigh": f"{_side}UpLeg", f"{_s}_Calf": f"{_side}Leg",
                      f"{_s}_Foot": f"{_side}Foot", f"{_s}_Toe": f"{_side}ToeBase", f"{_s}_Cup": f"{_side}HandPinky0"})
    for _sf, _bf in (("Thumb", "Thumb"), ("Index", "Index"), ("Middle", "Middle"), ("Ring", "Ring"), ("Pinky", "Pinky")):
        for _k, _suffix in enumerate(("", "1", "2"), 1):
            SF_TO_BF2[f"{_s}_{_sf}{_suffix}"] = f"{_side}Hand{_bf}{_k}"
ADDED = [(f"{side}Hand{f}0", f"{s}_Wrist") for s, side in (("L", "Left"), ("R", "Right")) for f in ("Index", "Middle", "Ring")]


def to_bf2(q, t):
    """(..., 4) xyzw and (..., 3) metres in Starfield's space -> Battlefront II's, as (..., 7)."""
    shape = q.shape[:-1]
    r = Rotation.from_quat(q.reshape(-1, 4)).as_matrix()
    out = np.empty(shape + (7,))
    out[..., :4] = Rotation.from_matrix(A @ r @ A.T).as_quat().reshape(shape + (4,))
    out[..., 4:7] = t @ A.T
    return out


class Rig:
    def __init__(self):
        sf = sf_anim.load_rig()
        self.sf = sf
        self.joints = [SF_TO_BF2.get(n, n) for n in sf.names] + [n for n, _p in ADDED]
        self.parents = list(sf.parents) + [sf.index[p] for _n, p in ADDED]
        q = np.concatenate([sf.local_q, np.tile([0.0, 0, 0, 1], (len(ADDED), 1))])
        t = np.concatenate([sf.pos, np.zeros((len(ADDED), 3))])
        self._rest = to_bf2(q, t)

    def rest(self):
        return self._rest.copy()


_state = {}


def rig():
    if "rig" not in _state:
        _state["rig"] = Rig()
    return _state["rig"]


def world(local, parents):
    import bf2_clip
    return bf2_clip.world(local, parents)


def sf_local(clip, sf):
    """(frames, bones, 4) xyzw and (frames, bones, 3): a clip's local transforms, rest included."""
    F, n = clip.frames, len(sf.names)
    q = np.repeat(sf.local_q[None], F, 0)
    t = np.repeat(sf.pos[None], F, 0)
    for i, b in enumerate(clip.blocks):
        if not b:
            continue
        keys, vals = b["rot"]
        if len(keys):
            q[:, i] = (Rotation.from_quat(sf.local_q[i]) * Rotation.from_quat(sf_anim.sample(keys, vals, F, True))).as_quat()
        keys, vals = b["tr"]
        if len(keys):
            t[:, i] = sf.pos[i] + sf_anim.sample(keys, vals, F)
    return q, t


def sf_world(q, t, sf):
    F, n = q.shape[:2]
    rot = np.zeros((F, n, 3, 3))
    pos = np.zeros((F, n, 3))
    for i, p in enumerate(sf.parents):
        r = Rotation.from_quat(q[:, i]).as_matrix()
        if p < 0:
            rot[:, i], pos[:, i] = r, t[:, i]
        else:
            rot[:, i] = rot[:, p] @ r
            pos[:, i] = pos[:, p] + np.einsum("fij,fj->fi", rot[:, p], t[:, i])
    return rot, pos


def mirrored(q, t, sf):
    """The clip with left and right swapped: every bone's turn from rest, in the character's space,
    reflected (M D M) and given to its twin; positions reflected; then back to local transforms."""
    rest_rot, rest_pos = sf_world(sf.local_q[None], sf.pos[None], sf)
    rot, pos = sf_world(q, t, sf)
    twin = [sf.index.get(n.replace("L_", "#").replace("R_", "L_").replace("#", "R_"), i) for i, n in enumerate(sf.names)]
    new_rot, new_pos = np.empty_like(rot), np.empty_like(pos)
    for i, j in enumerate(twin):
        delta = rot[:, j] @ rest_rot[0, j].T
        new_rot[:, i] = MIRROR @ delta @ MIRROR @ rest_rot[0, i]
        new_pos[:, i] = pos[:, j] @ MIRROR
    out_q, out_t = q.copy(), t.copy()
    for i, p in enumerate(sf.parents):
        if p < 0:
            out_q[:, i] = Rotation.from_matrix(new_rot[:, i]).as_quat()
            out_t[:, i] = new_pos[:, i]
        else:
            pr = new_rot[:, p]
            out_q[:, i] = Rotation.from_matrix(np.swapaxes(pr, 1, 2) @ new_rot[:, i]).as_quat()
            out_t[:, i] = np.einsum("fji,fj->fi", pr, new_pos[:, i] - new_pos[:, p])
    return out_q, out_t


class Clip:
    """A Starfield clip by name under meshes/actors/human/animations/ ("melee/unarmed/jogforward";
    "#mirror" after it for the clip mirrored)."""

    def __init__(self, name):
        options = name.split("#")[1:]
        base = name.split("#")[0]
        sf = rig().sf
        src = sf_anim.read_clip(base, sf)
        q, t = sf_local(src, sf)
        if "mirror" in options:
            q, t = mirrored(q, t, sf)
        # the travel is on the root (its own keys): the retarget takes the body relative to it
        root = sf.index["Root"]
        frames = len(q)
        _rot, pos = sf_world(q, t, sf)
        travel = pos[-1, root] - pos[0, root]
        travel[2] = 0.0
        self.velocity = travel * FPS / max(frames - 1, 1)     # metres a second, Starfield's axes
        self.name, self.fps, self.codec, self.additive = name, FPS, "sf:af", False
        n_added = len(ADDED)
        q = np.concatenate([q, np.tile([0.0, 0, 0, 1], (frames, n_added, 1))], axis=1)
        t = np.concatenate([t, np.zeros((frames, n_added, 3))], axis=1)
        self.sf_q, self.sf_t = q, t
        self.local = to_bf2(q, t)
        self.animated = set(range(len(sf.names) + n_added))
        self.unknown = []

    @property
    def frames(self):
        return len(self.local)
