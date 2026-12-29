"""Jedi: Survivor's hero rig and clips presented in Battlefront II's terms, for bf2_retarget.Retarget.

The retarget (tools/bf2-anim/bf2_retarget.py) takes a source module with rig() (joints, parents,
rest()), world(local, parents) and Clip(name) (local (frames, joints, 7): quaternion xyzw and
translation, Battlefront II's space: metres, Y up, facing +Z, left +X; fps, frames, animated), and
Battlefront II's joint names. Here the hero skeleton's bones that the retarget maps are renamed
(JS_TO_BF2) and every transform is carried from Unreal's space (centimetres, Z up, facing +Y,
left +X) by the same Y/Z swap the retarget undoes (M), so it lands on the Zero Company skeleton
as a Battlefront II clip does. The clips play in place: `origin` (the path joint, Battlefront
II's AITrajectory) stays where it is.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "bf2-anim"))
import js_ue  # noqa: E402

M = np.array([[1.0, 0, 0], [0, 0, 1], [0, 1, 0]])

JS_TO_BF2 = {"origin": "AITrajectory", "hip": "Hips", "spineA": "Spine", "spineB": "Spine1", "spineC": "Spine2",
             "neckA": "Neck", "neckB": "Neck1", "head": "Head"}
for _s, _side in (("l", "Left"), ("r", "Right")):
    JS_TO_BF2.update({f"{_s}_clav": f"{_side}Shoulder", f"{_s}_shoulder": f"{_side}Arm", f"{_s}_elbow": f"{_side}ForeArm",
                      f"{_s}_wrist": f"{_side}Hand", f"{_s}_thigh": f"{_side}UpLeg", f"{_s}_knee": f"{_side}Leg",
                      f"{_s}_ankle": f"{_side}Foot", f"{_s}_ball": f"{_side}ToeBase"})
    for _j, _k in (("A", 1), ("B", 2), ("C", 3)):
        JS_TO_BF2[f"{_s}_finThumb{_j}"] = f"{_side}HandThumb{_k}"
    for _js, _bf in (("Index", "Index"), ("Mid", "Middle"), ("Ring", "Ring"), ("Pinky", "Pinky")):
        JS_TO_BF2[f"{_s}_fin{_js}Carpal"] = f"{_side}Hand{_bf}0"
        for _j, _k in (("A", 1), ("B", 2), ("C", 3)):
            JS_TO_BF2[f"{_s}_fin{_js}{_j}"] = f"{_side}Hand{_bf}{_k}"


def to_bf2(local):
    """(..., 10) Unreal local transforms (cm) -> (..., 7) in Battlefront II's space (m)."""
    shape = local.shape[:-1]
    flat = local.reshape(-1, 10)
    r = Rotation.from_quat(flat[:, :4]).as_matrix()
    r = M @ r @ M
    out = np.empty((len(flat), 7))
    out[:, :4] = Rotation.from_matrix(r).as_quat()
    out[:, 4:7] = flat[:, 4:7] @ M.T / 100.0
    return out.reshape(shape + (7,))


class Rig:
    def __init__(self):
        sk = js_ue.load_skeleton()
        self.skeleton = sk
        self.joints = [JS_TO_BF2.get(n, n) for n in sk.names]
        self.parents = list(sk.parents)
        self._rest = to_bf2(sk.pose)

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


def root_turn_into_body(local):
    """The forward diagonal jogs turn their root (`origin`) toward the diagonal and play the body relative
    to it; the retarget takes the character relative to its path joint (the root), so the turn was lost:
    in game the hips faced ahead and the chest 28 degrees toward the other diagonal. The root's turn is
    put on the bones it carries and the root left unturned, so the clip keeps where its body faces."""
    sk = rig().skeleton
    o = sk.index["origin"]
    turn = Rotation.from_quat(local[:, o, :4])
    rest = Rotation.from_quat(np.repeat(sk.pose[None, o, :4], len(local), 0))
    delta = turn * rest.inv()                           # the root's turn from its rest
    if np.abs(delta.magnitude()).max() < 1e-4:
        return local
    out = local.copy()
    out[:, o, :4] = rest.as_quat()
    for i, p in enumerate(sk.parents):
        if p == o:
            # child world = root * child local: with the root at rest, the child takes rest^-1 * root * child
            r = rest.inv() * turn * Rotation.from_quat(local[:, i, :4])
            out[:, i, :4] = r.as_quat()
            out[:, i, 4:7] = (rest.inv() * turn).apply(local[:, i, 4:7])
    return out


def velocity(local, fps):
    """The ground velocity (cm/s, Unreal x, y) a clip played in place stands for: against the way a
    planted foot (the lowest ball, within 2 cm) slides under the body, averaged over those frames."""
    sk = rig().skeleton
    w = sk.world(local)
    moves = []
    for s in "lr":
        p = w[:, sk.index[f"{s}_ball"], :3, 3]
        low = p[:, 2] < p[:, 2].min() + 2.0
        planted = low[1:] & low[:-1]
        if planted.any():
            moves.append(-np.diff(p[:, :2], axis=0)[planted].mean(axis=0))
    return np.mean(moves, axis=0) * fps if moves else np.zeros(2)


class Clip:
    """A Jedi: Survivor clip by package path (swgame/content/...).

    Its clips play in place; Battlefront II's travel along their path joint, and the retarget takes
    the character relative to it (bf2_retarget.Retarget.in_place). So the path joint (`origin`) is
    moved here at the velocity the feet show (velocity): a planted foot then stands on the ground,
    as in Battlefront II's clips (bf2_sets.steps finds the footfalls by that), and the retarget
    takes the motion off again."""

    def __init__(self, name):
        name = name.split("#")[0]                       # (options for js_retarget, after a #)
        src = js_ue.read_clip(name, rig().skeleton)
        src.local = root_turn_into_body(src.local)
        self.source = src
        self.name, self.fps, self.codec, self.additive = name, src.fps, "js:" + src.codec, False
        local = src.local.copy()
        v = velocity(src.local, src.fps)
        origin = rig().skeleton.index["origin"]
        t = np.arange(len(local)) / src.fps
        local[:, origin, 4] += v[0] * t
        local[:, origin, 5] += v[1] * t
        self.local = to_bf2(local)
        self.animated, self.unknown = set(src.animated) | {origin}, []

    @property
    def frames(self):
        return len(self.local)
