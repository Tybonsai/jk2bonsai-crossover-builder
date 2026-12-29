"""Jedi: Survivor clips on the Zero Company skeleton, for the hybrid player skeleton (tools/zc-anim).

    python tools/js-anim/js_retarget.py check <asset> ...    # limb directions, ankles, travel speed

read_clip(asset, skeleton) returns what zca_ue.read_clip does, so build_zc_humanoid.py takes
"js:<asset>" (a package path, swgame/content/...) wherever it takes a Zero Company asset. The
retarget is Battlefront II's (tools/bf2-anim/bf2_retarget.py: rest poses aligned limb by limb,
the ankles put where the source's are by two-bone IK, the pelvis travelling as the source's
scaled by the leg lengths), fed by js_bf2, which presents the hero rig in its terms.

The clips play in place, so how fast the character travels in one is measured from its feet: the
speed a planted foot (the lowest, within 2 cm) slides back under the body, the median over the
frames it is planted, both feet averaged, in Zero Company centimetres (times the leg ratio). The
builder plays the clip faster to match JK2's speed with it.

The ankle joints sit higher above the floor at rest here (9.6 cm) than in Jedi: Survivor (7.7):
the body is lifted by the difference (after the leg ratio), so a foot on the floor stays on it.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "bf2-anim"))
sys.path.insert(0, str(HERE.parent / "zc-anim"))
sys.path.insert(0, str(HERE.parent))
import js_bf2  # noqa: E402
import js_ue  # noqa: E402

_retarget = {}


def retarget(skeleton):
    import bf2_retarget
    if id(skeleton) not in _retarget:
        _retarget[id(skeleton)] = bf2_retarget.Retarget(skeleton, js_bf2)
    return _retarget[id(skeleton)]


def travel(clip):
    """cm per second (Jedi: Survivor's) a clip played in place travels at."""
    sk = js_bf2.rig().skeleton
    w = sk.world(clip.source.local)
    speeds = []
    for s in "lr":
        p = w[:, sk.index[f"{s}_ball"], :3, 3]
        low = p[:, 2] < p[:, 2].min() + 2.0
        v = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) * clip.fps
        planted = low[1:] & low[:-1]
        if planted.any():
            speeds.append(float(np.median(v[planted])))
    return float(np.mean(speeds)) if speeds else 0.0


def square_chest(skeleton, local):
    """The chest turned to face the view on average: what its shoulders face, taken off by the three
    lower spine bones a third each (the arms, neck and head go with them). Battlefront II's medium
    style runs its forward diagonals with the hips turned into the run (38 and 42 degrees in game) and
    the chest to the view (2); Jedi: Survivor's forward diagonal jog leaves the chest 16 degrees into
    the run, its target-facing strafe being played with the camera beside the hero."""
    from scipy.spatial.transform import Rotation
    w = skeleton.world(local)
    v = w[:, skeleton.index["upperarm_l"], :3, 3] - w[:, skeleton.index["upperarm_r"], :3, 3]
    yaw = np.arctan2(-v[:, 1], v[:, 0])                 # left positive: forward is (-v_y, v_x)
    mean = float(np.arctan2(np.sin(yaw).mean(), np.cos(yaw).mean()))
    out = local.copy()
    spine = ["spine_01", "spine_02", "spine_03"]
    world_rot = {n: Rotation.from_matrix(w[:, skeleton.index[n], :3, :3]) for n in spine}
    parent = skeleton.names[skeleton.parents[skeleton.index["spine_01"]]]
    parent_rot = Rotation.from_matrix(w[:, skeleton.index[parent], :3, :3])
    for k, n in enumerate(spine, 1):
        # a turn of -mean * k/3 about the vertical, left positive: the math angle is its negative
        world_rot[n] = Rotation.from_rotvec(np.tile([0.0, 0.0, mean * k / 3], (len(local), 1))) * world_rot[n]
        up = parent_rot if k == 1 else world_rot[spine[k - 2]]
        out[:, skeleton.index[n], :4] = (up.inv() * world_rot[n]).as_quat()
    return out


def read_clip(name, skeleton=None, plant=False):
    import zca_ue
    skeleton = skeleton or zca_ue.load_skeleton()
    rt = retarget(skeleton)
    options = name.split("#")[1:]
    clip = js_bf2.Clip(name)
    local = rt.convert(clip, plant)
    # the ankle joint sits 7.7 cm above the floor at rest in Jedi: Survivor, 9.6 in Zero Company: scaled
    # by the leg ratio alone the ankles land 2.7 cm low and the feet sink into the floor. The whole body
    # is lifted by that (the pelvis carries everything; the legs are already solved)
    sk = js_bf2.rig().skeleton
    lift = rt.zp["foot_l"][2] - sk.world()[sk.index["l_ankle"], 2, 3] * rt.leg_ratio
    local[:, skeleton.index["pelvis"], 6] += lift
    if "square" in options:
        local = square_chest(skeleton, local)
    animated = np.array(sorted(skeleton.index[n] for n in rt.map))
    out = zca_ue.Clip(name.split("#")[0].rsplit("/", 1)[-1], local, clip.fps, animated, clip.codec)
    out.travel = travel(clip) * rt.leg_ratio
    out.weapon = None
    return out


if __name__ == "__main__":
    import zca_ue
    sk = zca_ue.load_skeleton()
    rt = retarget(sk)
    print(f"mapped {len(rt.map)} bones, leg ratio {rt.leg_ratio:.3f}")
    for name in sys.argv[2:]:
        clip = read_clip(name, sk)
        zw = sk.world(clip.local)
        feet = np.stack([zw[:, sk.index[f"foot_{s}"], :3, 3] for s in "lr"])
        print(f"{clip.name}: {len(clip.local)} frames at {clip.rate} fps; travels {clip.travel:.0f} cm/s; lowest ankle "
              f"{feet[..., 2].min():.1f} cm (rest {rt.zp['foot_l'][2]:.1f}); pelvis height "
              f"{zw[:, sk.index['pelvis'], 2, 3].min():.1f}-{zw[:, sk.index['pelvis'], 2, 3].max():.1f} cm")
