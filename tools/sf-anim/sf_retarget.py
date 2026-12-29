"""Starfield clips on the Zero Company skeleton, for the hybrid player skeleton (tools/zc-anim).

    python tools/sf-anim/sf_retarget.py check <name> ...     # travel speed, ankles, pelvis

read_clip(name, skeleton) returns what zca_ue.read_clip does, so build_zc_humanoid.py takes
"sf:<name>" (under meshes/actors/human/animations/, e.g. melee/unarmed/jogforward; "#mirror" after
it for the mirrored clip). The retarget is Battlefront II's (bf2_retarget.Retarget), fed by
sf_bf2, which presents Starfield's rig and clips in its terms. The ankles are lifted to Zero
Company's rest height as for Jedi: Survivor (js_retarget), and the lowest ankle of the clip put
there. "#square" turns the chest to face the view (js_retarget.square_chest). The travel speed is the clip's own
(its centre of mass from the first frame to the last), in Zero Company centimetres.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "bf2-anim"))
sys.path.insert(0, str(HERE.parent / "zc-anim"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "js-anim"))
import sf_bf2  # noqa: E402


def facing(skeleton, local):
    """Degrees (left positive) the hips and the chest face, averaged over the clip."""
    w = skeleton.world(local)
    out = []
    for a, b in (("thigh_l", "thigh_r"), ("upperarm_l", "upperarm_r")):
        v = w[:, skeleton.index[a], :3, 3] - w[:, skeleton.index[b], :3, 3]
        yaw = np.arctan2(-v[:, 1], v[:, 0])
        out.append(float(np.degrees(np.arctan2(np.sin(yaw).mean(), np.cos(yaw).mean()))))
    return out

_retarget = {}


def retarget(skeleton):
    import bf2_retarget
    if id(skeleton) not in _retarget:
        _retarget[id(skeleton)] = bf2_retarget.Retarget(skeleton, sf_bf2)
    return _retarget[id(skeleton)]


def read_clip(name, skeleton=None, plant=False):
    import zca_ue
    skeleton = skeleton or zca_ue.load_skeleton()
    rt = retarget(skeleton)
    clip = sf_bf2.Clip(name)
    local = rt.convert(clip, plant)
    # the ankle's rest height: Starfield's against Zero Company's (the body lifted by the difference)
    sf = sf_bf2.rig().sf
    _rot, pos = sf_bf2.sf_world(sf.local_q[None], sf.pos[None], sf)
    lift = rt.zp["foot_l"][2] - pos[0, sf.index["L_Foot"], 2] * 100.0 * rt.leg_ratio
    local[:, skeleton.index["pelvis"], 6] += lift
    # and onto the floor: Starfield's walks keep the planted ankle 3 cm above its rest height (the jogs
    # do not), so the lowest ankle of the clip is brought to the rest height
    zw = skeleton.world(local)
    low = min(zw[:, skeleton.index[f"foot_{s}"], 2, 3].min() for s in "lr")
    local[:, skeleton.index["pelvis"], 6] += rt.zp["foot_l"][2] - low
    if "square" in name.split("#")[1:]:
        import js_retarget
        local = js_retarget.square_chest(skeleton, local)
    animated = np.array(sorted(skeleton.index[n] for n in rt.map))
    out = zca_ue.Clip(name.split("#")[0].rsplit("/", 1)[-1], local, clip.fps, animated, clip.codec)
    out.travel = float(np.linalg.norm(clip.velocity)) * 100.0 * rt.leg_ratio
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
        print(f"{name}: {len(clip.local)} frames; travels {clip.travel:.0f} cm/s ({clip.travel * 0.3454:.0f} JK2 units/s); "
              f"lowest ankle {feet[..., 2].min():.1f} cm (rest {rt.zp['foot_l'][2]:.1f}); pelvis "
              f"{zw[:, sk.index['pelvis'], 2, 3].min():.1f}-{zw[:, sk.index['pelvis'], 2, 3].max():.1f} cm; "
              f"ankle fore-aft {feet[0, :, 1].min():.1f}..{feet[0, :, 1].max():.1f}; hips %.0f, chest %.0f deg" % tuple(facing(sk, clip.local)))
