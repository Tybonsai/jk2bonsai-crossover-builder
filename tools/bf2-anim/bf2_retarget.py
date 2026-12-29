"""Battlefront II clips on Zero Company's skeleton, for the hybrid player skeleton (tools/zc-anim).

    python bf2_retarget.py check C_Luke_Stand_Run_Fwd_04      # numbers: feet, limb directions
    python bf2_retarget.py figure L_Luke_Stand_Idle_01 ...     # source beside result, stick figures

read_clip(name, skeleton) returns the same object zca_ue.read_clip does (local transforms of every
Zero Company bone per frame), so build_zc_humanoid.py takes "bf2:<clip>" wherever it takes a Zero
Company asset.

Spaces. Battlefront II: metres, Y up, the character faces +Z, its left is +X. Zero Company (Unreal):
centimetres, Z up, faces +Y, left is +X. So p_zc = 100 * (x, z, y): the Y/Z swap M.

Method, per frame:
  * The character is taken relative to its AITrajectory joint (the path it moves along), so a
    locomotion cycle plays in place, as JK2's do. That joint's own axes are turned a quarter from
    the character's, so "relative" means relative to how far it has moved and turned from its rest.
  * Each mapped bone takes the source joint's world rotation since its rest pose, applied to the
    Zero Company bone's rest orientation after turning that so its limb points where the source's
    rest limb points: R = M Rs Rs_rest^-1 M^T . P . Rt_rest, with P from the two rest poses
    (direction to the child joint; a second axis for pelvis, spine, hands, feet, elbows).
  * Collarbones are the exception: they take the source collarbone's movement since its rest pose
    from their own rest pose (the chest's alignment, not one of their own). Battlefront II's
    collarbone slopes 20 degrees down and 14 back at rest and is 11.6 cm long; Zero Company's is
    nearly level (4 down) and 17.7 cm. Pointing the long one where the short one points dropped
    and narrowed the shoulders in every clip: 8 to 19 degrees below rest in the gun and grenade
    poses, where Zero Company's own gun animations hold them at rest or above (its rifle aim +22,
    pistol +5 and +29, grenade +3 and +6: tools/mods/check_shoulders.py). The arms still point
    where the source's do, so the hands go with the shoulders; they also end a little further
    apart, so where both hands are on a weapon the left one is put back at the distance from the
    right one that it had (a two-bone solve of the left arm).
  * The pelvis travels as the source's hips do, scaled by the leg-length ratio.
  * Legs: the ankles are put where the source's are (scaled the same way) by two-bone IK, keeping
    the retargeted knee direction. Without it the different hip widths and leg lengths let planted
    feet slide and sink; the footwork is what these clips are for.
  * The weapon: Battlefront II animates a weapon joint (Wep_Root: +Z along the barrel, +Y up; a
    lightsaber's blade is +Y). Its rotation per frame is returned with the clip (`weapon`), and the
    builder aims JK2's weapon tag by it, so a rifle points and a saber stands as in the source.

A name "<pose>+<additive clip>" layers additive clips on a pose first (see bf2_clip.Clip).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "zc-anim"))
sys.path.insert(0, str(HERE.parent))
import bf2_clip  # noqa: E402

M = np.array([[1.0, 0, 0], [0, 0, 1], [0, 1, 0]])          # Battlefront II axes -> Zero Company axes
TWO_HANDED = 45.0          # hands nearer than this (Zero Company cm) are on one weapon,
TWO_HANDED_FADE = 10.0     # fading in over this much
CLAVICLE_FLOOR = -2.0      # degrees from the Zero Company rest pose: a collarbone lower than this against the chest
CLAVICLE_BELOW = 0.3       # keeps this share of what is below it (Zero Company's own gun clips never pass -3)
KNEE_FACE = (0.10, 0.26)   # the sine of the thigh's lean from the hip-ankle line: below the first the knee points
                           # where the leg's bones face, above the second where the source's thigh leans (6 and 15 degrees)
FINGERS = (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("pinky", "Pinky"))


def bone_map():
    """Zero Company bone -> Battlefront II joint."""
    m = {"pelvis": "Hips", "spine_01": "Spine", "spine_02": "Spine1", "spine_03": "Spine2", "spine_04": "Spine2",
         "neck_01": "Neck", "neck_02": "Neck1", "head": "Head"}
    for s, side in (("l", "Left"), ("r", "Right")):
        m.update({f"clavicle_{s}": f"{side}Shoulder", f"upperarm_{s}": f"{side}Arm", f"lowerarm_{s}": f"{side}ForeArm",
                  f"hand_{s}": f"{side}Hand", f"thigh_{s}": f"{side}UpLeg", f"calf_{s}": f"{side}Leg",
                  f"foot_{s}": f"{side}Foot", f"ball_{s}": f"{side}ToeBase"})
        for zc, bf in FINGERS:
            if zc != "thumb":
                m[f"{zc}_metacarpal_{s}"] = f"{side}Hand{bf}0"
            for j in (1, 2, 3):
                m[f"{zc}_0{j}_{s}"] = f"{side}Hand{bf}{j}"
    return m


def frame(primary, secondary):
    """Columns x (along primary), y (secondary, made square to it), z."""
    x = primary / np.linalg.norm(primary)
    y = secondary - np.dot(secondary, x) * x
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1)


class Retarget:
    def __init__(self, skeleton, source=None):
        """source: the module the clips come from (rig(), world(), Clip): Battlefront II's, or one
        that presents another game's in its terms (tools/js-anim/js_bf2.py: Jedi: Survivor)."""
        self.zc = skeleton
        self.src = source or bf2_clip
        self.rig = self.src.rig()
        self.map = {z: b for z, b in bone_map().items() if z in skeleton.index and b in self.rig.joints}
        zw = skeleton.world()
        self.zc_rest_rot = {n: zw[skeleton.index[n]][:3, :3] for n in self.map}
        zp = {n: zw[i][:3, 3] for n, i in skeleton.index.items()}
        rest = self.src.world(self.rig.rest()[None], self.rig.parents)[0]
        self.bf_index = {n: i for i, n in enumerate(self.rig.joints)}
        self.path_rest = np.linalg.inv(rest[self.bf_index["AITrajectory"]])
        self.bf_rest_rot = {n: rest[i][:3, :3] for n, i in self.bf_index.items()}
        bp = {n: M @ rest[i][:3, 3] * 100.0 for n, i in self.bf_index.items()}
        up, forward, lateral = np.array([0.0, 0, 1]), np.array([0.0, 1, 0]), np.array([1.0, 0, 0])
        self.align = {}
        self.clavicle_pointing = {}

        def pair(zc_bone, zc_frame, bf_frame):
            self.align[zc_bone] = bf_frame @ zc_frame.T          # P: target rest frame onto the source's

        pair("pelvis", frame(zp["thigh_l"] - zp["thigh_r"], zp["spine_01"] - zp["pelvis"]),
             frame(bp["LeftUpLeg"] - bp["RightUpLeg"], bp["Spine"] - bp["Hips"]))
        for zc_bone, zc_next, bf_bone, bf_next in (("spine_01", "spine_02", "Spine", "Spine1"), ("spine_02", "spine_03", "Spine1", "Spine2"),
                                                   ("spine_03", "neck_01", "Spine2", "Neck"), ("spine_04", "neck_01", "Spine2", "Neck"),
                                                   ("neck_01", "neck_02", "Neck", "Neck1"), ("neck_02", "head", "Neck1", "Head")):
            pair(zc_bone, frame(zp[zc_next] - zp[zc_bone], lateral), frame(bp[bf_next] - bp[bf_bone], lateral))
        self.align["head"] = np.eye(3)                          # both heads are upright and face forward at rest
        for s, side in (("l", "Left"), ("r", "Right")):
            z = lambda n: zp[f"{n}_{s}"]                                               # noqa: E731
            b = lambda n: bp[f"{side}{n}"]                                              # noqa: E731
            pair(f"clavicle_{s}", frame(z("upperarm") - z("clavicle"), up), frame(b("Arm") - b("Shoulder"), up))
            self.clavicle_pointing[f"clavicle_{s}"] = self.align[f"clavicle_{s}"]     # as it was: see convert
            parent = skeleton.names[skeleton.parents[skeleton.index[f"clavicle_{s}"]]]
            while parent not in self.align:                                           # the chest bone it hangs from
                parent = skeleton.names[skeleton.parents[skeleton.index[parent]]]
            self.align[f"clavicle_{s}"] = self.align[parent]
            # the elbow's plane fixes the upper arm's roll, and the forearm's
            pair(f"upperarm_{s}", frame(z("lowerarm") - z("upperarm"), z("hand") - z("lowerarm")),
                 frame(b("ForeArm") - b("Arm"), b("Hand") - b("ForeArm")))
            pair(f"lowerarm_{s}", frame(z("hand") - z("lowerarm"), z("upperarm") - z("lowerarm")),
                 frame(b("Hand") - b("ForeArm"), b("Arm") - b("ForeArm")))
            pair(f"hand_{s}", frame(z("middle_01") - z("hand"), z("pinky_01") - z("index_01")),
                 frame(b("HandMiddle1") - b("Hand"), b("HandPinky1") - b("HandIndex1")))
            across_z, across_b = z("pinky_01") - z("index_01"), b("HandPinky1") - b("HandIndex1")
            for zc, bf in FINGERS:
                chain_z = ([f"{zc}_metacarpal"] if zc != "thumb" else []) + [f"{zc}_0{j}" for j in (1, 2, 3)]
                chain_b = ([f"Hand{bf}0"] if zc != "thumb" else []) + [f"Hand{bf}{j}" for j in (1, 2, 3)]
                for k in range(len(chain_z)):
                    a = min(k, len(chain_z) - 2)
                    pair(f"{chain_z[k]}_{s}", frame(z(chain_z[a + 1]) - z(chain_z[a]), across_z),
                         frame(b(chain_b[a + 1]) - b(chain_b[a]), across_b))
            pair(f"thigh_{s}", frame(z("calf") - z("thigh"), forward), frame(b("Leg") - b("UpLeg"), forward))
            pair(f"calf_{s}", frame(z("foot") - z("calf"), forward), frame(b("Foot") - b("Leg"), forward))
            pair(f"foot_{s}", frame(z("ball") - z("foot"), up), frame(b("ToeBase") - b("Foot"), up))
            self.align[f"ball_{s}"] = self.align[f"foot_{s}"]
        leg = lambda p, a, b_, c: np.linalg.norm(p[b_] - p[a]) + np.linalg.norm(p[c] - p[b_])      # noqa: E731
        self.leg_ratio = leg(zp, "thigh_l", "calf_l", "foot_l") / leg(bp, "LeftUpLeg", "LeftLeg", "LeftFoot")
        self.zp = zp
        self.order = [n for n in skeleton.names if n in self.map]            # parents before children

    def in_place(self, clip):
        """World matrices per frame and joint, relative to the path the character moves along."""
        w = self.src.world(clip.local, self.rig.parents)
        return np.linalg.inv(w[:, self.bf_index["AITrajectory"]] @ self.path_rest)[:, None] @ w

    def convert(self, clip, plant=False):
        """A bf2_clip.Clip -> (frames, Zero Company bones, 10) local transforms.

        plant: a clip the character stands still in. Battlefront II layers breathing on a held pose
        as an additive clip, which rocks the hips and swings the legs under them (it keeps the feet
        on the ground itself, while the game runs): the ankles travelled 1.6 to 5 JK2 units in the
        gun and grenade idles, and the feet slid on the floor. Planted, both feet stay where and as
        they are in the clip's first frame and the legs bend to the hips' movement."""
        zc, bi = self.zc, self.bf_index
        frames = clip.frames
        forward = np.array([0.0, 1.0, 0.0])
        w = self.in_place(clip)
        rot = {}
        for n in self.order:
            src = self.map[n]
            delta = M @ w[:, bi[src], :3, :3] @ self.bf_rest_rot[src].T @ M.T
            rot[n] = delta @ self.align[n] @ self.zc_rest_rot[n]
        scale = 100.0 * self.leg_ratio
        pos = lambda joint: (w[:, bi[joint], :3, 3] @ M.T) * scale                           # noqa: E731
        pelvis = pos("Hips")
        # legs: the ankle where the source's is, the knee on the side the retargeted knee is
        for s, side in (("l", "Left"), ("r", "Right")):
            thigh, calf, foot = f"thigh_{s}", f"calf_{s}", f"foot_{s}"
            hip = pelvis + np.einsum("fij,j->fi", rot["pelvis"], self.zc_rest_rot["pelvis"].T @ (self.zp[thigh] - self.zp["pelvis"]))
            l1, l2 = np.linalg.norm(self.zp[calf] - self.zp[thigh]), np.linalg.norm(self.zp[foot] - self.zp[calf])
            target = pos(f"{side}Foot")
            if plant:
                target = np.repeat(target[:1], frames, axis=0)
                for n in (foot, f"ball_{s}"):                              # the foot and its toes keep their attitude too
                    rot[n] = np.repeat(rot[n][:1], frames, axis=0)
            to = target - hip
            dist = np.linalg.norm(to, axis=1)
            reach = np.clip(dist, abs(l1 - l2) + 1e-3, l1 + l2 - 1e-3)
            axis = to / dist[:, None]
            # the knee direction the plain retarget gives, made square to the hip-ankle line
            d1 = np.einsum("fij,j->fi", rot[thigh], self.zc_rest_rot[thigh].T @ (self.zp[calf] - self.zp[thigh]))
            pole = d1 - (d1 * axis).sum(1, keepdims=True) * axis
            norm = np.linalg.norm(pole, axis=1, keepdims=True)
            # A source leg locked straight (Rey's walk holds one so for six frames of 54) has its thigh
            # along its own hip-ankle line: against this skeleton's line, which the other hip width
            # tilts a little, what is left of it points anywhere, while the leg here still has to bend
            # (36 degrees in those frames). The knee went to the side or behind for those frames. There
            # the knee points where the thigh and the calf themselves face: their rest pose's forward,
            # carried along (the kneecap). Faded in below KNEE_FACE of the thigh's lean from the line.
            face = (np.einsum("fij,j->fi", rot[thigh], self.zc_rest_rot[thigh].T @ forward)
                    + np.einsum("fij,j->fi", rot[calf], self.zc_rest_rot[calf].T @ forward))
            face = face - (face * axis).sum(1, keepdims=True) * axis
            face = face / np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-9)
            lean = norm / np.linalg.norm(d1, axis=1, keepdims=True)                       # the sine of the angle
            own = np.clip((lean - KNEE_FACE[0]) / (KNEE_FACE[1] - KNEE_FACE[0]), 0.0, 1.0)
            pole = own * pole / np.maximum(norm, 1e-9) + (1.0 - own) * face
            norm = np.linalg.norm(pole, axis=1, keepdims=True)
            pole = np.where(norm > 1e-6, pole / np.maximum(norm, 1e-6), face)
            along = (l1 * l1 - l2 * l2 + reach * reach) / (2 * reach)
            out = np.sqrt(np.maximum(l1 * l1 - along * along, 0.0))
            knee = hip + axis * along[:, None] + pole * out[:, None]
            ankle = hip + axis * reach[:, None]
            d2 = np.einsum("fij,j->fi", rot[calf], self.zc_rest_rot[calf].T @ (self.zp[foot] - self.zp[calf]))
            rot[thigh] = _turn(d1, knee - hip) @ rot[thigh]
            rot[calf] = _turn(d2, ankle - knee) @ rot[calf]
        # collarbones: the source drops them in passing (11 degrees below rest drawing a pistol), which on
        # Zero Company's long, level collarbone is a sloped shoulder; what is below the floor is softened.
        # The arms keep pointing where they point: only the shoulder joint comes up.
        up = np.array([0.0, 0.0, 1.0])
        for s in "lr":
            n = f"clavicle_{s}"
            parent = zc.names[zc.parents[zc.index[n]]]
            bone = self.zp[f"upperarm_{s}"] - self.zp[n]
            bone = bone / np.linalg.norm(bone)
            d = np.einsum("fij,j->fi", rot[n], self.zc_rest_rot[n].T @ bone)
            chest_up = np.einsum("fij,j->fi", rot[parent], self.zc_rest_rot[parent].T @ up)
            rise = np.degrees(np.arcsin(np.clip((d * chest_up).sum(1), -1, 1)) - np.arcsin(bone @ up))
            lift = np.radians(np.where(rise < CLAVICLE_FLOOR, (CLAVICLE_FLOOR - rise) * (1.0 - CLAVICLE_BELOW), 0.0))
            axis = np.cross(d, chest_up)
            axis = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
            rot[n] = Rotation.from_rotvec(axis * lift[:, None]).as_matrix() @ rot[n]

        def to_local(rotations):
            local = np.repeat(zc.pose[None], frames, 0)
            for n in self.order:
                i = zc.index[n]
                parent = zc.names[zc.parents[i]]
                r = rotations[n] if parent not in rotations else np.swapaxes(rotations[parent], 1, 2) @ rotations[n]
                local[:, i, :4] = _quats(r)
            local[:, zc.index["pelvis"], 4:7] = pelvis
            return local

        # both hands on a weapon: the left one back at the distance from the right one that it had with
        # the collarbones pointing where the source's point (which is how the two-handed poses were set)
        before = dict(rot)
        for n, align in self.clavicle_pointing.items():
            delta = M @ w[:, bi[self.map[n]], :3, :3] @ self.bf_rest_rot[self.map[n]].T @ M.T
            before[n] = delta @ align @ self.zc_rest_rot[n]
        was, now = zc.world(to_local(before)), zc.world(to_local(rot))
        at = lambda world, n: world[:, zc.index[n], :3, 3]                                   # noqa: E731
        apart = np.linalg.norm(at(was, "hand_l") - at(was, "hand_r"), axis=1)
        both = np.clip((TWO_HANDED - apart) / TWO_HANDED_FADE, 0.0, 1.0)[:, None]
        target = at(now, "hand_l") + both * (at(now, "hand_r") + at(was, "hand_l") - at(was, "hand_r") - at(now, "hand_l"))
        shoulder, elbow, wrist = at(now, "upperarm_l"), at(now, "lowerarm_l"), at(now, "hand_l")
        l1, l2 = np.linalg.norm(self.zp["lowerarm_l"] - self.zp["upperarm_l"]), np.linalg.norm(self.zp["hand_l"] - self.zp["lowerarm_l"])
        to = target - shoulder
        dist = np.linalg.norm(to, axis=1)
        reach = np.clip(dist, abs(l1 - l2) + 1e-3, l1 + l2 - 1e-3)
        axis = to / np.maximum(dist, 1e-9)[:, None]
        pole = (elbow - shoulder) - ((elbow - shoulder) * axis).sum(1, keepdims=True) * axis
        norm = np.linalg.norm(pole, axis=1, keepdims=True)
        pole = np.where(norm > 1e-6, pole / np.maximum(norm, 1e-6), [0.0, 0.0, -1.0])
        along = (l1 * l1 - l2 * l2 + reach * reach) / (2 * reach)
        out = np.sqrt(np.maximum(l1 * l1 - along * along, 0.0))
        new_elbow = shoulder + axis * along[:, None] + pole * out[:, None]
        turn_upper = _turn(elbow - shoulder, new_elbow - shoulder)
        turn_fore = _turn(np.einsum("fij,fj->fi", turn_upper, wrist - elbow), shoulder + axis * reach[:, None] - new_elbow) @ turn_upper
        rot["upperarm_l"] = turn_upper @ rot["upperarm_l"]
        rot["lowerarm_l"] = turn_fore @ rot["lowerarm_l"]
        return to_local(rot)


def _turn(a, b):
    """(F, 3) directions -> (F, 3, 3): the smallest rotation per frame taking a onto b."""
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis, axis=1, keepdims=True)
    angle = np.arctan2(s[:, 0], (a * b).sum(1))
    axis = np.where(s > 1e-9, axis / np.maximum(s, 1e-9), [1.0, 0.0, 0.0])
    return Rotation.from_rotvec(axis * angle[:, None]).as_matrix()


def _quats(r):
    """(F, 3, 3) -> (F, 4) xyzw, neighbours on the same side."""
    q = Rotation.from_matrix(r).as_quat()
    flip = np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))
    q[1:] *= flip[:, None]
    return q


_retarget = {}


def read_clip(name, skeleton=None, plant=False):
    """A Battlefront II clip as a zca_ue.Clip on the Zero Company skeleton. plant: see convert."""
    import zca_ue
    skeleton = skeleton or zca_ue.load_skeleton()
    if id(skeleton) not in _retarget:
        _retarget[id(skeleton)] = Retarget(skeleton)
    rt = _retarget[id(skeleton)]
    clip = bf2_clip.Clip(name)
    if clip.additive:
        raise SystemExit(f"{name} is an additive clip: it only makes sense on top of another")
    local = rt.convert(clip, plant)
    animated = np.array(sorted(skeleton.index[n] for n in rt.map))
    out = zca_ue.Clip(name, local, clip.fps, animated, "bf2:" + clip.codec)
    # how fast the character moves along its path in this clip (Zero Company cm per second), which
    # the in-place result no longer shows: the builder matches the playback rate to JK2's speed
    path = bf2_clip.world(clip.local, rt.rig.parents)[:, rt.bf_index["AITrajectory"], :3, 3]
    seconds = max(clip.frames - 1, 1) / clip.fps
    out.travel = float(np.linalg.norm(path[-1] - path[0])) * 100.0 * rt.leg_ratio / seconds
    # the weapon's rotation per frame from pointing straight ahead, upright (Zero Company axes)
    out.weapon = None
    if rt.bf_index["Wep_Root"] in clip.animated:
        out.weapon = M @ rt.in_place(clip)[:, rt.bf_index["Wep_Root"], :3, :3] @ M.T
    return out


if __name__ == "__main__":
    import zca_ue
    cmd, names = sys.argv[1], sys.argv[2:]
    sk = zca_ue.load_skeleton()
    rt = Retarget(sk)
    print(f"mapped {len(rt.map)} bones, leg ratio {rt.leg_ratio:.3f}")
    for name in names:
        src = bf2_clip.Clip(name)
        local = rt.convert(src)
        zw = sk.world(local)
        w = rt.in_place(src)
        worst = 0.0
        for zc_a, zc_b, bf_a, bf_b in (("upperarm_l", "lowerarm_l", "LeftArm", "LeftForeArm"), ("lowerarm_r", "hand_r", "RightForeArm", "RightHand"),
                                       ("thigh_l", "calf_l", "LeftUpLeg", "LeftLeg"), ("calf_r", "foot_r", "RightLeg", "RightFoot"),
                                       ("spine_01", "spine_03", "Spine", "Spine2"), ("neck_01", "head", "Neck", "Head")):
            a = zw[:, sk.index[zc_b], :3, 3] - zw[:, sk.index[zc_a], :3, 3]
            b = (w[:, rt.bf_index[bf_b], :3, 3] - w[:, rt.bf_index[bf_a], :3, 3]) @ M.T
            cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
            worst = max(worst, float(np.degrees(np.arccos(np.clip(cos, -1, 1))).max()))
        feet = np.stack([zw[:, sk.index[f"foot_{s}"], :3, 3] for s in "lr"])
        src_feet = np.stack([(w[:, rt.bf_index[f"{side}Foot"], :3, 3] @ M.T) * 100 * rt.leg_ratio for side in ("Left", "Right")])
        print(f"{name}: {src.frames} frames; limb directions within {worst:.1f} degrees of the source; ankles within"
              f" {np.linalg.norm(feet - src_feet, axis=2).max():.2f} cm; lowest ankle {feet[..., 2].min():.1f} cm"
              f" (rest {rt.zp['foot_l'][2]:.1f}); pelvis height {zw[:, sk.index['pelvis'], 2, 3].min():.1f}"
              f"-{zw[:, sk.index['pelvis'], 2, 3].max():.1f} cm")
