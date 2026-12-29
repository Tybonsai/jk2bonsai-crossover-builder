"""The hybrid player skeleton: Zero Company's joints and hierarchy, JK2's control-bone names.

Why a hybrid. Ghoul2 stores, per frame and bone, the bone's skinning delta relative to its
parent's delta (world = skin @ BasePoseMat, skin[child] = skin[parent] @ F[child]). A skeleton whose
joints sit where Zero Company's do can therefore take Zero Company meshes with their native
weights and Zero Company clips exactly (skin = ZC world @ ZC bind^-1), with no mesh re-posing.
JK2's game code drives a few bones by name (torso/legs animation split at lower_lumbar, aim
angles on upper_lumbar/lower_lumbar/thoracic/cervical/cranium, pelvis, the Motion bolt, arm bolts
on lradius/rradius), so those names sit on the matching Zero Company bones, and each named bone's
base orientation is JK2's (rotated by the bind-pose difference) so angle overrides keep their axes.

Conversions (JK2 model space: p_jk = SCALE * BASIS @ p_ue; the bind pose stands on z = 0 as Zero
Company's does, animated frames stand on z = FLOOR = -24 as JK2's do):
  * Zero Company clip -> hybrid: exact, per kept bone.
  * JK2 frame -> hybrid: each mapped bone takes the JK2 bone's skinning rotation times S^T, where S
    turns the JK2 bind segment direction into the hybrid bind direction; so the limb points where
    JK2's does. Positions are rebuilt down the hybrid hierarchy from its own bone lengths.
    Twist: JK2 keeps swing on humerus/radius/femurYZ and adds roll on the *X bones further down;
    Unreal keeps the full rotation on upperarm/thigh and un-twists upperarm_twist_01/thigh_twist_01.
    The pelvis keeps JK2's horizontal motion (scaled by the leg-length ratio); its height is set per
    frame so the lowest ankle is as far above the floor as JK2's lowest ankle, scaled, plus the
    difference in ankle height. Planted feet therefore stay on the floor despite other hip offsets.
    Hands (from_jk(..., hands=mask)): the arms' lengths and the shoulders' places are not JK2's, so
    a hand that points where JK2's does is not where JK2's is. For the frames in the mask (the
    lightsaber animations: SABER_ANIMS) both wrists are put exactly where JK2 has them and the
    elbows are solved for (see hands_to_jk): a server traces the blade from the stock skeleton, and
    the blade on the screen should be there.
"""
import re

import numpy as np
from scipy.spatial.transform import Rotation

BASIS = np.diag([1.0, -1.0, 1.0])
FLOOR = -24.0     # JK2 animation frames are relative to the player origin: the floor is 24 below it
# hands_to_jk: how straight an arm may get (share of its length), how far a collarbone may turn to
# bring the shoulder toward a wrist out of reach (degrees), and how much of the missing reach it
# is asked for (the shoulder moves on an arc, so a little more than the distance)
REACH = 0.995
CLAVICLE_MAX = 45.0
CLAVICLE_GAIN = 1.2
STRETCH_MAX = 0.15  # how much longer an arm may be made (share of its length),
STRETCH_LAST = 1.0  # plus this much (units) where the upper body went the other arm's way,
SPINE_MAX = 4.0     # and how far the upper body may move toward the wrist (units, over four spine joints), before the hand is left short
EXCLUDE = ("ik_", "VB", "prop_", "weapon_", "FACIAL")   # sockets, IK targets and the face rig
EXCLUDE_EXACT = ("Weapon",)
RENAME = {"root": "model_root", "pelvis": "pelvis", "spine_01": "lower_lumbar", "spine_02": "upper_lumbar",
          "spine_03": "thoracic", "neck_01": "cervical", "head": "cranium",
          "upperarm_r": "rhumerus", "upperarm_l": "lhumerus", "lowerarm_r": "rradius", "lowerarm_l": "lradius",
          "hand_r": "rhand", "hand_l": "lhand"}
FINGERS = (("thumb", 1), ("index", 2), ("middle", 3), ("ring", 4), ("pinky", 5))
# The lightsaber's animations by name: attacks (A), transitions (T), returns (R), starts (S), parries
# (P), knockaways (K), broken parries (V, H), bounces (B), deflections (D), locks, the special
# attacks and the stances. In these the hands are put where JK2's are (Hybrid.from_jk, hands=).
SABER_ANIMS = re.compile(r"BOTH_(A[1-7]_|T[1-7]_|R[1-7]_|S[1-7]_|P[1-7]_|K[1-7]_|V[1-7]_|H[1-7]_|B[1-7]_|D[1-7]_|BF[12]|CCWCIRCLE"
                         r"|CWCIRCLE|LUNGE|FLIP_|JUMPFLIP|BUTTERFLY|FORCELEAP|BACKSTAB|ATTACK_BACK|CROUCHATTACK|ROLL_STAB"
                         r"|STABDOWN|SABERFAST_STANCE|SABERSLOW_STANCE|STAND2$|SABERPULL|SABERDUAL|SABERSTAFF)")


def saber_frames(anims, num_frames):
    """A mask over a skeleton's frames: those of the lightsaber animations. anims: rows of an
    animation.cfg as (name, first, count, ...)."""
    mask = np.zeros(num_frames, bool)
    for row in anims:
        if SABER_ANIMS.match(row[0]) and row[2] > 0:
            mask[row[1]:row[1] + row[2]] = True
    return mask


def jk_sources():
    """ZC bone -> (JK bone, JK bone or None, blend), and ZC bone -> (JK from, JK to, ZC from, ZC to) bind segments."""
    src = {"root": ("model_root", None, 0), "pelvis": ("pelvis", None, 0),
           "spine_01": ("lower_lumbar", None, 0), "spine_02": ("upper_lumbar", None, 0),
           "spine_03": ("thoracic", None, 0), "spine_04": ("thoracic", None, 0), "spine_05": ("thoracic", None, 0),
           "neck_01": ("cervical", None, 0), "neck_02": ("cervical", "cranium", 0.5), "head": ("cranium", None, 0)}
    seg = {"spine_01": ("lower_lumbar", "upper_lumbar", "spine_01", "spine_02"),
           "spine_02": ("upper_lumbar", "thoracic", "spine_02", "spine_03"),
           "spine_03": ("thoracic", "cervical", "spine_03", "neck_01"),
           "spine_04": ("thoracic", "cervical", "spine_03", "neck_01"),
           "spine_05": ("thoracic", "cervical", "spine_03", "neck_01"),
           "neck_01": ("cervical", "cranium", "neck_01", "head"),
           "neck_02": ("cervical", "cranium", "neck_01", "head")}
    for s in ("l", "r"):
        arm = (f"{s}humerus", f"{s}radius", f"upperarm_{s}", f"lowerarm_{s}")
        fore = (f"{s}radius", f"{s}hand", f"lowerarm_{s}", f"hand_{s}")
        leg = (f"{s}femurYZ", f"{s}tibia", f"thigh_{s}", f"calf_{s}")
        shin = (f"{s}tibia", f"{s}talus", f"calf_{s}", f"foot_{s}")
        foot = (f"{s}talus", f"{s}tarsal", f"foot_{s}", f"ball_{s}")
        src.update({
            f"clavicle_{s}": (f"{s}clavical", None, 0),
            f"upperarm_{s}": (f"{s}humerusX", None, 0),
            f"upperarm_twist_01_{s}": (f"{s}humerus", None, 0),
            f"upperarm_twist_02_{s}": (f"{s}humerus", f"{s}humerusX", 0.5),
            f"lowerarm_{s}": (f"{s}radius", None, 0),
            f"lowerarm_twist_02_{s}": (f"{s}radius", f"{s}radiusX", 0.5),
            f"lowerarm_twist_01_{s}": (f"{s}radiusX", None, 0),
            f"hand_{s}": (f"{s}hand", None, 0),
            f"thigh_{s}": (f"{s}femurX", None, 0),
            f"thigh_twist_01_{s}": (f"{s}femurYZ", None, 0),
            f"thigh_twist_02_{s}": (f"{s}femurYZ", f"{s}femurX", 0.5),
            f"calf_{s}": (f"{s}tibia", None, 0),
            f"calf_twist_01_{s}": (f"{s}tibia", None, 0),
            f"calf_twist_02_{s}": (f"{s}tibia", None, 0),
            f"foot_{s}": (f"{s}talus", None, 0),
            f"ball_{s}": (f"{s}tarsal", None, 0),
        })
        seg.update({f"clavicle_{s}": (f"{s}clavical", f"{s}humerus", f"clavicle_{s}", f"upperarm_{s}"),
                    f"upperarm_{s}": arm, f"upperarm_twist_01_{s}": arm, f"upperarm_twist_02_{s}": arm,
                    f"lowerarm_{s}": fore, f"lowerarm_twist_02_{s}": fore, f"lowerarm_twist_01_{s}": fore,
                    f"thigh_{s}": leg, f"thigh_twist_01_{s}": leg, f"thigh_twist_02_{s}": leg,
                    f"calf_{s}": shin, f"calf_twist_01_{s}": shin, f"calf_twist_02_{s}": shin,
                    f"foot_{s}": foot, f"ball_{s}": foot})
        for finger, digit in FINGERS:
            for j in (1, 2, 3):
                src[f"{finger}_0{j}_{s}"] = (f"{s}_d{digit}_j{j}", None, 0)
                a = min(j, 2)
                seg[f"{finger}_0{j}_{s}"] = (f"{s}_d{digit}_j{a}", f"{s}_d{digit}_j{a + 1}",
                                             f"{finger}_0{a}_{s}", f"{finger}_0{a + 1}_{s}")
    return src, seg


def rotation_between(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.9999:
        raise SystemExit("opposite bind directions")
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def rotations_between(a, b):
    """(F, 3) -> (F, 3) directions: the smallest rotation per row taking a onto b, as (F, 3, 3)."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis, axis=-1, keepdims=True)
    angle = np.arctan2(s[:, 0], (a * b).sum(-1))
    axis = np.where(s > 1e-9, axis / np.maximum(s, 1e-9), [1.0, 0.0, 0.0])
    return Rotation.from_rotvec(axis * angle[:, None]).as_matrix()


def frame_from(primary, secondary):
    x = primary / np.linalg.norm(primary)
    y = secondary - np.dot(secondary, x) * x
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1)


class Hybrid:
    def __init__(self, zc, jk, animated):
        """zc: zca_ue.Skeleton; jk: jk2_gla.Gla (stock skeleton); animated: ZC bone names with tracks."""
        self.zc, self.jk = zc, jk
        keep = [str(n) for n in zc.names if n in animated and not n.startswith(EXCLUDE) and n not in EXCLUDE_EXACT]
        keep = [n for n in keep if all(zc.names[a] in keep or a < 0 for a in [zc.parents[zc.index[n]]])]
        self.zc_names = keep                                   # ZC name per hybrid bone; None for Motion
        self.zc_index = [zc.index[n] for n in keep]
        jkpos = {n: jk.base[i][:3, 3] for i, n in enumerate(jk.bones)}
        zw = zc.world()
        head, feet = zw[zc.index["head"]][2, 3], min(zw[zc.index["foot_l"]][2, 3], zw[zc.index["foot_r"]][2, 3])
        self.scale = (jkpos["cranium"][2] - min(jkpos["ltalus"][2], jkpos["rtalus"][2])) / (head - feet)
        self.names = [RENAME.get(n, n) for n in keep]
        self.parents = [keep.index(zc.names[zc.parents[zc.index[n]]]) if zc.parents[zc.index[n]] >= 0 else -1 for n in keep]
        # ZC bind in JK space
        self.zc_bind = np.array([self.convert(zw[i]) for i in self.zc_index])
        pos = self.zc_bind[:, :3, 3]
        src, seg = jk_sources()
        self.src = [src.get(n) for n in keep]
        k = {n: i for i, n in enumerate(keep)}
        self.align = [np.eye(3)] * len(keep)                   # S: JK bind direction -> hybrid bind direction
        for n, (ja, jb_, za, zb) in seg.items():
            if n in k and za in k and zb in k:
                self.align[k[n]] = rotation_between(jkpos[jb_] - jkpos[ja], pos[k[zb]] - pos[k[za]])
        for s in ("l", "r"):                                   # hands: two axes, so the palm keeps its roll
            jf = frame_from(jkpos[f"{s}_d3_j1"] - jkpos[f"{s}hand"], jkpos[f"{s}_d5_j1"] - jkpos[f"{s}_d2_j1"])
            hf = frame_from(pos[k[f"middle_01_{s}"]] - pos[k[f"hand_{s}"]], pos[k[f"pinky_01_{s}"]] - pos[k[f"index_01_{s}"]])
            self.align[k[f"hand_{s}"]] = hf @ jf.T
        self.align = np.array(self.align)
        # Base pose: ZC joint positions; JK orientation (through S) on mapped bones, ZC orientation otherwise.
        self.base = self.zc_bind.copy()
        for i, s in enumerate(self.src):
            if s:
                self.base[i, :3, :3] = self.align[i] @ jk.base[jk.bone(s[0])][:3, :3]
        # Motion: JK2's root-motion bolt bone, a child of the pelvis.
        self.names.append("Motion")
        self.zc_names = list(self.zc_names) + [None]
        self.parents.append(k["pelvis"])
        motion = jk.base[jk.bone("Motion")].copy()
        motion[:3, 3] = pos[k["pelvis"]] + (jkpos["Motion"] - jkpos["pelvis"])
        self.base = np.concatenate([self.base, motion[None]])
        # rhang_tag_bone: JK2 hangs the right-hand weapon tag (*r_hand) on this bone, not on the hand,
        # and animates it per pose. A child of the hand here, keeping JK2's offset from the hand.
        self.names.append("rhang_tag_bone")
        self.zc_names.append(None)
        self.parents.append(k["hand_r"])
        tag = jk.base[jk.bone("rhang_tag_bone")].copy()
        tag[:3, 3] = pos[k["hand_r"]] + (jkpos["rhang_tag_bone"] - jkpos["rhand"])
        self.base = np.concatenate([self.base, tag[None]])
        self.bind_pos = self.base[:, :3, 3].copy()
        self.pelvis, self.motion, self.tag, self.hand_r = k["pelvis"], len(self.names) - 2, len(self.names) - 1, k["hand_r"]
        self.feet = (k["foot_l"], k["foot_r"])
        # arms: (upper arm, forearm, hand, JK2 hand) and, per bone, what follows it when the arm is solved
        self.arms = []
        for side in ("l", "r"):
            upper, fore, hand = k[f"upperarm_{side}"], k[f"lowerarm_{side}"], k[f"hand_{side}"]

            def under(bone, top):
                while bone >= 0:
                    if bone == top:
                        return True
                    bone = self.parents[bone]
                return False
            below = [i for i in range(len(self.names)) if under(i, upper)]
            clavicle = self.parents[upper]
            if self.zc_names[clavicle] != f"clavicle_{side}":
                raise SystemExit(f"upperarm_{side} does not hang from clavicle_{side}")
            chain = [i for i in range(len(self.names)) if under(i, clavicle)]
            self.arms.append({"clavicle": clavicle, "upper": upper, "fore": fore, "hand": hand, "jk_hand": f"{side}hand",
                              "with_clavicle": [i for i in chain if not under(i, upper)],
                              "with_upper": [i for i in below if not under(i, fore)],
                              "with_fore": [i for i in below if under(i, fore) and not under(i, hand)],
                              "below_clavicle": [i for i in chain if i != clavicle],
                              "below": [i for i in below if i != upper]})
        self.reach = None                                      # from_jk(hands=): how far the wrists were out of reach
        # the upper body's lean toward a wrist (hands_to_jk): a quarter of it at each of the four spine
        # joints, so a bone moves by the quarters of the joints it hangs from
        spine = [k[n] for n in ("spine_01", "spine_02", "spine_03", "spine_04")]

        def joints_above(bone):
            count = 0
            while bone >= 0:
                count += bone in spine
                bone = self.parents[bone]
            return count
        self.spine_share = [joints_above(i) / len(spine) for i in range(len(self.names))]
        # Pelvis travel: JK height above its planted ankle, times the leg-length ratio, above ours.
        def leg(p, a, b, c):
            return np.linalg.norm(p[b] - p[a]) + np.linalg.norm(p[c] - p[b])
        hp = {n: pos[i] for n, i in k.items()}
        self.leg_ratio = leg(hp, "thigh_l", "calf_l", "foot_l") / leg(jkpos, "lfemurYZ", "ltibia", "ltalus")
        self.ankle = min(hp["foot_l"][2], hp["foot_r"][2])
        self.jk_ankle = None                                   # JK2's planted ankle height: set by the builder from a standing frame

    def stock_parents(self):
        """The parent list to write into the skeleton file: as flat as the stock skeleton's.

        JK2's _humanoid.gla hangs every bone of the upper body (collarbones, arms, hands, fingers,
        the weapon's tag bone) straight from the thoracic, and every bone of the legs from the
        pelvis; only the spine and the neck are chains. A frame is the same either way, but Ghoul2
        makes what is between two frames, and the blend from one animation into the next, by
        interpolating each bone's matrix relative to its parent. A hand that hangs from the chest
        goes from one frame to the next in a straight line; a hand at the end of collarbone, upper
        arm and forearm goes along an arc. In a fast lightsaber swing, which turns the arm far in
        one frame, the blade was up to 1.6 units and 4 degrees off the stock skeleton's between
        frames although every frame matched (check_saber_ingame.py), and a server traces the blade
        on the stock skeleton. With the same parents the same frames are interpolated the same way.

        self.parents stays the body's own chain: positions are built down it (from_jk, from_zc)."""
        names = {n: i for i, n in enumerate(self.zc_names) if n}
        thoracic, pelvis, neck, spine = names["spine_03"], names["pelvis"], names["neck_01"], names["spine_01"]

        def under(bone, top):
            while bone >= 0:
                if bone == top:
                    return True
                bone = self.parents[bone]
            return False
        out = list(self.parents)
        for i in range(len(out)):
            if i != thoracic and under(i, thoracic):
                if i == neck or not under(i, neck):            # the neck and head stay a chain, as in JK2
                    out[i] = thoracic
            elif i != pelvis and under(i, pelvis) and not under(i, spine) and i != self.motion:
                out[i] = pelvis
        if any(p >= i for i, p in enumerate(out)):
            raise SystemExit("a bone would come before its parent")
        return out

    def stock_pivots(self, jk_skin):
        """The base matrices to write into the skeleton file: self.base with the three spine bones
        the game turns at run time (lower_lumbar, upper_lumbar, thoracic) pivoting where the stock
        skeleton's joints are. jk_skin: a sample of JK2 frames ((F, 72, 4, 4)).

        cgame turns those bones every frame, on top of the animation, to twist the chest toward the
        aim and to follow the view up and down, and Ghoul2 turns a bone about its base position.
        This skeleton's spine joints are 2.5, 4.6 and 6.3 units below JK2's, so the same turn moved
        the arms and the weapon a different way: a lightsaber swing over the stance (the torso
        twisted against the legs) was up to 1.6 units and 4 degrees off JK2's although every frame
        of it matched. A base position does nothing else: meshes are skinned by the frames' own
        matrices, so no animation looks different; only where the run-time turns pivot. The pivot
        is the stock joint's place in the bone's own frame, averaged over the sample (it is within
        about a unit of the stock joint in any frame)."""
        jb = self.jk.bone
        skin = self.from_jk(jk_skin)
        base = self.base.copy()
        names = {n: i for i, n in enumerate(self.zc_names) if n}
        for zc_name, jk_name in (("spine_01", "lower_lumbar"), ("spine_02", "upper_lumbar"), ("spine_03", "thoracic")):
            i = names[zc_name]
            joint = (jk_skin[:, jb(jk_name)] @ self.jk.base[jb(jk_name)])[:, :3, 3]
            local = np.einsum("fji,fj->fi", skin[:, i, :3, :3], joint - skin[:, i, :3, 3])
            base[i, :3, 3] = local.mean(0)
        return base

    def convert(self, m):
        """Unreal 4x4 (cm, left handed) -> JK2 model space."""
        out = np.eye(4)
        out[:3, :3] = BASIS @ m[:3, :3] @ BASIS
        out[:3, 3] = self.scale * (BASIS @ m[:3, 3])
        return out

    # -- Zero Company clip -> skin matrices -----------------------------------------------------
    def from_zc(self, local, tag_rot=None, tag_point=None):
        """(F, zc bones, 10) local transforms -> (F, hybrid bones, 4, 4) skin matrices.

        Motion rides the pelvis without its turn (see level). The weapon tag bone rides the right
        hand rigidly, or takes `tag_rot` ((F, 3, 3) skin rotations) while its grip point (`tag_point`
        in the bind pose, default the bone itself) stays in the hand."""
        world = self.zc.world(local)[:, self.zc_index]
        rot = BASIS @ world[..., :3, :3] @ BASIS
        rot /= np.cbrt(np.abs(np.linalg.det(rot)))[..., None, None]        # drop any animated scale
        cur = np.zeros(world.shape)
        cur[..., :3, :3] = rot
        cur[..., :3, 3] = self.scale * (world[..., :3, 3] @ BASIS)
        cur[..., 2, 3] += FLOOR
        cur[..., 3, 3] = 1
        skin = cur @ np.linalg.inv(self.zc_bind)[None]
        hand = skin[:, self.hand_r]
        tag = hand.copy()
        if tag_rot is not None:
            point = self.bind_pos[self.tag] if tag_point is None else tag_point
            grip = np.einsum("fij,j->fi", hand[:, :3, :3], point) + hand[:, :3, 3]
            tag[:, :3, :3] = tag_rot
            tag[:, :3, 3] = grip - np.einsum("fij,j->fi", tag_rot, point)
        return np.concatenate([skin, self.level(skin[:, self.pelvis])[:, None], tag[:, None]], axis=1)

    def level(self, pelvis):
        """The Motion bone for a clip's pelvis ((F, 4, 4) skin matrices): on the pelvis, turned back
        by the pelvis's own turn about the vertical.

        cgame plays the torso animation on Motion too and, when the legs play something else, takes
        the Motion bolt's angles out of the spine. Motion hangs under the pelvis, so what it reads
        is the legs' pelvis turn minus the torso clip's: exactly the twist that keeps the chest
        where the torso clip had it. A torso clip that stands bladed (hips turned, chest forward)
        therefore still aims forward on any legs, and a legs clip that turns its hips into a strafe
        does not drag another torso animation round with it."""
        r = pelvis[:, :3, :3]
        yaw = np.arctan2(r[:, 1, 0], r[:, 0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        back = np.zeros((len(r), 3, 3))
        back[:, 0, 0], back[:, 0, 1], back[:, 1, 0], back[:, 1, 1], back[:, 2, 2] = c, s, -s, c, 1
        out = pelvis.copy()
        out[:, :3, :3] = r @ back
        point = self.bind_pos[self.motion]
        at = np.einsum("fij,j->fi", r, point) + pelvis[:, :3, 3]
        out[:, :3, 3] = at - np.einsum("fij,j->fi", out[:, :3, :3], point)
        return out

    # -- JK2 frames -> skin matrices -------------------------------------------------------------
    def hands_to_jk(self, rot, pos, jk_skin, frames):
        """Put both wrists where JK2 has them in `frames` (indices into the batch).

        The hand keeps its rotation, which is JK2's, so the weapon keeps its direction and now its
        place; the body is solved to carry it there. This skeleton's arms are shorter than JK2's and
        its shoulders lower, so JK2's wrist is often further from the shoulder than the arm is long.
        In order:
          1. each collarbone turns (up to CLAVICLE_MAX) to bring its shoulder toward the wrist, as a
             shoulder does when an arm reaches;
          2. what is still missing is shared between the upper body and the arm in proportion to
             what each may give: the upper body moves toward the wrist by up to SPINE_MAX, a
             quarter of it at each of the four spine joints (a lean or a stretch up, as a body
             reaching does), and
          3. the arm is solved (two bones: the elbow bends in the plane it was in, the upper arm
             and the forearm turn, with their twist bones) and is lengthened in both segments by
             up to STRETCH_MAX of its length (and STRETCH_LAST more if it is still short);
          4. beyond all that the hand stops short, on the line to JK2's wrist.
        self.reach records, per arm: how far the wrist was out of reach before (1), the stretch
        used in (3), how far short the wrist is left by (4), and how far the upper body moved."""
        jb = self.jk.bone
        self.reach = []
        tag_offset = pos[frames, self.tag] - pos[frames, self.hand_r]

        def rebuild(bones, moved=None):
            # rigid positions down the chain (parents come before their children)
            for i in bones:
                parent = self.parents[i]
                if i == self.tag:
                    pos[frames, i] = pos[frames, parent] + tag_offset
                elif moved is not None and i in moved:
                    pos[frames, i] = moved[i]
                else:
                    pos[frames, i] = pos[frames, parent] + np.einsum("fij,j->fi", rot[frames, parent], self.bind_pos[i] - self.bind_pos[parent])

        solved = []
        for arm in self.arms:
            clav, upper, fore, hand = arm["clavicle"], arm["upper"], arm["fore"], arm["hand"]
            l1 = np.linalg.norm(self.bind_pos[fore] - self.bind_pos[upper])
            l2 = np.linalg.norm(self.bind_pos[hand] - self.bind_pos[fore])
            full = (l1 + l2) * REACH
            target = (jk_skin[frames, jb(arm["jk_hand"])] @ self.jk.base[jb(arm["jk_hand"])])[:, :3, 3]
            # 1. the collarbone
            root, shoulder = pos[frames, clav], pos[frames, upper]
            d = target - shoulder
            dist = np.linalg.norm(d, axis=-1)
            before = dist - full
            need = np.maximum(before, 0)
            spoke = shoulder - root
            wanted = spoke + (need * CLAVICLE_GAIN / np.maximum(dist, 1e-9))[:, None] * d
            turn = Rotation.from_matrix(rotations_between(spoke, wanted)).as_rotvec()
            angle = np.linalg.norm(turn, axis=-1, keepdims=True)
            turn = turn * np.minimum(1.0, np.radians(CLAVICLE_MAX) / np.maximum(angle, 1e-9))
            turn = Rotation.from_rotvec(turn).as_matrix()
            for i in arm["with_clavicle"] + arm["with_upper"] + arm["with_fore"]:
                rot[frames, i] = turn @ rot[frames, i]
            rebuild(arm["below_clavicle"])
            solved.append({"l1": l1, "l2": l2, "full": full, "target": target, "before": before})
        # 2. the upper body: the share of what is missing that is not the arm's to stretch
        wants = []
        for arm, state in zip(self.arms, solved):
            d = state["target"] - pos[frames, arm["upper"]]
            dist = np.linalg.norm(d, axis=-1)
            missing = np.maximum(dist - state["full"], 0)
            cap = STRETCH_MAX * (state["l1"] + state["l2"])
            share = np.minimum(missing * SPINE_MAX / (SPINE_MAX + cap), SPINE_MAX)
            wants.append(d / np.maximum(dist, 1e-9)[:, None] * share[:, None])
        first = np.where((np.linalg.norm(wants[0], axis=-1) >= np.linalg.norm(wants[1], axis=-1))[:, None], wants[0], wants[1])
        other = np.where((np.linalg.norm(wants[0], axis=-1) >= np.linalg.norm(wants[1], axis=-1))[:, None], wants[1], wants[0])
        along = first / np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), 1e-9)
        lean = first + other - (other * along).sum(-1, keepdims=True) * along      # the larger, and the other's part across it
        length = np.linalg.norm(lean, axis=-1, keepdims=True)
        lean = lean * np.minimum(1.0, SPINE_MAX / np.maximum(length, 1e-9))
        for i, share in enumerate(self.spine_share):
            if share:
                pos[frames, i] += share * lean
        leaned = np.linalg.norm(lean, axis=-1)
        # 3. and 4. the arm
        for arm, state in zip(self.arms, solved):
            upper, fore, hand = arm["upper"], arm["fore"], arm["hand"]
            l1, l2, full, target = state["l1"], state["l2"], state["full"], state["target"]
            shoulder, elbow, wrist = pos[frames, upper], pos[frames, fore], pos[frames, hand]
            d = target - shoulder
            dist = np.linalg.norm(d, axis=-1)
            use = np.clip(dist, abs(l1 - l2) + 1e-3, full)
            direction = d / np.maximum(dist, 1e-9)[:, None]
            along = (l1 * l1 - l2 * l2 + use * use) / (2 * use)
            height = np.sqrt(np.maximum(l1 * l1 - along * along, 0))
            pole = elbow - shoulder
            pole = pole - (pole * direction).sum(-1, keepdims=True) * direction
            norm = np.linalg.norm(pole, axis=-1, keepdims=True)
            side = np.cross(direction, [0.0, 0.0, 1.0])            # a straight arm has no plane: bend sideways
            side = side / np.maximum(np.linalg.norm(side, axis=-1, keepdims=True), 1e-9)
            pole = np.where(norm > 1e-4, pole / np.maximum(norm, 1e-9), side)
            stretch = np.minimum(np.maximum(dist - use, 0), STRETCH_MAX * (l1 + l2))
            # the two arms pull the upper body different ways, so one can be left a little short: that last
            # bit is the arm's too
            stretch = stretch + np.minimum(np.maximum(dist - use - stretch, 0), STRETCH_LAST)
            short = np.maximum(dist - use - stretch, 0)
            reach_to = np.where((short > 0)[:, None], shoulder + direction * (use + stretch)[:, None], target)
            grow = (1 + stretch / np.maximum(use, 1e-9))[:, None]
            new_elbow = shoulder + (along[:, None] * direction + height[:, None] * pole) * grow
            turn_upper = rotations_between(elbow - shoulder, new_elbow - shoulder)
            turned_fore = np.einsum("fij,fj->fi", turn_upper, wrist - elbow)
            turn_fore = rotations_between(turned_fore, reach_to - new_elbow) @ turn_upper
            for i in arm["with_upper"]:
                rot[frames, i] = turn_upper @ rot[frames, i]
            for i in arm["with_fore"]:
                rot[frames, i] = turn_fore @ rot[frames, i]
            rebuild(arm["below"], {fore: new_elbow, hand: reach_to})
            self.reach.append((state["before"], stretch, short, leaned))

    def from_jk(self, jk_skin, hands=None):
        """(F, 72, 4, 4) JK2 skin matrices -> (F, hybrid bones, 4, 4). hands: an (F,) mask of the
        frames whose wrists go exactly where JK2's are (hands_to_jk); None for none."""
        frames = len(jk_skin)
        n = len(self.names)
        rot = np.zeros((frames, n, 3, 3))
        pos = np.zeros((frames, n, 3))
        jb = self.jk.bone
        for i in range(n):
            s = self.src[i] if i < len(self.src) else None
            p = self.parents[i]
            if i == self.motion:
                rot[:, i] = jk_skin[:, jb("Motion"), :3, :3]
            elif i == self.tag:
                rot[:, i] = jk_skin[:, jb("rhang_tag_bone"), :3, :3]
            elif s is None:
                rot[:, i] = rot[:, p]
            else:
                r = jk_skin[:, jb(s[0]), :3, :3]
                if s[1]:
                    r0, r1 = Rotation.from_matrix(r), Rotation.from_matrix(jk_skin[:, jb(s[1]), :3, :3])
                    r = (r0 * Rotation.from_rotvec((r0.inv() * r1).as_rotvec() * s[2])).as_matrix()
                rot[:, i] = r @ self.align[i].T
            if p < 0:
                pos[:, i] = jk_skin[:, jb("model_root"), :3, 3]
            elif i == self.pelvis:
                jp = (jk_skin[:, jb("pelvis")] @ self.jk.base[jb("pelvis")])[:, :3, 3]
                pos[:, i] = jp * self.leg_ratio             # height is corrected from the ankles below
            elif i == self.tag:                             # JK2's own offset between the hand and its tag bone
                offset = (jk_skin[:, jb("rhang_tag_bone")] @ self.jk.base[jb("rhang_tag_bone")]
                          - jk_skin[:, jb("rhand")] @ self.jk.base[jb("rhand")])[:, :3, 3]
                pos[:, i] = pos[:, p] + offset
            else:
                pos[:, i] = pos[:, p] + np.einsum("fij,j->fi", rot[:, p], self.bind_pos[i] - self.bind_pos[p])
        jk_low = np.minimum(*((jk_skin[:, jb(b)] @ self.jk.base[jb(b)])[:, 2, 3] for b in ("ltalus", "rtalus")))
        target = FLOOR + self.ankle + (jk_low - self.jk_ankle) * self.leg_ratio
        low = np.minimum(pos[:, self.feet[0], 2], pos[:, self.feet[1], 2])
        pos[:, 1:, 2] += (target - low)[:, None]           # everything below the root
        if hands is not None and np.any(hands):
            self.hands_to_jk(rot, pos, jk_skin, np.flatnonzero(hands))
        skin = np.zeros((frames, n, 4, 4))
        skin[..., :3, :3] = rot
        skin[..., :3, 3] = pos - np.einsum("fnij,nj->fni", rot, self.bind_pos)
        skin[..., 3, 3] = 1
        return skin

    def world_positions(self, skin):
        return np.einsum("fnij,nj->fni", skin[..., :3, :3], self.bind_pos) + skin[..., :3, 3]

    # -- skin matrices -> JK2 frames (the inverse of from_jk) --------------------------------------
    def jk_chain(self):
        """JK2 bone -> the bone it hangs from in the body (the GLA's own parent list is flat: most
        bones hang from the pelvis or the thoracic). Positions are rebuilt down this chain."""
        chain = {"pelvis": "model_root", "Motion": "pelvis", "lower_lumbar": "pelvis", "upper_lumbar": "lower_lumbar",
                 "thoracic": "upper_lumbar", "cervical": "thoracic", "cranium": "cervical", "face": "cranium"}
        for b in ("ceyebrow", "jaw", "lblip2", "leye", "rblip2", "ltlip2", "rtlip2", "reye"):
            chain[b] = "face"
        for s, mc in (("l", "mc5"), ("r", "mc7")):
            # the roll bones (*X) are helpers beside the limb: the next joint hangs from the swing bone
            chain.update({f"{s}femurYZ": "pelvis", f"{s}femurX": f"{s}femurYZ", f"{s}tibia": f"{s}femurYZ",
                          f"{s}talus": f"{s}tibia", f"{s}tarsal": f"{s}talus", f"{s}clavical": "thoracic",
                          f"{s}humerus": f"{s}clavical", f"{s}humerusX": f"{s}humerus", f"{s}radius": f"{s}humerus",
                          f"{s}radiusX": f"{s}radius", f"{s}hand": f"{s}radius", mc: f"{s}hand"})
            for digit in range(1, 6):
                chain[f"{s}_d{digit}_j1"] = f"{s}hand"
                chain[f"{s}_d{digit}_j2"] = f"{s}_d{digit}_j1"
                chain[f"{s}_d{digit}_j3"] = f"{s}_d{digit}_j2"
        chain["rhang_tag_bone"] = "rhand"
        return chain

    def jk_source(self, jk_name):
        """The hybrid bone whose rotation a JK2 bone takes back, or None for one that rides its chain
        parent rigidly (the face, the metacarpals)."""
        prefer = {"thoracic": "spine_05"}              # three Zero Company spine bones carry the thoracic: the top one
        if jk_name in prefer:
            return self.zc_names.index(prefer[jk_name])
        for i, s in enumerate(self.src):
            if s and s[0] == jk_name and not s[1]:
                return i
        return None

    def to_jk(self, skin, hands=False):
        """(F, hybrid bones, 4, 4) skin matrices -> (F, 72, 4, 4) JK2 skin matrices on the stock skeleton.

        hands: put the stock skeleton's wrists where this skeleton's are (the mirror of hands_to_jk,
        for a clip made for this skeleton: a lightsaber stance or run). The stock arm is the longer
        one, so it reaches; the elbow bends more. Without it the hand points the same way from a
        shoulder that is elsewhere, and the same clip held the hilt 2 to 3.5 units apart on a stock
        model and on a Zero Company one.

        Each mapped JK2 bone takes its hybrid bone's skinning rotation times S (from_jk took JK2's
        times S^T), so every limb points where the hybrid's does; joint positions are rebuilt down the
        JK2 body from JK2's own bone lengths; the pelvis travels by the inverse of the leg-length
        ratio and the body is set so the lowest ankle is as far above the floor as the hybrid's,
        scaled back. JK2 -> hybrid -> JK2 gives JK2's frames back (verify_retarget-style check:
        tools/mods/check_to_jk.py)."""
        jk = self.jk
        frames = len(skin)
        n = len(jk.bones)
        chain = self.jk_chain()
        order = ["model_root"]                          # parents before children
        while len(order) < n:
            for b in jk.bones:
                if b not in order and chain.get(b) in order:
                    order.append(b)
        bind = jk.base[:, :3, 3]
        hw = self.world_positions(skin)                 # hybrid joint positions
        rot = np.zeros((frames, n, 3, 3))
        pos = np.zeros((frames, n, 3))
        for b in order:
            j = jk.bone(b)
            if b == "Motion":
                rot[:, j] = skin[:, self.motion, :3, :3]
            elif b == "rhang_tag_bone":
                rot[:, j] = skin[:, self.tag, :3, :3]
            else:
                i = self.jk_source(b)
                rot[:, j] = rot[:, jk.bone(chain[b])] if i is None else skin[:, i, :3, :3] @ self.align[i]
            if b == "model_root":
                pos[:, j] = hw[:, 0]
            elif b == "pelvis":
                pos[:, j] = hw[:, self.pelvis] / self.leg_ratio
            elif b == "rhang_tag_bone":                  # JK2 keeps the hybrid's offset between the hand and its tag
                pos[:, j] = pos[:, jk.bone("rhand")] + (hw[:, self.tag] - hw[:, self.hand_r])
            else:
                p = jk.bone(chain[b])
                pos[:, j] = pos[:, p] + np.einsum("fij,j->fi", rot[:, p], bind[j] - bind[p])
        hyb_low = np.minimum(hw[:, self.feet[0], 2], hw[:, self.feet[1], 2])
        target = self.jk_ankle + (hyb_low - FLOOR - self.ankle) / self.leg_ratio
        low = np.minimum(pos[:, jk.bone("ltalus"), 2], pos[:, jk.bone("rtalus"), 2])
        root = jk.bone("model_root")
        below = [k for k in range(n) if k != root]
        pos[:, below, 2] += (target - low)[:, None]
        if hands:
            for arm in self.arms:
                side = arm["jk_hand"][0]
                upper, fore, hand = jk.bone(f"{side}humerus"), jk.bone(f"{side}radius"), jk.bone(f"{side}hand")
                l1, l2 = np.linalg.norm(bind[fore] - bind[upper]), np.linalg.norm(bind[hand] - bind[fore])
                shoulder, elbow, wrist = pos[:, upper].copy(), pos[:, fore].copy(), pos[:, hand].copy()
                goal = hw[:, arm["hand"]]
                d = goal - shoulder
                dist = np.linalg.norm(d, axis=-1)
                use = np.clip(dist, abs(l1 - l2) + 1e-3, (l1 + l2) * REACH)
                direction = d / np.maximum(dist, 1e-9)[:, None]
                along = (l1 * l1 - l2 * l2 + use * use) / (2 * use)
                height = np.sqrt(np.maximum(l1 * l1 - along * along, 0))
                pole = elbow - shoulder
                pole = pole - (pole * direction).sum(-1, keepdims=True) * direction
                norm = np.linalg.norm(pole, axis=-1, keepdims=True)
                side_way = np.cross(direction, [0.0, 0.0, 1.0])
                side_way = side_way / np.maximum(np.linalg.norm(side_way, axis=-1, keepdims=True), 1e-9)
                pole = np.where(norm > 1e-4, pole / np.maximum(norm, 1e-9), side_way)
                new_elbow = shoulder + along[:, None] * direction + height[:, None] * pole
                new_wrist = shoulder + direction * use[:, None]          # the goal, unless it is nearer than the arm folds
                new_wrist = np.where((np.abs(dist - use) < 1e-6)[:, None], goal, new_wrist)
                turn_upper = rotations_between(elbow - shoulder, new_elbow - shoulder)
                turn_fore = rotations_between(np.einsum("fij,fj->fi", turn_upper, wrist - elbow), new_wrist - new_elbow) @ turn_upper
                for b in (f"{side}humerus", f"{side}humerusX"):
                    rot[:, jk.bone(b)] = turn_upper @ rot[:, jk.bone(b)]
                for b in (f"{side}radius", f"{side}radiusX"):
                    rot[:, jk.bone(b)] = turn_fore @ rot[:, jk.bone(b)]
                for b in order:                                           # everything from the upper arm down, in order
                    j = jk.bone(b)
                    top = b
                    while top not in (f"{side}humerus", "model_root"):
                        top = chain[top]
                    if top != f"{side}humerus" or j == upper:
                        continue
                    if j == fore:
                        pos[:, j] = new_elbow
                    elif j == hand:
                        pos[:, j] = new_wrist
                    elif b == "rhang_tag_bone":
                        pos[:, j] = pos[:, jk.bone("rhand")] + (hw[:, self.tag] - hw[:, self.hand_r])
                    else:
                        p = jk.bone(chain[b])
                        pos[:, j] = pos[:, p] + np.einsum("fij,j->fi", rot[:, p], bind[j] - bind[p])
        out = np.zeros((frames, n, 4, 4))
        out[..., :3, :3] = rot
        out[..., :3, 3] = pos - np.einsum("fnij,nj->fni", rot, bind)
        out[..., 3, 3] = 1
        return out

    # -- additive life on a held pose -----------------------------------------------------------
    def layer(self, base_skin, motion_skin, amount=1.0, root="lower_lumbar", reference=0):
        """A held pose (1 frame of skin matrices) plus the motion of a clip, from `root` up.

        JK2's stances are single poses. For every bone under `root`, the clip's parent-relative
        rotation change since its `reference` frame is applied on top of the pose (scaled by
        `amount`); positions are rebuilt from the bind offsets. Bones outside `root` keep the pose,
        so planted feet stay planted.
        """
        n, frames = len(self.names), len(motion_skin)
        top = self.names.index(root)
        under = [False] * n
        for i in range(n):
            under[i] = i == top or (self.parents[i] >= 0 and under[self.parents[i]])
        rot = np.repeat(base_skin[:1, :, :3, :3], frames, 0)
        pos = np.repeat(self.world_positions(base_skin[:1]), frames, 0)
        m = motion_skin[..., :3, :3]
        for i in range(n):
            p = self.parents[i]
            if not under[i]:
                continue
            rel = np.swapaxes(m[:, p], -1, -2) @ m[:, i]                      # clip, parent-relative
            delta = Rotation.from_matrix(rel @ rel[reference].T)
            delta = Rotation.from_rotvec(delta.as_rotvec() * amount).as_matrix()
            base_rel = base_skin[0, p, :3, :3].T @ base_skin[0, i, :3, :3]
            rot[:, i] = rot[:, p] @ delta @ base_rel
            pos[:, i] = pos[:, p] + np.einsum("fij,j->fi", rot[:, p], self.bind_pos[i] - self.bind_pos[p])
        skin = np.zeros((frames, n, 4, 4))
        skin[..., :3, :3] = rot
        skin[..., :3, 3] = pos - np.einsum("fnij,nj->fni", rot, self.bind_pos)
        skin[..., 3, 3] = 1
        return skin

    # -- upper body of one clip on the lower body of another ------------------------------------
    def compose(self, lower_skin, upper_skin, root="lower_lumbar", spread=("lower_lumbar", "upper_lumbar")):
        """Lower body (pelvis, legs, Motion) from one clip, upper body world rotations from another.

        JK2 plays a torso animation from `root` up on whatever the legs are doing, and counter-rotates
        the spine by the Motion bone's yaw when the two differ. That only works if every animation's
        pelvis faces forward. Zero Company aim clips stand bladed (hips turned 60-90 degrees), so their
        upper body is put on a forward-facing lower body instead: bones above `spread` keep their
        world rotation (the weapon still aims forward), the `spread` bones share the twist between
        the pelvis and the first bone above them, and positions are rebuilt from the bind offsets.
        Both inputs are (F, bones, 4, 4); the lower clip is cycled to the upper clip's length.
        """
        n, frames = len(self.names), len(upper_skin)
        lower = lower_skin[np.arange(frames) % len(lower_skin)]
        top = self.names.index(root)
        under = [False] * n
        for i in range(n):
            under[i] = i == top or (self.parents[i] >= 0 and under[self.parents[i]])
        chain = [self.names.index(b) for b in spread]
        above = next(i for i in range(n) if self.parents[i] == chain[-1] and self.names[i] not in spread)
        rot = lower[..., :3, :3].copy()
        pos = self.world_positions(lower)
        r0 = Rotation.from_matrix(lower[:, self.parents[top], :3, :3])
        twist = (r0.inv() * Rotation.from_matrix(upper_skin[:, above, :3, :3])).as_rotvec()
        for i in range(n):
            if not under[i]:
                continue
            p = self.parents[i]
            if i in chain:
                share = (chain.index(i) + 1) / (len(chain) + 1)
                rot[:, i] = (r0 * Rotation.from_rotvec(twist * share)).as_matrix()
            else:
                rot[:, i] = upper_skin[:, i, :3, :3]
            pos[:, i] = pos[:, p] + np.einsum("fij,j->fi", rot[:, p], self.bind_pos[i] - self.bind_pos[p])
        skin = np.zeros((frames, n, 4, 4))
        skin[..., :3, :3] = rot
        skin[..., :3, 3] = pos - np.einsum("fnij,nj->fni", rot, self.bind_pos)
        skin[..., 3, 3] = 1
        return skin

    # -- a clip placed on fixed JK2 geometry (an emplaced gun) -----------------------------------
    def mount(self, skin, jk_frame, seat=False):
        """A Zero Company clip whose hands hold what a JK2 pose holds (an emplaced gun's two grips).

        `jk_frame` is the JK2 pose ((1, 72, 4, 4) skin matrices). Each arm is solved by two-bone IK
        from the clip's shoulder to a fixed target, the elbow keeping the side it bends to in the
        clip (twist bones turn with their limb bone); the hands, fingers and weapon tag take the
        JK2 pose's rotations, which is the grip itself. Two ways to place the targets:

        seat=False (JK2 multiplayer). The gun slot is a TORSO animation there: cgame plays it from
            lower_lumbar up on standing legs, so the hands end up where the pose puts them relative
            to the pelvis. The targets are therefore the pose's hands carried over to this clip's
            average pelvis, and the clip should be a standing one.
        seat=True (the pose played by the whole body, as JK2 single player does). The clip is turned
            to the pose's heading and moved so its average pelvis is the JK2 pelvis joint, and the
            targets are the JK2 hand joints themselves: the seat and grips of the gun model.
        """
        jk, jb = self.jk, self.jk.bone
        frames, n = len(skin), len(self.names)
        ref = self.from_jk(jk_frame)[0]
        ref_pos = self.world_positions(ref[None])[0]
        jk_pos = (jk_frame[0] @ jk.base)[:, :3, 3]
        rot = skin[..., :3, :3].copy()
        pos = self.world_positions(skin)
        carry = np.eye(4)                                                        # pose space -> this clip's space
        if seat:
            def heading(m):
                return np.arctan2(m[..., 1, 0], m[..., 0, 0])
            yaw = heading(rot[:, self.pelvis])
            yaw = np.arctan2(np.sin(yaw).mean(), np.cos(yaw).mean())             # circular mean
            turn = Rotation.from_euler("z", heading(jk_frame[0, jb("pelvis"), :3, :3]) - yaw).as_matrix()
            rot = turn @ rot
            pos = pos @ turn.T
            pos += jk_pos[jb("pelvis")] - pos[:, self.pelvis].mean(0)
            targets = {s: jk_pos[jb(f"{s}hand")] for s in ("l", "r")}
        else:
            mean = np.eye(4)
            mean[:3, :3] = Rotation.from_matrix(rot[:, self.pelvis]).mean().as_matrix()
            mean[:3, 3] = pos[:, self.pelvis].mean(0) - mean[:3, :3] @ self.bind_pos[self.pelvis]
            carry = mean @ np.linalg.inv(ref[self.pelvis])
            targets = {s: carry[:3, :3] @ ref_pos[self.names.index(f"{s}hand")] + carry[:3, 3] for s in ("l", "r")}

        children = [[c for c in range(n) if self.parents[c] == i] for i in range(n)]

        def subtree(i):
            out = [i]
            for c in children[i]:
                out += subtree(c)
            return out
        for s in ("l", "r"):
            upper, lower, hand = (self.names.index(f"{s}{b}") for b in ("humerus", "radius", "hand"))
            target = targets[s]
            l1 = np.linalg.norm(self.bind_pos[lower] - self.bind_pos[upper])
            l2 = np.linalg.norm(self.bind_pos[hand] - self.bind_pos[lower])
            shoulder = pos[:, upper]
            elbow = shoulder + np.einsum("fij,j->fi", rot[:, upper], self.bind_pos[lower] - self.bind_pos[upper])
            reach = target - shoulder
            d = np.clip(np.linalg.norm(reach, axis=1), abs(l1 - l2) + 1e-3, l1 + l2 - 1e-3)
            aim = reach / np.linalg.norm(reach, axis=1, keepdims=True)
            along = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
            out = np.sqrt(np.maximum(l1 * l1 - along * along, 0))
            pole = (elbow - shoulder) - ((elbow - shoulder) * aim).sum(1, keepdims=True) * aim
            pole /= np.maximum(np.linalg.norm(pole, axis=1, keepdims=True), 1e-9)
            new_elbow = shoulder + aim * along[:, None] + pole * out[:, None]
            swing = rotations_between(elbow - shoulder, new_elbow - shoulder)
            wrist = new_elbow + np.einsum("fij,fjk,k->fi", swing, rot[:, lower], self.bind_pos[hand] - self.bind_pos[lower])
            bend = rotations_between(wrist - new_elbow, shoulder + aim * d[:, None] - new_elbow)
            hand_tree, fore_tree = set(subtree(hand)), set(subtree(lower))
            for i in subtree(upper):                                             # parents come before children
                if i in hand_tree:
                    rot[:, i] = carry[:3, :3] @ ref[i, :3, :3]
                elif i in fore_tree:
                    rot[:, i] = bend @ swing @ rot[:, i]
                else:
                    rot[:, i] = swing @ rot[:, i]
                if i == upper:
                    continue
                p = self.parents[i]
                if i == self.tag:                                                # keeps JK2's offset from the hand
                    pos[:, i] = pos[:, p] + carry[:3, :3] @ (ref_pos[i] - ref_pos[p])
                else:
                    pos[:, i] = pos[:, p] + np.einsum("fij,j->fi", rot[:, p], self.bind_pos[i] - self.bind_pos[p])
        out = np.zeros((frames, n, 4, 4))
        out[..., :3, :3] = rot
        out[..., :3, 3] = pos - np.einsum("fnij,nj->fni", rot, self.bind_pos)
        out[..., 3, 3] = 1
        return out

    def jk_to_hybrid_bone(self, jk_name):
        """Hybrid bone index that carries a JK2 bone (for tags and bolts); nearest sensible bone otherwise."""
        fallback = {"mc7": "rhand", "mc5": "lhand", "face": "cranium", "jaw": "cranium",
                    "ceyebrow": "cranium", "leye": "cranium", "reye": "cranium", "lblip2": "cranium", "rblip2": "cranium",
                    "ltlip2": "cranium", "rtlip2": "cranium", "rhumerus": "rhumerus", "lhumerus": "lhumerus",
                    "rfemurYZ": "thigh_r", "lfemurYZ": "thigh_l", "rradiusX": "lowerarm_twist_01_r",
                    "lradiusX": "lowerarm_twist_01_l"}
        if jk_name in self.names and jk_name not in fallback:
            return self.names.index(jk_name)
        for i, s in enumerate(self.src):
            if s and s[0] == jk_name and not s[1] and jk_name not in fallback:
                return i
        return self.names.index(fallback.get(jk_name, "pelvis"))


def load():
    """The hybrid built from the installed Zero Company skeleton and the stock JK2 GLA (assets0.pk3)."""
    import json
    import sys
    import zipfile
    from pathlib import Path
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent))
    import jk2paths
    import jk2_gla
    import zca_ue
    with zipfile.ZipFile(jk2paths.BASE / "assets0.pk3") as z:
        stock = jk2_gla.Gla(z.read("models/players/_humanoid/_humanoid.gla"))
        cfg = z.read("models/players/_humanoid/animation.cfg").decode("latin1")
    sk = zca_ue.load_skeleton()
    cache = zca_ue.OUT / "animated_bones.json"
    if cache.exists():
        animated = set(json.loads(cache.read_text()))
    else:                                   # the bones a standard body clip animates
        clip = zca_ue.read_clip("A_Unarmed_Idle", sk)
        animated = {str(sk.names[i]) for i in clip.animated}
        cache.write_text(json.dumps(sorted(animated)))
    hybrid = Hybrid(sk, stock, animated)
    import zca_gla
    stand = next(a for a in jk2_gla.read_animation_cfg(cfg) if a[0] == "BOTH_STAND1")
    world = (zca_gla.Frames(stock).skin(stand[1], 1) @ stock.base)[0, :, 2, 3]
    hybrid.jk_ankle = float(min(world[stock.bone("ltalus")], world[stock.bone("rtalus")]))
    return hybrid
