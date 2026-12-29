"""Build the hybrid JK2 / Zero Company skeleton and its animation set for this repo's JK2MV mod.

    python tools/zc-anim/build_zc_humanoid.py            # build into out/zchumanoid/
    python tools/zc-anim/build_zc_humanoid.py --install  # also copy the pk3 into <GameData>/<fs_game>

Output pk3 (zz_zz_zchumanoid.pk3, for the mod folder, default zcmv):
  models/players/_humanoid/_humanoid.gla    the hybrid skeleton (see zca_hybrid.py), REPLACING the stock
                                            one: every frame of the effective stock GLA retargeted onto
                                            it, plus the new frames
  models/players/_humanoid/animation.cfg    the frame table, with the entries of clips.json pointing
                                            at the new frames

The skeleton file is replaced, not added to. JK2 has one animation.cfg and cgame only accepts player
models whose GLA sits under players/_humanoid/, so there is one skeleton for every player model.
A model.glm built for the 72-bone stock skeleton no longer loads against it: run
rerig_jk2_models.py to move the stock (and any other installed) player models onto the hybrid.
JK2's idles are 2 frames (a held pose) and its gun poses 1 frame; multi-second Zero Company clips
are therefore appended after the stock frames and the cfg entries repointed.

clips.json entries (see that file):
  {"anim": "BOTH_STAND1", "clip": "<ZC asset>", "range": [first, last]?, "loop": true?}
      a Zero Company clip, converted exactly, at its own frame rate
  {"anim": "BOTH_STAND2", "layer": "<ZC asset>", "amount": 1.0, "root": "lower_lumbar"?}
      JK2's own held pose (retargeted) with the clip's upper-body motion layered on top
  optional "bounce": true with "range"
      play the range forwards and then backwards, e.g. a recoil kick that returns to the aim pose
      (Zero Company fire clips hold the kick and then lower the weapon, far longer than a JK2 shot)
  optional "legs": "<ZC asset>" on a clip entry
      take the pelvis and legs from that clip and only the upper body from "clip". Needed for clips
      whose hips are turned (aim stances): JK2 assumes every animation's pelvis faces forward
      (see Hybrid.compose)
  optional "mount": "<JK2 anim>" (and "seat": true) on a clip entry
      hold the clip's hands by IK where that JK2 pose holds its hands, with the pose's own grip
      (hand and finger rotations): the emplaced gun's two grips. JK2 multiplayer plays that slot on
      the torso only, over standing legs, so the clip should stand. With "seat" the clip is also
      placed on the pose's seat, for a whole-body use of the slot (see Hybrid.mount)
  optional "weapon": {"pose": "<JK2 anim>", "ref": "<ZC asset>"} on a clip entry
      JK2 attaches the right-hand weapon to rhang_tag_bone and aims it per pose. This aims the tag as
      the JK2 pose does when the hand is where it is in frame 0 of the reference clip, and lets it
      follow the hand from there (so the gun points forward in an aim idle and kicks with a fire clip)
  "clip": "bf2:<clip>" or "bf2:<pose>+<additive clip>", "js:<package path>" (Jedi: Survivor) or "sf:<name>" (Starfield)
      a Battlefront II clip retargeted onto Zero Company's skeleton (tools/bf2-anim). Its weapon tag
      is aimed by the clip's own weapon joint, so no "weapon" option is needed.
  optional "cycle": true
      a loop whose last frame repeats its first (Battlefront II locomotion): the repeat is dropped
  optional "speed": <JK2 units per second> (and "speed_limits": [low, high], default [1.0, 1.3])
      play the clip faster so its feet travel as fast as the player moves with it, within the limits
  optional "upper" on a clip entry: the clip gives the pelvis and legs, the upper body comes from
      {"jk2": "<JK2 anim>"}   JK2's own animation, retimed to the clip's cadence: a cycle of it to each
                              of the clip's strides, in phase with the feet's fore-aft swing, so the
                              arms swing in step with the legs (upper_cadence)
The effective stock GLA and cfg are the highest-precedence ones in base/ (so an installed
zz_greenstyle.pk3 is carried over). clips.json is read first, then clips_bf2.json (written by
tools/bf2-anim/bf2_sets.py); a later entry for the same animation replaces an earlier one.
"""
import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "zc-port"))
import jk2paths  # noqa: E402
import jk2_gla  # noqa: E402
import zca_gla  # noqa: E402
import zca_hybrid  # noqa: E402
import zca_ue  # noqa: E402

OUT = jk2paths.out("zc-anim") / "zchumanoid"
PK3_NAME = "zz_zz_zchumanoid.pk3"
GLA_NAME = "models/players/_humanoid/_humanoid"
CHUNK = 1500


set_cfg = zca_gla.set_cfg


def read_clip(name, skeleton, plant=False):
    """A clip by name: a Zero Company asset, or "bf2:<clip>" for a Battlefront II clip retargeted
    onto Zero Company's skeleton (tools/bf2-anim/bf2_retarget.py). plant ("plant" in an entry): a
    Battlefront II clip to stand still in, its feet kept where they are in its first frame."""
    if name.startswith("bf2:"):
        sys.path.insert(0, str(HERE.parent / "bf2-anim"))
        import bf2_retarget
        return bf2_retarget.read_clip(name[4:], skeleton, plant)
    if name.startswith("js:"):                      # Star Wars Jedi: Survivor's (tools/js-anim/js_retarget.py)
        sys.path.insert(0, str(HERE.parent / "js-anim"))
        import js_retarget
        return js_retarget.read_clip(name[3:], skeleton, plant)
    if name.startswith("sf:"):                      # Starfield's (tools/sf-anim/sf_retarget.py)
        sys.path.insert(0, str(HERE.parent / "sf-anim"))
        import sf_retarget
        return sf_retarget.read_clip(name[3:], skeleton, plant)
    return zca_ue.read_clip(name, skeleton)


def weapon_bolt(hybrid, model="models/players/kyle/model.glm"):
    """(axes, point): how the right-hand weapon bolt sits on rhang_tag_bone in the bind pose.

    Ghoul2 builds a bolt from a tag surface's triangle (G2_ProcessSurfaceBolt): its origin is the
    third vertex, its axes come from the first and last sides. A weapon model hangs on the bolt
    axis for axis (barrel along -Y, up +Z; a saber's blade +Z), and the player faces -Y, so a tag
    bone skin rotation R holds the weapon as R @ axes does. Every player model carries the stock
    tag triangles, moved without turning onto the hybrid's bones."""
    import zcp_glm
    glm = None
    for pk3 in sorted(jk2paths.BASE.glob("assets*.pk3")):
        with zipfile.ZipFile(pk3) as z:
            if model in z.namelist():
                glm = zcp_glm.read_glm(z.read(model))
    if glm is None:
        raise SystemExit(f"{model} is not in {jk2paths.BASE}'s assets")
    index = next(i for i, h in enumerate(glm["hierarchy"]) if h["name"] == "*r_hand")
    tri = glm["lods"][0][index]["positions"][:3]
    unit = lambda v: v / np.linalg.norm(v)                      # noqa: E731
    longest, shortest = tri[1] - tri[0], tri[0] - tri[2]
    a1 = unit(shortest)
    a0 = unit(unit(longest) - np.dot(unit(longest), a1) * a1)
    a2 = unit(np.cross(longest, shortest))
    axes = np.stack([a1, a0, -a2], axis=1)
    jk = hybrid.jk
    point = hybrid.bind_pos[hybrid.tag] + (tri[2] - jk.base[jk.bone("rhang_tag_bone")][:3, 3])
    return axes, point


def read_entries(paths):
    """The entries of the clips files in order; a later entry for an animation replaces an earlier one."""
    entries = {}
    for path in paths:
        for entry in json.loads(path.read_text()):
            entries.pop(entry["anim"], None)
            entries[entry["anim"]] = entry
    return list(entries.values())


def known_names():
    """The animation names the game code has (the 1.04 list in anims.h)."""
    import re
    text = (HERE.parent.parent / "src" / "mvsdk" / "code" / "game" / "anims.h").read_text(encoding="latin1")
    return set(re.findall(r"^\s*((?:BOTH|TORSO|LEGS|FACE)_\w+)\s*,", text.split("_1_02")[0], re.M))


def landings(hybrid, skin, foot):
    """The fractional frames at which a foot lands in a looping clip (hybrid skin matrices): where its
    height comes down through a fifth of its range above its lowest, once per stride."""
    z = hybrid.world_positions(skin)[:, hybrid.names.index(foot), 2]
    cut = z.min() + 0.2 * (z.max() - z.min())
    out = []
    for f in range(len(z)):
        a, b = z[f - 1], z[f]
        if a >= cut > b:
            out.append((f - 1) + (a - cut) / (a - b) if f else (a - cut) / (a - b) - 1)
    return sorted(t % len(z) for t in out)


def resample(skin, times):
    """Skin matrices at fractional, cyclic frame times: rotations slerped, translations blended."""
    from scipy.spatial.transform import Rotation
    n = len(skin)
    lo = np.floor(times).astype(int) % n
    hi = (lo + 1) % n
    w = (np.asarray(times) - np.floor(times))[:, None]
    out = np.zeros((len(times),) + skin.shape[1:])
    out[..., 3, 3] = 1
    bones = skin.shape[1]
    ra = Rotation.from_matrix(skin[lo, :, :3, :3].reshape(-1, 3, 3))
    rb = Rotation.from_matrix(skin[hi, :, :3, :3].reshape(-1, 3, 3))
    delta = (ra.inv() * rb).as_rotvec()
    weight = np.repeat(w, bones, axis=0)
    out[..., :3, :3] = (ra * Rotation.from_rotvec(delta * weight)).as_matrix().reshape(len(times), bones, 3, 3)
    out[..., :3, 3] = skin[lo, :, :3, 3] * (1 - w[:, :, None]) + skin[hi, :, :3, 3] * w[:, :, None]
    return out


def upper_cadence(hybrid, legs, upper):
    """`upper` (a JK2 run on the hybrid) retimed to the legs' cadence: one of its cycles to each of the
    legs' strides (the left foot's landings give both periods), and in phase with them where each of
    its hands swings most against the legs' foot on the same side, fore and aft (circular cross-
    correlation over a stride): what verify_mods.py runs measures in game. (len(legs), bones, 4, 4).

    Lined up by the moment the foot lands instead, the forward run came out as JK2's own, but the back
    run did not: Battlefront II's back run lands its foot at another point of its swing than JK2's, and
    the arms moved against the feet with a correlation of -0.37 and -0.15 where JK2's own back run has
    -0.69 and -0.51 (measured as drawn in game). Lined up by the left foot's swing in the one against
    its swing in the other: -0.79 and -0.67 on Battlefront II's legs, but -0.68 and -0.44 on Starfield's
    backward jog (its feet swing otherwise than JK2's): so the hands are lined up against the feet."""
    mine, theirs = landings(hybrid, legs, "foot_l"), landings(hybrid, upper, "foot_l")
    if not mine or not theirs:
        raise SystemExit("upper: no footfall found to match the cadence by")
    stride, their_stride = len(legs) / len(mine), len(upper) / len(theirs)
    n = 100
    phase = np.arange(n) / n

    def swing(skin, start, period, joint):                  # a joint's fore-aft place over one stride
        y = hybrid.world_positions(skin)[:, hybrid.names.index(joint), 1]
        out = np.interp((start + phase * period) % len(skin), np.arange(len(skin) + 1), np.append(y, y[0]))
        out = out - out.mean()
        return out / max(float(np.linalg.norm(out)), 1e-9)
    pairs = [(swing(legs, mine[0], stride, foot), swing(upper, theirs[0], their_stride, hand))
             for foot, hand in (("foot_l", "lhand"), ("foot_r", "rhand"))]
    shift = int(np.argmin([sum(np.dot(f, np.roll(h, -k)) for f, h in pairs) for k in range(n)]))
    f = np.arange(len(legs), dtype=float)
    share = (((f - mine[0]) % stride) / stride + shift / n) % 1.0
    return resample(upper, (theirs[0] + share * their_stride) % len(upper))


def entry_skin(entry, hybrid, frames, anims, first, bolt_axes, bolt_point):
    """One clips.json entry as hybrid skin matrices: (skin (F, bones, 4, 4), fps, loop, clip, lo, hi).

    `frames` decodes the stock GLA, `anims` is its cfg by name, `first` the slot's stock first frame
    (for "layer" entries, which keep JK2's own pose). Shared by this builder and tools/mods/."""
    sk = hybrid.zc
    clip = read_clip(entry.get("clip") or entry["layer"], sk, bool(entry.get("plant")))
    # "cycle": a loop whose last frame repeats its first (Battlefront II's locomotion): drop it
    lo, hi = entry.get("range", [0, clip.frames - (2 if entry.get("cycle") else 1)])
    pick = np.arange(lo, hi + 1)
    if entry.get("bounce"):                                 # there and back: ends on its first frame
        pick = np.concatenate([pick, pick[-2::-1]])
    local = clip.local[pick]
    tag_rot = tag_point = None
    if getattr(clip, "weapon", None) is not None and "weapon" not in entry:
        # a Battlefront II clip: hold the weapon as its own weapon joint does (see weapon_bolt)
        tag_rot = zca_hybrid.BASIS @ clip.weapon[pick] @ zca_hybrid.BASIS @ bolt_axes.T
        tag_point = bolt_point
    if "weapon" in entry:
        # Aim the weapon tag as JK2's own pose does, then let it follow the hand's motion since
        # the reference clip's first frame (see clips.json).
        pose = anims[entry["weapon"]["pose"]]
        ready = hybrid.from_jk(frames.skin(pose[1], 1))[0, hybrid.tag, :3, :3]
        ref = read_clip(entry["weapon"]["ref"], sk)
        ref_hand = hybrid.from_zc(ref.local[:1])[0, hybrid.hand_r, :3, :3]
        hand = hybrid.from_zc(local)[:, hybrid.hand_r, :3, :3]
        tag_rot = hand @ ref_hand.T @ ready
    zc_skin = hybrid.from_zc(local, tag_rot, tag_point)
    if "layer" in entry:
        base = hybrid.from_jk(frames.skin(first + entry.get("frame", 0), 1))
        skin = hybrid.layer(base, zc_skin, entry.get("amount", 1.0), entry.get("root", "lower_lumbar"))
    else:
        skin = zc_skin
        if "legs" in entry:
            skin = hybrid.compose(hybrid.from_zc(read_clip(entry["legs"], sk).local), skin)
        if "upper" in entry:
            # the clip is the legs; the upper body is another animation's (see the docstring above)
            row = anims[entry["upper"]["jk2"]]
            skin = hybrid.compose(skin, upper_cadence(hybrid, skin, hybrid.from_jk(frames.skin(row[1], row[2]))))
        if "mount" in entry:                                # after "legs": the grips are placed from the final pelvis
            skin = hybrid.mount(skin, frames.skin(anims[entry["mount"]][1], 1), entry.get("seat", False))
    loop = 0 if entry.get("loop", "layer" in entry) else -1
    fps = entry.get("fps", clip.rate)
    if "speed" in entry and getattr(clip, "travel", 0) > 1e-6:
        # "speed": the JK2 units per second the player moves at with this animation. The clip is
        # played faster or slower so its feet travel as fast (within "speed_limits", default 1 to
        # 1.3 times its own rate: a run made half as fast again looks hurried, a little sliding does not)
        own = clip.travel * hybrid.scale                    # units per second at the clip's own rate
        low, high = entry.get("speed_limits", [1.0, 1.3])
        fps = clip.rate * min(max(entry["speed"] / own, low), high)
    return skin, int(round(fps)), loop, clip, lo, hi


def build(args):
    OUT.mkdir(parents=True, exist_ok=True)
    names = known_names()
    args.known = lambda name: name in names
    stock, cfg, source = zca_gla.effective(jk2paths.BASE, skip=(PK3_NAME,))
    hybrid = zca_hybrid.load()
    if stock.bones != hybrid.jk.bones:
        raise SystemExit(f"{source}: its skeleton is not the stock _humanoid skeleton")
    anims = {a[0]: a for a in jk2_gla.read_animation_cfg(cfg)}
    print(f"stock: {source}, {stock.num_frames} frames, {len(anims)} animations; hybrid: {len(hybrid.names)} bones,"
          f" scale {hybrid.scale:.4f}")
    frames = zca_gla.Frames(stock)
    comp = []
    for first in range(0, stock.num_frames, CHUNK):
        count = min(CHUNK, stock.num_frames - first)
        skin = hybrid.from_jk(frames.skin(first, count))
        comp.append(zca_gla.compress(zca_gla.rel_from_skin(skin, hybrid.parents)))
        print(f"\rretargeted {first + count}/{stock.num_frames}", end="")
    print()
    sk = hybrid.zc
    total = stock.num_frames
    record = {"stock": source, "stock_frames": stock.num_frames, "bones": len(hybrid.names), "clips": []}
    built = {}                                                 # identical entries share their frames
    bolt_axes, bolt_point = weapon_bolt(hybrid)
    for entry in read_entries(args.clips):
        name = entry["anim"]
        if name not in anims:
            # a name the game knows (anims.h) but the stock file has no line for: the slope poses
            # LEGS_S4_* and LEGS_S5_*, used as slots for movement sets. Give it a line to repoint.
            if not args.known(name):
                raise SystemExit(f"clips: {name} is not an animation name (anims.h)")
            cfg = cfg.rstrip("\r\n") + f"\r\n{name:<20}\t0\t1\t-1\t20\r\n"
            anims[name] = (name, 0, 1, -1, 20)
        _n, first, count, _loop, old_fps = anims[name]
        same = json.dumps({k: v for k, v in entry.items() if k not in ("anim", "note", "loop", "fps", "frame")}, sort_keys=True)
        if same in built and "layer" not in entry:
            at, length, rate = built[same]
            loop = 0 if entry.get("loop", False) else -1
            fps = int(round(entry.get("fps", rate)))
            cfg = set_cfg(cfg, name, at, length, loop, fps)
            record["clips"].append({"anim": name, "first": at, "frames": length, "fps": fps, "loop": loop,
                                    "was": [first, count, old_fps], "mode": "shared"})
            print(f"{name}: shares frames {at}..{at + length - 1} at {fps} fps")
            continue
        skin, fps, loop, clip, lo, hi = entry_skin(entry, hybrid, frames, anims, first, bolt_axes, bolt_point)
        comp.append(zca_gla.compress(zca_gla.rel_from_skin(skin, hybrid.parents)))
        cfg = set_cfg(cfg, name, total, len(skin), loop, fps)
        record["clips"].append({"anim": name, "source": clip.name, "codec": clip.codec, "first": total,
                                "frames": len(skin), "fps": fps, "loop": loop, "was": [first, count, old_fps],
                                "mode": "layer" if "layer" in entry else "clip"})
        print(f"{name}: {clip.name} [{lo}..{hi}] -> frames {total}..{total + len(skin) - 1} at {fps} fps"
              f"{' (layered on the JK2 pose)' if 'layer' in entry else ''}")
        built[same] = (total, len(skin), fps)                 # the rate it plays at ("speed" included)
        total += len(skin)
    comp = np.concatenate(comp)
    gla = zca_gla.write(GLA_NAME, hybrid.names, hybrid.parents, hybrid.base, comp, scale=stock.scale)
    assert len(comp) == total
    pk3 = OUT / PK3_NAME
    with zipfile.ZipFile(pk3, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("models/", "models/players/", "models/players/_humanoid/"):
            z.writestr(zipfile.ZipInfo(folder), b"")
        z.writestr(GLA_NAME + ".gla", gla)
        z.writestr(zca_gla.CFG_PATH, cfg.encode("latin1"))
    record.update({"frames": total, "gla_bytes": len(gla), "pk3": str(pk3)})
    (OUT / "build.json").write_text(json.dumps(record, indent=1))
    np.savez(OUT / "hybrid.npz", names=np.array(hybrid.names), parents=np.array(hybrid.parents), base=hybrid.base)
    print(f"built {pk3}: {total} frames, hybrid GLA {len(gla) / 1e6:.1f} MB")
    return pk3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, nargs="+",
                    default=[p for p in (HERE / "clips.json", HERE / "clips_bf2.json") if p.exists()])
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--fs-game", default="zcmv")
    args = ap.parse_args()
    pk3 = build(args)
    if args.install:
        dest = jk2paths.GAMEDATA / args.fs_game / PK3_NAME
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pk3, dest)
        print("installed", dest)


if __name__ == "__main__":
    main()
