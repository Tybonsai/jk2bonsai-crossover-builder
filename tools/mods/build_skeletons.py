"""The skeleton and animation files of the three private mods.

    python tools/mods/build_skeletons.py character     # Characters: the Zero Company skeleton under its own name
    python tools/mods/build_skeletons.py visual        # Visual animations: Battlefront II clips in the stock slots, stock timing
    python tools/mods/build_skeletons.py gameplay      # Gameplay animations: clips appended, for the server mod
    python tools/mods/build_skeletons.py all

Output: .local/out/mods/skeletons/<pk3>. tools/mods/build_mods.py puts them into the mods.

JK2 multiplayer plays every player model with one frame table, models/players/_humanoid/animation.cfg,
and its game code accepts any model whose skeleton file lies in models/players/_humanoid/ (cgame
CG_RegisterClientModelname). So a second skeleton can live beside the stock one as long as it has
the stock frame layout, and stock and custom models keep the stock skeleton:

  character  zc_characters_skeleton.pk3: models/players/_humanoid/_zchumanoid.gla, the hybrid of
             tools/zc-anim/zca_hybrid.py (Zero Company joints, JK2 control names) with every retail
             frame retargeted at its retail index. No animation.cfg: the retail one drives it. The
             Zero Company models and the creator's parts name this file.
  visual     zc_visual_animations.pk3: both skeletons, _humanoid.gla (the stock 72 bones) and
             _zchumanoid.gla, with the clips of clips.json and clips_bf2.json written over the
             retail frames of their slots, resampled to the slot's retail frame count. The retail
             animation.cfg is untouched, so a stock server times everything as before; only what a
             pose looks like changes. Held poses (one or two retail frames) take the clip's first
             frame. Slots only the gameplay mod's code plays (the movement sets, the rifle raise and
             lower) are left out.
  gameplay   zc_gameplay_animations.pk3: both skeletons with the clips appended after the retail frames
             and animation.cfg repointed at them (what tools/zc-anim/build_zc_humanoid.py did for
             zcmv), for the gameplay server mod, whose game code plays the new slots; and
             movesets.cfg (tools/movesets.py), which tells that code which slots those are.

The stock-skeleton frames come from the hybrid's through Hybrid.to_jk (checked by check_to_jk.py).
Frames come from the retail assets0.pk3, never from a pack installed in base/ (zz_greenstyle.pk3
there has a different frame table).
"""
import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "zc-anim"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "zc-port"))
import build_zc_humanoid as bzh  # noqa: E402
import jk2_gla  # noqa: E402
import jk2paths  # noqa: E402
import movesets  # noqa: E402
import zca_gla  # noqa: E402
import zca_hybrid  # noqa: E402

OUT = jk2paths.out("mods") / "skeletons"
STOCK_GLA = "models/players/_humanoid/_humanoid"
ZC_GLA = "models/players/_humanoid/_zchumanoid"
CFG = "models/players/_humanoid/animation.cfg"
PK3 = {"character": "zc_characters_skeleton.pk3", "visual": "zc_visual_animations.pk3",
       "gameplay": "zc_gameplay_animations.pk3"}
CLIPS = [ROOT / "tools" / "zc-anim" / "clips.json", ROOT / "tools" / "zc-anim" / "clips_bf2.json"]
GAMEPLAY_ONLY = {"TORSO_DROPWEAP4", "TORSO_RAISEWEAP4"}       # played only by the gameplay mod's bg_pmove.c
# The lightsaber's swings stay JK2's: a server times a swing by its own table and traces the blade on
# its own stock skeleton, so a different swing on the client would show hits that are not there.
# Only the stances (which are held, not swung) may be replaced.
SABER_STANCES = ("BOTH_STAND2", "BOTH_SABERFAST_STANCE", "BOTH_SABERSLOW_STANCE")
CHUNK = 1500


def saber_clip_slots():
    """The slots whose new clips are played with a lightsaber in the hand: the three stances and the
    movement sets of the saber styles (tools/movesets.py). On the stock skeleton
    these get the clip's own hand positions (zca_hybrid.to_jk, hands=True), so a stock model and a
    Zero Company one hold the hilt in the same place in them."""
    return set(SABER_STANCES) | movesets.slots(sets=("saberMedium", "saberStrong", "saberFast"))


def movement_slots():
    """The slots the movement sets use (tools/movesets.py): stock game code never plays them."""
    return movesets.slots()


class Context:
    def __init__(self):
        with zipfile.ZipFile(jk2paths.BASE / "assets0.pk3") as z:
            self.stock = jk2_gla.Gla(z.read(STOCK_GLA + ".gla"))
            self.cfg = z.read(CFG).decode("latin1")
        self.hybrid = zca_hybrid.load()
        if self.stock.bones != self.hybrid.jk.bones:
            raise SystemExit("the retail skeleton is not the one the hybrid was made from")
        self.anims = {a[0]: a for a in jk2_gla.read_animation_cfg(self.cfg)}
        self.frames = zca_gla.Frames(self.stock)
        # the spine bones cgame turns at run time pivot where the stock skeleton's joints are
        # (zca_hybrid.stock_pivots; check_saber_ingame.py is the measure)
        sample = np.concatenate([self.frames.skin(int(i), 1) for i in range(0, self.stock.num_frames, 23)])
        self.zc_base = self.hybrid.stock_pivots(sample)
        # and the file's hierarchy is as flat as the stock one's, so Ghoul2 interpolates between frames
        # and between animations as it does on a stock model (zca_hybrid.stock_parents)
        self.zc_parents = self.hybrid.stock_parents()
        self.saber_clips = saber_clip_slots()
        self.planted = set()                                      # set below: the clips to stand still in
        self.bolt_axes, self.bolt_point = bzh.weapon_bolt(self.hybrid)
        have = movesets.games()                                    # (a player's build: the games they own)
        moves = {row[0] for row in movesets.owned(have=have)[0]}
        self.entries = [e for e in bzh.read_entries([p for p in CLIPS if p.exists()])
                        if (movesets.game_of(e.get("clip", "")) or "zc") in have | {"zc"}
                        and (e["anim"] in moves or e["anim"] not in movesets.slots())]
        names = bzh.known_names()
        self.planted = {e["anim"] for e in self.entries if e.get("plant")}
        for e in self.entries:
            if e["anim"] not in self.anims and e["anim"] not in names:
                raise SystemExit(f"clips: {e['anim']} is not an animation name (anims.h)")
            if zca_hybrid.SABER_ANIMS.match(e["anim"]) and e["anim"] not in SABER_STANCES:
                raise SystemExit(f"clips: {e['anim']} is a lightsaber swing; those stay JK2's (see SABER_STANCES)")

    def retargeted(self):
        """Every retail frame on the hybrid, compressed: (F, hybrid bones, 7). In the lightsaber's
        animations the hands are where the stock skeleton has them (zca_hybrid.hands_to_jk), so the
        blade on a Zero Company character is where a server traces it; check_saber_match.py."""
        h, comp = self.hybrid, []
        saber = zca_hybrid.saber_frames(self.anims.values(), self.stock.num_frames)
        for first in range(0, self.stock.num_frames, CHUNK):
            count = min(CHUNK, self.stock.num_frames - first)
            skin = h.from_jk(self.frames.skin(first, count), hands=saber[first:first + count])
            comp.append(zca_gla.compress(zca_gla.rel_from_skin(skin, self.zc_parents)))
            print(f"\r  retail frames on the Zero Company skeleton: {first + count}/{self.stock.num_frames}", end="")
        print()
        return np.concatenate(comp)

    def skin(self, entry):
        first = self.anims[entry["anim"]][1] if entry["anim"] in self.anims else 0
        return bzh.entry_skin(entry, self.hybrid, self.frames, self.anims, first, self.bolt_axes, self.bolt_point)

    def write(self, name, kind, comp):
        if kind == "zc":
            h = self.hybrid
            return zca_gla.write(name, h.names, self.zc_parents, self.zc_base, comp, scale=self.stock.scale)
        s = self.stock
        return zca_gla.write(name, s.bones, s.parents, s.base, comp, scale=s.scale, always=("Motion", "face"))

    def stock_skin(self, skin, anim=None):
        """A clip's frames on JK2's own skeleton (what a stock character wears). In a clip to stand
        still in ("plant") the feet are planted on the Zero Company skeleton; JK2's legs have other
        proportions, so with the same joint angles its ankles still travel a little (0.2 to 0.33
        units) as the hips move. The whole body is moved against that, frame by frame, so that the
        point midway between the two ankles stays where it is in the first frame."""
        jk = self.hybrid.to_jk(skin, hands=anim in self.saber_clips)
        if anim in self.planted and len(jk) > 1:
            base = np.asarray(self.stock.base)[:, :3, 3]
            ankles = [self.stock.bone(n) for n in ("ltalus", "rtalus")]
            where = np.mean([np.einsum("fij,j->fi", jk[:, i, :3, :3], base[i]) + jk[:, i, :3, 3] for i in ankles], axis=0)
            drift = where - where[:1]
            drift[:, 2] = 0                                        # the height is set from the floor already (to_jk)
            jk = jk.copy()
            jk[:, :, :3, 3] -= drift[:, None, :]
        return jk

    def stock_comp(self, skin, anim=None):
        return zca_gla.compress(zca_gla.rel_from_skin(self.stock_skin(skin, anim), self.stock.parents))


SKELETON_CFG = "models/players/_humanoid/skeleton.cfg"
LEGS = ("thigh_l", "calf_l", "foot_l", "thigh_r", "calf_r", "foot_r")      # hip, knee, ankle


def skeleton_cfg(ctx, first, count, fps):
    """skeleton.cfg: what the engine needs to know of the second skeleton in this package, which it
    does not know by name. name: what a model's file calls its skeleton, so the menus know a model
    that stands on it (ui_charselect.c); idle: where Zero Company's standing idle is in the file, which
    the menus stand such a model in whatever animations the game plays (ui_charcreator.c CC_LoadIdle);
    legs: its leg joints, for cgame's measurements (cg_players.c CG_LegJoint). Every package with
    that skeleton carries the clip and this."""
    missing = [b for b in LEGS if b not in ctx.hybrid.names]
    if missing:
        raise SystemExit(f"skeleton.cfg: the skeleton has no {missing}")
    return (SKELETON_CFG, ("// The second skeleton beside JK2's own in this folder.\r\n"
                           "// name: as a model's file names it\r\n"
                           f"name {ZC_GLA.rsplit('/', 1)[-1]}\r\n"
                           "// idle: its standing idle for the menus: first frame, frames, frames a second\r\n"
                           f"idle {first} {count} {fps}\r\n"
                           "// legs: hip, knee and ankle, left then right\r\n"
                           f"legs {' '.join(LEGS)}\r\n").encode("latin1"))


def idle_clip(ctx):
    """(compressed frames, fps) of the idle: the clip of the unarmed stance (clips.json BOTH_STAND1)."""
    entry = next(e for e in ctx.entries if e["anim"] == "BOTH_STAND1")
    skin, fps, _loop, clip, _lo, _hi = ctx.skin(entry)
    return zca_gla.compress(zca_gla.rel_from_skin(skin, ctx.zc_parents)), int(round(fps)), clip.name


def pack(mode, files, record):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / PK3[mode]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("models/", "models/players/", "models/players/_humanoid/"):
            z.writestr(zipfile.ZipInfo(folder), b"")
        for name, data in files:
            z.writestr(name, data)
    (OUT / (PK3[mode] + ".json")).write_text(json.dumps(record, indent=1))
    print(f"built {path} ({path.stat().st_size / 1e6:.1f} MB): {', '.join(n for n, _ in files)}")
    return path


def build_character(ctx):
    comp = ctx.retargeted()
    idle, fps, name = idle_clip(ctx)                              # after the retail frames: no row plays it
    first = len(comp)
    comp = np.concatenate([comp, idle])
    print(f"  the Custom Character screen's idle: {name} -> frames {first}..{len(comp) - 1} at {fps} fps")
    return pack("character", [(ZC_GLA + ".gla", ctx.write(ZC_GLA, "zc", comp)), skeleton_cfg(ctx, first, len(idle), fps)],
                {"mode": "character", "frames": int(len(comp)), "bones": len(ctx.hybrid.names),
                 "idle": {"first": int(first), "frames": int(len(idle)), "fps": fps, "source": name}})


def build_visual(ctx):
    zc = ctx.retargeted()
    stock = ctx.stock.pool[ctx.stock.index].copy()            # retail frames, bit for bit
    skip = movement_slots() | GAMEPLAY_ONLY
    record = {"mode": "visual", "slots": [], "left_out": []}
    for entry in ctx.entries:
        name = entry["anim"]
        if name not in ctx.anims or name in skip:
            record["left_out"].append(name)
            continue
        _n, first, count, _loop, fps = ctx.anims[name]
        skin, _fps, _l, clip, lo, hi = ctx.skin(entry)
        if count <= 2:
            pick = np.zeros(count, int)                           # a held pose: the clip's first frame
        else:
            pick = np.round(np.linspace(0, len(skin) - 1, count)).astype(int)
        part = skin[pick]
        zc[first:first + count] = zca_gla.compress(zca_gla.rel_from_skin(part, ctx.zc_parents))
        stock[first:first + count] = ctx.stock_comp(part, name)
        record["slots"].append({"anim": name, "source": clip.name, "frames": int(count), "fps": int(fps),
                                "clip_frames": int(len(skin))})
        print(f"  {name}: {clip.name} [{lo}..{hi}] -> retail frames {first}..{first + count - 1} at {fps} fps")
    print(f"  left out (played only by the gameplay mod): {', '.join(record['left_out'])}")
    # the stock skeleton keeps the retail frame count; the Zero Company one has the idle after it
    idle, fps, name = idle_clip(ctx)
    first = len(zc)
    zc = np.concatenate([zc, idle])
    record["idle"] = {"first": int(first), "frames": int(len(idle)), "fps": fps, "source": name}
    print(f"  the Custom Character screen's idle: {name} -> frames {first}..{len(zc) - 1} at {fps} fps")
    return pack("visual", [(STOCK_GLA + ".gla", ctx.write(STOCK_GLA, "stock", stock)),
                           (ZC_GLA + ".gla", ctx.write(ZC_GLA, "zc", zc)), skeleton_cfg(ctx, first, len(idle), fps)], record)


def build_gameplay(ctx):
    zc = [ctx.retargeted()]
    stock = [ctx.stock.pool[ctx.stock.index].copy()]
    cfg, anims = ctx.cfg, dict(ctx.anims)
    total = ctx.stock.num_frames
    built, record = {}, {"mode": "gameplay", "clips": [], "new_rows": []}
    # A row the stock game plays keeps JK2's values, and the new clip goes in a row of its own,
    # NEW_<name>, which only this project's parser reads (bg_panimate.c): the old and the new
    # animation are both there and cgame chooses (cg_animSetsIdle), and any other game code that
    # reads the file plays JK2's. The movement sets' slots and the rifle's raise and lower are
    # rows the stock game never plays: those are simply pointed at their clips.
    free = movement_slots() | GAMEPLAY_ONLY

    def set_row(text, name, at, length, loop, fps):
        if name in ctx.anims and name not in free:
            record["new_rows"].append(name)
            return text.rstrip("\r\n") + f"\r\nNEW_{name}\t{at}\t{length}\t{loop}\t{fps}\r\n"
        return zca_gla.set_cfg(text, name, at, length, loop, fps)

    for entry in ctx.entries:
        name = entry["anim"]
        if name not in anims:                                     # a slot the retail cfg has no line for
            cfg = cfg.rstrip("\r\n") + f"\r\n{name:<20}\t0\t1\t-1\t20\r\n"
            anims[name] = (name, 0, 1, -1, 20)
        same = json.dumps({k: v for k, v in entry.items() if k not in ("anim", "note", "loop", "fps", "frame")}, sort_keys=True)
        if same in built and "layer" not in entry:
            at, length, rate = built[same]
            loop = 0 if entry.get("loop", False) else -1
            fps = int(round(entry.get("fps", rate)))
            cfg = set_row(cfg, name, at, length, loop, fps)
            record["clips"].append({"anim": name, "first": at, "frames": length, "fps": fps, "mode": "shared"})
            continue
        skin, fps, loop, clip, lo, hi = ctx.skin(entry)
        zc.append(zca_gla.compress(zca_gla.rel_from_skin(skin, ctx.zc_parents)))
        stock.append(ctx.stock_comp(skin, name))
        cfg = set_row(cfg, name, total, len(skin), loop, fps)
        record["clips"].append({"anim": name, "source": clip.name, "first": total, "frames": len(skin), "fps": fps})
        print(f"  {name}: {clip.name} [{lo}..{hi}] -> frames {total}..{total + len(skin) - 1} at {fps} fps")
        built[same] = (total, len(skin), fps)                 # the rate it plays at ("speed" included)
        total += len(skin)
    zc, stock = np.concatenate(zc), np.concatenate(stock)
    assert len(zc) == len(stock) == total
    record["frames"] = int(total)
    # every row the stock game plays is still JK2's, the lightsaber's swings among them
    after = {a[0]: a for a in jk2_gla.read_animation_cfg(cfg)}
    changed = [n for n, row in ctx.anims.items() if n not in free and tuple(after[n][1:]) != tuple(row[1:])]
    if changed:
        raise SystemExit(f"animation.cfg: rows the stock game plays were changed: {changed[:8]}")
    if len(cfg.encode("latin1")) >= 39999:
        raise SystemExit("animation.cfg: 40000 bytes or more, which stock game code cannot load")
    print(f"  {len(record['new_rows'])} new clips beside JK2's rows (NEW_): {', '.join(record['new_rows'])}")
    idle = next(c for c in record["clips"] if c["anim"] == "BOTH_STAND1")       # here the idle is the unarmed stance's clip
    record["idle"] = {"first": int(idle["first"]), "frames": int(idle["frames"]), "fps": int(idle["fps"])}
    files = [(STOCK_GLA + ".gla", ctx.write(STOCK_GLA, "stock", stock)),
             (ZC_GLA + ".gla", ctx.write(ZC_GLA, "zc", zc)),
             (CFG, cfg.encode("latin1"))]
    if movesets.games() == {"bf2", "sf", "js"}:
        files.append((movesets.PACKED, movesets.PATH.read_bytes()))
    elif movesets.owned()[0]:                                     # (no clips at all: no file, and JK2's movement)
        files.append((movesets.PACKED, movesets.text(*movesets.owned()).encode("latin1")))
    return pack("gameplay", files + [skeleton_cfg(ctx, idle["first"], idle["frames"], idle["fps"])], record)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("character", "visual", "gameplay", "all"))
    args = ap.parse_args()
    ctx = Context()
    for mode in (("character", "visual", "gameplay") if args.mode == "all" else (args.mode,)):
        print(mode)
        {"character": build_character, "visual": build_visual, "gameplay": build_gameplay}[mode](ctx)


if __name__ == "__main__":
    main()
