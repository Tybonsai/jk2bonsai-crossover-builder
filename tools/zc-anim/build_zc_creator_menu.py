"""Build the character creator's package for the mod folder: what its screen offers beyond the parts.

    python tools/zc-anim/build_zc_creator_menu.py [--install] [--fs-game zcmv]

The creator's screen is the engine's (the menu model's cc_creator, assets/ui/jk2mv/model/creator.txt; its
look the stylesheets' creator.style), and the Setup and player pages that open it are the model's too.
The logic is src/mvsdk/code/ui/ui_charcreator.c. This writes zz_zd_creator.pk3:
  ui/ccanims.txt                            the animations the PHYSICS tab offers (anims below)
  models/players/_ccparts/portrait_bg.jpg   the wall behind the portrait box (zc_portrait_backdrop.py)
"""
import argparse
import io
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import jk2paths  # noqa: E402
import movesets  # noqa: E402
import zc_portrait_backdrop  # noqa: E402

OUT = jk2paths.out("zc-anim") / "creator"
# Must outrank the other packages of the mod folder (the engine compares names in upper case, where "_" sorts
# after "Z") and stay below zca_test.py's temporary zz_zztest_autojoin.pk3.
PK3_NAME = "zz_zd_creator.pk3"


def anims():
    """ui/ccanims.txt: per line "<label>" <kind> <speed> <clip> ..., kind 0 in place, 1 travelling at
    that speed, 2 a jump (its clip, the air, the landing), 3 a held Force jump. A clip "A/B" is A where
    the new animations are installed, else B: the movement sets' clips live in rows of the animation
    table that multiplayer does not otherwise play (tools/movesets.py), so their names are read from it."""
    rows = movesets.clips()
    move = lambda s, g, h, old: f"{rows[(s, g, h)]}/{old}" if (s, g, h) in rows else old      # noqa: E731
    lines = [f'"WALK" 1 126 {move("unarmed", "walk", 0, "BOTH_WALK1")}',
             f'"RUN" 1 250 {move("unarmed", "run", 0, "BOTH_RUN1")}',
             f'"RUN BACK" 1 -187 {move("unarmed", "run", 180, "BOTH_RUNBACK1")}',
             '"JUMP" 2 0 BOTH_JUMP1 BOTH_INAIR1 BOTH_LAND1',
             '"FORCE JUMP" 3 0 BOTH_JUMP1 BOTH_INAIR1 BOTH_LAND1',
             '"ROLL" 1 250 BOTH_ROLL_F',
             '"SABER SWINGS" 0 0 BOTH_A2_T__B_ BOTH_A3_T__B_',
             f'"FAST STYLE RUN" 1 250 {move("FAST", "RUN", 0, "BOTH_RUN2")}',
             f'"STRONG STYLE WALK" 1 126 {move("REY", "WALK", 0, "BOTH_WALK2")}']
    return "\r\n".join(lines) + "\r\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--fs-game", default="zcmv")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pk3 = OUT / PK3_NAME
    with zipfile.ZipFile(pk3, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("ui/ccanims.txt", anims().encode("latin1"))
        image, source = zc_portrait_backdrop.for_package()
        data = io.BytesIO()
        image.save(data, "JPEG", quality=93)
        z.writestr("models/players/_ccparts/portrait_bg.jpg", data.getvalue())
        print(f"portrait backdrop: {source}")
    print("wrote", pk3)
    if args.install:
        dest = jk2paths.GAMEDATA / args.fs_game / PK3_NAME
        shutil.copy2(pk3, dest)
        print("installed", dest)


if __name__ == "__main__":
    main()
