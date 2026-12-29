"""Build the Zero Company menu theme: a stylesheet and its art.

    python tools/zc-menu-theme/build_zc_menus.py             # build into out/zc_menus/
    python tools/zc-menu-theme/build_zc_menus.py --install   # also copy the pk3 into <GameData>/<fs_game>

Output: zz_ze_zcmenus.pk3 for the mod folder (default zcmv). Every menu is a screen of the engine's menu
model (assets/ui/jk2mv/model/*.txt, ui_model.c); the theme only says how they look:

  ui/themes/zerocompany.style        the stylesheet (theme/zerocompany.style), over the engine's default.style:
                                     its colours, fonts, places, the look of the engine's pop-ups (dialogStyle)
  ui/themes/zerocompany/*.style      what it includes (the character creator's look)
  ui/mvtheme/, ui/zcmm/, ui/zc/      its art: plates, tabs, the slider, the switch, the scroll bar, the pop-up
                                     panels and frame, the home's backdrop, numbers and pills, the cursor
  ui/sabercolor/                     JK2's lightsaber picture in layers, for a colour of the player's own
  fonts/zcm_*                        its fonts; shaders/zc_*.shader its pictures' shaders

The design and every retail-derived piece come from the installed Zero Company (zcm_kit.py, build_zc_mainmenu.py),
read at build time into ignored folders. Needs this repository's menu module and ui.qvm.
"""
import argparse
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import build_zc_mainmenu as mm  # noqa: E402
import jk2paths  # noqa: E402
import zcm_kit as zk  # noqa: E402

OUT = jk2paths.out("zc-menu-theme") / "zc_menus"
STAGE = OUT / "stage"
PK3_NAME = "zz_ze_zcmenus.pk3"
# the pop-up panels the stylesheet places (ui/mvtheme/dlg_<w>x<h>): Setup's two dialogs, Join's and Host's
# pop-ups (one with a list, one that asks for a word), JK2's small boxes (video changes, the driver, an error),
# and the in-game menu's boxes (the server's details, joining, voting, adding a bot, leaving)
PANELS = ((380, 132), (430, 240), (430, 340), (340, 126), (470, 340), (460, 220),
          (300, 156), (300, 104), (360, 138), (440, 250), (470, 112))


def stylesheet():
    """The stylesheet and the files it includes, as the engine reads them (ui/themes/)."""
    (STAGE / "ui" / "themes" / "zerocompany").mkdir(parents=True, exist_ok=True)
    (STAGE / "ui" / "themes" / "zerocompany.style").write_bytes((HERE / "theme" / "zerocompany.style").read_bytes())
    for part in sorted((HERE / "theme" / "zerocompany").glob("*.style")):
        (STAGE / "ui" / "themes" / "zerocompany" / part.name).write_bytes(part.read_bytes())


HOME_NUMBERS = 12          # the home's rows are numbered 01.. (ui/zcmm/index$n in the stylesheet)


def home_art(bank):
    """The home's art (the stylesheet's screen.home; the home itself is the engine's menu model,
    assets/ui/jk2mv/model/home.txt): the backdrop with the title and linework, the lit row's plate, the
    pills, the rows' numbers in Aurebesh, each in the same box so one rect places any of them, and the
    cursor (build_zc_mainmenu.py's art). Clears the stage first."""
    import shutil as _shutil
    from PIL import Image
    mm.STAGE = STAGE
    if STAGE.exists():
        _shutil.rmtree(STAGE)
    (STAGE / "ui" / "zcmm").mkdir(parents=True)
    mm.cursor_texture(bank)
    mm.background(bank)
    grey1, grey2 = (mm.srgb8(bank[k][:3]) for k in ("Grey1", "Grey2"))
    pill = mm.srgb8(mm.PILL)
    mm.save_tga("plate", Image.new("RGBA", (16, 16), grey1 + (round(0.2 * 255),)))
    mm.save_tga("pill_dim", Image.new("RGBA", (8, 8), grey2 + (255,)))
    mm.save_tga("pill_lit", Image.new("RGBA", (8, 8), pill + (255,)))
    shaders = ["ui/zcmm/background", "ui/zcmm/plate", "ui/zcmm/pill_dim", "ui/zcmm/pill_lit"]
    box = (32 * mm.SUPER, mm.ROW_H * mm.SUPER)
    for n in range(1, HOME_NUMBERS + 1):
        im, _w = mm.text_mask(f"{n:02d}", "aurebesh", mm.INDEX_PT, pill + (round(0.4 * 255),), mm.ROW_H)
        canvas = Image.new("RGBA", box, pill + (0,))
        canvas.paste(im.crop((0, 0, min(im.width, box[0]), im.height)), (0, 0))
        mm.save_tga(f"index{n:02d}", canvas)
        shaders.append(f"ui/zcmm/index{n:02d}")
    lines = []
    for name in shaders:
        lines += [name, "{", "\tnopicmip", "\tnomipmaps", "\t{", f"\t\tclampmap {name}.tga",
                  "\t\tblendFunc GL_SRC_ALPHA GL_ONE_MINUS_SRC_ALPHA", "\t\trgbGen vertex", "\t\talphaGen vertex",
                  "\t}", "}", ""]
    (STAGE / "shaders").mkdir(exist_ok=True)
    (STAGE / "shaders" / "zc_mainmenu.shader").write_text("\n".join(lines), encoding="latin1", newline="\r\n")


def saber_layers():
    """JK2's own picture of a lightsaber (menu/art/saber_blue) in three layers, for a colour of the
    player's own (ui_main.c UI_DrawSaberPicture): ui/sabercolor/hilt (the hilt as it is), glow (the
    blade's glow in white, its strength as its alpha: drawn in the colour) and core (the white of
    the core over it). The blue's core is the whitest, its glow the most saturated."""
    import numpy as np
    from PIL import Image
    for pk3 in sorted(jk2paths.BASE.glob("assets*.pk3")):
        with zipfile.ZipFile(pk3) as z:
            if "menu/art/saber_blue.tga" in z.namelist():
                import io
                src = np.asarray(Image.open(io.BytesIO(z.read("menu/art/saber_blue.tga"))).convert("RGBA")).astype(float)
                break
    else:
        raise SystemExit("menu/art/saber_blue.tga is not in the game's assets")
    rgb, alpha = src[..., :3], src[..., 3] / 255.0
    # the blade starts where the pixels turn blue: the hilt is left of it (grey: its channels close together)
    blade = (rgb[..., 2] - rgb[..., 0] > 40) & (alpha > 0.05)
    start = int(np.argmax(blade.any(axis=0))) - 2
    hilt = src.copy()
    hilt[:, start:, 3] = 0
    white = rgb.min(axis=2) / 255.0                       # how white: the core
    strength = rgb.max(axis=2) / 255.0                    # how bright: glow and core
    glow = np.zeros_like(src)
    glow[..., :3] = 255
    glow[..., 3] = 255 * alpha * strength
    core = np.zeros_like(src)
    core[..., :3] = 255
    core[..., 3] = 255 * alpha * np.clip((white - 0.35) / 0.65, 0, 1)
    for layer in (glow, core):
        layer[:, :start, 3] = 0
    folder = STAGE / "ui" / "sabercolor"
    folder.mkdir(parents=True, exist_ok=True)
    for name, layer in (("hilt", hilt), ("glow", glow), ("core", core)):
        Image.fromarray(layer.round().clip(0, 255).astype("uint8"), "RGBA").save(folder / f"{name}.tga")


def build():
    if not (mm.OUT / "reference_manifest.json").exists():
        mm.references()
    bank = mm.color_bank()
    home_art(bank)                                            # clears the stage first
    zk.widget_references()
    art = zk.Art(STAGE, zk.Palette(bank))
    art.build()
    art.dialog_parts()                                        # the pop-ups' frame (the stylesheet's dialogStyle)
    for w, h in PANELS:
        art.dialog(w, h)
    zk.fonts(STAGE)
    saber_layers()
    art.shader_file()
    stylesheet()


def pack():
    pk3 = OUT / PK3_NAME
    files = sorted(p for p in STAGE.rglob("*") if p.is_file())
    with zipfile.ZipFile(pk3, "w", zipfile.ZIP_DEFLATED) as z:
        seen = set()
        for p in files:
            parts = p.relative_to(STAGE).parts[:-1]
            for n in range(1, len(parts) + 1):
                name = "/".join(parts[:n]) + "/"
                if name not in seen:                             # explicit directory entries, as the UI's file listing expects
                    seen.add(name)
                    z.writestr(name, b"")
        for p in files:
            z.write(p, p.relative_to(STAGE).as_posix())
    with zipfile.ZipFile(pk3) as z:
        assert z.testzip() is None
    return pk3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", action="store_true", help="copy the pk3 into <GameData>/<fs_game>")
    ap.add_argument("--fs-game", default="zcmv")
    args = ap.parse_args()
    build()
    pk3 = pack()
    print(f"built {pk3} ({pk3.stat().st_size // 1024} KB)")
    if args.install:
        dest = jk2paths.GAMEDATA / args.fs_game / PK3_NAME
        shutil.copy2(pk3, dest)
        print(f"installed {dest}")


if __name__ == "__main__":
    main()
