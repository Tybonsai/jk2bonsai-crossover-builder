"""Build a Zero Company style JK2 main menu: ZC's mouse cursor, transparent buttons that light up
with ZC's highlight animation, and ZC's main-menu linework.

    python tools/zc-menu-theme/build_zc_mainmenu.py            # build into out/zc_mainmenu/
    python tools/zc-menu-theme/build_zc_mainmenu.py --install  # also copy the pk3 into <GameData>/<fs_game>

Everything is read from the installed Zero Company build (nothing retail-derived is committed):

- Cursor: ZC uses a hardware cursor with mouse and keyboard (DefaultUI.ini bUseSoftwareCursorInKBM=False,
  DefaultEngine.ini HardwareCursors Default = Slate/DefaultCursor_Hardware_32), a loose 18x32 PNG in the
  legacy pak, hotspot at its top-left. It replaces ui/zc/cursor.tga, which every menu's assetGlobalDef
  (main and in-game) already points at; MVSDK draws the cursor 48x48 virtual units from its top-left in
  widescreen mode, so the image is scaled to show at ZC's 32 px on a 1080p screen.
- Colours: SWZeroCompany/Config/DefaultColors.ini (BitReactorColorBank, linear colours).
- Buttons: WBP_AnimatedSubMenuListButton (the main menu's list entries; see dump_widget_anims.py):
  500x40 at 1920x1080; backing and backing_1 = ColorBank Grey1 at 20% alpha with RenderOpacity 0 at rest,
  so the button is transparent; text Grey1; a 12x4 pill; a two-digit index in Aurebesh, blue-grey at 40%.
  SelectedAnim (0.15 s): both backings fade to opacity 1, text Grey1 -> OffWhite, pill grows 12 -> 24 px
  and turns blue-grey. Fonts: FS Industrie Condensed Medium 16.5 pt (DT_Bruno_SubHeader2_Style) and
  Aurebesh 15 pt (DT_Bruno_Decorative1_Style).
- Linework: T_UI_Menu_Line, T_UI_LineGreeble, T_UI_MarkingGreeble, T_UI_Copyright_Greeble and the
  channel-packed T_UI_MM_Linework from WBP_Strategy_MainMenu. ZC draws its menu over a live 3D scene;
  here a dark ColorBank Background gradient stands in for it.

In JK2 the highlight is menu script: the backings and the bright label are style-1 items whose
backcolor alpha fades (fadein/fadeout, 10 steps of 15 ms = ZC's 0.15 s, set per menu), the pill grows
with transition. The button itself has no text, so JK2's focus-colour pulse never shows. Textures are
proportioned for a 16:9 screen (the 640x480 menu canvas stretches: 3 px per x unit, 2.25 px per y unit
at 1920x1080). The other menus and their fonts still come from zz_zz_zc_menustyle.pk3 in base.
"""
import argparse
import configparser
import hashlib
import io
import json
import math
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "zc-port"))
import jk2paths  # noqa: E402
from extract_ui_textures import decode_inline  # noqa: E402
from zcp_common import Paks  # noqa: E402

OUT = jk2paths.out("zc-menu-theme") / "zc_mainmenu"
REF = OUT / "reference"
STAGE = OUT / "stage"
PK3_NAME = "zz_zcmainmenu.pk3"
SX, SY = 1920 / 640, 1080 / 480        # px per menu unit on a 16:9 1080p screen
SUPER = 2                              # label textures are rendered at 2x for higher resolutions

UI_TEXTURES = ["T_UI_Menu_Line", "T_UI_LineGreeble", "T_UI_MarkingGreeble", "T_UI_Copyright_Greeble",
               "T_UI_MM_Linework"]
FONTS = {"label": "SWZeroCompany/Content/Game/UI/Fonts/EFIGSFonts/FS_Industrie_Condensed/FSINDUSTRIECD-MEDIUM.ufont",
         "aurebesh": "SWZeroCompany/Content/Game/UI/Fonts/EFIGSFonts/Aurebesh/Aurebesh_new.ufont",
         "title": "SWZeroCompany/Content/Game/UI/Fonts/EFIGSFonts/TT_Firs_Neue/TTFirsNeue-DmBd.ufont",
         "body": "SWZeroCompany/Content/Game/UI/Fonts/EFIGSFonts/FS_Industrie/FSIndustrie-Medium.ufont"}
CURSOR_FILE = "SWZeroCompany/Content/Slate/DefaultCursor_Hardware_32.png"
COLORS_FILE = "SWZeroCompany/Config/DefaultColors.ini"
PILL = (0.074213, 0.162029, 0.219526)  # WBP_AnimatedSubMenuListButton pill / index colour (not in the bank)

# WBP_AnimatedSubMenuListButton, in 1920x1080 px.
ROW_W, ROW_H, ROW_GAP = 500, 40, 10
INSET = 4                              # backing_1 sits 4 px inside backing
PILL_W, PILL_W_LIT, PILL_H = 12, 24, 4
LABEL_PT, INDEX_PT = 16.5, 15.0        # UMG font sizes (1 pt = 96/72 px)
FADE_CYCLE_MS, FADE_AMOUNT = 15, 0.1   # 10 steps x 15 ms = 0.15 s (SelectedAnim length)

BUTTONS = [("PLAY", "Find a server or start a new operation.", "multiplayermenu"),
           ("SETTINGS", "Player, video, sound and game options.", "setup_menu"),
           ("CONTROLS", "Configure movement, combat and key bindings.", "controlsMenu"),
           ("FIELD MANUAL", "Game types, weapons, equipment and Force powers.", "rulesMenu"),
           ("CREDITS", "The people behind Jedi Knight II.", "creditsMenu"),
           ("EXIT GAME", "Leave Jedi Knight II.", "quitMenu")]
LIST_X, LIST_Y = 160, 440               # px: first row's top-left


def srgb8(linear):
    c = np.clip(np.asarray(linear, dtype=float), 0, 1)
    s = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return tuple(int(round(v * 255)) for v in s)


def legacy_reader():
    from extract_banks import load_index, read_entry
    from extract_menu_theme import oodle
    index = load_index()

    def read(path):
        entry = index[path]
        return read_entry(oodle() if entry["method"] else None, entry)
    return read


def references():
    """Extract the source assets into out/zc_mainmenu/reference and record their hashes."""
    REF.mkdir(parents=True, exist_ok=True)
    read = legacy_reader()
    record = {"source_executable": str(jk2paths.ZC_EXE), "assets": {}}
    cursor = read(CURSOR_FILE)
    assert cursor[:8] == b"\x89PNG\r\n\x1a\n", "hardware cursor is not a PNG"
    (REF / "cursor.png").write_bytes(cursor)
    record["assets"]["cursor"] = {"path": CURSOR_FILE, "sha256": hashlib.sha256(cursor).hexdigest()}
    for key, path in FONTS.items():
        data = read(path)
        assert struct_len(data) == len(data) - 8 and data[-4:] == b"\0" * 4, f"{path}: unexpected .ufont wrapper"
        assert data[4:8] in (b"OTTO", b"\0\1\0\0"), f"{path}: not an OpenType/TrueType font"
        (REF / f"{key}.otf").write_bytes(data[4:-4])
        record["assets"][key] = {"path": path, "sha256": hashlib.sha256(data).hexdigest()}
    ini = read(COLORS_FILE).decode("utf-8-sig")
    (REF / "DefaultColors.ini").write_text(ini, encoding="utf-8")
    record["assets"]["colors"] = {"path": COLORS_FILE, "sha256": hashlib.sha256(ini.encode()).hexdigest()}
    paks = Paks()
    for name in UI_TEXTURES:
        data = paks.extract(name, REF / "raw").read_bytes()
        rgba, info = decode_inline(data)
        Image.fromarray(np.asarray(rgba, np.uint8)).save(REF / f"{name}.png")
        record["assets"][name] = {"package": paks.lookup(name)[0], "sha256": hashlib.sha256(data).hexdigest(),
                                  "format": info["format"], "size": [info["width"], info["height"]]}
    (OUT / "reference_manifest.json").write_text(json.dumps(record, indent=1))


def struct_len(data):
    return int.from_bytes(data[:4], "little")


def color_bank():
    bank = {}
    for line in (REF / "DefaultColors.ini").read_text(encoding="utf-8").splitlines():
        m = re.search(r'TagName="ColorBank\.UI\.([\w.]+)"\),Color=\(R=([\d.]+),G=([\d.]+),B=([\d.]+),A=([\d.]+)\)', line)
        if m:
            bank[m[1]] = tuple(float(v) for v in m.groups()[1:])
    for need in ("Background", "Grey1", "Grey2", "Grey3", "OffWhite", "Foreground"):
        assert need in bank, f"ColorBank.UI.{need} missing from DefaultColors.ini"
    return bank


def pow2(n):
    return 1 << max(0, math.ceil(math.log2(max(1, n))))


def save_tga(name, image):
    """Pad to power-of-two (the retail renderer resamples otherwise); return the used UV fraction."""
    path = STAGE / "ui" / "zcmm" / f"{name}.tga"
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = image.size
    canvas = Image.new("RGBA", (pow2(w), pow2(h)), (0, 0, 0, 0))
    canvas.paste(image, (0, 0))
    canvas.save(path)
    return w / canvas.width, h / canvas.height


def font(key, pt):
    return ImageFont.truetype(str(REF / f"{key}.otf"), max(1, round(pt * 96 / 72 * SUPER)))


def text_mask(text, key, pt, rgba, height_px):
    """Text rendered at SUPER x into a box `height_px` tall at 1080p, vertically centred."""
    f = font(key, pt)
    box = f.getbbox(text)
    h = round(height_px * SUPER)
    w = box[2] + 2 * SUPER
    im = Image.new("RGBA", (w, h), rgba[:3] + (0,))
    ascent, descent = f.getmetrics()
    d = ImageDraw.Draw(im)
    d.text((SUPER, (h - (ascent + descent)) / 2), text, font=f, fill=rgba)
    return im, w / SUPER


def cursor_texture(bank):
    """ZC's 18x32 hardware cursor, scaled to its 1080p size inside MVSDK's 48x48 cursor quad."""
    src = Image.open(REF / "cursor.png").convert("RGBA")
    size = 128
    scale = size / (48 * 1080 / 480)            # texture px per screen px at 1080p
    w, h = round(src.width * scale), round(src.height * scale)
    big = src.resize((w, h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(big, (0, 0))
    path = STAGE / "ui" / "zc" / "cursor.tga"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def background(bank):
    """1920x1080 stand-in for ZC's 3D shell scene, with ZC's main-menu linework and greebles."""
    W, H = 1920, 1080
    bg, g3, g2 = (np.array(srgb8(bank[k][:3]), float) for k in ("Background", "Grey3", "Grey2"))
    yy, xx = np.mgrid[0:H, 0:W]
    glow = np.exp(-(((xx - 1300) / 900) ** 2 + ((yy - 520) / 620) ** 2))
    vertical = yy / H
    img = bg[None, None] * (1 - glow[..., None]) + g2[None, None] * glow[..., None] * 0.9
    img = img * (1 - 0.25 * vertical[..., None]) + g3[None, None] * 0.25 * vertical[..., None]
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")
    grey1, off, pill = srgb8(bank["Grey1"][:3]), srgb8(bank["OffWhite"][:3]), srgb8(PILL)

    def tinted(name, rgb, alpha, size=None):
        im = Image.open(REF / f"{name}.png").convert("RGBA")
        if size:
            im = im.resize(size, Image.Resampling.LANCZOS)
        a = np.asarray(im)[..., 3].astype(float) * alpha
        layer = np.zeros((im.height, im.width, 4), np.uint8)
        layer[..., :3] = rgb
        layer[..., 3] = np.clip(a, 0, 255).astype(np.uint8)
        return Image.fromarray(layer)

    # Channel-packed rings (R: spokes, G: rings, B: dashes), faint, centred right like ZC's holotable.
    rings = Image.open(REF / "T_UI_MM_Linework.png").convert("RGB").resize((1500, 844), Image.Resampling.LANCZOS)
    for channel, rgb, alpha in ((1, grey1, 0.30), (0, grey1, 0.16), (2, pill, 0.55)):
        a = np.asarray(rings)[..., channel].astype(float) * alpha
        layer = np.zeros((rings.height, rings.width, 4), np.uint8)
        layer[..., :3] = rgb
        layer[..., 3] = np.clip(a, 0, 255).astype(np.uint8)
        out.alpha_composite(Image.fromarray(layer), (560, 118))
    # Left rail: WBP_Strategy_MainMenu LeftLineHolder (1080 tall), LineGreeble (33 x 931.5),
    # MarkingGreeble (12 x 264).
    out.alpha_composite(tinted("T_UI_Menu_Line", grey1, 0.55, (24, 1080)), (68, 0))
    out.alpha_composite(tinted("T_UI_LineGreeble", grey1, 0.45, (33, 931)), (96, 74))
    out.alpha_composite(tinted("T_UI_MarkingGreeble", pill, 0.9, (12, 264)), (44, 120))
    out.alpha_composite(tinted("T_UI_Copyright_Greeble", grey1, 0.7, (34, 40)), (160, 1000))
    d = ImageDraw.Draw(out)
    title, body = ImageFont.truetype(str(REF / "title.otf"), 74), ImageFont.truetype(str(REF / "body.otf"), 22)
    d.text((158, 128), "STAR WARS", font=body, fill=off + (210,))
    d.text((154, 154), "JEDI KNIGHT II", font=title, fill=off + (255,))
    d.text((160, 250), "J E D I   O U T C A S T", font=body, fill=pill + (255,))
    d.line((160, 300, 660, 300), fill=grey1 + (110,), width=2)
    d.text((206, 1006), "JEDI KNIGHT II  /  MULTIPLAYER  /  1.04", font=ImageFont.truetype(str(REF / "body.otf"), 18),
           fill=grey1 + (190,))
    out.resize((2048, 1024), Image.Resampling.LANCZOS).save(STAGE / "ui" / "zcmm" / "background.tga")


def units(x, y, w, h):
    return f"{x / SX:.2f} {y / SY:.2f} {w / SX:.2f} {h / SY:.2f}"


# entries whose menu is an engine pop-up: it opens over the main menu, which stays beneath it (a pop-up alone does not
# stay on the main menu)
OVER_MAIN = {"ai_padawan_tab"}

def build(bank):
    if STAGE.exists():
        shutil.rmtree(STAGE)
    (STAGE / "ui" / "zcmm").mkdir(parents=True)
    cursor_texture(bank)
    background(bank)
    grey1, grey2, off = (srgb8(bank[k][:3]) for k in ("Grey1", "Grey2", "OffWhite"))
    pill = srgb8(PILL)
    # Plates: backing (Grey1, 20%) and backing_1 4 px inside it; solid textures, colour baked in.
    a20 = round(0.2 * 255)
    save_tga("plate", Image.new("RGBA", (16, 16), grey1 + (a20,)))
    save_tga("pill_dim", Image.new("RGBA", (8, 8), grey2 + (255,)))
    save_tga("pill_lit", Image.new("RGBA", (8, 8), pill + (255,)))
    shaders = ["ui/zcmm/background", "ui/zcmm/plate", "ui/zcmm/pill_dim", "ui/zcmm/pill_lit"]
    items = []
    for i, (label, desc, target) in enumerate(BUTTONS):
        y = LIST_Y + i * (ROW_H + ROW_GAP)
        x = LIST_X
        index_im, index_w = text_mask(f"{i + 1:02d}", "aurebesh", INDEX_PT, pill + (round(0.4 * 255),), ROW_H)
        dim_im, label_w = text_mask(label, "label", LABEL_PT, grey1 + (255,), ROW_H)
        lit_im, _ = text_mask(label, "label", LABEL_PT, off + (255,), ROW_H)
        uv = {}
        for name, im in ((f"index{i}", index_im), (f"label{i}_dim", dim_im), (f"label{i}_lit", lit_im)):
            uv[name] = save_tga(name, im)      # transparent padding to power-of-two: widen the rect to match
            shaders.append(f"ui/zcmm/{name}")
        pill_x, index_x = x + 14, x + 14 + PILL_W_LIT + 12
        label_x = index_x + index_w + 12
        pill_y = y + (ROW_H - PILL_H) / 2
        lit_rect_from, lit_rect_to = units(pill_x, pill_y, PILL_W, PILL_H), units(pill_x, pill_y, PILL_W_LIT, PILL_H)

        def padded(name, px, width):
            uw, uh = uv[name]
            return units(px, y, width / uw, ROW_H / uh)
        items += [
            f'itemDef {{ name nav{i}_plate group mm_lit rect {units(x, y, ROW_W, ROW_H)} style 1 background "ui/zcmm/plate" backcolor 1 1 1 0 visible 0 decoration }}',
            f'itemDef {{ name nav{i}_plate2 group mm_lit rect {units(x + INSET, y + INSET, ROW_W - 2 * INSET, ROW_H - 2 * INSET)} style 1 background "ui/zcmm/plate" backcolor 1 1 1 0 visible 0 decoration }}',
            f'itemDef {{ name nav{i}_pilldim group mm_intro rect {units(pill_x, pill_y, PILL_W, PILL_H)} style 1 background "ui/zcmm/pill_dim" backcolor 1 1 1 1 visible 1 decoration }}',
            f'itemDef {{ name nav{i}_pill group mm_lit rect {lit_rect_from} style 1 background "ui/zcmm/pill_lit" backcolor 1 1 1 0 visible 0 decoration }}',
            f'itemDef {{ name nav{i}_index group mm_intro rect {padded(f"index{i}", index_x, index_w)} style 1 background "ui/zcmm/index{i}" backcolor 1 1 1 1 visible 1 decoration }}',
            f'itemDef {{ name nav{i}_dim group mm_intro rect {padded(f"label{i}_dim", label_x, label_w)} style 1 background "ui/zcmm/label{i}_dim" backcolor 1 1 1 1 visible 1 decoration }}',
            f'itemDef {{ name nav{i}_lit group mm_lit rect {padded(f"label{i}_lit", label_x, label_w)} style 1 background "ui/zcmm/label{i}_lit" backcolor 1 1 1 0 visible 0 decoration }}',
            f'itemDef {{ name nav{i} rect {units(x, y, ROW_W, ROW_H)} type 1 style 0 text "" descText "{desc}" visible 1\n'
            # The lit pill turns blue-grey at once and grows; on leave it shrinks, then fades back to the
            # grey pill (transition and fade share the item's timer, so they run one after the other).
            f' onFocus {{ fadein nav{i}_plate ; fadein nav{i}_plate2 ; fadein nav{i}_lit ; setitemcolor nav{i}_pill backcolor 1 1 1 1 ; fadein nav{i}_pill ; transition nav{i}_pill {lit_rect_from} {lit_rect_to} {FADE_CYCLE_MS} 10 ; }}\n'
            f' leaveFocus {{ fadeout nav{i}_plate ; fadeout nav{i}_plate2 ; fadeout nav{i}_lit ; transition nav{i}_pill {lit_rect_to} {lit_rect_from} {FADE_CYCLE_MS} 10 ; fadeout nav{i}_pill ; }}\n'
            f' action {{ play "sound/interface/button1.wav" ; {"" if target in OVER_MAIN else "close all ; "}open {target} ; }}\n}}',
        ]
    # the music player along the bottom right (the engine's: ownerdraw 313, ui_music.c) on the theme's
    # background, what is on in the theme's yellow. Without the item the engine draws its own there.
    yellow, back = (" ".join(f"{c / 255:.3f}" for c in srgb8(bank[key][:3])) for key in ("AccentYellow", "Background"))
    items += [
        f'itemDef {{ name musicbar_plate rect 252 446 388 34 style 1 backcolor {back} 0.72 visible 1 decoration }}',
        f'itemDef {{ name musicbar rect 252 446 388 34 type 8 ownerdraw 313 outlinecolor {yellow} 1 forecolor 1 1 1 1 visible 1 decoration }}',
    ]
    g1 =" ".join(f"{c / 255:.3f}" for c in grey1)
    menu = (
        "{\n"
        'assetGlobalDef { font "zc_body" 18 smallFont "zc_small" 18 bigFont "zc_title" 20 cursor "ui/zc/cursor" '
        'gradientBar "ui/assets/gradientbar2.tga" itemFocusSound "sound/interface/menuroam.wav" fadeClamp 1 fadeCycle 1 '
        'fadeAmount 0.1 shadowColor 0 0 0 0 }\n'
        f'menuDef {{ name "main" fullScreen 1 rect 0 0 640 480 visible 1 focusColor 1 1 1 1 '
        f'fadeClamp 1 fadeCycle {FADE_CYCLE_MS} fadeAmount {FADE_AMOUNT} '
        f'descX {LIST_X / SX:.2f} descY {(LIST_Y + len(BUTTONS) * (ROW_H + ROW_GAP) + 24) / SY:.2f} descScale .6 '
        f'descColor {g1} 1 descAlignment 0\n'
        'onOpen { exec "music music/mp/zcmenu" ; hide mm_lit ; setitemcolor mm_lit backcolor 1 1 1 0 ; '
        'setitemcolor mm_intro backcolor 1 1 1 0 ; fadein mm_intro ; setfocus nav0 ; }\n'
        "onESC { close all ; open quitMenu ; }\n"
        'itemDef { name zcmm_background rect 0 0 640 480 style 3 background "ui/zcmm/background" forecolor 1 1 1 1 visible 1 decoration }\n'
        + "\n".join(items) + "\n}\n}\n")
    (STAGE / "ui" / "jk2mp").mkdir(parents=True)
    (STAGE / "ui" / "jk2mp" / "main.menu").write_text(menu, encoding="latin1", newline="\r\n")
    lines = []
    for entry in shaders:
        name = entry if isinstance(entry, str) else entry[0]
        lines += [name, "{", "\tnopicmip", "\tnomipmaps", "\t{", f"\t\tclampmap {name}.tga",
                  "\t\tblendFunc GL_SRC_ALPHA GL_ONE_MINUS_SRC_ALPHA", "\t\trgbGen vertex", "\t\talphaGen vertex",
                  "\t}", "}", ""]
    (STAGE / "shaders").mkdir()
    (STAGE / "shaders" / "zc_mainmenu.shader").write_text("\n".join(lines), encoding="latin1", newline="\r\n")
    return shaders


def pack():
    pk3 = OUT / PK3_NAME
    files = sorted(p for p in STAGE.rglob("*") if p.is_file())
    with zipfile.ZipFile(pk3, "w", zipfile.ZIP_DEFLATED) as z:
        dirs = sorted({str(p.relative_to(STAGE).parent).replace("\\", "/") for p in files} - {"."})
        for d in dirs:                 # explicit directory entries, as the UI's file listing expects
            parts = d.split("/")
            for k in range(1, len(parts) + 1):
                name = "/".join(parts[:k]) + "/"
                if name not in z.namelist():
                    z.writestr(name, b"")
        for p in files:
            z.write(p, p.relative_to(STAGE).as_posix())
    with zipfile.ZipFile(pk3) as z:
        assert z.testzip() is None
    return pk3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", action="store_true", help="copy the pk3 into <GameData>/<fs_game>")
    ap.add_argument("--fs-game", default="zcmv", help="mod folder of this repo's JK2MV build (default zcmv)")
    ap.add_argument("--refresh", action="store_true", help="re-extract the reference assets")
    args = ap.parse_args()
    if args.refresh or not (OUT / "reference_manifest.json").exists():
        references()
    bank = color_bank()
    build(bank)
    pk3 = pack()
    print(f"built {pk3} ({pk3.stat().st_size} bytes)")
    base = jk2paths.BASE
    if not (base / "zz_zz_zc_menustyle.pk3").exists():
        print(f"warning: {base / 'zz_zz_zc_menustyle.pk3'} is missing; the other menus and the zc fonts come from it")
    if args.install:
        dest = jk2paths.GAMEDATA / args.fs_game / PK3_NAME
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pk3, dest)
        print(f"installed {dest}")


if __name__ == "__main__":
    main()
