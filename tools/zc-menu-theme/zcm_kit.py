"""The Zero Company theme's art and fonts: its colour bank, its fonts, its control art.

build_zc_menus.py makes the theme's package with these: the stylesheet (theme/zerocompany.style) says how the
engine's menu model looks, and names the pictures and fonts made here. The design is taken from Zero
Company's own menus:

- Options (WBP_TabbedMenu_Options, WBP_Options_Panel, WBP_Option_Entry_*): slanted tabs, a plate behind the
  entry in focus, a thin separator, a description panel.
- Pop-ups (WBP_PopupMessageBase, popup_frame): a dark panel with a bracket frame at its left edge.

Colours are Zero Company's colour bank (DefaultColors.ini), fonts its own (FS Industrie Condensed
for labels, FS Industrie for body text, TT Firs Neue for titles), control shapes its UI textures
(slider line and knob, toggle pill, tab parallelograms, arrows). Everything retail-derived is read
from the installed game at build time into ignored folders.

Menu units: JK2 menus are laid out on 640x480 and stretched to the screen; on 16:9 a unit is 3 px
wide and 2.25 px high at 1080p. Art is drawn for that.
"""
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_zc_mainmenu as mm  # noqa: E402
import jk2paths  # noqa: E402  (on the path through build_zc_mainmenu)

SX, SY = 3.0, 2.25                      # px per menu unit at 1920x1080
UI_REF = jk2paths.out("zc-menu-theme") / "ui_textures"   # decoded Zero Company UI textures (extract_ui_textures.py)
WIDGET_TEXTURES = ["T_UI_SubMenuButton_BG", "T_UI_SubMenuButton_BG_stroke", "T_UI_Slider_Button", "T_UI_Slider_Line",
                   "T_UI_Toggle_stroke", "T_UI_NavigationArrow", "popup_frame", "popup_frame_edge_decoration",
                   "T_UI_Menu_Line", "T_UI_LineGreeble", "T_UI_MarkingGreeble", "T_UI_MM_Linework",
                   "T_UI_SaveLoad_Corner_Greebles_01", "T_UI_RadialBacking"]

TAB_H = 15.0                            # a tab's height (menu units)


class Palette:
    def __init__(self, bank):
        def rgb(name):
            return tuple(c / 255 for c in mm.srgb8(bank[name][:3]))
        self.bg, self.off, self.g1, self.g2, self.g3 = (rgb(k) for k in ("Background", "OffWhite", "Grey1", "Grey2", "Grey3"))
        self.blue1, self.blue2, self.blue3 = rgb("Blue1"), rgb("Blue2"), rgb("Blue3")
        self.yellow, self.red, self.teal, self.black = rgb("AccentYellow"), rgb("AccentRed1"), rgb("PositiveTeal"), rgb("Black")
        self.pill = tuple(c / 255 for c in mm.srgb8(mm.PILL))

    @staticmethod
    def c(rgb, a=1.0):
        return " ".join(f"{v:.3f}" for v in rgb) + f" {a:g}"

    @staticmethod
    def b(rgb):
        return tuple(int(round(v * 255)) for v in rgb)


# ------------------------------------------------------------------------------------------------ fonts
def _glyph_rows(font):
    rows = []
    for c in range(256):
        char = bytes([c]).decode("cp1252", errors="replace") if c >= 32 else " "
        left, top, right, bottom = font.getbbox(char, anchor="ls")
        rows.append((char, left, top, max(0, right - left), max(0, bottom - top), round(font.getlength(char))))
    return rows


def font_files(source, name, size, stage):
    """A Raven font (fonts/<name>.fontdat + .tga): glyphInfo_t[256] then point size, height, ascender,
    descender (qcommon/qfiles.h dfontdat_t). Glyphs are shelf-packed into a power-of-two atlas."""
    font = ImageFont.truetype(str(source), size)
    rows = _glyph_rows(font)
    pad = 2
    width = 512 if size <= 20 else 1024
    x = y = pad
    shelf = 0
    places = []
    for _char, _l, _t, w, h, _adv in rows:
        if x + w + pad > width:
            x, y, shelf = pad, y + shelf + pad, 0
        places.append((x, y))
        x += w + pad
        shelf = max(shelf, h)
    height = mm.pow2(y + shelf + pad)
    atlas = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    data = bytearray()
    for (char, left, top, w, h, advance), (px, py) in zip(rows, places):
        if w and h:
            draw.text((px - left, py - top), char, font=font, anchor="ls", fill=255)
        data += struct.pack("<4hi4f", w, h, advance, left, -top, px / width, py / height, (px + w) / width, (py + h) / height)
    atlas.putalpha(mask)
    ascent, descent = font.getmetrics()
    data += struct.pack("<5h2x", size, ascent + descent, ascent, descent, 0)
    assert len(data) == 7180
    (stage / "fonts").mkdir(parents=True, exist_ok=True)
    (stage / "fonts" / f"{name}.fontdat").write_bytes(bytes(data))
    atlas.save(stage / "fonts" / f"{name}.tga")


FONTS = {"zcm_label": "label", "zcm_body": "body", "zcm_title": "title"}     # medium, small, big
FONT_BASE, FONT_SHARP = 18, (27, 36, 54)       # JK2MV picks <name>_sharpN by screen size (tr_font.cpp)


def fonts(stage):
    for name, key in FONTS.items():
        source = mm.REF / f"{key}.otf"
        font_files(source, name, FONT_BASE, stage)
        for n, size in enumerate(FONT_SHARP):
            font_files(source, f"{name}_sharp{n + 1}", size, stage)


# ------------------------------------------------------------------------------------------------ art
def widget_references():
    """Decode the Zero Company widget textures this kit draws from (once)."""
    missing = [n for n in WIDGET_TEXTURES if not (UI_REF / f"{n}.png").exists()]
    if missing:
        import extract_ui_textures
        from zcp_common import Paks
        paks = Paks()
        UI_REF.mkdir(parents=True, exist_ok=True)
        for name in missing:
            rgba, _info = extract_ui_textures.decode_inline(paks.extract(name, UI_REF / "raw").read_bytes())
            Image.fromarray(np.asarray(rgba, np.uint8)).save(UI_REF / f"{name}.png")


def shape(name, size=None, flip=False, rotate=0):
    """The alpha of a Zero Company UI texture (they are white shapes), as an L image."""
    im = Image.open(UI_REF / f"{name}.png").convert("RGBA")
    a = im.getchannel("A")
    if np.asarray(a).min() == 255:                       # opaque texture: its luminance is the shape
        a = im.convert("L")
    if rotate:
        a = a.rotate(rotate, expand=True)
    if flip:
        a = a.transpose(Image.FLIP_LEFT_RIGHT)
    if size:
        a = a.resize(size, Image.Resampling.LANCZOS)
    return a


def tint(mask, rgb, alpha=1.0):
    out = Image.new("RGBA", mask.size, Palette.b(rgb) + (0,))
    out.putalpha(mask.point(lambda v: int(v * alpha)))
    return out


class Art:
    """Writes ui/mvtheme/<name>.tga and remembers the shaders to declare."""

    def __init__(self, stage, pal):
        self.stage, self.pal, self.shaders = stage, pal, []
        (stage / "ui" / "mvtheme").mkdir(parents=True, exist_ok=True)

    def save(self, name, image, pad=False):
        """Stretch to power-of-two (the shape fills its rect) or, with pad, keep pixels and return the
        used fraction."""
        w, h = image.size
        pw, ph = mm.pow2(w), mm.pow2(h)
        if pad:
            canvas = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            canvas.paste(image, (0, 0))
        else:
            canvas = image.resize((pw, ph), Image.Resampling.LANCZOS) if (pw, ph) != (w, h) else image
        canvas.save(self.stage / "ui" / "mvtheme" / f"{name}.tga")
        self.shaders.append(f"ui/mvtheme/{name}")
        return w / pw, h / ph

    def px(self, w, h):
        """A transparent canvas for a rect of w x h menu units, at 1080p scale."""
        return Image.new("RGBA", (max(1, round(w * SX)), max(1, round(h * SY))), (0, 0, 0, 0))

    def build(self):
        pal = self.pal
        b = Palette.b
        # flat fills that fade (style 1 items fade their backcolor alpha; a texture keeps the colour)
        self.save("plate", Image.new("RGBA", (16, 16), b(pal.g1) + (round(0.22 * 255),)))
        self.save("white", Image.new("RGBA", (16, 16), (255, 255, 255, 255)))
        # tabs: Zero Company's slanted sub-menu button, filled when selected, outlined otherwise
        tab = (round(66 * SX), round(TAB_H * SY))
        self.save("tab_on", tint(shape("T_UI_SubMenuButton_BG", tab), pal.off))
        off = tint(shape("T_UI_SubMenuButton_BG", tab), pal.g1, 0.10)
        off.alpha_composite(tint(shape("T_UI_SubMenuButton_BG_stroke", tab), pal.g1, 0.75))
        self.save("tab_off", off)
        # the plate of a tab the cursor is on: the tab's own slanted shape, not its rectangle
        self.save("tab_hover", tint(shape("T_UI_SubMenuButton_BG", tab), pal.g1, 0.22))
        # slider: the line with end ticks, and the ring knob (96 x 16 and 12 x 20 units, ui_shared.h)
        bar = self.px(96, 16)
        d = ImageDraw.Draw(bar)
        mid = bar.height // 2
        d.rectangle((0, mid - 1, bar.width - 1, mid), fill=b(pal.g1) + (200,))
        for x in (0, bar.width - 2):
            d.rectangle((x, mid - 7, x + 1, mid + 6), fill=b(pal.g1) + (200,))
        for k in range(1, 8):
            x = round(k * bar.width / 8)
            d.rectangle((x, mid - 3, x, mid + 2), fill=b(pal.g1) + (110,))
        self.save("slider", bar)
        knob = self.px(12, 20)
        size = 26
        ring = tint(shape("T_UI_Slider_Button", (size, size)), pal.off)
        core = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        ImageDraw.Draw(core).ellipse((3, 3, size - 4, size - 4), fill=b(pal.bg) + (255,))
        ImageDraw.Draw(core).ellipse((8, 8, size - 9, size - 9), fill=b(pal.off) + (255,))
        at = ((knob.width - size) // 2, round(2 * SY + 16 * SY / 2 - size / 2))
        knob.alpha_composite(core, at)
        knob.alpha_composite(ring, at)
        self.save("sliderthumb", knob)
        # toggle: Zero Company's pill outline with a knob; on is filled
        for name, on in (("toggle_off", False), ("toggle_on", True)):
            pill = self.px(20, 9)
            w, h = pill.size
            if on:
                ImageDraw.Draw(pill).rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=b(pal.blue2) + (255,))
            pill.alpha_composite(tint(shape("T_UI_Toggle_stroke", (w, h)), pal.off if on else pal.g1, 1.0 if on else 0.8))
            r = h - 8
            x = w - r - 4 if on else 4
            ImageDraw.Draw(pill).ellipse((x, 4, x + r - 1, 4 + r - 1), fill=b(pal.off if on else pal.g1) + (255,))
            self.save(name, pill)
        # scroll bars (16 units wide): a hairline track, a pill thumb, chevrons
        track = self.px(16, 32)
        ImageDraw.Draw(track).rectangle((track.width // 2 - 1, 0, track.width // 2, track.height), fill=b(pal.g2) + (255,))
        self.save("scrollbar", track)
        thumb = self.px(16, 16)
        ImageDraw.Draw(thumb).rounded_rectangle((thumb.width // 2 - 5, 3, thumb.width // 2 + 4, thumb.height - 4), radius=5,
                                                fill=b(pal.g1) + (255,))
        self.save("scroll_thumb", thumb)
        arrow = shape("T_UI_NavigationArrow")                       # points right
        for name, turn in (("scroll_right", 0), ("scroll_up", 90), ("scroll_left", 180), ("scroll_down", 270)):
            cell = self.px(16, 16)
            a = arrow.rotate(turn, expand=True)
            scale = min(cell.width * 0.5 / a.width, cell.height * 0.5 / a.height)
            a = a.resize((max(1, round(a.width * scale)), max(1, round(a.height * scale))), Image.Resampling.LANCZOS)
            cell.alpha_composite(tint(a, pal.g1), ((cell.width - a.width) // 2, (cell.height - a.height) // 2))
            self.save(name, cell)
        # small marks: the list pill, a key cap for the action bar, an arrow for "back"
        self.save("pill", Image.new("RGBA", (8, 8), b(pal.pill) + (255,)))
        cap = self.px(15, 11)
        ImageDraw.Draw(cap).rounded_rectangle((0, 0, cap.width - 1, cap.height - 1), radius=5, outline=b(pal.g1) + (230,), width=2)
        self.save("keycap", cap)
        # the ring a character model stands in front of: Zero Company's character screen's own
        # (T_UI_RadialBacking: three quarters of a circle, open at the feet, with a soft halo). The
        # menu code draws it round on screen whatever the aspect (ui_charselect.c UI_CC_DrawRing).
        ring = shape("T_UI_RadialBacking", (1024, 1024)).point(lambda v: min(255, int(v * 1.7)))
        self.save("char_ring", tint(ring, pal.g1))
        self.background()

    def background(self):
        """The page background: the main menu's gradient and left rail without its title, rings low."""
        pal, b = self.pal, Palette.b
        W, H = 1920, 1080
        bg, g2, g3 = (np.array(b(c), float) for c in (pal.bg, pal.g2, pal.g3))
        yy, xx = np.mgrid[0:H, 0:W]
        glow = np.exp(-(((xx - 1500) / 1000) ** 2 + ((yy - 760) / 620) ** 2))
        img = bg[None, None] * (1 - glow[..., None]) + g2[None, None] * glow[..., None] * 0.75
        img = img * (1 - 0.22 * (yy / H)[..., None]) + g3[None, None] * 0.22 * (yy / H)[..., None]
        out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")
        rings = Image.open(UI_REF / "T_UI_MM_Linework.png").convert("RGB").resize((1500, 844), Image.Resampling.LANCZOS)
        for channel, rgb, alpha in ((1, pal.g1, 0.13), (0, pal.g1, 0.07), (2, pal.pill, 0.28)):
            layer = np.zeros((rings.height, rings.width, 4), np.uint8)
            layer[..., :3] = b(rgb)
            layer[..., 3] = np.clip(np.asarray(rings)[..., channel].astype(float) * alpha, 0, 255).astype(np.uint8)
            out.alpha_composite(Image.fromarray(layer), (760, 330))
        out.alpha_composite(tint(shape("T_UI_Menu_Line", (24, 1080)), pal.g1, 0.55), (68, 0))
        out.alpha_composite(tint(shape("T_UI_LineGreeble", (33, 931)), pal.g1, 0.40), (96, 74))
        out.alpha_composite(tint(shape("T_UI_MarkingGreeble", (12, 264)), pal.pill, 0.9), (44, 120))
        out.resize((2048, 1024), Image.Resampling.LANCZOS).save(self.stage / "ui" / "mvtheme" / "bg.tga")
        self.shaders.append("ui/mvtheme/bg")

    def dialog(self, w, h):
        """The panel of a pop-up w x h units: dark, hairline border, Zero Company's bracket frame and
        striped edge at the left, a header rule. Returns its shader name."""
        name = f"dlg_{int(w)}x{int(h)}"
        if f"ui/mvtheme/{name}" in self.shaders:
            return f"ui/mvtheme/{name}"
        pal, b = self.pal, Palette.b
        im = self.px(w, h)
        d = ImageDraw.Draw(im)
        W, H = im.size
        d.rectangle((0, 0, W - 1, H - 1), fill=b(pal.bg) + (245,), outline=b(pal.g2) + (255,), width=2)
        d.rectangle((0, 0, W - 1, 3), fill=b(pal.g1) + (200,))
        d.rectangle((0, 0, 150, 7), fill=b(pal.off) + (255,))
        bracket = shape("popup_frame", (54, H - 16))                  # the panel's left edge
        im.alpha_composite(tint(bracket, pal.g1, 0.85), (6, 8))
        stripes = shape("popup_frame_edge_decoration", (26, min(H - 60, 96)))
        im.alpha_composite(tint(stripes, pal.pill, 0.9), (14, (H - stripes.height) // 2))
        self.save(name, im)
        return f"ui/mvtheme/{name}"

    def dialog_parts(self):
        """The two pictures of a pop-up's frame that its style stretches to any height (Kit.dialog_style):
        Zero Company's bracket at the left edge and the striped mark on it. Returns their shader names."""
        pal = self.pal
        bracket = tint(shape("popup_frame", (54, 640)), pal.g1, 0.85)
        stripes = tint(shape("popup_frame_edge_decoration", (26, 96)), pal.pill, 0.9)
        self.save("dlg_bracket", bracket)
        self.save("dlg_stripes", stripes)
        return "ui/mvtheme/dlg_bracket", "ui/mvtheme/dlg_stripes"

    def shader_file(self):
        lines = []
        for name in dict.fromkeys(self.shaders):
            lines += [name, "{", "\tnopicmip", "\tnomipmaps", "\t{", f"\t\tclampmap {name}.tga",
                      "\t\tblendFunc GL_SRC_ALPHA GL_ONE_MINUS_SRC_ALPHA", "\t\trgbGen vertex", "\t\talphaGen vertex", "\t}", "}", ""]
        (self.stage / "shaders").mkdir(exist_ok=True)
        (self.stage / "shaders" / "zc_menus.shader").write_text("\n".join(lines), encoding="latin1", newline="\r\n")
