"""Bake the Zero Company lightsaber into JK2 textures, shaders and the numbers cgame draws them by.

    python tools/saber-zc/bake_zc_saber.py   -> .local/out/saber-zc/pk3/, then into the saber package's files:
                                                .local/assets/zcsaber/gfx/effects/sabers/style/ (textures, tables.dat)
                                                assets/zcsaber/shaders/zc_saber.shader

The engine has no number of Zero Company's in it (docs/engine-cleanup.md): cgame's saber style
(src/mvsdk/code/cgame/cg_saberstyle.c) reads every one from tables.dat, written here, and draws JK2's
own blade when there is none.

The geometry mirrors ZC's SM_FX_LightSaber_Blade_01 (see docs/zc-saber-smear.md):
- fin/<color>_m<M>.tga   : one half-fin (u 0.5 axis .. 0 rim, v tip 0 .. hilt 1). The still blade is
                           a star of ten of these; the front five stay on the blade, the back five
                           move to the trailing edge of the swipe fan.
- sheet/<color>_m<M>.tga : the swing-plane sheet. ZC's five between-slice core ribbons, folded.
- cross/<color>.tga      : the cross-plane disc (seen looking down the blade).
- bloom/<color>_{e,k}<T>.tga : UE bloom as camera-facing strips across the fan, screen-blended.
                           T is the tier (strip count, spacing); e = the fan's two edge strips, k =
                           interior strips. Built from zc_reference.py's bloom of ZC's own still blade
                           so that n overlapping strips tonemap like UE's bloom of the whole fan.
M is the flicker tier: ZC multiplies core and glow by m = 0.7 + 1.3 b^3 (noise texture).
Each layer is tonemapped as UE would tonemap it alone over black (premultiplied, exact for one
layer). Exposure and bloom come from fit_true_mesh.py (EA's screenshot, real mesh).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jk2paths  # noqa: E402  (.local: the tools' outputs, mods, deps and the game folder)
import json
import os
import struct
from pathlib import Path

import numpy as np

import zc_model as zc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = jk2paths.out("saber-zc") / "pk3"
STYLE = "gfx/effects/sabers/style"            # where the engine looks (cg_saberstyle.c, tr_saberstyle.cpp)
PACKAGE = jk2paths.LOCAL_ASSETS / "zcsaber"   # the saber package's game-derived files (never tracked)
# the shader is our own text, tracked; a build into another working folder (tools/builder) leaves the program's alone
SHADER = (PACKAGE if os.environ.get("JK2MODS_LOCAL") else ROOT / "assets" / "zcsaber") / "shaders" / "zc_saber.shader"
NOISE = jk2paths.out("zc-port") / "saberfx" / "T_FX_Noise_Packed_07.npy"

FLICKER = (0.85, 1.15, 1.5, 1.9)          # m tiers
FIN_W, FIN_H = 64, 256
CROSS = 64
FIT = json.loads((HERE / "fit_true_mesh.json").read_text())
EMISSIVE = FIT["emissive"]
BLOOM_GAIN = FIT["bloom_gain"]
BLOOM_SIGMA_L = FIT["bloom_sigma_over_length"]
THICKNESS, LENGTH_SCALE = 0.75, 4.35
FIN_RADIUS_OVER_LENGTH = 15.84 * THICKNESS / (26.4 * LENGTH_SCALE)   # 0.1034
CAP_RATIO = LENGTH_SCALE / THICKNESS                                # PS capped-UV stretch
SHEET_LAYERS = 5                     # ribbons at y = 0, +-0.146 u2, +-0.619 u2 (mesh units)
# (strips, spacing deg) over the fan; cgame draws n strips phi / (n - 1) apart and picks the nearest
# Bloom strip tiers: (strips over the fan, their spacing in degrees). cgame draws the first count
# that keeps strips <= 1.5 degrees apart (32 at most), phi / (n - 1) apart, and picks the tier of
# that count with the nearest spacing. Tier 0 is the still blade.
BLOOM_TIERS = ((1, 0.0), (3, 1.22), (5, 1.06), (9, 1.06), (17, 1.06), (32, 1.08), (32, 1.9), (32, 3.06))
# Sheet visibility levels: the interior strips stand for the swept sheet, whose emission on screen
# is |N.V| x ZC's fresnel fade (a translucent surface does not pile up when seen edge-on).
BLOOM_LEVELS = (0.0, 0.25, 0.5, 0.9)
# Fitted against zc_reference.py over 17 swing frames (fit numbers in docs/zc-saber-smear.md).
BLOOM_W0 = 2.2       # interior strip HDR share (x still blade) at the tip, sheet face-on
BLOOM_BETA = 0.85    # how much of it grows hilt -> tip (the fan widens toward the tip)
BLOOM_EDGE = 0.7     # each edge strip: a half fin star, core plus one-sided halo
BLOOM_SIZE = (64, 128)   # texels across, along
# Still blade seen foreshortened: sin(blade, view) tiers. The idle stance in third person points
# the blade well toward the camera (sin < 0.4 in about a third of all frames).
STILL_SINS = (1.0, 0.75, 0.55, 0.4, 0.28, 0.18, 0.1)
STILL_FLICKER = (0.95, 1.3, 1.65)   # still bloom flicker tiers (m; cgame scales by m / tier, at most 1)
BLOOM_EXTENT = 5.0                   # bloom strips reach 5 sigma beyond the blade

# What cgame draws the layers by, beside the tiers above (tables.dat). The blade's light begins and ends
# inside the mesh's length (the fin and sheet textures' empty rows at the hilt end and the tip).
BLADE_HILT, BLADE_TIP = 0.074, 0.080
FRESNEL = 0.996                           # zc_model.fresnel_fade: 0.996 * (1 - (1 - |N.V|)^5)
FLICKER_BASE, FLICKER_SCALE = 0.7, 1.3    # m = 0.7 + 1.3 b^3
FLICKER_STEP_MS = 10
BLOOM_FLICKER = 1.18                      # the m the swing's bloom strips are baked at (bloom_rgba's m_ref)
COLOR_ORDER = ("red", "orange", "yellow", "green", "blue", "purple")   # cgame's colour index

# JK2 saber colors. ZC ships blue, green and red; the rest use ZC's recipe on JK2's hues.
COLORS = {
    "blue": zc.ZC_COLORS["blue"],
    "green": zc.ZC_COLORS["green"],
    "red": zc.ZC_COLORS["red"],
    "orange": ((1.0, 0.25, 0.0), (1.0, 0.36, 0.04)),
    "yellow": ((1.0, 0.72, 0.0), (1.0, 0.86, 0.12)),
    "purple": ((0.55, 0.0, 1.0), (0.66, 0.12, 1.0)),
}


def capped_d(u, v0):
    """MF_FX_UV_CappedCoordinates then distance from the capsule axis (0.5 = card edge)."""
    vcap = np.minimum(CAP_RATIO * v0, np.maximum(1 - CAP_RATIO * (1 - v0), 0.5))
    return np.hypot(u - 0.5, vcap - 0.5)


FADE_STEPS = 17   # fade gain table entries, fade 0 .. 1
# Engine bloom (JK2MV r_bloom): bloomOnly textures hold sqrt(HDR emission / EMIT_SCALE) (r_bloomEmitScale).
EMIT_SCALE = 64.0


def emit_rgba(P, A):
    """Premultiplied HDR emission for the engine's bloom pass: rgb = sqrt(P / EMIT_SCALE), alpha = A.
    JK2MV squares it back while drawing, so the 8-bit texture keeps its precision in the dim glow."""
    return np.concatenate([np.sqrt(np.clip(P / EMIT_SCALE, 0, 1)), np.asarray(A)[..., None]], -1)


def fade_gain(P):
    """g(fade) with g x T(P) ~ T(fade x P) over a premultiplied HDR layer (least squares).

    ZC's fresnel fade multiplies HDR before the tonemapper, so a faded bright core stays white;
    JK2's vertex modulate scales the already tonemapped color. cgame sets rgb modulate to g(fade)
    and keeps alpha = fade (the real coverage)."""
    T = zc.ue_filmic(P).reshape(-1, 3)
    out = []
    for a in np.linspace(0, 1, FADE_STEPS):
        Ta = zc.ue_filmic(a * P).reshape(-1, 3)
        out.append(float((Ta * T).sum() / max((T * T).sum(), 1e-9)))
    return np.clip(out, 0, 1)


def fade_gain_screen(P, n):
    """g(fade) for a screen-blended layer: g x s(P) ~ s(fade x P), s = screen_share(., n)."""
    S = screen_share(P, n).reshape(-1, 3)
    out = []
    for a in np.linspace(0, 1, FADE_STEPS):
        Sa = screen_share(a * P, n).reshape(-1, 3)
        out.append(float((Sa * S).sum() / max((S * S).sum(), 1e-9)))
    return np.clip(out, 0, 1)


def fin_hdr(outer, inner, m):
    u = (np.arange(FIN_W) + 0.5) / FIN_W
    v = (np.arange(FIN_H) + 0.5) / FIN_H          # 0 tip .. 1 hilt (fins: v0 = v2 = 1 - z/len)
    U, V = np.meshgrid(u, v)
    G = zc.glow_mask(capped_d(U, V), V, m=m)
    A = zc.body_alpha(G, V)
    return zc.body_color(G, outer, inner) * EMISSIVE * A[..., None], A


def sheet_hdr(outer, inner, m):
    v = (np.arange(FIN_H) + 0.5) / FIN_H
    G = zc.glow_mask(capped_d(np.full_like(v, 0.5), v), v, m=m)
    A = 1 - (1 - zc.body_alpha(G, v)) ** SHEET_LAYERS
    return zc.body_color(G, outer, inner) * EMISSIVE * A[..., None], A


def cross_hdr(outer, inner):
    u = (np.arange(CROSS) + 0.5) / CROSS
    U, V = np.meshgrid(u, u)
    g = np.clip(1 - zc.CROSS_SCALE * np.hypot(U - 0.5, V - 0.5), 0, 1) ** zc.CROSS_POWER
    c = np.asarray(outer) + (np.asarray(inner) - np.asarray(outer)) * (g ** zc.CROSS_EXPONENT_IN)[..., None]
    return c * EMISSIVE * g[..., None], g


FIN_SHARE = 5.0   # fins are screen-blended; each texture is a 1/5 share of five overlapping fins


def screen_share(P, n):
    """Screen-blend texture for one of n overlapping layers: 1 - exp(-D(n P) / n), D = -ln(1 - T).
    n such layers add up (screen blending multiplies the 1 - x terms) to UE's tonemap of their HDR
    sum, so the overlap bleaches pale instead of stacking saturated rims under a hard white core."""
    D = -np.log(np.maximum(1 - zc.ue_filmic(n * P), 1 / 1024))
    return 1 - np.exp(-D / n)


def fin_rgba(outer, inner, m):
    P, A = fin_hdr(outer, inner, m)
    return np.dstack([screen_share(P, FIN_SHARE), A])


def sheet_rgba(outer, inner, m):
    P, A = sheet_hdr(outer, inner, m)
    prem = zc.ue_filmic(P)
    return np.repeat(np.concatenate([prem, A[..., None]], -1)[:, None, :], 4, axis=1)


def cross_rgba(outer, inner):
    P, g = cross_hdr(outer, inner)
    return np.dstack([zc.ue_filmic(P), g])


def bloom_rgba(outer, inner, m_ref=1.18):
    """Screen-blended bloom strips, built from the bloom of ZC's still blade (real mesh, side-on).

    UE blooms the summed HDR of the whole swept fan and tonemaps once, so a swing's halo bleaches
    pale. JK2 blends after tonemapping; screen blending (1 - (1 - s)(1 - d)) adds strips in the
    optical depth D = -ln(1 - T), and each texture holds one strip's share of D for its tier
    (strip count, spacing) and sheet level. Returns {(tier, level, "e"|"k"): rgba}."""
    import zc_reference as R
    mesh = dict(np.load(R.MESH))
    noise = R.Noise()
    L, blade_px = 40.0, 256
    sig_px = BLOOM_SIGMA_L * blade_px
    margin = int(np.ceil(BLOOM_EXTENT * sig_px))
    w, h = blade_px + 2 * margin, 2 * margin + 1
    fov = 30.0
    dist = (L / blade_px) * (w / 2) / np.tan(np.radians(fov / 2))
    fov_y = 2 * np.degrees(np.arctan(np.tan(np.radians(fov / 2)) * h / w))
    cam = dict(org=np.array([-dist, 0.0, 0.0]), fwd=np.array([1.0, 0, 0]), left=np.array([0, 1.0, 0]),
               up=np.array([0, 0, 1.0]), fov=np.array([fov, fov_y]), size=np.array([w, h]))
    acc = np.zeros((h, w, 3))
    rolls = (0.0, 12.0, 24.0)          # the fin star's roll changes the emission a little: average
    for roll in rolls:
        a = np.radians(roll)
        dirv = np.array([0, -1.0, 0])
        sx = np.array([np.sin(a), 0, np.cos(a)])
        pose = dict(base=np.array([0.0, L / 2, 0.0]), dir=dirv, sx=sx, sy=np.cross(dirv, sx), len=L, phi=0.0,
                    m=m_ref, t=0)
        C, _ = R.render_hdr({"pose": pose, "cam": cam}, mesh, noise, (outer, inner), 3)
        acc += C.reshape(h, 3, w, 3, 3).mean((1, 3)) if C.shape[0] == h * 3 else C
    C = acc / len(rolls)
    from scipy.ndimage import gaussian_filter
    from PIL import Image
    B = np.stack([gaussian_filter(C[..., i], sig_px) for i in range(3)], -1) * BLOOM_GAIN
    hue = B[h // 2, w // 2] / B[h // 2, w // 2].max()
    xs = np.concatenate([[0.0], np.geomspace(1e-3, 200, 2000)])
    Dtab = -np.log(np.maximum(1 - zc.ue_filmic(xs[:, None] * hue), 1 / 1024))   # exact -ln(1 - T)
    X = B.max(-1)                                  # bloom intensity along its (fixed) hue, (across, along)
    cols = np.arange(w) - margin                   # px from the hilt along the blade
    r = np.clip(cols / blade_px, 0, 1)
    profile = BLOOM_W0 * ((1 - BLOOM_BETA) + BLOOM_BETA * r)             # interior strip share, face-on
    base = zc.ue_filmic(C)
    depth = lambda x: np.stack([np.interp(x, xs, Dtab[:, c]) for c in range(3)], -1)
    d_axis = np.arange(h) - margin                 # px across, 0 = strip centre

    def comb(dist, step, weights):
        """Sum of strips at dist, dist + step, ... (px) with these weights, per column."""
        tot = np.zeros_like(dist)
        for k, wk in enumerate(weights):
            dd = dist + k * step
            for j in range(w):
                tot[:, j] += wk[j] * np.interp(dd[:, j], d_axis, X[:, j], left=0, right=0)
        return tot

    def pot(img, size):   # JK2's TGA loader rejects sizes that are not powers of two
        u8 = Image.fromarray(np.clip(np.round(img * 255), 0, 255).astype(np.uint8))
        return np.asarray(u8.resize(size, Image.LANCZOS)).astype(np.float64) / 255
    out = {}
    one = np.ones(w)

    def emit(key, disp):
        strip = pot(np.transpose(disp, (1, 0, 2))[::-1], BLOOM_SIZE)   # rows along (tip first), cols across
        out[key] = np.dstack([strip, np.zeros(strip.shape[:2])])
    # Still blade: exactly what UE's bloom adds over the tonemapped blade.
    emit((0, 0, "e"), core_fill(np.clip((zc.ue_filmic(C + B) - base) / np.maximum(1 - base, 1e-3), 0, 1), base))
    dist = np.abs(d_axis)[:, None] + np.zeros((1, w))
    for t, (n, step_deg) in enumerate(BLOOM_TIERS):
        if n == 1:
            continue
        # n strips step_deg apart over the fan: the two edge strips are the still blade (weight 1),
        # the interior ones the swept sheet (weight level x profile). Each strip takes its share of
        # D(H), H = the comb sum seen from it, so the strips add up to D(sum): the halo tonemaps
        # like UE's bloom of the whole fan, toe included. Exact where the strips coincide (hilt)
        # and where they are far apart.
        step = np.abs(cols)[None, :] * np.radians(step_deg)   # strips fan out behind the hilt too
        for li, level in enumerate(BLOOM_LEVELS):
            inner_w = level * profile
            for kind in (("e", "k") if level > 0 else ("e",)):
                edge_w = BLOOM_EDGE * one
                ws = ([edge_w] + [inner_w] * (n - 2) + [edge_w]) if kind == "e" else ([inner_w] * (n - 2) + [edge_w])
                H = comb(dist, step, ws)
                own = X * (edge_w if kind == "e" else inner_w)[None, :]
                share = np.where(H > 1e-6, own / np.maximum(H, 1e-6), 0)
                emit((t, li, kind), 1 - np.exp(-depth(H) * share[..., None]))
    return out, margin / blade_px
def core_fill(disp, T0, reach=7):
    """Where the tonemapped core is already white, (T(C + B) - T(C)) / (1 - T(C)) is unstable: it
    dips on the blade axis (a dark line wherever the strip and the core miss by a pixel) and turns
    to noise near the hilt. The value does not matter there, since the core is white, so spread
    the ridge around the core inward (max filter, then a light blur): the glow profile tops out
    flat across the core and runs straight into it."""
    from scipy.ndimage import gaussian_filter, grey_dilation
    w = np.clip((1 - T0.max(-1)) / 0.6, 0, 1) ** 2
    k = 2 * reach + 1
    fill = np.stack([gaussian_filter(grey_dilation(disp[..., c], size=(k, k)), 2.0) for c in range(3)], -1)
    fill = np.maximum(fill, disp)
    return w[..., None] * disp + (1 - w[..., None]) * fill


def still_rgba(outer, inner, m_ref=1.18):
    """Still-blade bloom textures for each STILL_SINS tier, from ZC's blade rendered at that view.

    UE blurs the foreshortened blade in screen space. The strip that draws it has its body along
    the projected blade (L x sin on screen) and end caps of fixed screen size (M), so each texture
    is ZC's bloom at that view resampled onto exactly that layout. Screen-blended over the core,
    like the still tier: (T(C + B) - T(C)) / (1 - T(C))."""
    import zc_reference as R
    from scipy.ndimage import gaussian_filter, map_coordinates
    mesh = dict(np.load(R.MESH))
    noise = R.Noise()
    L, blade_px = 40.0, 256
    ppu = blade_px / L
    sig_px = BLOOM_SIGMA_L * blade_px
    margin = int(np.ceil(BLOOM_EXTENT * sig_px))
    t_m = margin / (blade_px + 2 * margin)
    out = []
    for sn in STILL_SINS:
        lp = blade_px * sn
        w = 2 * margin + 9
        h = int(np.ceil(lp + 2 * margin)) + 9
        D = 3000.0                                          # far camera: nearly orthographic
        fov_x = 2 * np.degrees(np.arctan(w / (2 * ppu * D)))
        fov_y = 2 * np.degrees(np.arctan(h / (2 * ppu * D)))
        cam = dict(org=np.array([-D, 0.0, 0.0]), fwd=np.array([1.0, 0, 0]), left=np.array([0, 1.0, 0]),
                   up=np.array([0, 0, 1.0]), fov=np.array([fov_x, fov_y]), size=np.array([w, h]))
        d = np.array([np.sqrt(max(0.0, 1 - sn * sn)), 0.0, sn])  # away from the camera and up
        e1 = np.array([0.0, 1.0, 0.0]); e2 = np.cross(d, e1)
        base = -0.5 * L * d
        acc = np.zeros((h, w, 3))
        rolls = (0.0, 12.0, 24.0)
        for roll in rolls:
            a = np.radians(roll)
            sx = np.cos(a) * e1 + np.sin(a) * e2
            pose = dict(base=base, dir=d, sx=sx, sy=np.cross(d, sx), len=L, phi=0.0, m=m_ref, t=0)
            C, _ = R.render_hdr({"pose": pose, "cam": cam}, mesh, noise, (outer, inner), 3)
            acc += C.reshape(h, 3, w, 3, 3).mean((1, 3))
        C = acc / len(rolls)
        B = np.stack([gaussian_filter(C[..., i], sig_px) for i in range(3)], -1) * BLOOM_GAIN
        T0 = zc.ue_filmic(C)
        disp = core_fill(np.clip((zc.ue_filmic(C + B) - T0) / np.maximum(1 - T0, 1e-3), 0, 1), T0)
        S, _ = R.project(np.array([base, base + L * d]), cam, 1)
        b_px, t_px = S[0] - 0.5, S[1] - 0.5                 # pixel centres
        ax = (t_px - b_px) / max(np.linalg.norm(t_px - b_px), 1e-6)
        pp = np.array([-ax[1], ax[0]])
        rows, cols = BLOOM_SIZE[1], BLOOM_SIZE[0]
        t = (np.arange(rows) + 0.5) / rows
        u = np.where(t < t_m, lp + margin * (1 - t / t_m),
                     np.where(t <= 1 - t_m, lp * (1 - (t - t_m) / (1 - 2 * t_m)), -margin * (t - (1 - t_m)) / t_m))
        v = (0.5 - (np.arange(cols) + 0.5) / cols) * 2 * margin
        U, V = np.meshgrid(u, v, indexing="ij")
        X = b_px[0] + U * ax[0] + V * pp[0]
        Y = b_px[1] + U * ax[1] + V * pp[1]
        tex = np.stack([map_coordinates(disp[..., c], [Y, X], order=1, mode="constant") for c in range(3)], -1)
        out.append(np.dstack([np.clip(tex, 0, 1), np.zeros((rows, cols))]))
    return out


def write_tga(path, rgba):
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = rgba.shape
    px = np.clip(np.round(np.asarray(rgba) * 255), 0, 255).astype(np.uint8)
    head = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, w, h, 32, 8)
    path.write_bytes(head + px[::-1, :, [2, 1, 0, 3]].tobytes())


def stage(name, image, blend, bloom=False):
    lines = [name, "{", "\tcull none", "\tnopicmip", "\tnomipmaps", "\t{", f"\t\tclampmap {image}",
             f"\t\tblendFunc {blend}", "\t\trgbGen vertex"]
    if "SRC_ALPHA" in blend:
        lines.append("\t\talphaGen vertex")
    if bloom:
        lines[-2] = "\t\trgbGen exactVertex"   # HDR emission: not scaled by the overbright identityLight
        lines.append("\t\tbloomOnly")         # JK2MV r_bloom: drawn only into the HDR bloom buffer
    return lines + ["\t}", "}", ""]


def bloom_keys():
    keys = [(0, 0, "e")]
    for t, (n, _) in enumerate(BLOOM_TIERS):
        if n > 1:
            keys += [(t, l, k) for l, level in enumerate(BLOOM_LEVELS) for k in (("e", "k") if level > 0 else ("e",))]
    return keys


def shader_text():
    out = ["// Zero Company lightsaber (tools/saber-zc). Premultiplied layers; vertex alpha carries ZC's",
           "// fresnel fade and the same fade scales rgb. Bloom layers are additive.", ""]
    prem = "GL_ONE GL_ONE_MINUS_SRC_ALPHA"
    for name in COLORS:
        base = STYLE
        for k, _ in enumerate(FLICKER):
            out += stage(f"{base}/{name}_fin_m{k}", f"{base}/fin/{name}_m{k}.tga", "GL_ONE GL_ONE_MINUS_SRC_COLOR")
            out += stage(f"{base}/{name}_sheet_m{k}", f"{base}/sheet/{name}_m{k}.tga", prem)
        out += stage(f"{base}/{name}_cross", f"{base}/cross/{name}.tga", prem)
        for k, _ in enumerate(FLICKER):   # engine bloom sources (JK2MV r_bloom)
            out += stage(f"{base}/{name}_emit_fin_m{k}", f"{base}/emit/{name}_fin_m{k}.tga", prem, bloom=True)
            out += stage(f"{base}/{name}_emit_sheet_m{k}", f"{base}/emit/{name}_sheet_m{k}.tga", prem, bloom=True)
        for k, _ in enumerate(STILL_SINS):
            for j, _ in enumerate(STILL_FLICKER):
                out += stage(f"{base}/{name}_bloom_still{k}m{j}", f"{base}/bloom/{name}_still{k}m{j}.tga", "GL_ONE GL_ONE_MINUS_SRC_COLOR")
        for t, l, kind in bloom_keys():
            tag = f"t{t}l{l}{kind}"
            out += stage(f"{base}/{name}_bloom_{tag}", f"{base}/bloom/{name}_{tag}.tga", "GL_ONE GL_ONE_MINUS_SRC_COLOR")
    return "\n".join(out)


def tables(bloom_margin, gains):
    """Flicker m(t) and wobble noise, sampled from ZC's T_FX_Noise_Packed_07 as the shaders do."""
    tex = np.load(NOISE).astype(np.float64) / 255
    h, w = tex.shape[:2]

    def sample(channel, u, v):
        x = (np.asarray(u) % 1) * w - 0.5; y = (np.asarray(v) % 1) * h - 0.5
        x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx = x - x0; fy = y - y0
        c = tex[..., channel]
        g = lambda yy, xx: c[yy % h, xx % w]
        return (g(y0, x0) * (1 - fx) * (1 - fy) + g(y0, x0 + 1) * fx * (1 - fy)
                + g(y0 + 1, x0) * (1 - fx) * fy + g(y0 + 1, x0 + 1) * fx * fy)

    t = np.arange(500) * 0.01                      # PS: b at (frac(0.2 t), frac(1.2 t)), period 5 s
    b = sample(2, t * 0.2, t * 1.2)
    m = np.where(b <= 1.19e-7, 0.7, 0.7 + 1.3 * b ** 3)
    def row(key, values, fmt="{:.2f}"):
        return f"{key} {len(values)} " + " ".join(fmt.format(x) for x in values)

    # Plain decimals only: the QVM's atof reads no exponent. (The wobble noise the vertex shader reads
    # from the texture's red channel is not drawn here: nothing of it is written.)
    cross_alpha = [min(max(0.8 * (1 - h), 0.0), 1.0) for h in zc.CROSS_HEIGHTS]      # saturate(0.8 * v2)
    lines = ["// The saber style's numbers (cg_saberstyle.c reads them). Written by the baker with the textures",
             "// beside it: do not edit.",
             f"swipeWindow {zc.SWIPE_WINDOW * 1000:.0f}",
             f"swipeMax {zc.SWIPE_MAX:.0f}",
             f"bladeHilt {BLADE_HILT:.3f}",
             f"bladeTip {BLADE_TIP:.3f}",
             f"fresnel {FRESNEL:.3f}",
             f"finRadius {FIN_RADIUS_OVER_LENGTH:.5f}",
             f"bloomMargin {bloom_margin:.5f}",
             f"bloomFlicker {BLOOM_FLICKER:.2f}",
             row("fins", zc.FIN_ANGLES, "{:.0f}"),
             row("crossHeight", zc.CROSS_HEIGHTS, "{:.4f}"),
             row("crossAlpha", cross_alpha, "{:.4f}"),
             f"flicker {FLICKER_STEP_MS} {FLICKER_BASE:.1f} {FLICKER_SCALE:.1f} {len(m)}",
             " ".join(str(int(round((x - FLICKER_BASE) / FLICKER_SCALE * 255))) for x in m),
             row("flickerTiers", FLICKER),
             row("bloomStrips", [n for n, _ in BLOOM_TIERS], "{:d}"),
             row("bloomStep", [d for _, d in BLOOM_TIERS]),
             row("bloomLevel", BLOOM_LEVELS),
             row("stillSin", STILL_SINS),
             row("stillFlicker", STILL_FLICKER),
             f"fadeGain {len(COLOR_ORDER)} 3 {FADE_STEPS}"]
    for name in COLOR_ORDER:
        for k in range(3):           # 0 sheet, 1 fin, 2 cross
            lines.append(" ".join(f"{x:.3f}" for x in gains[name][k]))
    return "\n".join(lines) + "\n", m


def install():
    """The baked files into the saber package's sources: the textures and tables.dat into the ignored
    .local/assets/zcsaber (param/, the colour layers of tools/saber-rgb, is left alone), the shader into
    the tracked assets/zcsaber."""
    import shutil
    src, dst = OUT / STYLE, PACKAGE / STYLE
    for folder in ("bloom", "cross", "emit", "fin", "sheet"):
        if (dst / folder).exists():
            shutil.rmtree(dst / folder)
        shutil.copytree(src / folder, dst / folder)
    shutil.copy2(src / "tables.dat", dst / "tables.dat")
    SHADER.parent.mkdir(parents=True, exist_ok=True)
    SHADER.write_bytes((OUT / "shaders" / "zc_saber.shader").read_bytes())
    print("installed into", dst, "and", SHADER)


def main():
    margin = None
    gains = {}
    for name, (outer, inner) in COLORS.items():
        mid = FLICKER[1]
        gains[name] = [fade_gain(sheet_hdr(outer, inner, mid)[0]), fade_gain_screen(fin_hdr(outer, inner, mid)[0], FIN_SHARE),
                       fade_gain(cross_hdr(outer, inner)[0])]
        for k, m in enumerate(FLICKER):
            write_tga(OUT / f"{STYLE}/emit/{name}_fin_m{k}.tga", emit_rgba(*fin_hdr(outer, inner, m)))
            Ps, As = sheet_hdr(outer, inner, m)
            write_tga(OUT / f"{STYLE}/emit/{name}_sheet_m{k}.tga",
                      np.repeat(emit_rgba(Ps, As)[:, None, :], 4, axis=1))
            write_tga(OUT / f"{STYLE}/fin/{name}_m{k}.tga", fin_rgba(outer, inner, m))
            write_tga(OUT / f"{STYLE}/sheet/{name}_m{k}.tga", sheet_rgba(outer, inner, m))
        write_tga(OUT / f"{STYLE}/cross/{name}.tga", cross_rgba(outer, inner))
        for j, mf in enumerate(STILL_FLICKER):
            for k, img in enumerate(still_rgba(outer, inner, mf)):
                write_tga(OUT / f"{STYLE}/bloom/{name}_still{k}m{j}.tga", img)
        texs, margin = bloom_rgba(outer, inner)
        for (t, l, kind), img in texs.items():
            write_tga(OUT / f"{STYLE}/bloom/{name}_t{t}l{l}{kind}.tga", img)
        print("baked", name)
    (OUT / "shaders").mkdir(parents=True, exist_ok=True)
    (OUT / "shaders" / "zc_saber.shader").write_text(shader_text(), encoding="ascii")
    text, m = tables(margin, gains)
    (jk2paths.out("saber-zc") / "fade_gain.json").write_text(json.dumps({k: [list(map(float, g)) for g in v] for k, v in gains.items()}))
    (OUT / STYLE / "tables.dat").write_text(text, encoding="ascii", newline="\n")
    install()
    print("flicker m: min %.2f mean %.2f max %.2f" % (m.min(), m.mean(), m.max()), "bloom margin/L %.3f" % margin)


if __name__ == "__main__":
    main()
