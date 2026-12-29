"""The Zero Company lightsaber's textures without their colour, for a blade of any colour.

    python tools/saber-rgb/bake_saber_params.py            # writes .local/assets/zcsaber/gfx/effects/sabers/style/param/*.sbp
    python tools/saber-rgb/bake_saber_params.py --check    # ... and compares the six shipped colours with what they give

The blade's Baked style is drawn from textures baked per colour (tools/saber-zc/bake_zc_saber.py:
fins, the swing's sheet, cross discs, the bloom's strips, each
tonemapped as Unreal would). Six colours are shipped. A colour is two colours there, the blade's
outer and inner one, and everything before the tonemapper is linear in them:

    emission = a x outer + b x inner            (a and b: numbers per texel, the same for every colour)

So this bakes a and b instead of colours (and for the bloom's strips the sums they are shared out
of), and the renderer makes a colour's textures from them when a shader saberrgb/<rrggbb>/<layer> is
asked for (src/renderer/tr_saberstyle.cpp; generate() below is the same arithmetic, kept beside it so
that --check can say how far the result is from the baker's own). cgame asks for those shaders for
a player whose saber colour is a colour of its own (userinfo color2 "x<rrggbb>").

A file <layer>.sbp: "SBSP", then int32 kind, width, height, channels, four float32 (the bloom's hue
weights), then height x width x channels float16, little endian.
  kind 0  premultiplied, tonemapped: rgb = film(a outer + b inner), alpha        (sheet, cross)
  kind 1  one fin of five, screen blended: rgb = share5(a outer + b inner), alpha (fin)
  kind 3  a bloom strip of a swing: rgb = 1 - exp(-depth(H) own / H)             (bloom_t<tier>l<level><e|k>)
  kind 4  the still blade's bloom: (film(C + B) - film(C)) / (1 - film(C)), its core filled in
The engine's HDR bloom takes its emission from the fin and sheet files (rgb = sqrt(emission / 64)).

colors.dat beside them: the shipped colours' outer and inner colour, six numbers a line. The renderer
draws a colour of a player's own that is one of them with the same two (its names and numbers are
Zero Company's: they are in this file, not in the engine).

Needs tools/saber-zc (the baker) and its source data in the ignored .local/out/zc-port/saberfx.
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import jk2paths  # noqa: E402

SOURCE = ROOT / "tools" / "saber-zc"
sys.path.insert(0, str(SOURCE))
OUT = jk2paths.LOCAL_ASSETS / "zcsaber" / "gfx" / "effects" / "sabers" / "style"     # (game-derived: never tracked)
PARAM = OUT / "param"
LIFT = 0.05             # a colour's inner colour: this share of the way from it to white. The six shipped ones' inner
                        # colours are between 0.04 and 0.29 of the way in single channels; a blue with 0.13 of red in
                        # its core is violet white beside the shipped blue, whose inner colour has none
CORE_REACH = (2, 4)     # the still bloom's core fill, texels along and across (7 pixels of the baker's render)
CORE_BLUR = (0.7, 1.2)


def colours_of(rgb):
    """(outer, inner) for a chosen colour, as tr_saberstyle.cpp: its hue at full strength and a little
    nearer white; one of the six shipped colours (at whatever strength) has the shipped two."""
    import bake_zc_saber as B
    c = np.clip(np.asarray(rgb, float), 0.0, 1.0)
    outer = c / c.max() if c.max() > 0 else np.ones(3)
    for shipped_outer, shipped_inner in B.COLORS.values():
        if np.abs(np.asarray(shipped_outer) / max(shipped_outer) - outer).max() < 0.02:
            return np.asarray(shipped_outer, float), np.asarray(shipped_inner, float)
    return outer, outer + LIFT * (1.0 - outer)


# ------------------------------------------------------------------ baking

def bake():
    """{layer: (kind, array (h, w, channels), extra[4])}"""
    import bake_zc_saber as B
    import zc_model as zc
    import zc_reference as R
    from PIL import Image
    from scipy.ndimage import gaussian_filter, map_coordinates

    E = B.EMISSIVE
    out = {}
    for k, m in enumerate(B.FLICKER):
        u = (np.arange(B.FIN_W) + 0.5) / B.FIN_W
        v = (np.arange(B.FIN_H) + 0.5) / B.FIN_H
        U, V = np.meshgrid(u, v)
        G = zc.glow_mask(B.capped_d(U, V), V, m=m)
        A = zc.body_alpha(G, V)
        out[f"fin_m{k}"] = (1, np.dstack([E * A * zc.OUTER_GLOW * (1 - G), E * A * zc.INNER_GLOW * G, A]), (0, 0, 0, 0))
        G = zc.glow_mask(B.capped_d(np.full_like(v, 0.5), v), v, m=m)
        A = 1 - (1 - zc.body_alpha(G, v)) ** B.SHEET_LAYERS
        out[f"sheet_m{k}"] = (0, np.stack([E * A * zc.OUTER_GLOW * (1 - G), E * A * zc.INNER_GLOW * G, A], -1)[:, None, :], (0, 0, 0, 0))
    u = (np.arange(B.CROSS) + 0.5) / B.CROSS
    U, V = np.meshgrid(u, u)
    g = np.clip(1 - zc.CROSS_SCALE * np.hypot(U - 0.5, V - 0.5), 0, 1) ** zc.CROSS_POWER
    mix = g ** zc.CROSS_EXPONENT_IN
    out["cross"] = (0, np.dstack([E * g * (1 - mix), E * g * mix, g]), (0, 0, 0, 0))

    # the bloom: the baker's own renders of Zero Company's mesh, with the outer colour in the red
    # channel and the inner one in the green (the render is linear in both)
    basis = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    mesh = dict(np.load(R.MESH))
    noise = R.Noise()
    L, blade_px = 40.0, 256
    sig_px = B.BLOOM_SIGMA_L * blade_px
    margin = int(np.ceil(B.BLOOM_EXTENT * sig_px))

    def resize(img, size):                                  # as the baker's pot(), on numbers instead of bytes
        chans = [np.asarray(Image.fromarray(img[..., c].astype(np.float32), "F").resize(size, Image.LANCZOS), np.float64)
                 for c in range(img.shape[-1])]
        return np.stack(chans, -1)

    def strip(img):                                         # rows along the blade (tip first), columns across
        return resize(np.transpose(img, (1, 0, 2))[::-1], B.BLOOM_SIZE)

    w, h = blade_px + 2 * margin, 2 * margin + 1
    fov = 30.0
    dist = (L / blade_px) * (w / 2) / np.tan(np.radians(fov / 2))
    fov_y = 2 * np.degrees(np.arctan(np.tan(np.radians(fov / 2)) * h / w))
    cam = dict(org=np.array([-dist, 0.0, 0.0]), fwd=np.array([1.0, 0, 0]), left=np.array([0, 1.0, 0]),
               up=np.array([0, 0, 1.0]), fov=np.array([fov, fov_y]), size=np.array([w, h]))
    acc = np.zeros((h, w, 3))
    rolls = (0.0, 12.0, 24.0)
    for roll in rolls:
        a = np.radians(roll)
        dirv = np.array([0, -1.0, 0])
        sx = np.array([np.sin(a), 0, np.cos(a)])
        pose = dict(base=np.array([0.0, L / 2, 0.0]), dir=dirv, sx=sx, sy=np.cross(dirv, sx), len=L, phi=0.0, m=1.18, t=0)
        C, _ = R.render_hdr({"pose": pose, "cam": cam}, mesh, noise, basis, 3)
        acc += C.reshape(h, 3, w, 3, 3).mean((1, 3)) if C.shape[0] == h * 3 else C
    C = (acc / len(rolls))[..., :2]
    Bl = np.stack([gaussian_filter(C[..., i], sig_px) for i in range(2)], -1) * B.BLOOM_GAIN
    hue = tuple(float(x) for x in Bl[h // 2, w // 2])
    out["bloom_t0l0e"] = (4, strip(np.concatenate([C, Bl], -1)), hue + (0, 0))
    cols = np.arange(w) - margin
    r = np.clip(cols / blade_px, 0, 1)
    profile = B.BLOOM_W0 * ((1 - B.BLOOM_BETA) + B.BLOOM_BETA * r)
    d_axis = np.arange(h) - margin
    one = np.ones(w)

    def comb(X, dist, step, weights):
        tot = np.zeros_like(dist)
        for k, wk in enumerate(weights):
            dd = dist + k * step
            for j in range(w):
                tot[:, j] += wk[j] * np.interp(dd[:, j], d_axis, X[:, j], left=0, right=0)
        return tot

    dist = np.abs(d_axis)[:, None] + np.zeros((1, w))
    for t, (n, step_deg) in enumerate(B.BLOOM_TIERS):
        if n == 1:
            continue
        step = np.abs(cols)[None, :] * np.radians(step_deg)
        for li, level in enumerate(B.BLOOM_LEVELS):
            inner_w = level * profile
            for kind in (("e", "k") if level > 0 else ("e",)):
                edge_w = B.BLOOM_EDGE * one
                ws = ([edge_w] + [inner_w] * (n - 2) + [edge_w]) if kind == "e" else ([inner_w] * (n - 2) + [edge_w])
                own_w = (edge_w if kind == "e" else inner_w)[None, :]
                # (the strips' sum H and this strip's own part of it, for the outer and for the inner colour)
                chans = [comb(Bl[..., 0], dist, step, ws), comb(Bl[..., 1], dist, step, ws), Bl[..., 0] * own_w, Bl[..., 1] * own_w]
                out[f"bloom_t{t}l{li}{kind}"] = (3, strip(np.stack(chans, -1)), hue + (0, 0))
        print("bloom tier", t, flush=True)

    # the still blade seen foreshortened, at each flicker tier
    ppu = blade_px / L
    t_m = margin / (blade_px + 2 * margin)
    for j, m_ref in enumerate(B.STILL_FLICKER):
        for k, sn in enumerate(B.STILL_SINS):
            lp = blade_px * sn
            w2 = 2 * margin + 9
            h2 = int(np.ceil(lp + 2 * margin)) + 9
            D = 3000.0
            fov_x = 2 * np.degrees(np.arctan(w2 / (2 * ppu * D)))
            fov_y = 2 * np.degrees(np.arctan(h2 / (2 * ppu * D)))
            cam = dict(org=np.array([-D, 0.0, 0.0]), fwd=np.array([1.0, 0, 0]), left=np.array([0, 1.0, 0]),
                       up=np.array([0, 0, 1.0]), fov=np.array([fov_x, fov_y]), size=np.array([w2, h2]))
            d = np.array([np.sqrt(max(0.0, 1 - sn * sn)), 0.0, sn])
            e1 = np.array([0.0, 1.0, 0.0])
            e2 = np.cross(d, e1)
            base = -0.5 * L * d
            acc = np.zeros((h2, w2, 3))
            for roll in rolls:
                a = np.radians(roll)
                sx = np.cos(a) * e1 + np.sin(a) * e2
                pose = dict(base=base, dir=d, sx=sx, sy=np.cross(d, sx), len=L, phi=0.0, m=m_ref, t=0)
                Cr, _ = R.render_hdr({"pose": pose, "cam": cam}, mesh, noise, basis, 3)
                acc += Cr.reshape(h2, 3, w2, 3, 3).mean((1, 3))
            C2 = (acc / len(rolls))[..., :2]
            B2 = np.stack([gaussian_filter(C2[..., i], sig_px) for i in range(2)], -1) * B.BLOOM_GAIN
            S, _ = R.project(np.array([base, base + L * d]), cam, 1)
            b_px, t_px = S[0] - 0.5, S[1] - 0.5
            ax = (t_px - b_px) / max(np.linalg.norm(t_px - b_px), 1e-6)
            pp = np.array([-ax[1], ax[0]])
            rows, colsn = B.BLOOM_SIZE[1], B.BLOOM_SIZE[0]
            tt = (np.arange(rows) + 0.5) / rows
            uu = np.where(tt < t_m, lp + margin * (1 - tt / t_m),
                          np.where(tt <= 1 - t_m, lp * (1 - (tt - t_m) / (1 - 2 * t_m)), -margin * (tt - (1 - t_m)) / t_m))
            vv = (0.5 - (np.arange(colsn) + 0.5) / colsn) * 2 * margin
            Ug, Vg = np.meshgrid(uu, vv, indexing="ij")
            Xg = b_px[0] + Ug * ax[0] + Vg * pp[0]
            Yg = b_px[1] + Ug * ax[1] + Vg * pp[1]
            four = np.concatenate([C2, B2], -1)
            tex = np.stack([map_coordinates(four[..., c], [Yg, Xg], order=1, mode="constant") for c in range(4)], -1)
            out[f"bloom_still{k}m{j}"] = (4, tex, hue + (0, 0))
        print("still flicker", j, flush=True)
    return out


def write(layers):
    PARAM.mkdir(parents=True, exist_ok=True)
    for name, (kind, data, extra) in layers.items():
        data = np.maximum(np.asarray(data, np.float64), 0.0)
        h, w, c = data.shape
        head = b"SBSP" + struct.pack("<4i4f", kind, w, h, c, *extra)
        (PARAM / f"{name}.sbp").write_bytes(head + data.astype("<f2").tobytes())


def write_colours():
    import bake_zc_saber as B
    lines = [" ".join(f"{x:.6f}" for x in tuple(B.COLORS[name][0]) + tuple(B.COLORS[name][1])) for name in B.COLOR_ORDER]
    (PARAM / "colors.dat").write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


def read(name):
    raw = (PARAM / f"{name}.sbp").read_bytes()
    kind, w, h, c = struct.unpack("<4i", raw[4:20])
    extra = struct.unpack("<4f", raw[20:36])
    return kind, np.frombuffer(raw[36:], "<f2").reshape(h, w, c).astype(np.float64), extra


# ------------------------------------------------------------------ a colour's textures (as tr_saberstyle.cpp)

def generate(name, outer, inner):
    """RGBA (h, w, 4), 0-1, for a layer name as cgame's shaders name it (emit_fin_m0, bloom_t3l1k ...)."""
    import zc_model as zc
    from scipy.ndimage import gaussian_filter, grey_dilation
    outer, inner = np.asarray(outer, float), np.asarray(inner, float)
    emit = name.startswith("emit_")
    kind, p, extra = read(name[5:] if emit else name)
    if kind in (0, 1):
        P = p[..., 0:1] * outer + p[..., 1:2] * inner
        A = np.clip(p[..., 2], 0, 1)
        if emit:
            rgb = np.sqrt(np.clip(P / 64.0, 0, 1))
        elif kind == 1:
            n = 5.0
            D = -np.log(np.maximum(1 - zc.ue_filmic(n * P), 1 / 1024))
            rgb = 1 - np.exp(-D / n)
        else:
            rgb = zc.ue_filmic(P)
        img = np.dstack([rgb, A])
        return np.repeat(img, 4, axis=1) if img.shape[1] == 1 else img
    b0 = extra[0] * outer + extra[1] * inner
    top = int(np.argmax(b0))                                    # the channel the bloom is strongest in
    if kind == 3:
        hue = b0 / b0.max()
        xs = np.concatenate([[0.0], np.geomspace(1e-3, 200, 2000)])
        Dtab = -np.log(np.maximum(1 - zc.ue_filmic(xs[:, None] * hue), 1 / 1024))
        H = p[..., 0] * outer[top] + p[..., 1] * inner[top]
        own = p[..., 2] * outer[top] + p[..., 3] * inner[top]
        share = np.where(H > 1e-6, own / np.maximum(H, 1e-6), 0)
        depth = np.stack([np.interp(H, xs, Dtab[:, c]) for c in range(3)], -1)
        rgb = 1 - np.exp(-depth * share[..., None])
    else:
        C = p[..., 0:1] * outer + p[..., 1:2] * inner
        Bl = p[..., 2:3] * outer + p[..., 3:4] * inner
        T0 = zc.ue_filmic(C)
        disp = np.clip((zc.ue_filmic(C + Bl) - T0) / np.maximum(1 - T0, 1e-3), 0, 1)
        wgt = np.clip((1 - T0.max(-1)) / 0.6, 0, 1) ** 2
        size = (2 * CORE_REACH[0] + 1, 2 * CORE_REACH[1] + 1)
        fill = np.stack([gaussian_filter(grey_dilation(disp[..., c], size=size), CORE_BLUR) for c in range(3)], -1)
        fill = np.maximum(fill, disp)
        rgb = wgt[..., None] * disp + (1 - wgt[..., None]) * fill
    return np.dstack([np.clip(rgb, 0, 1), np.zeros(rgb.shape[:2])])


def read_tga(path):
    raw = path.read_bytes()
    w, h = struct.unpack("<HH", raw[12:16])
    px = np.frombuffer(raw[18:18 + w * h * 4], np.uint8).reshape(h, w, 4)[::-1, :, [2, 1, 0, 3]]
    return px.astype(np.float64) / 255


def layer_names():
    return sorted(p.stem for p in PARAM.glob("*.sbp"))


def check():
    """The six shipped colours against what their own outer and inner colour give here."""
    import bake_zc_saber as B
    groups = {}
    for colour, (outer, inner) in B.COLORS.items():
        for name in layer_names() + [f"emit_{n}" for n in layer_names() if n.startswith(("fin", "sheet"))]:
            if name.startswith("emit_"):
                shipped = OUT / "emit" / f"{colour}_{name[5:]}.tga"
            elif name.startswith("bloom_"):
                shipped = OUT / "bloom" / f"{colour}_{name[6:]}.tga"
            elif name == "cross":
                shipped = OUT / "cross" / f"{colour}.tga"
            else:
                kind, rest = name.split("_", 1)
                shipped = OUT / kind / f"{colour}_{rest}.tga"
            if not shipped.exists():
                print("  no shipped texture for", name, shipped)
                continue
            want = read_tga(shipped)
            got = generate(name, outer, inner)
            if got.shape != want.shape:
                print("  shape", name, got.shape, want.shape)
                continue
            err = np.abs(got - want) * 255
            key = (name.split("_")[0] if not name.startswith("bloom") else ("still" if "still" in name or "t0l0" in name else "bloom"))
            groups.setdefault((colour, key), []).append((err[..., :3].mean(), np.percentile(err[..., :3], 99), err[..., 3].max()))
    print("difference from the shipped textures, 8 bit levels: mean, 99th percentile (rgb); largest (alpha)")
    worst = 0.0
    for (colour, key), rows in sorted(groups.items()):
        rows = np.array(rows)
        worst = max(worst, rows[:, 0].max())
        print(f"  {colour:7s} {key:6s} {len(rows):3d} textures  mean {rows[:, 0].mean():5.2f}  99% {rows[:, 1].max():6.1f}  alpha {rows[:, 2].max():4.1f}")
    print("largest mean difference of a texture group:", round(worst, 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare the six shipped colours (after baking if no files are there)")
    ap.add_argument("--only-check", action="store_true", help="do not bake")
    args = ap.parse_args()
    if not args.only_check:
        layers = bake()
        write(layers)
        write_colours()
        total = sum(p.stat().st_size for p in PARAM.glob("*.sbp"))
        print(f"{len(layers)} layers, {total / 1e6:.1f} MB in {PARAM}")
    if args.check or args.only_check:
        check()


if __name__ == "__main__":
    main()
