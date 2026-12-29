"""Render Zero Company's own lightsaber for a JK2 frame: the reference the JK2 port is compared to.

    python tools/saber-zc/zc_reference.py <qconsole.log> <shots dir> [--color blue] [--ss 3]

For every `zcshot <tag>` marker in the log, the next `saberpose`/`sabercam` lines (cg_saberStyleDebug 2) give
the blade pose, ZC fan angle and JK2 camera of that screenshot. This renders ZC's actual blade mesh
(SM_FX_LightSaber_Blade_01, 1142 vertices with its UV0/UV2) through the decoded vertex shader
(fan rotation u2 * -phi about the swing-plane normal, noise wobble from T_FX_Noise_Packed_07) and
the decoded body / cross-plane pixel shaders, alpha-blended back to front in HDR, then adds bloom,
anti-aliases (supersampling, standing in for TAA) and tonemaps with UE's filmic curve.
Output: <shots dir>/ref_<tag>.png (over black) next to the JK2 screenshot <tag>.jpg.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jk2paths  # noqa: E402  (.local: the tools' outputs, mods, deps and the game folder)
import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

import zc_model as zc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MESH = jk2paths.out("zc-port") / "saberfx" / "blade_mesh.npz"
NOISE = jk2paths.out("zc-port") / "saberfx" / "T_FX_Noise_Packed_07.npy"
FIT = json.loads((HERE / "fit_reference.json").read_text())
# fit_true_mesh.py refits exposure and bloom with this real mesh (the first fit assumed body cards
# that the mesh does not have); prefer it when present.
if (HERE / "fit_true_mesh.json").exists():
    FIT.update(json.loads((HERE / "fit_true_mesh.json").read_text()))
THICKNESS, LENGTH_SCALE = 0.75, 4.35
MESH_LEN = 26.4
CAP_RATIO = LENGTH_SCALE / THICKNESS          # PS: |Z scale| / |X scale|, capped-UV stretch
CROSS_TRIS = 304                              # section 0 = cross-plane, section 1 = body
JK2_COLORS = {0: "red", 1: "orange", 2: "yellow", 3: "green", 4: "blue", 5: "purple"}


def vec(s):
    return np.array([float(x) for x in s.split(",")])


def parse_log(path, back=2):
    """Pose and camera of each screenshot. Retail JK2's screenshot command reads the already
    presented frame: `back` frames logged before the `zcshot` marker (2, measured by overlaying the
    fans). JK2MV takes it at the end of the same frame: the first pose after the marker (back=-1).
    JK2MV also prefixes log lines with a timestamp."""
    lines = Path(path).read_text(errors="replace").splitlines()
    frames, poses, cams, pending = {}, [], {}, []
    tag = re.compile(r"(?:^|\s)(saberpose|sabercam|zcshot) ")
    for line in lines:
        m = tag.search(line)
        if not m:
            continue
        line = line[m.start(1):]
        if line.startswith("saberpose "):
            kv = dict(re.findall(r"(\w+)=(\S+)", line))
            pose = {k: vec(kv[k]) for k in ("base", "dir", "sx", "sy")}
            pose.update(t=int(kv["t"]), len=float(kv["len"]), phi=float(kv["phi"]), m=float(kv["m"]))
            poses.append(pose)
            for name in pending:                       # back < 0: the next pose after the marker
                frames[name] = {"pose": dict(pose), "cam": None}
            pending = []
        elif line.startswith("sabercam "):
            kv = dict(re.findall(r"(\w+)=(\S+)", line))
            cams[int(kv["t"])] = dict(org=vec(kv["org"]), fwd=vec(kv["fwd"]), left=vec(kv["left"]), up=vec(kv["up"]),
                                      fov=vec(kv["fov"]), size=vec(kv["size"]).astype(int))
        elif line.startswith("zcshot "):
            name = line.split()[1]
            if back < 0:
                pending.append(name)
            elif len(poses) >= back:
                frames[name] = {"pose": dict(poses[-back]), "cam": None}
    out = {}
    for name, f in frames.items():
        if f["pose"]["t"] in cams:
            f["cam"] = dict(cams[f["pose"]["t"]])
            out[name] = f
    return out


class Noise:
    def __init__(self):
        self.r = np.load(NOISE)[..., 0].astype(np.float64) / 255

    def sample(self, u, v):
        h, w = self.r.shape
        x = (np.asarray(u) % 1) * w - 0.5
        y = (np.asarray(v) % 1) * h - 0.5
        x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx = x - x0; fy = y - y0
        g = lambda yy, xx: self.r[yy % h, xx % w]
        return (g(y0, x0) * (1 - fx) * (1 - fy) + g(y0, x0 + 1) * fx * (1 - fy)
                + g(y0 + 1, x0) * (1 - fx) * fy + g(y0 + 1, x0 + 1) * fx * fy)


def blade_vertices(mesh, pose, noise):
    """ZC vertex shader: scale, fan rotation about the swing-plane normal, wobble. JK2 units."""
    pos, uv = mesh["pos"], mesh["uv"]
    u2, v2 = uv[:, 2, 0], uv[:, 2, 1]
    to_units = pose["len"] / (MESH_LEN * LENGTH_SCALE)        # cm -> JK2 units
    x = pos[:, 0] * THICKNESS * to_units
    y = pos[:, 1] * THICKNESS * to_units
    z = pos[:, 2] / MESH_LEN * pose["len"]
    phi = np.radians(pose["phi"])
    a = u2 * phi
    X, Y, Z = pose["sx"], pose["sy"], pose["dir"]
    Zr = np.cos(a)[:, None] * Z - np.sin(a)[:, None] * X
    Xr = np.cos(a)[:, None] * X + np.sin(a)[:, None] * Z
    t = (pose["t"] % 400000) * 0.001
    n = noise.sample((u2 - 20 * t) * 0.05, (0.05 * t + u2) * 0.05)
    mask = 1 - np.maximum(u2 ** 7.25, (1 - u2) ** 7.25)
    wob_cm = (min(pose["phi"], zc.SWIPE_MAX) / 360) * (n * 100 - 50) * (1 - v2) * mask
    y = y + wob_cm * to_units
    return pose["base"] + x[:, None] * Xr + y[:, None] * Y + z[:, None] * Zr


def project(p, cam, ss):
    w, h = cam["size"] * ss
    rel = p - cam["org"]
    zf = rel @ cam["fwd"]
    sx = w / 2 - (rel @ cam["left"]) / zf * (w / 2) / np.tan(np.radians(cam["fov"][0] / 2))
    sy = h / 2 - (rel @ cam["up"]) / zf * (h / 2) / np.tan(np.radians(cam["fov"][1] / 2))
    return np.stack([sx, sy], 1), zf


def shade(kind, u0, v0, v2, ndotv, m, outer, inner):
    if kind == "body":
        vcap = np.minimum(CAP_RATIO * v0, np.maximum(1 - CAP_RATIO * (1 - v0), 0.5))
        d = np.hypot(u0 - 0.5, vcap - 0.5)
        G = zc.glow_mask(d, v2, m=m, ndotv=np.abs(ndotv))
        A = zc.body_alpha(G, v2) * zc.fresnel_fade(ndotv)
        C = zc.body_color(G, outer, inner)
    else:
        r = np.hypot(u0 - 0.5, v0 - 0.5)
        g = np.clip(1 - zc.CROSS_SCALE * r, 0, 1) ** zc.CROSS_POWER
        A = g * np.clip(0.8 * v2, 0, 1) * zc.fresnel_fade(ndotv)
        C = np.asarray(outer) + (np.asarray(inner) - np.asarray(outer)) * (g ** zc.CROSS_EXPONENT_IN)[..., None]
    return np.clip(A, 0, 1), C


SIGMA_SCREEN = None   # bloom sigma as a fraction of image height, like JK2MV's r_bloomSigma (else blade-relative)
CROSS = False   # ZC's cross-plane discs read as knobs of light along the core; the port leaves them out


def render_hdr(frame, mesh, noise, color, ss=3):
    """HDR emission (premultiplied, over black) at ss x resolution, and the blade length in pixels."""
    pose, cam = frame["pose"], frame["cam"]
    outer, inner = color
    w, h = cam["size"] * ss
    P = blade_vertices(mesh, pose, noise)
    S, depth = project(P, cam, ss)
    uv = mesh["uv"]; tris = mesh["tris"]
    order = np.argsort(-depth[tris].mean(1))                  # back to front
    C = np.zeros((h, w, 3)); A = np.zeros((h, w))
    for ti in order:
        if depth[tris[ti]].min() <= 1:
            continue
        kind = "cross" if ti < CROSS_TRIS else "body"
        if kind == "cross" and not CROSS:
            continue
        i0, i1, i2 = tris[ti]
        p0, p1, p2 = S[i0], S[i1], S[i2]
        xmin = int(max(0, np.floor(min(p0[0], p1[0], p2[0])))); xmax = int(min(w - 1, np.ceil(max(p0[0], p1[0], p2[0]))))
        ymin = int(max(0, np.floor(min(p0[1], p1[1], p2[1])))); ymax = int(min(h - 1, np.ceil(max(p0[1], p1[1], p2[1]))))
        if xmax < xmin or ymax < ymin:
            continue
        den = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(den) < 1e-9:
            continue
        xs, ys = np.meshgrid(np.arange(xmin, xmax + 1) + 0.5, np.arange(ymin, ymax + 1) + 0.5)
        b0 = ((p1[1] - p2[1]) * (xs - p2[0]) + (p2[0] - p1[0]) * (ys - p2[1])) / den
        b1 = ((p2[1] - p0[1]) * (xs - p2[0]) + (p0[0] - p2[0]) * (ys - p2[1])) / den
        b2 = 1 - b0 - b1
        inside = (b0 >= 0) & (b1 >= 0) & (b2 >= 0)
        if not inside.any():
            continue
        iz = np.array([1 / depth[i0], 1 / depth[i1], 1 / depth[i2]])      # perspective-correct
        wsum = b0 * iz[0] + b1 * iz[1] + b2 * iz[2]
        lerp = lambda a0, a1, a2: (b0 * a0 * iz[0] + b1 * a1 * iz[1] + b2 * a2 * iz[2]) / wsum
        u0 = lerp(uv[i0, 0, 0], uv[i1, 0, 0], uv[i2, 0, 0]); v0 = lerp(uv[i0, 0, 1], uv[i1, 0, 1], uv[i2, 0, 1])
        v2 = lerp(uv[i0, 2, 1], uv[i1, 2, 1], uv[i2, 2, 1])
        nrm = np.cross(P[i1] - P[i0], P[i2] - P[i0]); nrm /= np.linalg.norm(nrm) + 1e-12
        view = (P[i0] + P[i1] + P[i2]) / 3 - cam["org"]; view /= np.linalg.norm(view)
        a, c = shade(kind, u0, v0, v2, float(np.dot(nrm, view)), pose["m"], outer, inner)
        a = np.where(inside, a, 0)
        sub = (slice(ymin, ymax + 1), slice(xmin, xmax + 1))
        C[sub] = c * (a[..., None] * FIT["emissive"]) + C[sub] * (1 - a[..., None])
        A[sub] = a + A[sub] * (1 - a)
    # Bloom scale: the blade's unforeshortened on-screen length (length x pixels per unit at its
    # middle), so a blade pointing at the camera keeps its glow. Matches the side-on fit.
    mid = pose["base"] + 0.5 * pose["len"] * pose["dir"]
    depth_mid = float((mid - cam["org"]) @ cam["fwd"])
    blade_px = pose["len"] * (w / 2) / np.tan(np.radians(cam["fov"][0] / 2)) / depth_mid   # at ss resolution
    global LAST_ALPHA
    LAST_ALPHA = A                                            # coverage, for compositing over a background
    return C, blade_px


def gaussian(img, sigma):
    from scipy.ndimage import gaussian_filter
    return np.stack([gaussian_filter(img[..., i], sigma) for i in range(3)], -1)


BLOOM_GAIN = None


def calibrate_bloom(mesh, noise, color):
    """Bloom = gain * blur(emission). Pick the gain so a static, face-on blade gets the bloom the
    screenshot fit found at the blade axis (0.17 x hot color, sigma 0.037 of the blade length)."""
    cam = dict(org=np.array([-80.0, 0.0, 20.0]), fwd=np.array([1.0, 0, 0]), left=np.array([0, 1.0, 0]),
               up=np.array([0, 0, 1.0]), fov=np.array([60.0, 47.0]), size=np.array([400, 300]))
    pose = dict(base=np.array([0.0, 0, 0]), dir=np.array([0, 0, 1.0]), sx=np.array([0, -1.0, 0]),
                sy=np.array([1.0, 0, 0]), len=40.0, phi=0.0, m=1.18, t=0)
    C, blade_px = render_hdr({"pose": pose, "cam": cam}, mesh, noise, color, 1)
    blur = gaussian(C, FIT["bloom_sigma_over_length"] * blade_px)
    rows = np.nonzero(C.sum(2).max(1) > 0)[0]
    cy = int(rows.mean()); cx = int(np.argmax(C[cy].sum(1)))
    hot = (np.asarray(color[1]) * (1 - FIT["bloom_outer_mix"]) + np.asarray(color[0]) * FIT["bloom_outer_mix"])         * zc.INNER_GLOW * FIT["emissive"]
    target = FIT["bloom"] * hot
    return float(np.dot(target, blur[cy, cx]) / max(np.dot(blur[cy, cx], blur[cy, cx]), 1e-9))


def render(frame, mesh, noise, color, ss=3, background=None):
    """Display image. With background (display sRGB, 0..1), the blade is composited over that flat
    color in HDR before the tonemapper, as UE would (the background's own bloom left out)."""
    C, blade_px = render_hdr(frame, mesh, noise, color, ss)
    h, w = C.shape[:2]
    small = C.reshape(h // ss, ss, w // ss, ss, 3).mean((1, 3))           # anti-aliasing
    sigma = SIGMA_SCREEN * small.shape[0] if SIGMA_SCREEN else FIT["bloom_sigma_over_length"] * blade_px / ss
    bloom = gaussian(small, max(0.5, sigma)) * BLOOM_GAIN
    if background is None:
        return zc.ue_filmic(small + bloom)
    cover = LAST_ALPHA.reshape(h // ss, ss, w // ss, ss).mean((1, 3))[..., None]
    bg = zc.ue_filmic_inverse(np.asarray(background, float))
    return zc.ue_filmic(small + bg * (1 - cover) + bloom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("shots")
    ap.add_argument("--color", type=int, default=4)
    ap.add_argument("--ss", type=int, default=3)
    ap.add_argument("--back", type=int, default=2, help="frames between the shown frame and the zcshot marker")
    ap.add_argument("--sigma-screen", type=float, help="bloom sigma as a fraction of image height (JK2MV r_bloomSigma)")
    ap.add_argument("--cross", action="store_true", help="include ZC's cross-plane discs (left out by default)")
    ap.add_argument("--background", help="r,g,b 0-255: also write refbg_<tag>.png over this color (e.g. r_clear's 255,1,126)")
    a = ap.parse_args()
    global CROSS, SIGMA_SCREEN
    CROSS = a.cross
    SIGMA_SCREEN = a.sigma_screen
    mesh = np.load(MESH)
    noise = Noise()
    color = zc.ZC_COLORS.get(JK2_COLORS[a.color]) or zc.ZC_COLORS["blue"]
    global BLOOM_GAIN
    gain = BLOOM_GAIN = FIT["bloom_gain"] if "bloom_gain" in FIT else calibrate_bloom(mesh, noise, color)
    frames = parse_log(a.log, a.back)
    out = Path(a.shots)
    for tag, frame in frames.items():
        img = render(frame, mesh, noise, color, a.ss)
        Image.fromarray(np.clip(np.round(img * 255), 0, 255).astype(np.uint8)).save(out / f"ref_{tag}.png")
        print(tag, "phi=%.1f" % frame["pose"]["phi"], "->", out / f"ref_{tag}.png")
        if a.background:
            bg = [int(x) / 255 for x in a.background.split(",")]
            img = render(frame, mesh, noise, color, a.ss, bg)
            Image.fromarray(np.clip(np.round(img * 255), 0, 255).astype(np.uint8)).save(out / f"refbg_{tag}.png")
    print("bloom gain", gain)


if __name__ == "__main__":
    main()
