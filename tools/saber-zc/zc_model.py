"""Zero Company lightsaber blade model, decoded from M_FX_Lightsaber_01_Body/CrossPlane shaders.

Shared by the texture baker and the offline reference renderer. All formulas come from the
disassembled D3D12 shaders (see docs/zc-saber-smear.md); parameters are the cooked material and
material-instance values recovered with tools/zc-port/zcp_matparams.py.
"""
import numpy as np

# MI_FX_Lightsaber_01_Body overrides over M_FX_Lightsaber_01_Body defaults
INNER_GLOW = 3.0        # Inner Glow Strength
OUTER_GLOW = 0.4        # Outer Glow Strength
TIP_FALLOFF = 24.0      # Tip Glow Falloff
OPACITY = 0.45          # Opacity (parent default)
FRESNEL_EXP = 5.0       # Alpha Fresnel Exp (parent default)
SLICES = 48             # body cards between the front and back half-fins
FIN_ANGLES = (0.0, 36.0, -36.0, 72.0, -72.0)   # front half-fins, degrees from +X toward +Y
CROSS_HEIGHTS = (2.985 / 26.4, 3.608 / 26.4, 13.102 / 26.4, 22.595 / 26.4)  # tip=0 .. hilt=1 is v2
# Cross-plane alpha = saturate(1 - [0].x * r) ^ [0].y. The parameters are named Radius (0.3) and
# Exp (10); only [0].x = 10, [0].y = 0.3 gives a dot the size of the blade core (r < 0.1 card
# widths) rather than a square filling the quad, so that is the assignment used.
CROSS_SCALE = 10.0      # [0].x
CROSS_POWER = 0.3       # [0].y
CROSS_EXPONENT_IN = 0.1 # ExponentIn
SWIPE_WINDOW = 0.02     # BP Calculate And Set Swipe: angle * 0.02 / DeltaTime
SWIPE_MAX = 120.0       # preshader clamp(Swipe Angle, 0, 120)

# BladeOuterColor / BladeInnerColor from the gear blueprints (ZC has blue, green, red)
ZC_COLORS = {
    "blue": ((0.0, 0.109804, 1.0), (0.0, 0.286275, 1.0)),        # BP_FX_LightSaber_Base
    "green": ((0.0, 0.609375, 0.0), (0.185642, 0.651, 0.111932)),  # BP_LightSaber_Tel_Padawan
    "red": ((1.0, 0.0, 0.0), (1.0, 0.0, 0.04)),                  # BP_LightSaber_Enemy_Imperial_Trilla
}


def taper(v2):
    """Width profile along the blade (v2: 0 tip .. 1 hilt): tip falloff plus emitter flare."""
    s = np.clip(1.6 * v2 - 0.13, 0, 1)
    tip = 1 - (1 - s) ** TIP_FALLOFF
    flare = np.clip(np.clip(3.2 * v2 - 2.4, 0, 1) * (11.6 - 12.8 * v2), 0, 1)
    return tip + flare


def glow_mask(d, v2, m=1.0, ndotv=1.0):
    """G: max of core, glow and halo terms; d is distance from the capsule axis in card widths."""
    L = taper(v2)
    core = np.clip(1.002 * (1 - d / np.maximum(0.095 * L, 1e-5)), 0, 1) ** 2
    glow = 2 * np.clip(1 - d / np.maximum(0.15 * (0.6 + 0.4 * L), 1e-5), 0, 1) ** 5
    halo = 0.96 * ndotv * 0.01 * np.clip(1 - d / 0.32, 0, 1) ** 1.3
    return np.maximum(np.maximum(m * core, m * glow), halo)


def body_alpha(G, v2, sheath=1.0):
    return np.clip(G * np.clip(8 * v2 - (1 - sheath) * 10, 0, 1) * OPACITY, 0, 1)


def body_color(G, outer, inner):
    """HDR emissive: lerp(Outer*OuterGlow, Inner*InnerGlow, G) (G extrapolates past 1)."""
    o = np.asarray(outer) * OUTER_GLOW
    i = np.asarray(inner) * INNER_GLOW
    return o + (i - o) * np.asarray(G)[..., None]


def fresnel_fade(ndotv):
    f = np.maximum(np.abs(1 - np.maximum(0, np.abs(ndotv))), 1e-4)
    return 0.996 * (1 - f ** FRESNEL_EXP)


def aces(x):
    x = np.maximum(x, 0)
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def to_srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055)


def from_srgb(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


# Unreal Engine filmic tonemapper (TonemapCommon.ush FilmToneMap, default film settings).
# The RRT glow, red modifier and blue correction are omitted; they barely touch a saber core.
SRGB_2_AP1 = np.array([[0.61319, 0.33951, 0.04737], [0.07021, 0.91634, 0.01345], [0.02062, 0.10957, 0.86961]])
AP1_2_SRGB = np.linalg.inv(SRGB_2_AP1)
AP1_RGB2Y = np.array([0.2722287168, 0.6740817658, 0.0536895174])
FILM_SLOPE, FILM_TOE, FILM_SHOULDER, FILM_BLACK, FILM_WHITE = 0.88, 0.55, 0.26, 0.0, 0.04


def _film_curve(x):
    toe_scale = 1 + FILM_BLACK - FILM_TOE
    shoulder_scale = 1 + FILM_WHITE - FILM_SHOULDER
    in_match = out_match = 0.18
    bt = (out_match + FILM_BLACK) / toe_scale - 1
    toe_match = np.log10(in_match) - 0.5 * np.log((1 + bt) / (1 - bt)) * (toe_scale / FILM_SLOPE)
    straight_match = (1 - FILM_TOE) / FILM_SLOPE - toe_match
    shoulder_match = FILM_SHOULDER / FILM_SLOPE - straight_match
    log_c = np.log10(np.maximum(x, 1e-10))
    straight = FILM_SLOPE * (log_c + straight_match)
    toe = -FILM_BLACK + (2 * toe_scale) / (1 + np.exp((-2 * FILM_SLOPE / toe_scale) * (log_c - toe_match)))
    shoulder = (1 + FILM_WHITE) - (2 * shoulder_scale) / (1 + np.exp((2 * FILM_SLOPE / shoulder_scale) * (log_c - shoulder_match)))
    toe = np.where(log_c < toe_match, toe, straight)
    shoulder = np.where(log_c > shoulder_match, shoulder, straight)
    t = np.clip((log_c - toe_match) / (shoulder_match - toe_match), 0, 1)
    # UE flips the blend when the shoulder starts below the toe, which the default film settings
    # do (shoulder match -0.61 < toe match -0.39). Without this everything under ~0.4 is crushed.
    t = 1 - t if shoulder_match < toe_match else t
    t = (3 - 2 * t) * t * t
    return toe + (shoulder - toe) * t


def ue_filmic(linear_srgb):
    """Linear scene color (sRGB primaries) -> display sRGB, like UE's default tonemapper."""
    c = np.asarray(linear_srgb, float)
    ap1 = np.maximum(c @ SRGB_2_AP1.T, 0)
    y = ap1 @ AP1_RGB2Y
    ap1 = y[..., None] + (ap1 - y[..., None]) * 0.96         # pre desaturate
    tone = _film_curve(ap1)
    y = tone @ AP1_RGB2Y
    tone = y[..., None] + (tone - y[..., None]) * 0.93       # post desaturate
    return to_srgb(np.clip(np.maximum(tone @ AP1_2_SRGB.T, 0), 0, 1))


def ue_filmic_inverse(display):
    """Scene color whose tonemapped value is `display` (one color, bounded least squares)."""
    from scipy.optimize import least_squares
    target = np.asarray(display, float)
    r = least_squares(lambda x: ue_filmic(x) - target, from_srgb(np.clip(target, 0.01, 0.99)),
                      bounds=(1e-5, 50.0))
    return r.x
