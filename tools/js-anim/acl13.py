"""Decode an ACL 1.3 compressed clip (the ACL plugin 1.x in Unreal 4: tag 0xac10ac10, version 5).

    decode(buffer) -> (rotations (F, B, 4) xyzw, translations (F, B, 3), scales (F, B, 3), sample rate)

Written from ACL 1.1's uniformly sampled decoder (AnimeStudio's copy, decompress_data.h,
vector4_packing.h) and checked against Jedi: Survivor's buffers, whose 1.3 layout differs in:
  * the clip header: num_bones u16, num_segments u16, rotation/translation/scale formats u8,
    clip/segment range reduction flags u8, has_scale u8, default_scale u8, pad u8, num_samples u32,
    sample_rate float (1.1: u32), then u16 offsets from the clip header: segment start indices
    (0xffff: one segment), segment headers, default tracks bitset, constant tracks bitset,
    constant track data, clip range data;
  * the segment header: animated pose bit size u32, then u32 offsets (from the clip header) of the
    format per track data, the segment range data (0xffffffff: none) and the track data; its number
    of samples is the clip's when there is one segment, else from the start indices.
Only the variable formats are handled (rotations: quaternion without w, translations and scales:
vector3, each N bits a component, N from the per track bit rate); they are what the plugin's
default settings produce. Tracks go per bone: rotation, translation, scale. A track is default
(identity, zero, the default scale), constant (one full precision value in the constant data) or
animated (a bit rate per segment; samples bit-packed big-endian, normalised to [0, 1], then
mapped by the segment range and the clip range; bit rate 0 a constant in the segment range data,
the highest 32-bit floats that skip both ranges).
"""
import struct

import numpy as np

TAG = 0xAC10AC10
BIT_RATE_BITS = (0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 32)
RAW = len(BIT_RATE_BITS) - 1
QUAT_DROP_W_VARIABLE, VECTOR3_VARIABLE = 4, 3
RR_ROTATIONS, RR_TRANSLATIONS, RR_SCALES = 1, 2, 4


def _bit(bitset, index):
    return (bitset[index // 32] >> (31 - index % 32)) & 1


class _Bits:
    """A big-endian bit stream."""

    def __init__(self, data):
        self.value = int.from_bytes(data, "big")
        self.size = 8 * len(data)

    def read(self, offset, n):
        return (self.value >> (self.size - offset - n)) & ((1 << n) - 1)


def decode(buf):
    size, _hash, tag, version, algorithm = struct.unpack_from("<IIIHB", buf, 0)
    if tag != TAG:
        raise ValueError("not an ACL compressed clip")
    if version != 5 or algorithm != 0:
        raise ValueError(f"ACL compressed clip version {version} algorithm {algorithm}: only 1.3 uniformly sampled (5, 0)")
    h = 16
    (bones, segments, rot_fmt, trans_fmt, scale_fmt, clip_rr, seg_rr, has_scale, default_scale, _pad,
     samples, rate) = struct.unpack_from("<HHBBBBBBBBIf", buf, h)
    starts_off, seg_off, default_off, constant_off, const_data_off, range_off = struct.unpack_from("<6H", buf, h + 20)
    if rot_fmt != QUAT_DROP_W_VARIABLE or trans_fmt != VECTOR3_VARIABLE or (has_scale and scale_fmt != VECTOR3_VARIABLE):
        raise ValueError(f"formats {rot_fmt} {trans_fmt} {scale_fmt}: only the variable ones are handled")
    per_bone = 3 if has_scale else 2
    tracks = bones * per_bone
    words = (tracks + 31) // 32
    default = struct.unpack_from(f"<{words}I", buf, h + default_off)
    constant = struct.unpack_from(f"<{words}I", buf, h + constant_off)
    if segments == 1:
        seg_samples = [samples]
    else:
        starts = list(struct.unpack_from(f"<{segments}I", buf, h + starts_off)) + [samples]   # (each segment's first sample)
        seg_samples = [starts[i + 1] - starts[i] for i in range(segments)]
    seg_headers = [struct.unpack_from("<4I", buf, h + seg_off + 16 * i) for i in range(segments)]

    rot = np.zeros((samples, bones, 4))
    rot[..., 3] = 1.0
    trans = np.zeros((samples, bones, 3))
    scale = np.full((samples, bones, 3), 1.0 if default_scale else 0.0)

    # the constant and default tracks, and which tracks are animated (in order)
    animated = []                                   # (bone, kind 0 rot / 1 trans / 2 scale)
    const_at = h + const_data_off
    for bone in range(bones):
        for kind in range(per_bone):
            t = bone * per_bone + kind
            if _bit(default, t):
                continue
            if _bit(constant, t):
                v = struct.unpack_from("<3f", buf, const_at)
                const_at += 12
                if kind == 0:
                    w = np.sqrt(max(0.0, 1.0 - v[0] * v[0] - v[1] * v[1] - v[2] * v[2]))
                    rot[:, bone] = (v[0], v[1], v[2], w)
                elif kind == 1:
                    trans[:, bone] = v
                else:
                    scale[:, bone] = v
                continue
            animated.append((bone, kind))
    # the clip ranges: (min, extent) as 3 + 3 floats per animated track whose kind is range reduced
    flags = (RR_ROTATIONS, RR_TRANSLATIONS, RR_SCALES)
    clip_range = {}
    at = h + range_off
    for n, (bone, kind) in enumerate(animated):
        if clip_rr & flags[kind]:
            clip_range[n] = (np.array(struct.unpack_from("<3f", buf, at)), np.array(struct.unpack_from("<3f", buf, at + 12)))
            at += 24
    # the segments
    first = 0
    for s, (pose_bits, fmt_off, srange_off, data_off) in enumerate(seg_headers):
        count = seg_samples[s]
        rates = buf[h + fmt_off:h + fmt_off + len(animated)]
        seg_range = {}
        if srange_off != 0xFFFFFFFF:
            at = h + srange_off
            for n, (bone, kind) in enumerate(animated):
                if seg_rr & flags[kind] or rates[n] == 0:
                    raw = buf[at:at + 6]
                    seg_range[n] = raw
                    at += 6
        data = buf[h + data_off:h + data_off + (pose_bits * count + 7) // 8 + 8]
        bits = _Bits(data)
        for f in range(count):
            offset = f * pose_bits
            for n, (bone, kind) in enumerate(animated):
                rate_i = rates[n]
                nb = BIT_RATE_BITS[rate_i]
                if rate_i == 0:                     # constant in this segment: 3 x 16 bits in its range data
                    v = np.array(struct.unpack_from("<3H", seg_range[n], 0), float) / 65535.0
                    use_seg, use_clip = False, True
                elif rate_i == RAW:
                    v = np.array([struct.unpack("<f", struct.pack("<I", bits.read(offset + 32 * k, 32)))[0] for k in range(3)])
                    use_seg = use_clip = False
                else:
                    v = np.array([bits.read(offset + nb * k, nb) for k in range(3)], float) / float((1 << nb) - 1)
                    use_seg, use_clip = True, True
                offset += 3 * nb
                if use_seg and n in seg_range and seg_rr & flags[kind]:
                    raw = seg_range[n]
                    lo = np.frombuffer(raw[:3], np.uint8).astype(float) / 255.0
                    ext = np.frombuffer(raw[3:6], np.uint8).astype(float) / 255.0
                    v = v * ext + lo
                if use_clip and n in clip_range:
                    lo, ext = clip_range[n]
                    v = v * ext + lo
                elif rate_i != RAW and not (clip_rr & flags[kind]):
                    v = v * 2.0 - 1.0               # (signed, without clip range reduction)
                if kind == 0:
                    w = np.sqrt(max(0.0, 1.0 - float(v @ v)))
                    rot[first + f, bone] = (v[0], v[1], v[2], w)
                elif kind == 1:
                    trans[first + f, bone] = v
                else:
                    scale[first + f, bone] = v
        first += count
    return rot, trans, scale, float(rate)
