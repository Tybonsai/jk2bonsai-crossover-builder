"""Read Zero Company (UE5.6) skeletons and animation sequences without type mappings.

    python tools/zc-anim/zca_ue.py skeleton                      # reference skeleton summary
    python tools/zc-anim/zca_ue.py clip A_1HPistol_Aim_Idle ...  # codec, frames, track bones
    python tools/zc-anim/zca_ue.py find "1hpistol.*fire"         # search animation assets

Skeleton (USkeleton, e.g. /Game/Game/Characters/Humanoid/_Rig/SKEL_Humanoid_01): the cooked
FReferenceSkeleton is found by shape: int32 N, N x (FName index u32, number u32, parent i32) with
bone 0 a root and every parent before its child, then int32 N and N x FTransform as 10 doubles
(rotation xyzw, translation, scale). 632 bones; indices above that in a clip are virtual bones.

Animation sequence (UAnimSequence), FCompressedAnimSequence layout in this build:
    i32 CompressedRawDataSize ... i32 T, T x i32 bone-tree index (track -> skeleton bone)
    i32 C, C x FName curve names (8 bytes each)
    i32 NumBytes, u32 bUseBulkDataForLoad (0 here), NumBytes of compressed bone data
    FString bone codec, FString curve codec, i32 curve bytes + data, then codec fields.
Two bone codecs occur:
  * AnimBoneCompressionCodec_ACL_0: an ACL v2.1 compressed_tracks buffer (tag 0xac11ac11, 30 Hz,
    sub-tracks equal to the bind pose are stripped). Decoded with CUE4Parse-Natives.dll
    (nReadACLData), which needs the reference pose for the stripped tracks.
  * AnimCompress_PerTrackCompression_3: Unreal's per-track codec. Codec fields are i32 frames,
    u8 key format, 3 x u8 formats, i32 stream size, i32 track offsets, i32 scale offsets,
    i32 strip size; the buffer is [track offsets][scale offsets][keys]. Decoded here.
Clips are returned as local (parent-relative) transforms per frame for every skeleton bone, in
Unreal space (cm, left handed, Z up, the character facing +Y); bones without a track keep their
reference pose.
"""
import argparse
import ctypes
import json
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "zc-port"))
import jk2paths  # noqa: E402
from zcp_common import Paks, build_index, header_size, names_of  # noqa: E402

OUT = jk2paths.out("zc-anim")
RAW = OUT / "raw"
SKELETON_ASSET = "/Game/Game/Characters/Humanoid/_Rig/SKEL_Humanoid_01"
ACL_TAG = b"\x11\xac\x11\xac"
DLL_CANDIDATES = [jk2paths.DEPS / "CUE4Parse-Natives" / "CUE4Parse-Natives.dll",
                  jk2paths.DEPS / "CUE4Parse" / "CUE4Parse" / "bin" / "Release" / "net10.0" / "CUE4Parse-Natives.dll"]
_paks = None


def paks():
    global _paks
    if _paks is None:
        _paks = Paks()
    return _paks


# ---------------------------------------------------------------- skeleton

class Skeleton:
    def __init__(self, names, parents, pose):
        self.names = list(names)
        self.parents = [int(p) for p in parents]
        self.pose = np.asarray(pose, dtype=np.float64)      # (N, 10): quat xyzw, translation, scale
        self.index = {n: i for i, n in enumerate(self.names)}

    def world(self, local=None):
        """World 4x4 matrices from local transforms ((N, 10) or (F, N, 10)); default: reference pose."""
        local = self.pose if local is None else np.asarray(local, dtype=np.float64)
        mats = local_matrices(local)
        out = np.empty_like(mats)
        for i, p in enumerate(self.parents):
            out[..., i, :, :] = mats[..., i, :, :] if p < 0 else out[..., p, :, :] @ mats[..., i, :, :]
        return out


def local_matrices(t):
    """(..., 10) quat xyzw + translation + scale -> (..., 4, 4)."""
    t = np.asarray(t, dtype=np.float64)
    x, y, z, w = (t[..., i] for i in range(4))
    m = np.zeros(t.shape[:-1] + (4, 4))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    m[..., :3, :3] *= t[..., None, 7:10]
    m[..., :3, 3] = t[..., 4:7]
    m[..., 3, 3] = 1
    return m


def parse_reference_skeleton(data):
    names = names_of(data)
    for q in range(header_size(data), len(data) - 16):
        n = struct.unpack_from("<i", data, q)[0]
        if not 20 <= n <= 4000 or q + 8 + 12 * n + 80 * n > len(data):
            continue
        rec = struct.unpack_from("<" + "IIi" * n, data, q + 4)
        idx, par = rec[0::3], rec[2::3]
        if par[0] != -1 or any(not -1 <= par[i] < i for i in range(1, n)) or any(i >= len(names) for i in idx):
            continue
        if struct.unpack_from("<i", data, q + 4 + 12 * n)[0] != n:
            continue
        pose = np.frombuffer(data, dtype="<f8", count=n * 10, offset=q + 8 + 12 * n).reshape(n, 10)
        norms = np.linalg.norm(pose[:, :4], axis=1)
        if np.abs(norms - 1).max() > 1e-3:
            continue
        return Skeleton([names[i] for i in idx], par, pose.copy())
    raise SystemExit("reference skeleton not found in the package")


def load_skeleton(asset=SKELETON_ASSET):
    cache = OUT / (asset.rsplit("/", 1)[-1] + ".skeleton.npz")
    if cache.exists():
        z = np.load(cache)
        return Skeleton(z["names"], z["parents"], z["pose"])
    sk = parse_reference_skeleton(paks().extract(asset, RAW).read_bytes())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, names=np.array(sk.names), parents=np.array(sk.parents), pose=sk.pose)
    return sk


# ---------------------------------------------------------------- clips

def _fstring(data, at):
    n = struct.unpack_from("<i", data, at)[0]
    if not 0 <= n < 512:
        raise ValueError("bad FString")
    return data[at + 4:at + 4 + n].split(b"\0")[0].decode("latin1"), at + 4 + n


def _find_stream(data, max_bone):
    """Locate the track table and the compressed byte stream; returns a dict of offsets."""
    for p in range(header_size(data), len(data) - 16):
        n = struct.unpack_from("<i", data, p)[0]
        if not 2 <= n <= 1200 or p + 4 + 4 * n + 12 > len(data):
            continue
        v = struct.unpack_from(f"<{n}i", data, p + 4)
        if v[0] != 0 or len(set(v)) != n or min(v) < 0 or max(v) > max_bone:
            continue
        q = p + 4 + 4 * n
        curves = struct.unpack_from("<i", data, q)[0]
        if not 0 <= curves <= 2000:
            continue
        q += 4 + 8 * curves
        if q + 8 > len(data):
            continue
        nbytes, bulk = struct.unpack_from("<iI", data, q)
        if nbytes <= 0 or bulk not in (0, 1) or q + 8 + nbytes > len(data):
            continue
        if bulk:
            raise SystemExit("clip keeps its bone data in bulk storage (not seen in this build; unsupported)")
        try:
            codec, at = _fstring(data, q + 8 + nbytes)
            _curve_codec, at = _fstring(data, at)
        except (ValueError, struct.error):
            continue
        if "Codec" not in codec and "AnimCompress" not in codec:
            continue
        curve_bytes = struct.unpack_from("<i", data, at)[0]
        return {"tracks": np.array(v, dtype=np.int32), "stream": q + 8, "size": nbytes, "codec": codec,
                "after": at + 4 + curve_bytes}
    raise SystemExit("compressed animation data not found (not an animation sequence?)")


_lib = None


def acl_library():
    global _lib
    if _lib is None:
        env = os.environ.get("ZC_ACL_DLL")
        # A CUE4Parse build without its ACL submodule produces a DLL with no ACL reader: skip those.
        for path in ([Path(env)] if env else []) + DLL_CANDIDATES:
            if path.exists():
                lib = ctypes.CDLL(str(path))
                if hasattr(lib, "nReadACLData"):
                    _lib = lib
                    break
        else:
            raise SystemExit("no CUE4Parse-Natives.dll built with ACL: run tools/asset-workflows/setup_deps.py "
                             "--natives <dll> (it checks the export and copies it into .local/deps/CUE4Parse-Natives) "
                             "or set ZC_ACL_DLL")
        _lib.nAllocate.restype = ctypes.c_void_p
        _lib.nAllocate.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
        _lib.nDeallocate.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        _lib.nCompressedTracks_IsValid.restype = ctypes.c_char_p
        _lib.nCompressedTracks_IsValid.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        _lib.nReadACLData.argtypes = [ctypes.c_void_p] * 4
    return _lib


def _decode_acl(buf, tracks, ref_pose):
    lib = acl_library()
    if buf[8:12] != ACL_TAG:
        raise SystemExit("ACL codec named, but the stream is not an ACL compressed_tracks buffer")
    num_tracks, num_samples, rate = struct.unpack_from("<IIf", buf, 16)
    if num_tracks != len(tracks):
        raise SystemExit(f"ACL track count {num_tracks} != track table {len(tracks)}")
    mem = lib.nAllocate(len(buf) + 64, 16)
    try:
        ctypes.memmove(mem, buf, len(buf))
        error = lib.nCompressedTracks_IsValid(mem, True)
        if error:
            raise SystemExit(f"invalid ACL buffer: {error.decode()}")
        count = max(len(ref_pose), int(tracks.max()) + 1)
        ref = np.zeros((count, 10), np.float32)
        ref[:, 3] = 1
        ref[:, 7:] = 1
        ref[:len(ref_pose)] = ref_pose
        out = np.zeros((num_tracks * num_samples, 10), np.float32)
        tmap = np.ascontiguousarray(tracks, dtype=np.int32)
        lib.nReadACLData(mem, ref.ctypes.data, tmap.ctypes.data, out.ctypes.data)
    finally:
        lib.nDeallocate(mem, len(buf) + 64)
    return out.reshape(num_tracks, num_samples, 10).transpose(1, 0, 2).astype(np.float64), float(rate)


class _Bytes:
    def __init__(self, data, at):
        self.d, self.at = data, at

    def take(self, fmt):
        v = struct.unpack_from(fmt, self.d, self.at)
        self.at += struct.calcsize(fmt)
        return v

    def align(self, base):
        self.at = base + ((self.at - base + 3) & ~3)


def _w(x, y, z):
    w2 = 1.0 - x * x - y * y - z * z
    return np.sqrt(w2) if w2 > 0 else 0.0


def _times(r, base, num_keys, num_frames):
    if num_keys <= 1:
        return None
    t = r.take(f"<{num_keys}{'B' if num_frames < 256 else 'H'}")
    r.align(base)
    return np.array(t, dtype=np.float64)


def _per_track_quats(r, base, num_frames):
    info = r.take("<I")[0]
    fmt, mask, n = info >> 28, (info >> 24) & 0xF, info & 0xFFFFFF
    mins, ranges = [0.0] * 3, [0.0] * 3
    if fmt == 3:
        for c in range(3):
            if mask & (1 << c):
                mins[c], ranges[c] = r.take("<2f")
    keys = np.zeros((n, 4))
    for k in range(n):
        if fmt in (0, 1):                                   # ACF_None / Float96NoW
            x, y, z = r.take("<3f")
        elif fmt == 2:                                      # Fixed48NoW, masked components
            x, y, z = ((r.take("<H")[0] - 32767) / 32767.0 if mask & (1 << c) else 0.0 for c in range(3))
        elif fmt in (3, 4):                                 # (Interval)Fixed32NoW 11/11/10
            p = r.take("<I")[0]
            x, y, z = ((p >> 21) - 1023) / 1023.0, (((p >> 10) & 0x7FF) - 1023) / 1023.0, ((p & 0x3FF) - 511) / 511.0
            if fmt == 3:
                x, y, z = x * ranges[0] + mins[0], y * ranges[1] + mins[1], z * ranges[2] + mins[2]
        elif fmt == 6:                                      # Identity
            keys[k] = (0, 0, 0, 1)
            continue
        else:
            raise SystemExit(f"per-track rotation format {fmt} is not supported")
        keys[k] = (x, y, z, _w(x, y, z))
    r.align(base)
    return keys, (_times(r, base, n, num_frames) if mask & 8 else None)


def _per_track_vectors(r, base, num_frames):
    info = r.take("<I")[0]
    fmt, mask, n = info >> 28, (info >> 24) & 0xF, info & 0xFFFFFF
    mins, ranges = [0.0] * 3, [0.0] * 3
    if fmt == 3:
        for c in range(3):
            if mask & (1 << c):
                mins[c], ranges[c] = r.take("<2f")
    keys = np.zeros((n, 3))
    for k in range(n):
        if fmt in (0, 1):
            keys[k] = [r.take("<f")[0] if mask & (1 << c) else 0.0 for c in range(3)] if mask & 7 else r.take("<3f")
        elif fmt == 3:
            p = r.take("<I")[0]
            keys[k] = (((p & 0x3FF) - 511) / 511.0 * ranges[0] + mins[0],
                       (((p >> 10) & 0x7FF) - 1023) / 1023.0 * ranges[1] + mins[1],
                       ((p >> 21) - 1023) / 1023.0 * ranges[2] + mins[2])
        elif fmt == 2:
            keys[k] = [(r.take("<H")[0] - 32767) / 255.0 if mask & (1 << c) else 0.0 for c in range(3)]
        elif fmt == 6:
            pass
        else:
            raise SystemExit(f"per-track vector format {fmt} is not supported")
    r.align(base)
    return keys, (_times(r, base, n, num_frames) if mask & 8 else None)


def _sample(keys, times, num_frames, quat=False):
    """Resample a key list onto every frame (uniform keys, or keys at the given frame indices)."""
    n = len(keys)
    if n == 1 or num_frames == 1:
        return np.repeat(keys[:1], num_frames, 0)
    frames = np.arange(num_frames, dtype=np.float64)
    pos = times if times is not None else np.linspace(0, num_frames - 1, n)
    hi = np.clip(np.searchsorted(pos, frames, side="right"), 1, n - 1)
    lo = hi - 1
    span = np.maximum(pos[hi] - pos[lo], 1e-9)
    a = np.clip((frames - pos[lo]) / span, 0, 1)[:, None]
    k0, k1 = keys[lo], keys[hi]
    if quat:
        k1 = np.where((np.sum(k0 * k1, axis=1) < 0)[:, None], -k1, k1)
    out = k0 * (1 - a) + k1 * a
    if quat:
        out /= np.linalg.norm(out, axis=1)[:, None]
    return out


def _decode_per_track(data, info):
    at = info["after"]
    num_frames, key_format, _tf, _rf, _sf = struct.unpack_from("<iBBBB", data, at)
    stream_size, num_offsets, num_scale, strip = struct.unpack_from("<4i", data, at + 8)
    if key_format != 2:
        raise SystemExit(f"key format {key_format} (not per-track) is not supported")
    tracks = info["tracks"]
    if num_offsets != 2 * len(tracks):
        raise SystemExit("per-track offset table does not match the track count")
    buf = info["stream"]
    offsets = struct.unpack_from(f"<{num_offsets}i", data, buf)
    scale_offsets = struct.unpack_from(f"<{num_scale}i", data, buf + 4 * num_offsets)
    base = buf + 4 * (num_offsets + num_scale)
    if base + stream_size != buf + info["size"]:
        raise SystemExit("per-track stream size does not add up")
    out = np.zeros((num_frames, len(tracks), 10))
    out[:, :, 3] = 1
    out[:, :, 7:] = 1
    for t in range(len(tracks)):
        if offsets[2 * t] != -1:
            keys, times = _per_track_vectors(_Bytes(data, base + offsets[2 * t]), base, num_frames)
            out[:, t, 4:7] = _sample(keys, times, num_frames)
        if offsets[2 * t + 1] != -1:
            keys, times = _per_track_quats(_Bytes(data, base + offsets[2 * t + 1]), base, num_frames)
            out[:, t, :4] = _sample(keys, times, num_frames, quat=True)
        if strip > 0 and num_scale and scale_offsets[t * strip] != -1:
            # Scale tracks here hold one key of raw (256, 256, 256): unit scale in an encoding that
            # is not the translation one. Scale is left at 1: some clips key it (weapon and prop bones),
            # which a Ghoul2 skeleton cannot use anyway.
            pass
    return out, 30.0


class Clip:
    """local: (frames, skeleton bones, 10) parent-relative transforms; animated: skeleton bone indices."""

    def __init__(self, name, local, rate, animated, codec):
        self.name, self.local, self.rate, self.animated, self.codec = name, local, rate, animated, codec

    @property
    def frames(self):
        return len(self.local)


def find_assets(pattern):
    rx = re.compile(pattern)
    return sorted(k for k, v in build_index().items() if ".uasset" in v and rx.search(k))


def read_clip(asset, skeleton=None):
    skeleton = skeleton or load_skeleton()
    path = paks().extract(asset, RAW)
    data = path.read_bytes()
    info = _find_stream(data, len(skeleton.names) + 64)
    tracks = info["tracks"]
    if "ACL" in info["codec"]:
        keys, rate = _decode_acl(data[info["stream"]:info["stream"] + info["size"]], tracks, skeleton.pose)
    elif "PerTrack" in info["codec"]:
        keys, rate = _decode_per_track(data, info)
    else:
        raise SystemExit(f"{path.stem}: bone codec {info['codec']} is not supported")
    local = np.repeat(skeleton.pose[None], len(keys), 0)
    real = tracks < len(skeleton.names)
    local[:, tracks[real]] = keys[:, real]
    return Clip(path.stem, local, rate, tracks[real], info["codec"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("skeleton", "clip", "find"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    if a.cmd == "find":
        for key in find_assets(a.args[0]):
            print(key)
        return
    sk = load_skeleton()
    if a.cmd == "skeleton":
        world = sk.world()
        print(f"{SKELETON_ASSET}: {len(sk.names)} bones")
        for name in ("root", "pelvis", "spine_04", "head", "hand_r", "foot_r"):
            print(f"  {name:10} parent {sk.names[sk.parents[sk.index[name]]] if sk.parents[sk.index[name]] >= 0 else '-':10}"
                  f" world {np.round(world[sk.index[name]][:3, 3], 2)}")
        return
    report = {}
    for asset in a.args:
        clip = read_clip(asset, sk)
        world = sk.world(clip.local[[0, clip.frames // 2, -1]])
        pelvis = world[:, sk.index["pelvis"], :3, 3]
        report[clip.name] = {"codec": clip.codec, "frames": clip.frames, "rate": clip.rate,
                             "seconds": round(clip.frames / clip.rate, 3), "tracks": len(clip.animated)}
        print(f"{clip.name}: {clip.codec}, {clip.frames} frames at {clip.rate:g} Hz, {len(clip.animated)} bone tracks,"
              f" pelvis {np.round(pelvis[0], 1)} -> {np.round(pelvis[-1], 1)}")
    if a.json:
        a.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
