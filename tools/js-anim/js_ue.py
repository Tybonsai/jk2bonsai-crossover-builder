"""Read Star Wars Jedi: Survivor's (Unreal 4.27 IoStore) skeletons and animation sequences.

    python tools/js-anim/js_ue.py skeleton [<asset>]     # the hero's reference skeleton
    python tools/js-anim/js_ue.py clip <asset> ...        # frames, rate, tracks of clips

Packages (zen, 4.27 layout) start with FPackageSummary: Name, SourceName (FMappedName), PackageFlags,
CookedHeaderSize, NameMapNamesOffset, NameMapNamesSize, NameMapHashesOffset, NameMapHashesSize,
ImportMapOffset, ExportMapOffset, ExportBundlesOffset, GraphDataOffset, GraphDataSize. Each package
has its own name map (a batch: per name a 2-byte header, bit 7 of the first byte UTF-16, the rest
the length, then the characters; the count is the hashes' size / 8 - 1). The exports follow the
graph data; an export's data is at the header's end + (CookedSerialOffset - CookedHeaderSize).
Properties are tagged (versioned), unlike Zero Company's.

USkeleton keeps its FReferenceSkeleton after its properties: int32 N, N x (FName, int32 parent),
int32 N, N x FTransform as 10 floats (rotation xyzw, translation, scale). UAnimSequence keeps
its compressed data as Zero Company's does (track table, curve names, byte count, bulk flag, bytes,
codec names): ACL (the ACL plugin), decoded with zca_ue's reader.

Unreal space: centimetres, Z up, left handed. The hero faces +Y.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jk2paths  # noqa: E402  (.local: the tools' outputs, mods, deps and the game folder)
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "zc-anim"))
sys.path.insert(0, str(HERE.parent / "zc-port"))
sys.path.insert(0, str(HERE.parent))
import jsv_paks  # noqa: E402

HERO_SKELETON = "swgame/content/characters/hero/rig/skeleton/hero_rig_skeleton"
OUT = jk2paths.out("js-anim")
_paks = None


def paks():
    global _paks
    if _paks is None:
        _paks = jsv_paks.Paks()
    return _paks


class Package:
    def __init__(self, data):
        self.data = data
        (_n0, _n1, _s0, _s1, self.flags, self.cooked, names_at, names_size, hashes_at, hashes_size, imports_at,
         exports_at, bundles_at, graph_at, graph_size) = struct.unpack_from("<4I2I9i", data, 0)
        self.header = graph_at + graph_size
        count = hashes_size // 8 - 1
        self.names = []
        at = names_at
        for _ in range(count):
            wide = data[at] & 0x80
            length = ((data[at] & 0x7F) << 8) + data[at + 1]
            at += 2
            if wide:
                self.names.append(data[at:at + 2 * length].decode("utf-16le"))
                at += 2 * length
            else:
                self.names.append(data[at:at + length].decode("latin1"))
                at += length
        self.exports = []
        for e in range(exports_at, bundles_at, 72):
            off, size = struct.unpack_from("<QQ", data, e)
            ni, nn = struct.unpack_from("<II", data, e + 16)
            name = self.names[ni] + (f"_{nn - 1}" if nn else "")
            self.exports.append((name, self.header + off - self.cooked, size))

    def name(self, index, number=0):
        return self.names[index] + (f"_{number - 1}" if number else "")


class Skeleton:
    def __init__(self, names, parents, pose):
        self.names = list(names)
        self.parents = list(parents)
        self.pose = np.asarray(pose, np.float64)            # (N, 10): quat xyzw, translation, scale
        self.index = {n: i for i, n in enumerate(self.names)}

    def world(self, local=None):
        import zca_ue
        m = zca_ue.local_matrices(self.pose if local is None else local)
        out = np.empty_like(m)
        for i, p in enumerate(self.parents):
            out[..., i, :, :] = m[..., i, :, :] if p < 0 else out[..., p, :, :] @ m[..., i, :, :]
        return out


def parse_skeleton(pkg):
    data, names = pkg.data, pkg.names
    for q in range(pkg.header, len(data) - 16):
        n = struct.unpack_from("<i", data, q)[0]
        if not 20 <= n <= 4000 or q + 8 + 12 * n + 40 * n > len(data):
            continue
        rec = struct.unpack_from("<" + "IIi" * n, data, q + 4)
        idx, par = rec[0::3], rec[2::3]
        if par[0] != -1 or any(not -1 <= par[i] < i for i in range(1, n)) or any(i >= len(names) for i in idx):
            continue
        if struct.unpack_from("<i", data, q + 4 + 12 * n)[0] != n:
            continue
        pose = np.frombuffer(data, dtype="<f4", count=n * 10, offset=q + 8 + 12 * n).reshape(n, 10)
        if np.abs(np.linalg.norm(pose[:, :4], axis=1) - 1).max() > 1e-3:
            continue
        return Skeleton([pkg.name(i, nn) for i, nn in zip(idx, rec[1::3])], par, pose.astype(np.float64))
    raise SystemExit("reference skeleton not found in the package")


def load_skeleton(asset=HERO_SKELETON):
    cache = OUT / (asset.rsplit("/", 1)[-1] + ".skeleton.npz")
    if cache.exists():
        z = np.load(cache)
        return Skeleton(z["names"], z["parents"], z["pose"])
    sk = parse_skeleton(Package(paks().package(asset)))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, names=np.array(sk.names), parents=np.array(sk.parents), pose=sk.pose)
    return sk


class Clip:
    """A sequence's local transforms for every skeleton bone: local (F, N, 10) quat xyzw, translation,
    scale; fps; name; animated (bone indices with a track)."""

    def __init__(self, name, local, fps, animated, codec):
        self.name, self.local, self.fps, self.animated, self.codec = name, local, fps, animated, codec

    @property
    def frames(self):
        return len(self.local)


def _fstring(data, at):
    n = struct.unpack_from("<i", data, at)[0]
    if not 0 <= n < 512:
        raise ValueError("bad FString")
    return data[at + 4:at + 4 + n].split(b"\0")[0].decode("latin1"), at + 4 + n


def _stream(blob, max_bone):
    """(track table, byte stream, codec) of a sequence export: the track table (int32 N, N bone
    indices), curve names (int32 C, C FNames), int32 bytes, u32 bulk flag, the bytes, the codec name."""
    for p in range(0, len(blob) - 16):
        n = struct.unpack_from("<i", blob, p)[0]
        if not 2 <= n <= 1200 or p + 4 + 4 * n + 12 > len(blob):
            continue
        v = struct.unpack_from(f"<{n}i", blob, p + 4)
        if v[0] != 0 or len(set(v)) != n or min(v) < 0 or max(v) > max_bone:
            continue
        q = p + 4 + 4 * n
        curves = struct.unpack_from("<i", blob, q)[0]
        if not 0 <= curves <= 2000:
            continue
        q += 4 + 8 * curves
        for skip in (0, 4, 8):                      # (a raw data size before the byte count, in some versions)
            r = q + skip
            if r + 8 > len(blob):
                continue
            nbytes, bulk = struct.unpack_from("<iI", blob, r)
            if nbytes <= 0 or bulk not in (0, 1) or r + 8 + nbytes > len(blob):
                continue
            try:
                codec, _at = _fstring(blob, r + 8 + nbytes)
            except (ValueError, struct.error):
                continue
            if "Codec" in codec or "AnimCompress" in codec:
                return np.array(v), blob[r + 8:r + 8 + nbytes], codec
    raise SystemExit("compressed animation data not found")


def read_clip(asset, skeleton=None):
    import acl13
    skeleton = skeleton or load_skeleton()
    pkg = Package(paks().package(asset))
    stem = asset.rsplit("/", 1)[-1].lower()
    name, at, size = next(e for e in pkg.exports if e[0].lower() == stem)
    # (track indices can pass the reference skeleton's bones: virtual bones; those are left out)
    tracks, stream, codec = _stream(pkg.data[at:at + size], 4 * len(skeleton.names))
    k = stream.find(struct.pack("<I", acl13.TAG))
    if "ACL" not in codec or k != 8:
        raise SystemExit(f"{asset}: codec {codec}, not an ACL 1.3 clip")
    rot, trans, scale, rate = acl13.decode(stream)
    if rot.shape[1] != len(tracks):
        raise SystemExit(f"{asset}: {rot.shape[1]} ACL tracks, {len(tracks)} in the track table")
    local = np.repeat(skeleton.pose[None], len(rot), 0)
    real = tracks < len(skeleton.names)
    local[:, tracks[real], 0:4] = rot[:, real]
    local[:, tracks[real], 4:7] = trans[:, real]
    local[:, tracks[real], 7:10] = scale[:, real]
    return Clip(name, local, rate, sorted(int(t) for t in tracks[real]), "acl13")


def main():
    cmd = sys.argv[1]
    if cmd == "clip":
        sk = load_skeleton()
        for asset in sys.argv[2:]:
            clip = read_clip(asset, sk)
            w = sk.world(clip.local)
            q = clip.local[..., :4]
            feet = {s: w[:, sk.index[f"{s}_ankle"], :3, 3] for s in "lr"}
            print(f"{clip.name}: {clip.frames} frames at {clip.fps} fps, {len(clip.animated)} tracks; quaternion norms "
                  f"{np.abs(np.linalg.norm(q, axis=-1) - 1).max():.4f} from 1; hip height {w[:, 1, 2, 3].min():.1f}-{w[:, 1, 2, 3].max():.1f};"
                  f" origin travels {np.round(w[-1, 0, :3, 3] - w[0, 0, :3, 3], 1)} cm; left ankle y {feet['l'][:, 1].min():.1f}.."
                  f"{feet['l'][:, 1].max():.1f}, z {feet['l'][:, 2].min():.1f}..{feet['l'][:, 2].max():.1f}")
        return
    if cmd == "skeleton":
        sk = load_skeleton(sys.argv[2] if len(sys.argv) > 2 else HERO_SKELETON)
        w = sk.world()
        print(len(sk.names), "bones")
        for i, n in enumerate(sk.names):
            p = sk.parents[i]
            print(f"  {i:3d} {n:28s} parent {sk.names[p] if p >= 0 else '-':24s} at {np.round(w[i, :3, 3], 1)}")
    elif cmd == "peek":
        pkg = Package(paks().package(sys.argv[2]))
        print("names", len(pkg.names), "exports", pkg.exports)
        name, at, size = pkg.exports[-1] if len(sys.argv) < 4 else next(e for e in pkg.exports if e[0] == sys.argv[3])
        blob = pkg.data[at:at + size]
        k = blob.find(b"\x11\xac\x11\xac")
        print(name, "size", size, "ACL tag at", k, blob[max(0, k - 16):k + 32].hex(" ") if k >= 0 else "")


if __name__ == "__main__":
    main()
