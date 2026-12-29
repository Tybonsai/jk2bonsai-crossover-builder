"""The two files the saber baker reads from Zero Company, made from the player's own install.

    python tools/saber-zc/extract_blade.py             # writes .local/out/zc-port/saberfx/ where they are missing
    python tools/saber-zc/extract_blade.py --check     # reads them again and compares with what is there

  blade_mesh.npz             SM_FX_LightSaber_Blade_01: pos (n, 3) cm, uv (n, 4, 2), tris (t, 3)
  T_FX_Noise_Packed_07.npy   the noise its shaders sample, RGBA bytes

The mesh is small enough that Unreal cooks its buffers into the .uasset. They are found by what they say
of themselves (stride, count, stride, count, then the data), so nothing here depends on where they
are, and a game update that changes them stops here with a message.
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "zc-port"), str(HERE.parent / "zc-menu-theme")]
import jk2paths  # noqa: E402

OUT = jk2paths.out("zc-port") / "saberfx"
MESH, NOISE = "SM_FX_LightSaber_Blade_01", "T_FX_Noise_Packed_07"


def blade_mesh(data):
    """{pos, uv, tris} of the mesh's finest level (the first one its file holds)."""
    at = 0
    while True:                                             # FPositionVertexBuffer: 12, n, 12, n, n positions
        at = data.find(struct.pack("<i", 12), at)
        if at < 0:
            raise SystemExit(f"{MESH}: no vertex positions found: the game's file is not what this tool knows")
        _stride, n, size, count = struct.unpack_from("<4i", data.ljust(at + 16, b"\0"), at)
        if size == 12 and n == count and n > 100 and at + 16 + n * 12 <= len(data):
            break
        at += 1
    pos = np.frombuffer(data, "<f4", n * 3, at + 16).reshape(n, 3)
    at += 16 + n * 12
    # FStaticMeshVertexBuffer: tangents 8 bytes a vertex, then the texture coordinates as half floats
    tangents = data.find(struct.pack("<2i", 8, n), at)
    sets = 0
    if tangents >= 0:
        after = tangents + 8 + n * 8
        size, count = struct.unpack_from("<2i", data, after)
        sets = count // n if size == 4 and count % n == 0 else 0
    if sets != 4:
        raise SystemExit(f"{MESH}: expected four sets of texture coordinates, found {sets}: the game's file has changed")
    uv = np.frombuffer(data, "<f2", n * sets * 2, after + 8).reshape(n, sets, 2).astype(np.float64)
    at = after + 8 + n * sets * 4
    # FRawStaticIndexBuffer: 32 bit?, 1, byte count, the indices (vertex colours, if any, come before it)
    while True:
        at = data.find(struct.pack("<i", 1), at)
        if at < 0:
            raise SystemExit(f"{MESH}: no triangles found: the game's file is not what this tool knows")
        size = struct.unpack_from("<i", data.ljust(at + 8, b"\0"), at + 4)[0]
        if size >= 600 and size % 6 == 0 and at + 8 + size <= len(data):
            tris = np.frombuffer(data, "<u2", size // 2, at + 8).reshape(-1, 3).astype(np.int64)
            if tris.max() == n - 1 and tris.min() == 0:
                return {"pos": pos, "uv": uv, "tris": tris}
        at += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the files there are")
    args = ap.parse_args()
    mesh_file, noise_file = OUT / "blade_mesh.npz", OUT / f"{NOISE}.npy"
    if mesh_file.exists() and noise_file.exists() and not args.check:
        print("the blade's mesh and noise are there")
        return
    from zcp_common import Paks
    from zcp_textures import decode_texture
    paks = Paks()
    mesh = blade_mesh(paks.extract(MESH, OUT / "raw").read_bytes())
    noise, _info = decode_texture(paks.extract(NOISE, OUT / "raw"))
    if args.check:
        have = np.load(mesh_file)
        for key, value in mesh.items():
            print(f"{key}: {value.shape}, {'the same' if np.array_equal(have[key], value) else 'DIFFERS'}")
        print(f"noise: {noise.shape}, {'the same' if np.array_equal(np.load(noise_file), noise) else 'DIFFERS'}")
        return
    np.savez(mesh_file, **mesh)
    np.save(noise_file, noise)
    print(f"{mesh_file.name}: {len(mesh['pos'])} vertices, {len(mesh['tris'])} triangles; {noise_file.name}: {noise.shape}")


if __name__ == "__main__":
    main()
