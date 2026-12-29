"""Decode Zero Company UI textures (inline, non-virtual) to PNG, with bounds checks.

    python tools/zc-menu-theme/extract_ui_textures.py T_UI_Mouse T_UI_CommonButton_Long_BG ...
    python tools/zc-menu-theme/extract_ui_textures.py --out <dir> <asset> ...

Each argument is a bare asset name, a content path (Game/UI/...) or a /Game/... path, as
zcp_common.Paks.lookup accepts. Writes <out>/<asset>.png (default out:
.local/out/zc-menu-theme/ui_textures/) and prints format, size and mip count.

Layout (cooked UE5.6, this Zero Company build): after the "PF_<format>" FString come
FirstMip (i32), MipCount (i32), then per mip: bulk-data flags/size header, the mip payload,
and SizeX, SizeY, SizeZ (3 x i32). One-mip UI textures end with a 24-byte trailer after the
payload. This reader takes mip 0 only and checks that its trailing size triple matches the
texture size. Streamed (.ubulk) and virtual textures are rejected: use zcp_textures for those.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jk2paths  # noqa: E402  (.local: the tools' outputs, mods, deps and the game folder)
import argparse
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "zc-port"))
from zcp_common import Paks, header_size  # noqa: E402
from zcp_textures import BLOCK_BYTES, decode_blocks, parse  # noqa: E402

UNCOMPRESSED = {"PF_B8G8R8A8": 4, "PF_G8": 1}


def mip_bytes(fmt, w, h):
    if fmt in UNCOMPRESSED:
        return w * h * UNCOMPRESSED[fmt]
    if fmt not in BLOCK_BYTES:
        raise SystemExit(f"unsupported pixel format {fmt}")
    return ((w + 3) // 4) * ((h + 3) // 4) * BLOCK_BYTES[fmt]


def decode_inline(data):
    """Return (RGBA uint8 array, info) for mip 0 of an inline cooked texture."""
    info = parse(data)
    if info["virtual"]:
        raise SystemExit("virtual texture: use zcp_textures.decode_texture")
    at = data.find(b"PF_", header_size(data))
    start = data.index(b"\0", at) + 13      # FString NUL, FirstMip, MipCount, 5-byte bulk header
    w, h, fmt = info["width"], info["height"], info["format"]
    size = mip_bytes(fmt, w, h)
    if start + size + 12 > len(data):
        raise SystemExit(f"{fmt} {w}x{h}: payload runs past the package (streamed mip?)")
    if struct.unpack_from("<3i", data, start + size) != (w, h, 1):
        raise SystemExit(f"{fmt} {w}x{h}: mip 0 size triple not found after the payload")
    blob = data[start:start + size]
    if fmt == "PF_G8":
        g = np.frombuffer(blob, np.uint8).reshape(h, w)
        rgba = np.dstack([g, g, g, np.full_like(g, 255)])
    else:
        rgba = decode_blocks(fmt, blob, w, h)
    return rgba, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("assets", nargs="+")
    ap.add_argument("--out", type=Path, default=jk2paths.out("zc-menu-theme") / "ui_textures")
    args = ap.parse_args()
    paks = Paks()
    raw = args.out / "raw"
    for asset in args.assets:
        path = paks.extract(asset, raw)
        if path.with_suffix(".ubulk").exists():
            print(f"skip   {asset}: streamed (.ubulk); use zcp_textures.decode_texture")
            continue
        rgba, info = decode_inline(path.read_bytes())
        out = args.out / (path.stem + ".png")
        Image.fromarray(np.asarray(rgba, np.uint8)).save(out)
        alpha = np.asarray(rgba)[..., 3]
        print(f"ok     {path.stem}: {info['format']} {info['width']}x{info['height']} mips {info['mips']}"
              f" alpha {alpha.min()}..{alpha.max()} -> {out}")


if __name__ == "__main__":
    main()
