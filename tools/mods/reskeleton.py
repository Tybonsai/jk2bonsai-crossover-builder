"""Point the models in a package at the Zero Company skeleton under its own name.

    python tools/mods/reskeleton.py <in.pk3> <out.pk3>

A Ghoul2 model names its skeleton file in its header (mdxmHeader_t.animName, 64 bytes at offset 72).
The Zero Company models and the creator's parts were built for the hybrid skeleton when it was
installed as the stock models/players/_humanoid/_humanoid.gla. The hybrid itself is unchanged, so
this copies a package and renames the skeleton in every header that names the stock one, to
models/players/_humanoid/_zchumanoid (tools/mods/build_skeletons.py character). Everything else is
copied as it is. Future builds name it directly (build_zc_model.GLA_NAME).
"""
import sys
import zipfile
from pathlib import Path

OLD = b"models/players/_humanoid/_humanoid"
NEW = b"models/players/_humanoid/_zchumanoid"


def reskeleton(src, dst):
    changed = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info)
            if info.filename.lower().endswith(".glm") and data[:4] == b"2LGM":
                name = data[72:136].split(b"\0")[0]
                if name.lower() == OLD.lower():
                    data = data[:72] + NEW.ljust(64, b"\0") + data[136:]
                    changed += 1
                elif name.lower() != NEW.lower():
                    print(f"  {info.filename}: names {name.decode('latin1')}, left as it is")
            out = zipfile.ZipInfo(info.filename, info.date_time)
            out.compress_type, out.external_attr = info.compress_type, info.external_attr
            zout.writestr(out, data)
    print(f"{dst.name}: {changed} models now use {NEW.decode()}")
    return changed


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    reskeleton(Path(sys.argv[1]), Path(sys.argv[2]))
