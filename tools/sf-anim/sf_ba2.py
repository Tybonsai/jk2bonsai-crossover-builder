"""Read Starfield's BA2 archives (general archives, "BTDX" / "GNRL").

    python tools/sf-anim/sf_ba2.py list <archive> [<regex>]     # file names (in Data/)
    python tools/sf-anim/sf_ba2.py extract <archive> <name> <dir>

Header: "BTDX", version (Starfield: 2 or 3), type "GNRL", file count, name table offset (u64);
version 2 and 3 add two u32 (unknown, 1), version 3 a compression method (0 zlib, 3 LZ4 block).
Each file record (36 bytes): name hash, extension (4 chars), directory hash, flags, data offset
(u64), packed size (0: stored), unpacked size, a 0xBAADF00D sentinel. The name table: per file a
u16 length and the path.
"""
import re
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jk2paths  # noqa: E402

DATA = jk2paths.SF_DATA


class Archive:
    """An archive's files. read() keeps each file it reads in .local/store/starfield/<archive>/ and
    reads it from there afterwards: the archive itself is opened only for what is not there yet."""

    def __init__(self, path):
        self.path = Path(path)
        self._files = None

    @property
    def files(self):
        if self._files is None:
            self._load()
        return self._files

    def _load(self):
        with open(self.path, "rb") as f:
            head = f.read(36)
            magic, version, kind, count, names_at = struct.unpack_from("<4sI4sIQ", head, 0)
            if magic != b"BTDX" or kind != b"GNRL":
                raise ValueError(f"{path}: {magic} {kind}: not a general BA2")
            at = 24
            self.method = 0
            if version >= 2:
                at += 8
            if version == 3:
                self.method = struct.unpack_from("<I", head, 32)[0]
                at += 4
            f.seek(at)
            recs = f.read(36 * count)
            f.seek(names_at)
            names = f.read()
        self._files = {}
        p = 0
        for i in range(count):
            n = struct.unpack_from("<H", names, p)[0]
            name = names[p + 2:p + 2 + n].decode("latin1").replace("\\", "/")
            p += 2 + n
            _h, _ext, _d, _flags, off, packed, size, _s = struct.unpack_from("<I4sIIQIII", recs, 36 * i)
            self._files[name.lower()] = (name, off, packed, size)

    def read(self, name):
        return jk2paths.stored("starfield", f"{self.path.name}/{name.lower()}", lambda: self._read(name))

    def _read(self, name):
        real, off, packed, size = self.files[name.lower()]
        with open(self.path, "rb") as f:
            f.seek(off)
            data = f.read(packed or size)
        if not packed:
            return data
        if self.method == 3:
            import lz4.block
            return lz4.block.decompress(data, uncompressed_size=size)
        return zlib.decompress(data)


def main():
    cmd, archive = sys.argv[1], sys.argv[2]
    a = Archive(DATA / archive if not Path(archive).exists() else archive)
    if cmd == "list":
        pat = re.compile(sys.argv[3], re.I) if len(sys.argv) > 3 else None
        for k, (name, _o, packed, size) in sorted(a.files.items()):
            if not pat or pat.search(k):
                print(name, size)
    elif cmd == "extract":
        dest = Path(sys.argv[4])
        dest.mkdir(parents=True, exist_ok=True)
        data = a.read(sys.argv[3])
        out = dest / sys.argv[3].replace("\\", "/").rsplit("/", 1)[-1]
        out.write_bytes(data)
        print(out, len(data))


if __name__ == "__main__":
    main()
