"""Read Star Wars Jedi: Survivor's packages (Unreal Engine 4, IoStore containers, not encrypted).

    python tools/js-anim/jsv_paks.py index                 # build the file index (out/index.json)
    python tools/js-anim/jsv_paks.py find <regex>          # list matching package paths
    python tools/js-anim/jsv_paks.py extract <path> <dir>  # write one package's bytes

The containers (SwGame/Content/Paks/pakchunk*-WindowsNoEditor.utoc/.ucas) are IoStore version 2
(Unreal 4.26/4.27: a directory index, no partitions), flags Compressed | Indexed (0x09), no
encryption key. Blocks are Oodle compressed; the game's own oo2core_8_win64.dll decompresses them.
The table of contents is read with the Zero Company tools' parser (extract_menu_theme.parse_toc),
which takes the same layout. The legacy .pak files beside them hold what is not in a container.
"""
import ctypes
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "zc-menu-theme"))
sys.path.insert(0, str(HERE.parent))
from extract_menu_theme import parse_toc  # noqa: E402
import jk2paths  # noqa: E402

INSTALL = jk2paths.JS_INSTALL
PAKS = INSTALL / "SwGame" / "Content" / "Paks"
OODLE_DLL = INSTALL / "Engine" / "Binaries" / "ThirdParty" / "Oodle" / "Win64" / "oo2core_8_win64.dll"
OUT = jk2paths.out("js-anim")
INDEX = OUT / "index.json"
MOUNT = "../../../"


class Paks:
    """Lazy reader of the containers; files by lowercase path without extension -> {ext: (container, chunk)}."""

    def __init__(self):
        self.index = build_index()
        self.tocs = {}
        self._decompress = None

    @property
    def decompress(self):
        """The game's own Oodle, loaded only when a file is read from the game (not from the store)."""
        if self._decompress is None:
            self.dll = ctypes.WinDLL(str(OODLE_DLL))
            f = self.dll.OodleLZ_Decompress
            f.restype = ctypes.c_int64
            f.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64] + [ctypes.c_int] * 3 + \
                         [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int]
            self._decompress = f
        return self._decompress

    def toc(self, name):
        if name not in self.tocs:
            self.tocs[name] = parse_toc(str(PAKS / (name + ".utoc")))
        return self.tocs[name]

    def lookup(self, path):
        key = path.lower().lstrip("/")
        if key in self.index:
            return key, self.index[key]
        hits = [k for k in self.index if k.endswith("/" + key)]
        if len(hits) == 1:
            return hits[0], self.index[hits[0]]
        raise KeyError(f"{path}: {len(hits)} matches {hits[:5]}")

    def read(self, container, chunk):
        toc = self.toc(container)
        offset, length = toc["offsets"][chunk]
        size = toc["block_size"]
        out = bytearray()
        cursor, remaining = offset, length
        with open(PAKS / (container + ".ucas"), "rb") as f:
            while remaining:
                b_off, b_comp, b_raw = toc["blocks"][cursor // size]
                inner = cursor % size
                f.seek(b_off)
                comp = f.read(b_comp)
                if b_comp == b_raw:
                    plain = comp
                else:
                    buf = ctypes.create_string_buffer(b_raw)
                    got = self.decompress(comp, len(comp), buf, b_raw, 1, 0, 0, None, 0, None, None, None, 0, 3)
                    if got != b_raw:
                        raise RuntimeError(f"{container}: block at {b_off} decompressed to {got} of {b_raw}")
                    plain = buf.raw
                take = min(remaining, len(plain) - inner)
                out += plain[inner:inner + take]
                remaining -= take
                cursor += take
        return bytes(out)

    def package(self, path):
        """A package's bytes: from the store (.local/store/jedi-survivor), else from the game, kept there."""
        key, entry = self.lookup(path)
        return jk2paths.stored("jedi-survivor", key + ".uasset", lambda: self.read(*entry[".uasset"]))


def build_index():
    if INDEX.exists():
        return json.loads(INDEX.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    index = {}
    for name in sorted(os.listdir(PAKS)):
        if not name.endswith(".utoc") or name.startswith("global"):
            continue
        try:
            toc = parse_toc(str(PAKS / name))
        except SystemExit as error:
            print(f"  {name}: {error}")
            continue
        for path, chunk in toc["files"]:
            if path.startswith(MOUNT):
                path = path[len(MOUNT):]
            stem, ext = os.path.splitext(path)
            index.setdefault(stem.lower(), {})[ext.lower()] = [name[:-5], chunk]
    INDEX.write_text(json.dumps(index))
    return index


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "index":
        if INDEX.exists():
            INDEX.unlink()
        print(len(build_index()), "files")
    elif sys.argv[1] == "find":
        pat = re.compile(sys.argv[2], re.I)
        for k in sorted(build_index()):
            if pat.search(k):
                print(k)
    elif sys.argv[1] == "extract":
        p = Paks()
        data = p.package(sys.argv[2])
        dest = Path(sys.argv[3]) / (sys.argv[2].rsplit("/", 1)[-1] + ".uasset")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(dest, len(data))


if __name__ == "__main__":
    main()
