"""Where the installed Zero Company's program has its Oodle decompressor (OodleLZ_Decompress).

    python tools/zc-menu-theme/find_oodle_symbol.py

The game is installed with its program's symbols (SWZeroCompany.pdb), which name the function; its
address differs with every version of the game. address() looks it up and keeps it in
.local/out/zc-port/oodle.json for the program it was found in (by the identity the program and its
symbols share), so a game update is looked up again by itself.

A PDB is an MSF file: a directory of streams made of blocks. Stream 1 has the identity (GUID, age),
stream 3 (DBI) names the stream of public symbols, whose S_PUB32 records give section and offset.
"""
import json
import mmap
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # tools/: jk2paths
import jk2paths  # noqa: E402

NEEDLE = b"OodleLZ_Decompress"
S_PUB32 = 0x110E


class Pdb:
    def __init__(self, path):
        self.file = open(path, "rb")
        self.mm = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        if not self.mm[:32].startswith(b"Microsoft C/C++ MSF 7.00"):
            raise SystemExit(f"{path}: not a symbol file (is the game still being installed?)")
        self.block, _free, _blocks, size, _unknown, map_at = struct.unpack_from("<6I", self.mm, 32)
        count = self._blocks_of(size)
        # the directory's block numbers fill the blocks from map_at on
        numbers = struct.unpack_from(f"<{count}I", self.mm, map_at * self.block)
        self.directory = b"".join(self.mm[n * self.block:(n + 1) * self.block] for n in numbers)[:size]
        streams, = struct.unpack_from("<I", self.directory, 0)
        self.sizes = [0 if s == 0xFFFFFFFF else s for s in struct.unpack_from(f"<{streams}I", self.directory, 4)]
        self.first, at = [], 4 + 4 * streams
        for s in self.sizes:
            self.first.append(at)
            at += 4 * self._blocks_of(s)

    def _blocks_of(self, size):
        return (size + self.block - 1) // self.block

    def stream(self, number):
        size = self.sizes[number]
        blocks = struct.unpack_from(f"<{self._blocks_of(size)}I", self.directory, self.first[number])
        return b"".join(self.mm[b * self.block:(b + 1) * self.block] for b in blocks)[:size]

    def guid(self):
        return self.stream(1)[12:28]

    def public(self, name):
        """[(section, offset)] of the public symbols with exactly this name."""
        symbols = self.stream(struct.unpack_from("<H", self.stream(3), 20)[0])
        hits, at = [], symbols.find(name + b"\0")
        while at >= 0:
            record = at - 14                                # u16 length, u16 kind, u32 flags, u32 offset, u16 section
            if record >= 0 and struct.unpack_from("<H", symbols, record + 2)[0] == S_PUB32:
                offset, section = struct.unpack_from("<IH", symbols, record + 8)
                hits.append((section, offset))
            at = symbols.find(name + b"\0", at + 1)
        return hits

    def close(self):
        self.mm.close()
        self.file.close()


def program(path):
    """(identity shared with the symbols as hex, [section addresses]) of a program."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if mm[:2] != b"MZ":
            raise SystemExit(f"{path}: not a program (is the game still being installed?)")
        pe, = struct.unpack_from("<I", mm, 0x3C)
        count, = struct.unpack_from("<H", mm, pe + 6)
        optional, = struct.unpack_from("<H", mm, pe + 20)
        table = pe + 24 + optional
        sections = [struct.unpack_from("<IIII", mm, table + 40 * i + 8) for i in range(count)]    # size, address, raw size, raw
        debug, size = struct.unpack_from("<II", mm, pe + 24 + 112 + 6 * 8)
        raw = next((debug - va + at for vsize, va, _rs, at in sections if va <= debug < va + vsize), None)
        for i in range(size // 28 if raw else 0):
            kind, length, _va, at = struct.unpack_from("<4I", mm, raw + 28 * i + 12)
            if kind == 2 and mm[at:at + 4] == b"RSDS":
                return mm[at + 4:at + 20].hex(), [va for _s, va, _rs, _at in sections]
    raise SystemExit(f"{path}: names no symbols")


def address(exe=None, pdb=None):
    """OodleLZ_Decompress's address relative to the program's start."""
    exe, pdb = exe or jk2paths.ZC_EXE, pdb or jk2paths.ZC_PDB
    identity, sections = program(exe)
    cache = jk2paths.out("zc-port") / "oodle.json"
    if cache.exists():
        kept = json.loads(cache.read_text())
        if kept["program"] == identity:
            return kept["address"]
    if not os.path.exists(pdb):
        raise SystemExit(f"{pdb} is missing: it says where the game's decompressor is. In Steam, "
                         "verify the integrity of Zero Company's files to get it back.")
    symbols = Pdb(pdb)
    try:
        if symbols.guid().hex() != identity:
            raise SystemExit(f"{pdb} belongs to another version of the game than {exe}. In Steam, "
                             "verify the integrity of Zero Company's files.")
        hits = sorted({h for h in symbols.public(NEEDLE) if 0 < h[0] <= len(sections)})
    finally:
        symbols.close()
    if len(hits) != 1:
        raise SystemExit(f"{pdb}: {len(hits)} symbols named {NEEDLE.decode()}: this version of the game is not supported yet")
    found = sections[hits[0][0] - 1] + hits[0][1]
    cache.write_text(json.dumps({"program": identity, "address": found}))
    return found


if __name__ == "__main__":
    print(f"{NEEDLE.decode()} at 0x{address():X} in {jk2paths.ZC_EXE}")
