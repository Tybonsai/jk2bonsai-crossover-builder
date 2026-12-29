"""Battlefront II animation banks (Frostbite ANT "AssetBank" resources, type 51A3C853).

A bank is a run of GenericData sections (format from the bank's own bytes and marv7000's
AssetBankPlugin source):

  u32 BE packaging type, an optional header (u32 BE size) unless "GD." follows directly
  GD.STRM[bl]  stream header
  GD.REFL[bl]  the classes of this bank: per class its fields (name, offset, type, array or not)
  GD.DATA[bl]  one asset each: a header (hash, type, offset of its values), then its values laid
               out as its class says; arrays and strings are (capacity u32, size u32, offset i64)
               into the same section

Nothing is assumed about a class beyond what its REFL entry says, so every asset type reads.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jk2paths  # noqa: E402  (.local: the tools' outputs, mods, deps and the game folder)
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bf2_fs  # noqa: E402

BANK_TYPE = 0x51A3C853
SCALARS = {"Bool": "?", "UInt8": "B", "Int8": "b", "Int16": "h", "UInt16": "H", "Int32": "i", "UInt32": "I",
           "Int64": "q", "UInt64": "Q", "Float": "f", "Double": "d", "DataRef": "q"}


def sections(data):
    """[(kind, endian '<' or '>', start, size)] of a bank."""
    at = 4
    if data[at:at + 3] != b"GD.":
        at += struct.unpack_from(">I", data, at)[0]
    out = []
    while at + 16 <= len(data):
        kind = data[at:at + 7].decode("latin1")
        endian = ">" if data[at + 7:at + 8] == b"b" else "<"
        if not kind.startswith("GD."):
            raise ValueError(f"bank: no section at {at}: {data[at:at + 8]!r}")
        size, = struct.unpack_from(endian + "I", data, at + 8)
        out.append((kind, endian, at, size))
        at += 16 if kind == "GD.STRM" else size      # the stream header wraps the sections that follow
    return out


def read_refl(data, endian, start):
    """{type hash: {"name", "size", "align", "fields": [(name, offset, type name, type hash, array,
    element size, element align)]}} of a GD.REFL section."""
    base = start + 16
    count, = struct.unpack_from(endian + "q", data, base)
    offsets = struct.unpack_from(f"{endian}{count}q", data, base + 8)

    def layout(at):
        lo, hi, size, align, strings, _strings_len = struct.unpack_from(endian + "iiIIII", data, at)
        hash_, = struct.unpack_from(endian + "I", data, at + 28)
        fields, pos, wanted = [], at + 32, hi - lo + 1
        while len(fields) < wanted:
            _lh, esize, offset, name, n, flags, ealign, _rle, sub = struct.unpack_from(endian + "IIIIHHHhq", data, pos)
            pos += 32
            if esize == 0 or n == 0:
                wanted -= 1                     # an empty slot
                continue
            fields.append((name, offset, flags, sub, esize, ealign))
        pos += 1
        end = data.index(b"\0", pos)
        return {"name": data[pos:end].decode("latin1"), "size": size, "align": align, "hash": hash_,
                "strings": at + strings, "raw": fields}

    classes = {}
    for off in offsets:
        cl = layout(base + off)
        fields = []
        for name, offset, flags, sub, esize, ealign in cl["raw"]:
            end = data.index(b"\0", cl["strings"] + name)
            kind = layout(base + sub)
            fields.append((data[cl["strings"] + name:end].decode("latin1"), offset, kind["name"], kind["hash"],
                           bool(flags & 1), kind["size"], kind["align"]))
        classes[cl["hash"]] = {"name": cl["name"], "size": cl["size"], "align": cl["align"], "fields": fields}
    return classes


def pointer(data, endian, at):
    """A REF2/DAT2 pointer: relative to its own position, 60 bits signed (the top four are flags)."""
    value, = struct.unpack_from(endian + "Q", data, at)
    value &= (1 << 60) - 1
    if value >> 59:
        value -= 1 << 60
    return at + value


def read_ref2(data, endian, start):
    """GD.REF2 (Battlefront II): as GD.REFL, with self-relative pointers: "GD.REF2l", u32 size, u32
    class count, u32 0, a pointer per class; a class is the same 32-byte head and 32-byte fields."""
    count, = struct.unpack_from(endian + "I", data, start + 12)

    def layout(at):
        lo, hi, size, align, strings, _strings_len = struct.unpack_from(endian + "iiIIII", data, at)
        hash_, = struct.unpack_from(endian + "I", data, at + 28)
        fields, pos = [], at + 32
        for _ in range(max(hi - lo + 1, 0)):
            _lh, esize, offset, name, n, flags, ealign, _rle = struct.unpack_from(endian + "IIIIHHHh", data, pos)
            if esize and n:
                fields.append((name, offset, flags, pointer(data, endian, pos + 24), esize, ealign))
            pos += 32
        end = data.index(b"\0", at + strings + 1)
        return {"name": data[at + strings + 1:end].decode("latin1"), "size": size, "align": align, "hash": hash_,
                "strings": at + strings, "raw": fields}

    classes = {}
    for i in range(count):
        cl = layout(pointer(data, endian, start + 20 + 8 * i))
        fields = []
        for name, offset, flags, sub, esize, ealign in cl["raw"]:
            end = data.index(b"\0", cl["strings"] + name)
            kind = layout(sub)
            fields.append((data[cl["strings"] + name:end].decode("latin1"), offset, kind["name"], kind["hash"],
                           bool(flags & 1), kind["size"], kind["align"]))
        classes[cl["hash"]] = {"name": cl["name"], "size": cl["size"], "align": cl["align"], "fields": fields}
    return classes


class Bank:
    """A bank's assets, read on demand: bank.assets is [(endian, section start)], bank.kind(i) the
    class name of one, bank.read(i) its values."""
    def __init__(self, data):
        self.data = data
        self.classes, self.assets = {}, []
        self.v2 = False                         # GD.REF2 / GD.DAT2: self-relative pointers
        for kind, endian, start, _size in sections(data):
            if kind == "GD.REFL":
                self.classes = read_refl(data, endian, start)
            elif kind == "GD.REF2":
                self.classes, self.v2 = read_ref2(data, endian, start), True
            elif kind in ("GD.DATA", "GD.DAT2"):
                self.assets.append((endian, start))

    def header(self, endian, start):
        base = start + (12 if self.v2 else 16)
        _hash, _a, kind, _b, offset, _c = struct.unpack_from(endian + "QQQIHH", self.data, base)
        return kind & 0xFFFFFFFF, base, offset

    def kind(self, i):
        endian, start = self.assets[i]
        kind, _base, _offset = self.header(endian, start)
        return self.classes[kind]["name"] if kind in self.classes else f"{kind:08x}"

    def read(self, i):
        endian, start = self.assets[i]
        kind, base, offset = self.header(endian, start)
        values = self.values(endian, base, base + offset, kind)
        values["__class"] = self.classes[kind]["name"]
        # a class that extends another keeps the parent's values in a block of its own: __base
        at, seen = values.get("__base"), 0
        while at and seen < 8:
            _hash, _a, pk, _b, po, _c = struct.unpack_from(endian + "QQQIHH", self.data, at)
            pk &= 0xFFFFFFFF
            if pk not in self.classes:
                break
            parent = self.values(endian, base, at + po, pk)
            for k, v in parent.items():
                values.setdefault(k, v)
            at, seen = parent.get("__base"), seen + 1
        return values

    def values(self, endian, base, at, kind):
        data, out = self.data, {}
        for name, offset, tname, thash, array, esize, ealign in self.classes[kind]["fields"]:
            pos = at + offset
            if name == "__base":                # where the parent class's block is (0: none)
                raw, = struct.unpack_from(endian + "q", data, pos)
                out[name] = 0 if not raw else pointer(data, endian, pos) if self.v2 else base + raw
                continue
            if array or tname == "String":
                _cap, size, off = struct.unpack_from(endian + "IIq", data, pos)
                pos = pointer(data, endian, pos + 8) if self.v2 else base + off
            if tname == "String":
                out[name] = data[pos:pos + size].rstrip(b"\0").decode("latin1")
            elif tname == "Guid":
                out[name] = [data[pos + 16 * k:pos + 16 * k + 16] for k in range(size)] if array else data[pos:pos + 16]
            elif tname == "DataRef" and array:
                out[name] = [data[pos + 16 * k:pos + 16 * k + 16] for k in range(size)]
            elif tname in SCALARS:
                code = SCALARS[tname]
                out[name] = list(struct.unpack_from(f"{endian}{size}{code}", data, pos)) if array \
                    else struct.unpack_from(endian + code, data, pos)[0]
            elif thash in self.classes:
                if array:
                    step = esize + (-esize) % max(ealign, 1)
                    out[name] = [self.values(endian, base, pos + step * k, thash) for k in range(size)]
                else:
                    out[name] = self.values(endian, base, pos, thash)
            else:
                out[name] = None
        return out


def load_bank(fs, names, name):
    bundle, number, kind = names["res"][name]
    if kind != BANK_TYPE:
        raise ValueError(f"{name} is not an animation bank")
    cache = jk2paths.out("bf2-anim") / "banks" / (name.rsplit("/", 1)[-1] + ".bank")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(fs.bundle_entry(bundle, "res", number))
    return cache.read_bytes()


if __name__ == "__main__":
    import collections
    fs = bf2_fs.FileSystem()
    names = bf2_fs.index(fs)
    data = load_bank(fs, names, sys.argv[1])
    print(len(data), data[:64].hex(" "))
    secs = sections(data)
    print(collections.Counter(k for k, _e, _s, _n in secs), secs[:4])
    bank = Bank(data)
    print("classes", sorted(c["name"] for c in bank.classes.values()))
    print(collections.Counter(bank.kind(i) for i in range(len(bank.assets))).most_common(40))
