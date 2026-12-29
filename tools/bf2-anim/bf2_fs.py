"""Star Wars Battlefront II (2017, Frostbite) file system: layout.toc, the manifest, bundles, cas data.

Read-only. Format from the game's files and from FrostyToolsuite's source (FileSystem.cs: the
manifest layout Battlefront II uses instead of per-superbundle toc files):

  Data/layout.toc      556 bytes of signature (magic 00 D1 CE 01), then a DbObject: superBundles,
                       installManifest.installChunks (the catalogs: win32/<name>/cas_NN.cas), manifest
                       {file, offset, size}: where the manifest is.
  manifest             u32 files, bundles, chunks; files (i32 ref, u32 offset, i64 size); bundles (i32
                       name hash, i32 first file, i32 count, 2 x i32); chunks (guid, i32 file).
                       A file ref is ((catalog + 1) << 12) | patch 0x100 | (cas number - 1).
  bundle               its first file is the bundle's table (binary superbundle format, big endian),
                       the following files are its payload in table order.
"""
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import jk2paths  # noqa: E402



def install():
    path = jk2paths.BF2_INSTALL
    if not (path / "Data" / "layout.toc").exists():
        raise SystemExit(f"Battlefront II not found at {path} (Data/layout.toc)")
    return path


class Reader:
    def __init__(self, data, pos=0):
        self.data, self.pos = data, pos

    def take(self, fmt):
        size = struct.calcsize(fmt)
        values = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return values if len(values) > 1 else values[0]

    def bytes(self, n):
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def leb(self):
        value = shift = 0
        while True:
            b = self.data[self.pos]
            self.pos += 1
            value |= (b & 0x7F) << shift
            if not b & 0x80:
                return value
            shift += 7

    def cstring(self):
        end = self.data.index(b"\0", self.pos)
        out = self.data[self.pos:end].decode("latin1")
        self.pos = end + 1
        return out


def read_db(r):
    """One DbObject entry's value at r (its type byte already read is passed by the caller)."""
    def value(kind):
        if kind == 0x01:                        # list
            size = r.leb()
            end, out = r.pos + size, []
            while r.pos < end:
                t = r.take("B")
                if t == 0:
                    break
                out.append(value(t & 0x1F))
            r.pos = end
            return out
        if kind == 0x02:                        # object
            size = r.leb()
            end, out = r.pos + size, {}
            while r.pos < end:
                t = r.take("B")
                if t == 0:
                    break
                name = r.cstring()
                out[name] = value(t & 0x1F)
            r.pos = end
            return out
        if kind == 0x06:
            return bool(r.take("B"))
        if kind == 0x07:
            return r.bytes(r.leb()).rstrip(b"\0").decode("latin1")
        if kind == 0x08:
            return r.take("<i")
        if kind == 0x09:
            return r.take("<q")
        if kind == 0x0B:
            return r.take("<f")
        if kind == 0x0C:
            return r.take("<d")
        if kind == 0x0F:
            return r.bytes(16)
        if kind == 0x10:
            return r.bytes(20)
        if kind in (0x02 | 0x10, 0x13):
            return r.bytes(r.leb())
        raise ValueError(f"DbObject type {kind:#x} at {r.pos}")
    t = r.take("B")
    return value(t & 0x1F)


def read_toc(path):
    data = path.read_bytes()
    if data[:3] == b"\x00\xd1\xce":
        data = data[556:]
    return read_db(Reader(data))


class FileSystem:
    def __init__(self, root=None):
        self.root = Path(root) if root else install()
        self.layout = read_toc(self.root / "Data" / "layout.toc")
        patch = self.root / "Patch" / "layout.toc"
        self.patch_layout = read_toc(patch) if patch.exists() else None
        layout = self.patch_layout or self.layout
        # (a catalog without cas.cat, "installation/default" here, is not counted: file refs skip it)
        self.catalogs = ["Win32/" + c["name"] for c in layout["installManifest"]["installChunks"]
                         if not c.get("testDLC") and ((self.root / "Data" / "Win32" / c["name"] / "cas.cat").exists()
                                                      or (self.root / "Patch" / "Win32" / c["name"] / "cas.cat").exists())]
        m = layout["manifest"]
        with open(self.cas_path(m["file"]), "rb") as f:
            f.seek(m["offset"])
            data = f.read(m["size"])
        r = Reader(data)
        nfiles, nbundles, nchunks = r.take("<3I")
        self.files = [r.take("<iIq") for _ in range(nfiles)]
        self.bundles = [r.take("<5i") for _ in range(nbundles)]
        self.chunks = {}
        for _ in range(nchunks):
            guid = r.bytes(16)
            self.chunks[guid] = self.files[r.take("<i")]
        self._handles = {}

    def cas_path(self, ref):
        catalog, patch, cas = (ref >> 12) - 1, bool(ref & 0x100), (ref & 0xFF) + 1
        return self.root / ("Patch" if patch else "Data") / self.catalogs[catalog] / f"cas_{cas:02d}.cas"

    def read(self, ref, offset, size):
        f = self._handles.get(ref)
        if f is None:
            f = self._handles[ref] = open(self.cas_path(ref), "rb")
        f.seek(offset)
        return f.read(size)


    # ---------------------------------------------------------------- bundles

    def bundle_table(self, index):
        """A bundle's table: {"ebx": [(name, size)], "res": [(name, size, type, meta, rid)],
        "chunks": [(guid, logical offset, logical size)]}, sizes uncompressed, in payload order.
        Big endian: u32 size, magic 9D798ED5, counts (total, ebx, res, chunks), offsets of the strings
        and the chunk meta (from byte 4), meta size; a SHA-1 per entry; the entries; the strings."""
        _hash, first, _count, _a, _b = self.bundles[index]
        ref, offset, size = self.files[first]
        data = self.read(ref, offset, size)
        r = Reader(data, 4)
        magic, total, n_ebx, n_res, n_chunks, strings, _meta, _meta_size = r.take(">8I")
        if magic != 0x9D798ED5:
            raise ValueError(f"bundle {index}: magic {magic:#x}")
        r.pos += 20 * total
        strings += 4

        def name(at):
            end = data.index(b"\0", strings + at)
            return data[strings + at:end].decode("latin1")
        ebx = [r.take(">II") for _ in range(n_ebx)]
        res = [r.take(">II") for _ in range(n_res)]
        types = [r.take(">I") for _ in range(n_res)]
        metas = [r.bytes(16) for _ in range(n_res)]
        rids = [r.take(">Q") for _ in range(n_res)]
        chunks = [(r.bytes(16),) + r.take(">II") for _ in range(n_chunks)]
        return {"ebx": [(name(a), s) for a, s in ebx],
                "res": [(name(a), s, t, m, rid) for (a, s), t, m, rid in zip(res, types, metas, rids)],
                "chunks": chunks}

    def bundle_entry(self, index, kind, number):
        """The uncompressed bytes of a bundle's ebx or res entry: the payload (the bundle's files
        after its table, end to end) holds the entries in table order, each a run of cas blocks."""
        table = self.bundle_table(index)
        sizes = [s for _n, s in table["ebx"]] + [e[1] for e in table["res"]]
        target = number if kind == "ebx" else len(table["ebx"]) + number
        _hash, first, count, _a, _b = self.bundles[index]
        stream = _Payload(self, [self.files[i] for i in range(first + 1, first + count)])
        for size in sizes[:target]:
            stream.skip_blocks(size)
        return stream.read_blocks(sizes[target])

    def chunk(self, guid):
        ref, offset, size = self.chunks[guid]
        return decompress_blocks(self.read(ref, offset, size))


class _Payload:
    """A bundle's payload files as one stream of cas blocks."""
    def __init__(self, fs, files):
        self.fs, self.files, self.index, self.at = fs, files, 0, 0

    def _read(self, n):
        out = b""
        while n:
            ref, offset, size = self.files[self.index]
            take = min(n, size - self.at)
            out += self.fs.read(ref, offset + self.at, take)
            self.at += take
            n -= take
            if self.at == size:
                self.index, self.at = self.index + 1, 0
        return out

    def _skip(self, n):
        while n:
            _ref, _offset, size = self.files[self.index]
            take = min(n, size - self.at)
            self.at += take
            n -= take
            if self.at == size:
                self.index, self.at = self.index + 1, 0

    def skip_blocks(self, size):
        while size > 0:
            full, _code, packed = struct.unpack(">IHH", self._read(8))
            self._skip(packed if _code >> 8 else full)
            size -= full

    def read_blocks(self, size):
        out = []
        while size > 0:
            full, code, packed = struct.unpack(">IHH", self._read(8))
            out.append(decompress(code >> 8, self._read(packed if code >> 8 else full), full))
            size -= full
        return b"".join(out)


_zstd = None


def decompress(kind, data, full):
    """One cas block: 0 stored, 0x0f zstd (the only ones Battlefront II's data was seen to use)."""
    global _zstd
    if kind == 0:
        return data
    if kind != 0x0F:
        raise ValueError(f"cas block compression {kind:#x} is not handled")
    if _zstd is None:
        try:
            import zstandard                            # the builder's Python has it (tools/builder/runtime.txt)
            _zstd = zstandard.ZstdDecompressor()
        except ImportError:
            pass
    if hasattr(_zstd, "decompress"):
        return _zstd.decompress(data, max_output_size=full)
    if _zstd is None:
        import ctypes
        # no zstd module in this Python: the library Git for Windows ships
        for path in (r"C:\Program Files\Git\mingw64\bin\libzstd.dll", "libzstd.dll", "zstd.dll"):
            try:
                _zstd = ctypes.CDLL(path)
                break
            except OSError:
                continue
        else:
            raise SystemExit("no zstd library found (libzstd.dll: Git for Windows has one)")
        _zstd.ZSTD_decompress.restype = ctypes.c_size_t
        _zstd.ZSTD_decompress.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        _zstd.ZSTD_isError.argtypes = [ctypes.c_size_t]
    import ctypes
    out = ctypes.create_string_buffer(full)
    n = _zstd.ZSTD_decompress(out, full, data, len(data))
    if _zstd.ZSTD_isError(n):
        raise ValueError("zstd: a block did not decompress")
    return out.raw[:n]


def decompress_blocks(data):
    out, at = [], 0
    while at < len(data):
        full, code, packed = struct.unpack_from(">IHH", data, at)
        size = packed if code >> 8 else full
        out.append(decompress(code >> 8, data[at + 8:at + 8 + size], full))
        at += 8 + size
    return b"".join(out)


def index(fs, cache=None):
    """{"ebx": {name: [bundle, number]}, "res": {name: [bundle, number, type]}} over every bundle
    (the first bundle that has a name), cached beside the tools' output."""
    import json
    cache = cache or jk2paths.out("bf2-anim") / "index.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out = {"ebx": {}, "res": {}}
    for b in range(len(fs.bundles)):
        table = fs.bundle_table(b)
        for n, (name, _size) in enumerate(table["ebx"]):
            out["ebx"].setdefault(name, [b, n])
        for n, (name, _size, kind, _meta, _rid) in enumerate(table["res"]):
            out["res"].setdefault(name, [b, n, kind])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    import collections
    import re
    fs = FileSystem()
    print("catalogs", len(fs.catalogs), "files", len(fs.files), "bundles", len(fs.bundles), "chunks", len(fs.chunks))
    names = index(fs)
    print("ebx", len(names["ebx"]), "res", len(names["res"]))
    print("res types", collections.Counter(f"{t:08x}" for _b, _n, t in names["res"].values()).most_common(12))
    pattern = re.compile(sys.argv[1], re.I) if len(sys.argv) > 1 else None
    if pattern:
        for kind in ("ebx", "res"):
            hits = sorted(n for n in names[kind] if pattern.search(n))
            print(kind, len(hits))
            for n in hits[:int(sys.argv[2]) if len(sys.argv) > 2 else 40]:
                print("  ", n, names[kind][n])
