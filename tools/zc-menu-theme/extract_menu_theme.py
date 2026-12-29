"""Extract Zero Company's MenuLoop audio using the installed game's Oodle decompressor."""
import ctypes
import os
import struct
import sys
from ctypes import wintypes

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # tools/: jk2paths
import jk2paths  # noqa: E402

PAKS = str(jk2paths.ZC_PAKS)   # ZC_INSTALL overrides the install folder
EXE = str(jk2paths.ZC_EXE)
UTOC = os.path.join(PAKS, "pakchunk0-Windows.utoc")
UCAS = os.path.join(PAKS, "pakchunk0-Windows.ucas")
OUT_DIR = str(jk2paths.out("zc-menu-theme"))

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.VirtualAlloc.restype = ctypes.c_void_p
kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
kernel32.LoadLibraryW.restype = wintypes.HMODULE
kernel32.LoadLibraryW.argtypes = [wintypes.LPCWSTR]
kernel32.GetProcAddress.restype = ctypes.c_void_p
kernel32.GetProcAddress.argtypes = [wintypes.HMODULE, ctypes.c_void_p]


def load_executable_image(path):
    with open(path, "rb") as f:
        data = f.read()
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    pe = e_lfanew
    if data[pe : pe + 4] != b"PE\x00\x00":
        raise SystemExit("bad pe")
    file_header = pe + 4
    num_sections = struct.unpack_from("<H", data, file_header + 2)[0]
    size_opt = struct.unpack_from("<H", data, file_header + 16)[0]
    opt = file_header + 20
    magic = struct.unpack_from("<H", data, opt)[0]
    if magic != 0x20B:
        raise SystemExit(f"expected PE32+ magic, got {magic:#x}")
    image_base = struct.unpack_from("<Q", data, opt + 24)[0]
    size_of_image = struct.unpack_from("<I", data, opt + 56)[0]
    size_of_headers = struct.unpack_from("<I", data, opt + 60)[0]
    import_rva = struct.unpack_from("<I", data, opt + 120)[0]
    reloc_rva, reloc_size = struct.unpack_from("<II", data, opt + 152)
    image = bytearray(size_of_image)
    image[:size_of_headers] = data[:size_of_headers]
    sec_off = opt + size_opt
    for n in range(num_sections):
        off = sec_off + n * 40
        vsize, va, rawsize, raw = struct.unpack_from("<IIII", data, off + 8)
        if rawsize and raw:
            image[va : va + rawsize] = data[raw : raw + rawsize]
    MEM_COMMIT = 0x1000
    MEM_RESERVE = 0x2000
    PAGE_EXECUTE_READWRITE = 0x40
    base = kernel32.VirtualAlloc(None, size_of_image, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
    if not base:
        raise SystemExit(f"VirtualAlloc failed {ctypes.get_last_error()}")
    delta = base - image_base
    if delta and reloc_rva and reloc_size:
        cursor = reloc_rva
        end = reloc_rva + reloc_size
        slots64 = []
        slots32 = []
        while cursor + 8 <= end:
            page_rva, block_size = struct.unpack_from("<II", image, cursor)
            if block_size < 8 or cursor + block_size > end:
                break
            count = (block_size - 8) // 2
            entries = np.frombuffer(image, dtype=np.uint16, count=count, offset=cursor + 8)
            kinds = entries >> 12
            rels = (entries & 0xFFF).astype(np.uint32)
            mask64 = kinds == 10
            if mask64.any():
                slots64.append(np.uint32(page_rva) + rels[mask64])
            mask32 = kinds == 3
            if mask32.any():
                slots32.append(np.uint32(page_rva) + rels[mask32])
            bad = (kinds != 0) & (kinds != 10) & (kinds != 3)
            if bad.any():
                raise SystemExit(f"unsupported reloc {int(kinds[bad][0])}")
            cursor += block_size
        delta64 = np.uint64(delta & 0xFFFFFFFFFFFFFFFF)
        if slots64:
            idx = np.concatenate(slots64).astype(np.uint64)
            view = np.frombuffer(image, dtype=np.uint64)
            view[idx // 8] += delta64
        if slots32:
            idx = np.concatenate(slots32).astype(np.uint64)
            view = np.frombuffer(image, dtype=np.uint32)
            view[idx // 4] += np.uint32(delta & 0xFFFFFFFF)
        print(f"applied relocs dir64 {sum(len(s) for s in slots64)} highlow {sum(len(s) for s in slots32)}", flush=True)
    ctypes.memmove(base, (ctypes.c_char * size_of_image).from_buffer(image), size_of_image)
    if import_rva:
        desc = import_rva
        while True:
            oft, _time, _fwd, name_rva, ft = struct.unpack_from("<IIIII", image, desc)
            if name_rva == 0:
                break
            dll_name = image[name_rva : image.index(0, name_rva)].decode("ascii")
            module = kernel32.LoadLibraryW(dll_name)
            if not module:
                raise SystemExit(f"failed to load import {dll_name}")
            thunk_rva = oft or ft
            iat_rva = ft
            while True:
                thunk = struct.unpack_from("<Q", image, thunk_rva)[0]
                if thunk == 0:
                    break
                if thunk & (1 << 63):
                    proc = kernel32.GetProcAddress(module, thunk & 0xFFFF)
                    label = str(thunk & 0xFFFF)
                else:
                    hint_name = bytes(image[thunk + 2 : image.index(0, thunk + 2)])
                    name_buf = ctypes.create_string_buffer(hint_name)
                    proc = kernel32.GetProcAddress(module, ctypes.addressof(name_buf))
                    label = hint_name.decode("ascii", "replace")
                if not proc:
                    raise SystemExit(f"missing import {dll_name}!{label}")
                ctypes.memmove(base + iat_rva, struct.pack("<Q", proc), 8)
                thunk_rva += 8
                iat_rva += 8
            desc += 20
    return base


_oodle = None


def oodle():
    """The address of the game's own Oodle decompressor, in its program mapped into this process.
    Where it is in the program differs with every version of the game: find_oodle_symbol.py looks it up
    in the symbols the game is installed with."""
    global _oodle
    if _oodle is None:
        import find_oodle_symbol
        _oodle = load_executable_image(EXE) + find_oodle_symbol.address()
    return _oodle


def oodle_decompress(func, src, dst_size):
    dst = ctypes.create_string_buffer(dst_size + 64)
    src_buf = ctypes.create_string_buffer(src, len(src))
    Oodle = ctypes.CFUNCTYPE(
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    )
    call = Oodle(func)
    got = call(src_buf, len(src), dst, dst_size, 1, 0, 0, None, 0, None, None, None, 0, 3)
    if got != dst_size:
        raise RuntimeError(f"oodle returned {got}, wanted {dst_size}")
    return dst.raw[:dst_size]


def parse_toc(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:16] != b"-==--==--==-==-":
        # magic is -==--==--==--==-
        pass
    if data[:16] != b"-==--==--==--==-":
        raise SystemExit(f"bad utoc magic {data[:16]!r}")
    entry_count, block_count = struct.unpack_from("<II", data, 24)
    block_entry_size, method_count, method_len, block_size, dir_size = struct.unpack_from("<IIIII", data, 32)
    cursor = 144
    chunk_ids = [data[cursor + i * 12 : cursor + (i + 1) * 12] for i in range(entry_count)]
    cursor += entry_count * 12
    offsets = []
    for i in range(entry_count):
        raw = data[cursor + i * 10 : cursor + (i + 1) * 10]
        # FIoOffsetAndLength stores each 40-bit field big-endian.
        off = int.from_bytes(raw[:5], "big")
        length = int.from_bytes(raw[5:], "big")
        offsets.append((off, length))
    cursor += entry_count * 10
    # Perfect-hash seeds sit between the offset table and the block table.
    # The block table ends where the 32-byte "Oodle" method name begins.
    oodle_at = data.find(b"Oodle\x00")
    block_bytes = block_count * block_entry_size
    block_at = oodle_at - block_bytes
    if cursor > block_at:
        raise SystemExit(f"toc layout mismatch cursor {cursor} block {block_at}")
    blocks = []
    for i in range(block_count):
        raw = data[block_at + i * 12 : block_at + (i + 1) * 12]
        off = int.from_bytes(raw[:5], "little") & ((1 << 40) - 1)
        comp = int.from_bytes(raw[5:8], "little")
        uncomp = int.from_bytes(raw[8:12], "little") & 0xFFFFFF
        blocks.append((off, comp, uncomp))
    dir_at = oodle_at + method_count * method_len
    directory = data[dir_at : dir_at + dir_size]
    files = parse_directory(directory)
    return {
        "block_size": block_size,
        "blocks": blocks,
        "offsets": offsets,
        "files": files,
        "chunk_ids": chunk_ids,
    }


def read_fstring(buf, cursor):
    if cursor + 4 > len(buf):
        raise RuntimeError("truncated string")
    length = struct.unpack_from("<i", buf, cursor)[0]
    cursor += 4
    if length == 0:
        return "", cursor
    if length < 0:
        nchars = -length
        raw = buf[cursor : cursor + nchars * 2]
        cursor += nchars * 2
        text = raw.decode("utf-16le", "replace").rstrip("\x00")
        return text, cursor
    raw = buf[cursor : cursor + length]
    cursor += length
    return raw.decode("utf-8", "replace").rstrip("\x00"), cursor


def parse_directory(buf):
    mount, cursor = read_fstring(buf, 0)
    dir_count = struct.unpack_from("<I", buf, cursor)[0]
    cursor += 4
    directories = []
    for _ in range(dir_count):
        name, first_child, next_sibling, first_file = struct.unpack_from("<IIII", buf, cursor)
        directories.append((name, first_child, next_sibling, first_file))
        cursor += 16
    file_count = struct.unpack_from("<I", buf, cursor)[0]
    cursor += 4
    files = []
    for _ in range(file_count):
        name, next_file, user_data = struct.unpack_from("<III", buf, cursor)
        files.append([name, next_file, user_data])
        cursor += 12
    string_count = struct.unpack_from("<I", buf, cursor)[0]
    cursor += 4
    strings = []
    for _ in range(string_count):
        text, cursor = read_fstring(buf, cursor)
        strings.append(text)
    none = 0xFFFFFFFF

    def dirname(index, trail):
        if index == none or index in trail:
            return ""
        trail.add(index)
        name_i, first_child, next_sibling, first_file = directories[index]
        parent = ""
        # Parent is not stored. Rebuild from the child links by walking from root 0.
        return strings[name_i] if name_i != none else ""

    # Build parent map from child/sibling links.
    parent = {0: none}
    stack = [0]
    while stack:
        current = stack.pop()
        child = directories[current][1]
        while child != none:
            parent[child] = current
            stack.append(child)
            child = directories[child][2]

    def dir_path(index):
        parts = []
        seen = set()
        while index != none and index not in seen:
            seen.add(index)
            name_i = directories[index][0]
            if name_i != none:
                parts.append(strings[name_i])
            index = parent.get(index, none)
        parts.reverse()
        return "/".join(parts)

    # Map each file index to its directory via first_file / next_file chains.
    file_dir = {}
    for dir_index, (_name, _child, _sibling, first_file) in enumerate(directories):
        file_index = first_file
        seen = set()
        while file_index != none and file_index not in seen:
            seen.add(file_index)
            file_dir[file_index] = dir_index
            file_index = files[file_index][1]
    resolved = []
    for file_index, (name_i, _next, user_data) in enumerate(files):
        folder = dir_path(file_dir[file_index]) if file_index in file_dir else ""
        name = strings[name_i] if name_i != none else ""
        path = f"{mount}{folder}/{name}" if folder else f"{mount}{name}"
        resolved.append((path.replace("\\", "/"), user_data))
    return resolved


def read_chunk(ucas, toc, oodle, index):
    offset, length = toc["offsets"][index]
    block_size = toc["block_size"]
    out = bytearray()
    remaining = length
    cursor = offset
    with open(ucas, "rb") as f:
        while remaining:
            block_index = cursor // block_size
            inner = cursor % block_size
            b_off, b_comp, b_uncomp = toc["blocks"][block_index]
            f.seek(b_off)
            compressed = f.read(b_comp)
            if b_comp == b_uncomp:
                plain = compressed
            else:
                plain = oodle_decompress(oodle, compressed, b_uncomp)
            take = min(remaining, len(plain) - inner)
            out += plain[inner : inner + take]
            remaining -= take
            cursor += take
    return bytes(out)


AUDIO_KEYS = (
    "menuloop",
    "mainmenu",
    "pressstart",
    "menu_theme",
    "theme",
    "wwise",
    "music",
    ".bnk",
    ".wem",
    "mx_",
    "mus_",
    "shell",
)


def catalog_toc(utoc, label, handle):
    toc = parse_toc(utoc)
    print(f"{label} files {len(toc['files'])} blocks {len(toc['blocks'])}", flush=True)
    hits = []
    for path, index in toc["files"]:
        low = path.lower()
        if any(key in low for key in AUDIO_KEYS):
            length = toc["offsets"][index][1]
            hits.append((length, index, path))
    hits.sort(key=lambda item: (-item[0], item[2]))
    for length, index, path in hits:
        handle.write(f"{label}\t{index}\t{length}\t{path}\n")
    print(f"{label} audio-like names {len(hits)}", flush=True)
    for length, index, path in hits[:40]:
        print(f"  {length:10}  {index:6}  {path}", flush=True)
    return toc


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    list_path = os.path.join(OUT_DIR, "menu_files.txt")
    tocs = {}
    with open(list_path, "w", encoding="utf-8") as handle:
        for label, utoc in (
            ("pakchunk0", UTOC),
            ("pakchunk1", os.path.join(PAKS, "pakchunk1-Windows.utoc")),
        ):
            if os.path.exists(utoc):
                tocs[label] = catalog_toc(utoc, label, handle)
    print(f"wrote catalog {list_path}", flush=True)
    toc = tocs["pakchunk0"]
    targets = [
        item
        for item in toc["files"]
        if item[0].lower().endswith("menuloop.uasset")
    ]
    if not targets:
        print("MenuLoop.uasset was not in pakchunk0", flush=True)
        return
    print("mapping game image", flush=True)
    preview = ctypes.string_at(oodle(), 8)
    print(f"oodle entry bytes {preview.hex()}", flush=True)
    for path, index in targets:
        length = toc["offsets"][index][1]
        print(f"extract {path} chunk {index} length {length}", flush=True)
        if length > 32 * 1024 * 1024:
            print("skipping, larger than 32MB", flush=True)
            continue
        blob = read_chunk(UCAS, toc, oodle(), index)
        safe = path.replace("/", "_").replace(":", "")
        dest = os.path.join(OUT_DIR, safe)
        with open(dest, "wb") as f:
            f.write(blob)
        print(f"wrote {dest} {len(blob)} bytes head {blob[:16]!r}", flush=True)


if __name__ == "__main__":
    main()
