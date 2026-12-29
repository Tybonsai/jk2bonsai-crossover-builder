"""Pull Shell.bnk and the longest Wwise media out of the legacy pak."""
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extract_menu_theme as theme  # noqa: E402  (one copy for every tool: it maps the game's program once)

PAK = os.path.join(theme.PAKS, "pakchunk0-Windows.pak")
OUT_DIR = theme.OUT_DIR
PAK_MAGIC = struct.pack("<I", 0x5A6F12E1)


def read_fstring(buf, cursor):
    length = struct.unpack_from("<i", buf, cursor)[0]
    cursor += 4
    raw = buf[cursor : cursor + length]
    cursor += length
    return raw.decode("utf-8", "replace").rstrip("\x00"), cursor


def decode_entry(data, offset):
    bitfield = struct.unpack_from("<I", data, offset)[0]
    pos = offset + 4
    if (bitfield & 0x3F) == 0x3F:
        block_size = struct.unpack_from("<I", data, pos)[0]
        pos += 4
    else:
        block_size = (bitfield & 0x3F) << 11
    method = (bitfield >> 23) & 0x3F
    if bitfield & (1 << 31):
        file_off = struct.unpack_from("<I", data, pos)[0]
        pos += 4
    else:
        file_off = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
    if bitfield & (1 << 30):
        uncompressed = struct.unpack_from("<I", data, pos)[0]
        pos += 4
    else:
        uncompressed = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
    encrypted = (bitfield & (1 << 22)) != 0
    if method:
        if bitfield & (1 << 29):
            compressed = struct.unpack_from("<I", data, pos)[0]
            pos += 4
        else:
            compressed = struct.unpack_from("<Q", data, pos)[0]
            pos += 8
    else:
        compressed = uncompressed
    block_count = (bitfield >> 6) & 0xFFFF
    header = 8 * 3 + 4 * 2 + 1 + 20
    if method:
        header += 4 + block_count * 16
    lengths = []
    if block_count == 1 and not encrypted:
        lengths.append(compressed)
    elif block_count:
        for _ in range(block_count):
            lengths.append(struct.unpack_from("<I", data, pos)[0])
            pos += 4
    if block_count <= 1:
        block_size = uncompressed
    return {
        "method": method,
        "offset": file_off,
        "compressed": compressed,
        "uncompressed": uncompressed,
        "encrypted": encrypted,
        "block_size": block_size,
        "lengths": lengths,
        "header": header,
    }


def load_index():
    """The pak's files. Where its index is comes from its own footer (magic, version, index offset and
    size) and the index says where the directory is: both differ with every version of the game."""
    with open(PAK, "rb") as handle:
        handle.seek(max(0, os.path.getsize(PAK) - 512))
        tail = handle.read()
        at = tail.rfind(PAK_MAGIC)
        if at < 0:
            raise SystemExit(f"{PAK}: no pak footer (is the game still being installed?)")
        version, index_off, index_size = struct.unpack_from("<iqq", tail, at + 4)
        if version != 11 or tail[at - 1]:
            raise SystemExit(f"{PAK}: pak version {version}, encrypted {bool(tail[at - 1])}: not supported")
        handle.seek(index_off)
        index = handle.read(index_size)
        mount_len = struct.unpack_from("<i", index, 0)[0]
        cursor = 4 + mount_len + 4 + 8                          # the mount point, the entry count, the hash seed
        cursor += 4 + (36 if struct.unpack_from("<i", index, cursor)[0] else 0)       # the path hash index
        if not struct.unpack_from("<i", index, cursor)[0]:
            raise SystemExit(f"{PAK}: no directory index")
        dir_off, dir_size = struct.unpack_from("<qq", index, cursor + 4)
        cursor += 4 + 36
        handle.seek(dir_off)
        directory = handle.read(dir_size)
    encoded_size = struct.unpack_from("<i", index, cursor)[0]
    cursor += 4
    encoded = index[cursor : cursor + encoded_size]
    cursor = 0
    dir_count = struct.unpack_from("<i", directory, cursor)[0]
    cursor += 4
    files = {}
    for _ in range(dir_count):
        folder, cursor = read_fstring(directory, cursor)
        count = struct.unpack_from("<i", directory, cursor)[0]
        cursor += 4
        for _file in range(count):
            name, cursor = read_fstring(directory, cursor)
            entry_off = struct.unpack_from("<i", directory, cursor)[0]
            cursor += 4
            if entry_off < 0:
                continue
            files[folder + name] = decode_entry(encoded, entry_off)
    return files


def read_entry(oodle, entry):
    if entry["encrypted"]:
        raise RuntimeError("encrypted pak entry")
    out = bytearray()
    remaining = entry["uncompressed"]
    with open(PAK, "rb") as handle:
        handle.seek(entry["offset"] + entry["header"])
        if entry["method"] == 0 and not entry["lengths"]:
            # Stored entries (e.g. loose .png files) have no compression blocks: the payload
            # follows the 53-byte in-data entry header directly.
            data = handle.read(remaining)
            if len(data) != remaining:
                raise RuntimeError("stored pak entry runs past the end of the file")
            return data
        for index, length in enumerate(entry["lengths"]):
            compressed = handle.read(length)
            take = entry["block_size"] if index < len(entry["lengths"]) - 1 else remaining
            if entry["method"] == 0:
                plain = compressed[:take]
            else:
                plain = theme.oodle_decompress(oodle, compressed, take)
            out += plain
            remaining -= take
    return bytes(out)


def split_wems(bank):
    cursor = 0
    wems = []
    while cursor + 8 <= len(bank):
        tag = bank[cursor : cursor + 4]
        size = struct.unpack_from("<I", bank, cursor + 4)[0]
        body = bank[cursor + 8 : cursor + 8 + size]
        if tag == b"DIDX":
            data_at = cursor + 8 + size
            if bank[data_at : data_at + 4] != b"DATA":
                break
            data_size = struct.unpack_from("<I", bank, data_at + 4)[0]
            data = bank[data_at + 8 : data_at + 8 + data_size]
            for item in range(0, len(body), 12):
                media_id, offset, length = struct.unpack_from("<III", body, item)
                wems.append((media_id, data[offset : offset + length]))
            break
        cursor += 8 + size
    return wems


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = load_index()
    wanted = [
        path
        for path in files
        if path.endswith(("Shell.bnk", "MX_Global.bnk", "MX_Strategy.bnk", "Init.bnk"))
    ]
    wems = [(path, entry["uncompressed"]) for path, entry in files.items() if path.endswith(".wem")]
    wems.sort(reverse=True, key=lambda item: item[1])
    print(f"wem files {len(wems)}", flush=True)
    for path, size in wems[:25]:
        print(f"  {size:10} {path}", flush=True)
    print("mapping oodle", flush=True)
    oodle = theme.oodle()
    for path in wanted:
        entry = files[path]
        print(f"extract {path} {entry['uncompressed']}", flush=True)
        blob = read_entry(oodle, entry)
        dest = os.path.join(OUT_DIR, os.path.basename(path))
        with open(dest, "wb") as handle:
            handle.write(blob)
        print(f"  head {blob[:12]!r}", flush=True)
        for media_id, wem in split_wems(blob):
            print(f"  wem {media_id} {len(wem)} head {wem[:12]!r}", flush=True)
            wem_path = os.path.join(OUT_DIR, f"{os.path.basename(path)}.{media_id}.wem")
            with open(wem_path, "wb") as handle:
                handle.write(wem)


if __name__ == "__main__":
    main()
