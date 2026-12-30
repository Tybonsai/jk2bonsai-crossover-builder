"""Shared helpers for porting Zero Company characters to JK2 multiplayer.

Reads the installed Zero Company IoStore paks through the game's own Oodle
decompressor (see tools/zc-menu-theme/extract_menu_theme.py), caches a
filename index, and follows package imports mesh -> material -> texture.
"""
import json
import os
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
LEGACY = ROOT / "tools" / "zc-menu-theme"
sys.path.insert(0, str(LEGACY))
from extract_menu_theme import PAKS, oodle, parse_toc, read_chunk  # noqa: E402

CHARACTERS = HERE / "characters"
sys.path.insert(0, str(ROOT / "tools"))
import jk2paths  # noqa: E402

OUT = jk2paths.out("zc-port")

GAMEDATA = jk2paths.GAMEDATA
BASE = jk2paths.BASE
ASSETS0 = BASE / "assets0.pk3"
INDEX = OUT / "index.json"
EXPORTER = HERE / "export-mesh" / "export-mesh.csproj"
MOUNT_PREFIX = "../../../SWZeroCompany/Content/"


def char_dir(name):
    path = OUT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def pk3_for(name, create=False):
    """The aa_*.pk3 holding models/players/<name>/, or a new name that sorts below every port.

    paksort is stricmp ascending and each pak is prepended to the search path, so
    the lowest-sorting pk3 is searched last and its folders land at the end of the
    UI head list. New ports therefore take aa_99999_, aa_99998_, ... and existing
    ui_selectedModelIndex values (stock and earlier ports) never shift.
    """
    import zipfile
    folder = f"models/players/{name}/".lower()
    numbers = []
    for pak in BASE.glob("aa_*.pk3"):
        with zipfile.ZipFile(pak) as z:
            if any(n.lower() == folder for n in z.namelist()):
                return pak
        m = re.match(r"aa_(\d{5})_", pak.name)
        if m:
            numbers.append(int(m.group(1)))
    if not create:
        return None
    return BASE / f"aa_{(min(numbers) - 1) if numbers else 99999:05d}_{name}.pk3"


def load_config(name_or_path):
    path = Path(name_or_path)
    if not path.suffix:
        path = CHARACTERS / f"{name_or_path}.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config.setdefault("name", path.stem)
    return config


# ---------------------------------------------------------------- pak index

def build_index():
    """Map lowercase package path (no extension) -> {ext: [pak, index]} across all paks."""
    if INDEX.exists():
        return json.loads(INDEX.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    index = {}
    for name in sorted(os.listdir(PAKS)):
        if not name.endswith(".utoc") or name.startswith("global"):
            continue
        try:
            toc = parse_toc(os.path.join(PAKS, name))
        except SystemExit:
            continue
        for path, chunk in toc["files"]:
            if not path.startswith(MOUNT_PREFIX):
                continue
            stem, ext = os.path.splitext(path[len(MOUNT_PREFIX):])
            index.setdefault(stem.lower(), {})[ext.lower()] = [name[:-5], chunk, stem]
    INDEX.write_text(json.dumps(index))
    return index


class Rows:
    """A table of whole numbers in a file, read as it is used: rows of plain ints."""

    def __init__(self, table):
        self.table = table

    def __getitem__(self, i):
        return self.table[i].tolist()


def chunk_table(pak):
    """What read_chunk needs of a pak's table of contents. Reading that table takes seconds and much memory, and
    a first build starts hundreds of processes that need it: it is kept as plain numbers, for this version of
    the pak (its size and date), and shared by all of them (mapped, not loaded)."""
    import numpy as np
    utoc = os.path.join(PAKS, pak + ".utoc")
    stat = os.stat(utoc)
    kept = OUT / "toc" / f"{pak}-{stat.st_size}-{stat.st_mtime_ns}.npy"
    try:
        flat = np.load(kept, mmap_mode="r")
    except (OSError, ValueError):
        toc = parse_toc(utoc)
        flat = np.concatenate([[toc["block_size"], len(toc["offsets"])], np.array(toc["offsets"], np.int64).reshape(-1),
                               np.array(toc["blocks"], np.int64).reshape(-1)]).astype(np.int64)
        part = kept.with_suffix(f".{os.getpid()}.part")
        try:
            kept.parent.mkdir(parents=True, exist_ok=True)
            with open(part, "wb") as f:
                np.save(f, flat)
            part.replace(kept)
        except OSError:                                         # another process kept it first, and has it open
            part.unlink(missing_ok=True)
    split = 2 + 2 * int(flat[1])
    return {"block_size": int(flat[0]), "offsets": Rows(flat[2:split].reshape(-1, 2)), "blocks": Rows(flat[split:].reshape(-1, 3))}


class Paks:
    """Lazy pak reader; decompresses chunks with the game's Oodle."""

    def __init__(self):
        self.index = build_index()
        self.tocs = {}
        self.named = None

    def _toc(self, pak):
        if pak not in self.tocs:
            self.tocs[pak] = chunk_table(pak)
        return self.tocs[pak]

    def lookup(self, package):
        """package: '/Game/Game/...' path, 'Game/...' content path, or a bare asset name."""
        key = package.lower()
        if key.startswith("/game/"):
            key = key[len("/game/"):]
        if key in self.index:
            return key, self.index[key]
        if self.named is None:                                  # {asset name: its paths}
            self.named = {}
            for k in self.index:
                if "/" in k:
                    self.named.setdefault(k.rsplit("/", 1)[-1], []).append(k)
        hits = self.named.get(key.rsplit("/", 1)[-1], [])
        if len(hits) == 1:
            return hits[0], self.index[hits[0]]
        if not hits:
            raise SystemExit(f"asset not found: {package}")
        raise SystemExit(f"ambiguous asset {package}: {hits[:6]}")

    def read(self, pak, chunk, name=None):
        """A chunk's bytes. With the file's name (an index entry's third field plus its extension) it is
        kept in .local/store/zero-company/ and read from there afterwards, so the game is not needed."""
        if name is not None:
            return jk2paths.stored("zero-company", name.lower(), lambda: self.read(pak, chunk))
        return read_chunk(os.path.join(PAKS, pak + ".ucas"), self._toc(pak), oodle(), chunk)

    def extract(self, package, dest_dir):
        """Write <name>.uasset (+ .ubulk) into dest_dir; returns the .uasset path."""
        key, entry = self.lookup(package)
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        stem = key.rsplit("/", 1)[-1]
        out = None
        for ext in (".uasset", ".ubulk"):
            if ext not in entry:
                continue
            pak, chunk, original = entry[ext]
            dest = dest_dir / (original.rsplit("/", 1)[-1] + ext)
            if not dest.exists():
                dest.write_bytes(self.read(pak, chunk))
            if ext == ".uasset":
                out = dest
        if out is None:
            raise SystemExit(f"{stem}: no .uasset")
        return out


# ---------------------------------------------------------------- zen headers

def name_batch(data, start):
    num = struct.unpack_from("<i", data, start)[0]
    header = start + 16 + num * 8
    cursor = header + num * 2
    names = []
    for i in range(num):
        length = ((data[header + i * 2] & 0x7F) << 8) + data[header + i * 2 + 1]
        names.append(data[cursor : cursor + length].decode("latin1"))
        cursor += length
    return names


def names_of(data):
    return name_batch(data, 60)


def header_size(data):
    return struct.unpack_from("<I", data, 4)[0]


def imported_packages(data):
    return name_batch(data, struct.unpack_from("<i", data, 48)[0])


def body(data):
    return data[header_size(data):]


def resolve_import(data, package_index):
    """FPackageIndex (negative = import) -> imported package path, or None."""
    if package_index >= 0:
        return None
    import_map, export_map = struct.unpack_from("<ii", data, 28)
    slot = -package_index - 1
    if import_map + slot * 8 >= export_map:
        return None
    value = struct.unpack_from("<Q", data, import_map + slot * 8)[0]
    if value >> 62 != 2:
        return None
    packages = imported_packages(data)
    which = (value >> 32) & 0x3FFFFFFF
    return packages[which] if which < len(packages) else None


# Colours of materials without a base colour texture: glass (MM_CH_Glass), a plain colour
# (M_Basic_Color), a liquid (MMI_Water_Surface)
FLAT_COLOURS = ("Base Color", "Color", "Transmittance Color", "Fresnel Color", "Scattering", "Absorption")
PARAM_TAIL = b"\0\0\0\0\x02\xff\xff\xff\xff"


def material_params(data):
    """Scalar and vector parameter values of a cooked material instance.

    Each set parameter is its name index (u32), four zero bytes, 02 ff ff ff ff, then the value. A
    scalar set to zero is written without its value: the next parameter then starts 33 or 34 bytes on
    instead of 37, and what would be read as the value is that parameter's own bytes. 80 colour
    intensities of the outfit materials are zero (a channel the material does not tint): read as
    the garbage after them they painted those channels white or black. An intensity outside 0 to 50
    is such a zero too (the last parameter of a material has no next one to tell by)."""
    names = names_of(data)
    blob = body(data)
    scalars, vectors = {}, {}
    for i, name in enumerate(names):
        key = struct.pack("<ii", i, 0) + b"\x02\xff\xff\xff\xff"
        at = blob.find(key)
        if at < 0:
            continue
        value = blob[at + 13 : at + 29]
        if len(value) < 16:
            continue
        if "Intensity" in name or name.endswith(" EV") or name.startswith("Use ") or name == "Opacity":
            number = struct.unpack_from("<f", value)[0]
            if PARAM_TAIL in (blob[at + 37 : at + 46], blob[at + 38 : at + 47]) or \
                    ("Intensity" in name and not 0.0 <= number <= 50.0) or number != number:
                number = 0.0
            scalars[name] = number
        elif re.fullmatch(r"Color \d\d", name) or name in FLAT_COLOURS:
            vectors[name] = list(struct.unpack_from("<4f", value))
    return scalars, vectors


def texture_role(name):
    upper = name.upper()
    for suffix, role in (("_D", "D"), ("_N", "N"), ("_MSK", "MSK"), ("_TINT", "TINT"), ("_BC", "D"), ("_BSC", "D")):
        if upper.endswith(suffix):
            return role
    return None
