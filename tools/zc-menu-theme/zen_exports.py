"""List the exports of a cooked Zero Company (zen/IoStore) package, with outers and payload floats.

    python tools/zc-menu-theme/zen_exports.py WBP_Strategy_MainMenu [--match Slot] [--floats]

Zen package header (UE5.6, this build): int32 fields at 28/32/36 give the import map, export
map and the following section. Each FExportMapEntry is 72 bytes: CookedSerialOffset u64,
CookedSerialSize u64, ObjectName (name index u32, number u32), OuterIndex, ClassIndex,
SuperIndex, TemplateIndex, PublicExportHash (u64 each), ObjectFlags u32, FilterFlags u8 + pad.
Export payloads start at header_size + CookedSerialOffset. Outer indices below 2^62 are export
indices in this package. Properties are unversioned (no names), so --floats prints the plausible
float values in each payload as leads, e.g. CanvasPanelSlot offsets/sizes or brush tints; confirm
a reading against more than one export before relying on it.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jk2paths  # noqa: E402  (.local: the tools' outputs, mods, deps and the game folder)
import argparse
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "zc-port"))
from zcp_common import Paks, header_size, names_of  # noqa: E402

EXPORT_ENTRY = 72


def exports(data):
    names = names_of(data)
    base = header_size(data)
    export_map, following = struct.unpack_from("<ii", data, 32)
    out = []
    for i in range((following - export_map) // EXPORT_ENTRY):
        offset, size, name, number, outer = struct.unpack_from("<QQIIQ", data, export_map + i * EXPORT_ENTRY)
        label = names[name & 0x3FFFFFFF] + (f"_{number - 1}" if number else "")
        out.append({"index": i, "name": label, "start": base + offset, "size": size,
                    "outer": outer if outer < 1 << 62 else None})
    return out


def floats(blob, low=1e-3, high=1e5):
    found = []
    for i in range(len(blob) - 3):
        value = struct.unpack_from("<f", blob, i)[0]
        if low <= abs(value) <= high and abs(value * 64 - round(value * 64)) < 1e-3:
            found.append((i, round(value, 4)))
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asset")
    ap.add_argument("--match", help="regex on export names")
    ap.add_argument("--floats", action="store_true", help="print plausible float values per payload")
    args = ap.parse_args()
    data = Paks().extract(args.asset, jk2paths.out("zc-menu-theme") / "zen_exports").read_bytes()
    table = exports(data)
    for e in table:
        if args.match and not re.search(args.match, e["name"]):
            continue
        outer = table[e["outer"]]["name"] if e["outer"] is not None and e["outer"] < len(table) else "-"
        line = f"[{e['index']:3}] {e['name']:40} size {e['size']:6} outer {outer}"
        if args.floats:
            line += "  " + str(floats(data[e["start"]:e["start"] + e["size"]]))
        print(line)


if __name__ == "__main__":
    main()
