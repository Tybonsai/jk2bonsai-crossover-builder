"""List a bank's assets: out/names/<bank>.txt, one line per asset: index, class, name, and for
animations their codec's sizes. `python bf2_names.py <bank res name> [regex]` prints the matches."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jk2paths  # noqa: E402  (.local: the tools' outputs, mods, deps and the game folder)
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bf2_ant  # noqa: E402
import bf2_fs  # noqa: E402

COMMON = "animations/antanimations/gameplay/bundles/sharedbundles/common/animation/sharedbundleanimation_common_win32_antstate"


def names(bank_name=COMMON):
    out = jk2paths.out("bf2-anim") / "names" / (bank_name.rsplit("/", 1)[-1] + ".txt")
    if out.exists():
        return out.read_text(encoding="utf-8").splitlines()
    fs = bf2_fs.FileSystem()
    bank = bf2_ant.Bank(bf2_ant.load_bank(fs, bf2_fs.index(fs), bank_name))
    lines = []
    for i in range(len(bank.assets)):
        kind = bank.kind(i)
        try:
            v = bank.read(i)
        except Exception as error:  # noqa: BLE001 - list what reads, note what does not
            lines.append(f"{i}\t{kind}\t!{error}")
            continue
        extra = ""
        if kind.endswith("AnimationAsset"):
            extra = "\t" + " ".join(f"{k}={v[k]}" for k in ("NumKeys", "QuatCount", "Vec3Count", "FloatCount", "NumQuats",
                                                             "NumVec3", "NumFloat", "EndFrame", "CodecType") if k in v)
        elif kind == "ClipControllerAsset":
            extra = f"\tfps={v.get('FPS')} ticks={v.get('NumTicks')} anims={len(v.get('Anims') or [])}"
        lines.append(f"{i}\t{kind}\t{v.get('__name', '')}{extra}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


if __name__ == "__main__":
    bank = sys.argv[1] if len(sys.argv) > 1 and "/" in sys.argv[1] else COMMON
    pattern = re.compile(sys.argv[-1], re.I) if len(sys.argv) > 1 and "/" not in sys.argv[-1] else None
    lines = names(bank)
    print(len(lines), "assets")
    for line in lines:
        if pattern and pattern.search(line):
            print(line)
