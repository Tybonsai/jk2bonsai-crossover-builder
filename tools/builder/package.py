"""Put the builder's download together: a folder that runs on a PC with nothing installed, and its zip. It is
an add-on of jk2bonsai (src/client/cl_addon.cpp there): the zip unpacks into jk2bonsai's folder, as
addons/jk2bonsai-crossover-builder, and the game's main menu then shows it.

    python tools/builder/package.py --window <folder> --exporter <export-mesh.exe> --natives <CUE4Parse-Natives.dll>
                                    --licenses <folder> [--out dist] [--cache <folder>]

    jk2bonsai-crossover-builder.exe    the window (tools/builder/window, built)
    addon.txt                what the game reads: title, program, version, what the packages are made for
    python/                  Python and the libraries of runtime.txt, each checked against its size and SHA-256
    tools/, src/, assets/    the scripts and the data they read, as in the repository
    tools/builder/bin/       the mesh exporter and the clip decompressor (built from sources)
    licenses/                the licences of the mesh exporter and of what the helpers are made of (LICENSES below);
                             a library's own is beside it in python/

The public repository's workflow runs this (publish/builder/workflow.yml); docs/builder.md.
"""
import argparse
import ast
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAME = "jk2bonsai-crossover-builder"
TITLE = "Crossover Builder"
ABOUT = ("Builds a character creator, new animations, a menu theme and a lightsaber for jk2bonsai from other games "
         "you own and have installed. It shows what each game adds before it starts.")
SCRIPTS = ("tools", "src", "assets")
FILES = ("README.md", "LICENSE", "VERSION.txt")
LICENSES = ("CUE4Parse-LICENSE.txt", "CUE4Parse-NOTICE.txt", "ACL-LICENSE.txt", "RTM-LICENSE.txt", "dotnet-LICENSE.txt",
            "dotnet-ThirdPartyNotices.txt", "exporter-libraries.txt")
EXPORTER_LICENSE = ROOT / "tools" / "zc-port" / "export-mesh" / "LICENSE"      # MIT, not the GPL of the rest
LEAVE = ("__pycache__", "window", "export-mesh", "package.py", "library_licenses.py", "bin", "obj")      # sources of what is shipped built
# The embeddable Python looks at nothing outside its own folder (python312._pth), which is what keeps another
# Python on the PC out of it; it also leaves out the script's own folder and the output's encoding.
CUSTOM = '''import os
import sys

for word in sys.orig_argv[1:]:
    if word.endswith(".py"):
        sys.path.insert(0, os.path.dirname(os.path.abspath(word)))
        break
for stream in (sys.stdout, sys.stderr):
    if stream is not None:
        stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
'''


def fetch(name, size, digest, address, cache):
    path = cache / name
    if not path.exists():
        print("downloading", name)
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(address, timeout=60) as answer, open(path.with_suffix(".part"), "wb") as out:
            shutil.copyfileobj(answer, out)
        path.with_suffix(".part").replace(path)
    data = path.read_bytes()
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        path.unlink()
        raise SystemExit(f"{name} is not the file runtime.txt names")
    return path


def python(folder, cache):
    site = folder / "Lib" / "site-packages"
    site.mkdir(parents=True)
    for line in (HERE / "runtime.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("//"):
            continue
        part, name, size, digest, address = line.split()
        with zipfile.ZipFile(fetch(name, int(size), digest, address, cache)) as z:
            z.extractall(folder if part == "python" else site)
    # a wheel's "data" folder holds scripts and the like: nothing here needs them
    for extra in site.glob("*.data"):
        shutil.rmtree(extra)
    (path,) = folder.glob("python3*._pth")
    lines = [l for l in path.read_text().splitlines() if l and not l.startswith("#")]
    path.write_text("\n".join(lines + ["Lib\\site-packages", "import site"]) + "\n")
    (site / "sitecustomize.py").write_text(CUSTOM)


def content():
    """builder.py's CONTENT, read without running it."""
    for node in ast.parse((HERE / "builder.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "CONTENT":
            return ast.literal_eval(node.value)
    raise SystemExit("builder.py has no CONTENT")


def addon(version):
    return (f'title "{TITLE}"\nprogram "{NAME}.exe"\nversion "{version}"\ncontent {content()}\nabout "{ABOUT}"\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=Path, required=True, help="the built window's folder")
    ap.add_argument("--exporter", type=Path, required=True)
    ap.add_argument("--natives", type=Path, required=True)
    ap.add_argument("--licenses", type=Path, required=True, help="a folder with " + ", ".join(LICENSES))
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--cache", type=Path, default=ROOT / "dist" / "cache")
    args = ap.parse_args()
    lacking = [name for name in LICENSES if not (args.licenses / name).is_file()]
    if lacking:
        raise SystemExit(f"no download without its licences: {', '.join(lacking)} not in {args.licenses}")
    folder = args.out / "addons" / NAME
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for name in SCRIPTS:
        if (ROOT / name).exists():
            shutil.copytree(ROOT / name, folder / name, ignore=shutil.ignore_patterns(*LEAVE))
    for name in FILES:
        shutil.copy2(ROOT / name, folder / name)
    (folder / "licenses").mkdir()
    for name in LICENSES:
        shutil.copy2(args.licenses / name, folder / "licenses" / name)
    shutil.copy2(EXPORTER_LICENSE, folder / "licenses" / "export-mesh-LICENSE.txt")
    built = folder / "tools" / "builder" / "bin"
    built.mkdir()
    shutil.copy2(args.exporter, built / "export-mesh.exe")
    shutil.copy2(args.natives, built / "CUE4Parse-Natives.dll")
    for path in args.window.glob(NAME + ".exe*"):
        shutil.copy2(path, folder / path.name)
    python(folder / "python", args.cache)
    version = (ROOT / "VERSION.txt").read_text().strip()
    (folder / "addon.txt").write_text(addon(version), encoding="ascii")
    pack = args.out / f"{NAME}-v{version}.zip"
    with zipfile.ZipFile(pack, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(args.out).as_posix())
    print(f"{pack} ({pack.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
