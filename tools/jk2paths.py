"""Where the tools find the JK2 install, the other games' installs, and everything kept out of git.

Everything that never goes upstream is under one folder, .local/ (ignored; docs/publishing.md):

    .local/game/         the JK2 game folder (GAMEDATA): retail files, the mods installed into it
    .local/store/<game>/ raw files read from other games' installs (STORE, stored())
    .local/assets/<pkg>/ files made from them, laid over assets/<pkg>/ in packages (asset_files())
    .local/out/<tool>/   each tool's working files: extractions, caches, built parts, screenshots (out())
    .local/mods/         the finished mod packages (MODS)
    .local/deps/         third-party helpers: CUE4Parse, vgmstream, CUE4Parse-Natives, .NET builds (DEPS)

Outside it only build/ (this repository's own compiled code) and public/ (exports) are ignored.

Every install path can be set by an environment variable; otherwise the defaults below are used.
Nothing outside this repository is needed but the games themselves.

    JK2MODS_LOCAL    another folder in place of .local/ (the builder's working folder, tools/builder)
    JK2MODS_MESH_EXPORTER   the built mesh exporter's program (tools/zc-port/export-mesh). Default: none,
                     and it is run from its source with the .NET SDK.
    JK2_GAMEDATA     retail JK2 install (jk2mp.exe, base/assets*.pk3). Default: <repo>/.local/game
    JK2_SOURCECODE   an older checkout to copy local dependencies from
                     (tools/asset-workflows/setup_deps.py --source). No default: not needed.
    ZC_INSTALL       Star Wars Zero Company install folder (the one containing SWZeroCompany/).
                     Default for this and the next three: where a Steam library of this PC has it.
    BF2_INSTALL      Star Wars Battlefront II (2017) install folder (the one containing Data/layout.toc),
                     read by tools/bf2-anim.
    JS_INSTALL       Star Wars Jedi: Survivor's install folder, read by tools/js-anim.
    SF_DATA          Starfield's Data folder, read by tools/sf-anim.
What the builds read from those installs is kept in .local/store (STORE, stored()), so once read the
builds no longer need the games.
"""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env_path(name, *candidates):
    value = os.environ.get(name)
    if value:
        return Path(value)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def registry(key, value):
    """A path in Windows' registry (the machine's or the user's, 32 or 64 bit), or None."""
    try:
        import winreg
    except ImportError:
        return None
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for view in (winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
            try:
                with winreg.OpenKey(root, key, 0, winreg.KEY_READ | view) as k:
                    found = str(winreg.QueryValueEx(k, value)[0]).strip().strip('"')
                    if found:
                        return Path(found)
            except OSError:
                pass
    return None


def steam_libraries():
    """Every Steam library's steamapps/common on this PC."""
    steam = registry(r"SOFTWARE\Valve\Steam", "InstallPath") or registry(r"SOFTWARE\Valve\Steam", "SteamPath")
    if not steam:
        return []
    roots = [steam]
    for listing in (steam / "steamapps" / "libraryfolders.vdf", steam / "config" / "libraryfolders.vdf"):
        try:
            text = listing.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        roots += [Path(m.replace("\\\\", "\\")) for m in re.findall(r'"path"\s+"([^"]+)"', text)]
    seen, found = set(), []
    for root in roots:
        common = root / "steamapps" / "common"
        name = os.path.normcase(str(common))
        if name not in seen and common.is_dir():
            seen.add(name)
            found.append(common)
    return found


def _steam(name):
    """Where a game is, or would be, in this PC's Steam libraries."""
    places = [library / name for library in steam_libraries()]
    return next((p for p in places if p.exists()), places[0] if places else Path("C:/") / name)


# Everything kept out of git: never tracked, never shared (docs/publishing.md). Each folder of
# .local/assets is laid over its tracked counterpart under assets/ when a package is built.
LOCAL = Path(os.environ["JK2MODS_LOCAL"]) if os.environ.get("JK2MODS_LOCAL") else ROOT / ".local"
GAMEDATA = _env_path("JK2_GAMEDATA", LOCAL / "game")
LOCAL_ASSETS = LOCAL / "assets"
OUT = LOCAL / "out"
MODS = LOCAL / "mods"
DEPS = LOCAL / "deps"


def out(tool):
    """A tool's working folder, .local/out/<tool> (made if missing)."""
    path = OUT / tool
    path.mkdir(parents=True, exist_ok=True)
    return path
# The raw files the builds read from other games' installs, kept the first time they are read so that
# the builds run without the games (the mods are not distributed). .local/store/<game>/<path in the game>;
# a game's archives are opened only for what is not here yet.
STORE = LOCAL / "store"


def stored(game, path, read):
    """The bytes of one file of a game: from the store, or read(), kept in the store first. Several processes
    may want the same file at once: each writes its own copy, and the first one done is the one kept."""
    dest = STORE / game / path.lstrip("/").replace(":", "_")
    if dest.exists():
        try:
            return dest.read_bytes()
        except PermissionError:                                 # another process is just putting it there
            pass
    data = read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    tmp.write_bytes(data)
    try:
        tmp.rename(dest)                                        # (on Windows: refused if it is there)
    except OSError:
        tmp.unlink(missing_ok=True)
        if not dest.exists():
            raise
    return data


def asset_files(name):
    """[(path inside the package, file)] of assets/<name> and .local/assets/<name>, the local ones last
    (they win where both have a path)."""
    out = {}
    for root in (ROOT / "assets" / name, LOCAL_ASSETS / name):
        if root.exists():
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    out[p.relative_to(root).as_posix()] = p
    return sorted(out.items())
BASE = GAMEDATA / "base"
JK2_SOURCECODE = Path(os.environ["JK2_SOURCECODE"]) if os.environ.get("JK2_SOURCECODE") else None
ZC_INSTALL = _env_path("ZC_INSTALL", _steam("Star Wars Zero Company"))
ZC_PAKS = ZC_INSTALL / "SWZeroCompany" / "Content" / "Paks"
ZC_EXE = ZC_INSTALL / "SWZeroCompany" / "Binaries" / "Win64" / "SWZeroCompany.exe"
ZC_PDB = ZC_EXE.with_suffix(".pdb")
BF2_INSTALL = _env_path("BF2_INSTALL", _steam("STAR WARS Battlefront II"))
JS_INSTALL = _env_path("JS_INSTALL", _steam("Jedi Survivor"))
SF_DATA = _env_path("SF_DATA", _steam("Starfield/Data"))


if __name__ == "__main__":
    for key in ("GAMEDATA", "OUT", "MODS", "DEPS", "STORE", "ZC_PAKS", "ZC_EXE", "BF2_INSTALL"):
        path = globals()[key]
        print(f"{key:15} {'ok     ' if path.exists() else 'MISSING'} {path}")
