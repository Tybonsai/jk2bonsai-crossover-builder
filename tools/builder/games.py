"""The games the builder reads, where they are on this PC, and what each one is for.

    python tools/builder/games.py            # what is installed, and what would be missing
    python tools/builder/games.py --json     # the same for the builder's window

A game counts as installed only when the data files a build reads are there: Steam leaves a game's
folder behind after uninstalling it, with little more than steam_appid.txt inside, and makes the
folder before a download is done.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jk2paths import registry, steam_libraries  # noqa: E402

GB = 1 << 30
ADDON = Path(__file__).resolve().parents[2]      # the download's folder (addon.txt in it), or this repository


class Game:
    """key: its name on the command line; env: the variable jk2paths.py reads its folder from; files: what
    a build reads, relative to the folder, each a glob (all must be there); required: nothing can be
    built without it; needs: another game without which this one adds nothing; gives, without: for the
    player, what it adds and what they have in its place."""

    def __init__(self, key, title, env, folders, files, registry=(), required=False, needs=None, gives=(), without=""):
        self.key, self.title, self.env, self.folders, self.files = key, title, env, folders, files
        self.registry, self.required, self.needs = registry, required, needs
        self.gives, self.without = gives, without

    def missing(self, folder):
        """The first thing a build reads that is not in this folder, or None: the game is there."""
        for pattern in self.files:
            if not any(p.is_file() and p.stat().st_size for p in Path(folder).glob(pattern)):
                return pattern
        return None


GAMES = [
    Game("jk2", "Star Wars Jedi Knight II: Jedi Outcast", "JK2_GAMEDATA",
         ("Jedi Outcast/GameData", "Star Wars Jedi Knight II - Jedi Outcast/GameData"),
         ("base/assets0.pk3", "base/assets1.pk3", "base/assets2.pk3", "base/assets5.pk3"),
         registry=((r"SOFTWARE\LucasArts Entertainment Company LLC\Star Wars JK II Jedi Outcast\1.0", "Install Path"),
                   (r"SOFTWARE\GOG.com\Games\1428935917", "path")),
         required=True,
         gives=("The game itself (with its 1.04 update)",)),
    Game("zc", "Star Wars Zero Company", "ZC_INSTALL", ("Star Wars Zero Company",),
         ("SWZeroCompany/Content/Paks/pakchunk0-Windows.ucas", "SWZeroCompany/Content/Paks/pakchunk0-Windows.utoc",
          "SWZeroCompany/Content/Paks/pakchunk0-Windows.pak", "SWZeroCompany/Binaries/Win64/SWZeroCompany.exe",
          "SWZeroCompany/Binaries/Win64/SWZeroCompany.pdb"),
         required=True,
         gives=("The character creator, with every head, hairstyle and outfit", "Cloth and hair that move",
                "The menu theme", "The lightsaber blade"),
         without="Nothing can be built: the other games' animations are fitted to its characters' skeleton too."),
    Game("bf2", "Star Wars Battlefront II (2017)", "BF2_INSTALL", ("STAR WARS Battlefront II",),
         ("Data/layout.toc", "Data/Win32/**/cas_01.cas"),
         registry=((r"SOFTWARE\EA Games\STAR WARS Battlefront II", "Install Dir"),),
         gives=("Running, walking and crouching in every direction with guns and lightsabers",
                "Stances for the three lightsaber styles", "Holding, firing and switching guns, thrown detonators"),
         without="Jedi Knight II's own animations with a gun or a lightsaber in the hand."),
    Game("sf", "Starfield", "SF_DATA", ("Starfield/Data",),
         ("Starfield - Animations.ba2",),
         gives=("Running and walking with empty hands",),
         without="Jedi Knight II's own run and walk with empty hands."),
    Game("js", "Star Wars Jedi: Survivor", "JS_INSTALL", ("Jedi Survivor",),
         ("SwGame/Content/Paks/*.utoc", "SwGame/Content/Paks/*.ucas",
          "Engine/Binaries/ThirdParty/Oodle/Win64/oo2core_8_win64.dll"),
         registry=((r"SOFTWARE\Respawn\Jedi Survivor", "Install Dir"),),
         gives=("Running to the side with empty hands",), needs="sf",
         without="No side step of its own with empty hands: Starfield's forward run, turned to the side."),
]
BY_KEY = {g.key: g for g in GAMES}


def epic_folders():
    """Where the Epic launcher installed anything (its manifests)."""
    folder = Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "Epic" / "EpicGamesLauncher" / "Data" / "Manifests"
    out = []
    for item in folder.glob("*.item") if folder.is_dir() else ():
        try:
            out.append(Path(json.loads(item.read_text(encoding="utf-8"))["InstallLocation"]))
        except (OSError, ValueError, KeyError):
            continue
    return out


def within(game, folder):
    """A folder a player might give for a game, as the folder the build wants: that one, one inside it
    (Starfield's Data, Jedi Knight II's GameData) or the one it is inside (GameData for its base)."""
    folder = Path(folder)
    inner = [folder / Path(f).name for f in game.folders if "/" in f]
    for place in [folder, *inner, *list(folder.parents)[:3]]:
        if game.missing(place) is None:
            return place
    return None


def candidates(game):
    given = os.environ.get(game.env)
    if given:
        yield Path(given)
    for library in steam_libraries():
        for folder in game.folders:
            yield library / folder
    for key, value in game.registry:
        found = registry(key, value)
        if found:
            yield found
    if len(game.folders) and game.key != "jk2":
        yield from epic_folders()


def find(game):
    """(folder, None) of an installed game, or (None, why not): a folder that is there but not whole is
    worth a word, since the player will think the game is installed."""
    partial = None
    for folder in candidates(game):
        whole = within(game, folder) if folder.is_dir() else None
        if whole:
            return whole, None
        if partial is None and folder.is_dir() and any(name in str(folder).replace("\\", "/") for name in game.folders):
            partial = folder
    if partial:
        return None, f"{partial} is there, but the game's files are not: it is not installed, or still installing"
    return None, "not found on this PC"


def engine():
    """jk2bonsai's folder, or None: the packages go into its base folder. The one this add-on is in
    (addons/<this>), which may be a copy that was never installed; else the installed one."""
    beside = ADDON.parents[1]
    if ADDON.parent.name.lower() == "addons" and (beside / "jk2bonsai.exe").is_file():
        return beside
    folder = registry(r"Software\Microsoft\Windows\CurrentVersion\Uninstall\jk2bonsai", "InstallLocation")
    return folder if folder and (folder / "jk2bonsai.exe").is_file() else None


def survey(folders=None):
    """What the window shows for each game. folders: {key: folder} the player chose instead of what was
    found; a wrong one is said to be wrong, never quietly replaced by another."""
    out = []
    for game in GAMES:
        chosen = (folders or {}).get(game.key)
        if chosen:
            folder = within(game, chosen)
            why = None if folder else f"{chosen} does not hold {game.title}"
        else:
            folder, why = find(game)
        out.append({"key": game.key, "title": game.title, "required": game.required, "found": folder is not None,
                    "folder": str(folder) if folder else None, "why": why, "gives": list(game.gives), "without": game.without,
                    "needs": game.needs})
    found = {r["key"] for r in out if r["found"]}
    for row in out:                                              # adds: this game changes what is built
        row["adds"] = row["found"] and (row["needs"] is None or row["needs"] in found)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    for game in GAMES:
        ap.add_argument(f"--{game.key}", metavar="FOLDER", help=game.title)
    args = ap.parse_args()
    rows = survey({g.key: getattr(args, g.key) for g in GAMES if getattr(args, g.key)})
    if args.json:
        home = engine()
        for row in rows:
            row["needs_title"] = BY_KEY[row["needs"]].title if row["needs"] else None
        print(json.dumps({"games": rows, "base": str(home / "base") if home else None}))
        return
    for row in rows:
        print(f"{'found  ' if row['found'] else 'MISSING'}  {row['title']}: {row['folder'] or row['why']}")
        if row["found"] and not row["adds"]:
            print(f"           adds nothing without {BY_KEY[row['needs']].title}")
        if not row["found"]:
            for line in row["gives"]:
                print(f"           you will miss: {line}")
            if row["without"]:
                print(f"           instead: {row['without']}")
    sys.exit(0 if all(r["found"] for r in rows if r["required"]) else 1)


if __name__ == "__main__":
    main()
