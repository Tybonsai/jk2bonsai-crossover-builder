"""Put together the private mods from what the builders made, in .local/mods/.

    python tools/mods/build_mods.py                         # all four into .local/mods/
    python tools/mods/build_mods.py --mods creator,saber    # only these

It only builds: placing the mods in a game folder is done by hand (the user, 2026-12-02). Each mod's
folder in .local/mods/ holds its packages under base/, the folder they go in, and
.local/mods/README.txt, written on every build, says what each is, what it needs and what not to
place with it. .local/mods/zip-output/zc-mods-base.zip, also written on every build, holds the packages of all
but the optional override, to unpack straight into base/ (the user, 2026-12-03; in zip-output/ since
2026-12-05, the user). install() is for
the tests' and play.py's throwaway game folders.

The mods (README.md in this folder says what each is for and where it works). Each is something a
player may want without the others, and each stops working on its own kind of server: the plain
data keeps working where code is refused (2026-12-03, the user: "as modular as possible").

  creator     Custom Character, base/zc_characters_*.pk3: the Zero Company skeleton beside the
              stock one, the creator's parts, its cloth and hair physics settings, and the menus
              (the Zero Company menu theme: a stylesheet and its art, which only this engine's
              menu model reads; the creator's screen is the engine's). The parts and the menus go together: neither is any use alone.
  animations  Player animations, base/zc_player_animations.pk3: both skeletons with the
              Battlefront II clips appended, the animation table and the movement sets. The
              engine's own game code (assetsmv2.pk3) reads them: in a game you host its server
              chooses the new animations itself (g_moveSets 1), on anyone else's server its client
              code translates what that server sends.
  saber       Saber, base/zc_saber.pk3: the Zero Company blade's textures and shader (data only;
              the engine's client code draws it).
  override    Client code override, base/zc_client_override.pk3 (optional): this engine's
              cgame.qvm with "override server cgame", for servers that bring client code of their
              own. It is the build's client code: replace it with every new engine.

No longer built (2026-12-03; their last builds are in .local/mods/archive/, their code in git):
the five ready-made characters (the user wants only the creator's parts), Visual animations
(Battlefront II clips in the stock slots: Player animations does more with this engine), Full
animations (client-side) and Gameplay animations (one package now, with the engine's own game
code) and In-game menus (assetsmv2.pk3 carries the same ui.qvm).

Inputs (build them first): tools/mods/build_skeletons.py all; .local/out/zc-anim/parts/zcm_parts.pk3
(zc_parts.py); the menu packages .local/out/zc-menu-theme/zc_menus/zz_ze_zcmenus.pk3 and
.local/out/zc-anim/creator/zz_zd_creator.pk3; the QVMs of build/<dir>/src/mvsdk/code/vm (cmake
target qvms); assets/zcsaber with the ignored .local/assets/zcsaber laid over it
(jk2paths.asset_files).
Nothing here is part of the engine: the engine is the distributable JK2MV fork (see README.md).
"""
import argparse
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
import jk2paths  # noqa: E402
import reskeleton  # noqa: E402

OUT = jk2paths.MODS
ARCHIVE = OUT / "archive"
SKELETONS = jk2paths.out("mods") / "skeletons"
ZC_ANIM = jk2paths.out("zc-anim")
MENUS = [jk2paths.out("zc-anim") / "creator" / "zz_zd_creator.pk3",          # lower precedence first
         jk2paths.out("zc-menu-theme") / "zc_menus" / "zz_ze_zcmenus.pk3"]
# Zero Company's menu audio, which the menus play: (package in the install's base/, file in it, where the menus
# package carries it). The audio port made these packages for the shared install, where they replace the stock
# sounds for every menu; a game folder without them (the tests', .local/out/mods/play) played JK2's own click and
# hover and no menu music. The menus package carries them at paths of their own, and its menus point there.
MENU_AUDIO = [("zz_menutheme.pk3", "music/mp/zcmenu.mp3", "music/mp/zcmenu.mp3"),
              ("zz_zc_select.pk3", "sound/interface/button1.wav", "sound/mvtheme/button1.wav"),
              ("zz_zc_hover.pk3", "sound/interface/menuroam.wav", "sound/mvtheme/menuroam.wav")]


def theme(out):
    """The menu packages as one: the Zero Company theme (its stylesheet, ui/themes/, and its art) and the
    creator's own files, with the theme's menu audio at paths of its own. The menus themselves are the
    engine's menu model; a package with a menu or menu list at a stock path is refused."""
    files = {}
    for pk3 in MENUS:
        with zipfile.ZipFile(pk3) as z:
            for name in z.namelist():
                if not name.endswith("/"):
                    files[name] = z.read(name)
    moved = {}
    # the menu audio, and the menus' references to the stock paths it replaces (with and without the extension)
    audio = 0
    for pk3, inside, where in MENU_AUDIO:
        source = Path(jk2paths.GAMEDATA) / "base" / pk3
        try:
            with zipfile.ZipFile(source) as z:
                files[where] = z.read(inside)
        except (OSError, KeyError, zipfile.BadZipFile) as error:
            print(f"  {out.name}: menu audio {inside} not taken from {source} ({error}): the stock sound plays")
            continue
        audio += 1
        if inside != where:
            moved[inside] = where
            moved[inside.rsplit(".", 1)[0]] = where.rsplit(".", 1)[0]
    text = re.compile("|".join(re.escape(k) for k in sorted(moved, key=len, reverse=True)), re.I)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(files.items()):
            if name in [w for _p, _i, w in MENU_AUDIO]:
                z.writestr(name, data)
                continue
            if moved and name.lower().endswith((".menu", ".txt", ".style")):
                data = text.sub(lambda m: moved[next(k for k in moved if k.lower() == m.group(0).lower())],
                                data.decode("latin1")).encode("latin1")
            z.writestr(moved.get(name, name), data)
    stock = [n for n in files if n not in moved and re.match(r"ui/(jk2mp|jk2mv)[^/]*\.txt$|ui/(jk2mp|jk2mv)/", n, re.I)]
    if stock:
        raise SystemExit(f"{out.name}: still at stock paths: {stock}")
    print(f"  {out.name}: {len(files)} files, {len(moved)} references moved to the menus' own sounds, "
          f"{audio} of {len(MENU_AUDIO)} menu sounds")


def find_qvms():
    for b in sorted((ROOT / "build").glob("*")):
        vm = b / "src" / "mvsdk" / "code" / "vm"
        if all((vm / f).exists() for f in ("jk2mpgame.qvm", "cgame.qvm", "ui.qvm")):
            return vm
    raise SystemExit("MVSDK QVMs not found: build the cmake target qvms first")


def fresh(folder):
    """An empty folder for a mod's packages. The old packages are removed, never written over:
    test folders hold hard links to them (install with link=True), and a link keeps the file it
    was made of. Windows cannot remove a file a running game has open, and writing over it would
    change the package under that game: stop instead."""
    for old in sorted(folder.parent.rglob("*")) if folder.parent.exists() else ():
        if old.is_file():
            try:
                old.unlink()
            except OSError as error:
                raise SystemExit(f"{old} is open in a running game (a test in progress?): close it and build again ({error})")
    shutil.rmtree(folder.parent, ignore_errors=True)
    folder.mkdir(parents=True)


def creator():
    folder = OUT / FOLDERS["creator"] / "base"
    fresh(folder)
    # the skeleton the parts are made for, with JK2's own animations: Player animations brings it again
    # with the new ones and sorts after it (zc_player_* > zc_characters_*), so this one counts only without it
    shutil.copy2(SKELETONS / "zc_characters_skeleton.pk3", folder)
    reskeleton.reskeleton(ZC_ANIM / "parts" / "zcm_parts.pk3", folder / "zc_characters_parts.pk3")
    theme(folder / "zc_characters_menus.pk3")
    # per item physics settings (tr_clothphys.cpp reads clothphysics/<key>.cfg; clothphys_save writes them into
    # the home folder, which outranks this)
    settings = sorted((ROOT / "tools" / "zc-anim" / "physics_settings").glob("*.cfg"))
    with zipfile.ZipFile(folder / "zc_characters_physics.pk3", "w", zipfile.ZIP_DEFLATED) as z:
        for cfg in settings:
            z.write(cfg, f"clothphysics/{cfg.name}")
    print(f"  zc_characters_physics.pk3: {len(settings)} physics settings files")
    return folder.parent


# JK2MV loads game modules from a pk3 in base/ only if the pk3 says which game version they are for.
# This engine also reads two requests there, each with a switch of its own (files.cpp):
#   override server cgame        this pk3's cgame.qvm goes before a server's own client code (mv_baseClientCode, on)
#   override server animations   its skeletons and animation.cfg go before a server mod's (mv_baseAnimations, off)
MV_INFO = "compatible 1.04\n"
MV_INFO_CODE = MV_INFO + "override server cgame\n"
MV_INFO_ANIMS = MV_INFO + "override server animations\n"


def animations():
    """Both skeletons and the animation table, every clip at its full length (build_skeletons.py's
    gameplay set). The engine's own game code reads them, on a server and on a client."""
    folder = OUT / FOLDERS["animations"] / "base"
    fresh(folder)
    with zipfile.ZipFile(SKELETONS / "zc_gameplay_animations.pk3") as src, \
            zipfile.ZipFile(folder / "zc_player_animations.pk3", "w", zipfile.ZIP_DEFLATED) as z:
        for info in src.infolist():
            z.writestr(info, src.read(info))
        z.writestr("mv.info", MV_INFO_ANIMS)
    print("  zc_player_animations.pk3: the skeletons and the animation table, mv.info")
    return folder.parent


def saber():
    """The Zero Company blade's textures and shader. Not assets/zcsaber's ui/ menus: the saber's
    settings are in the menu theme (Custom Character), and those stock-path copies would replace
    JK2's own settings menus for everyone without it."""
    folder = OUT / FOLDERS["saber"] / "base"
    fresh(folder)
    count = 0
    with zipfile.ZipFile(folder / "zc_saber.pk3", "w", zipfile.ZIP_DEFLATED) as z:
        for name, p in jk2paths.asset_files("zcsaber"):
            if not name.lower().startswith("ui/"):
                z.write(p, name)
                count += 1
    print(f"  zc_saber.pk3: {count} files")
    return folder.parent


def override():
    """cgame.qvm, which the engine itself has in assetsmv2.pk3, once more with "override server
    cgame": the engine has no such request for its own package."""
    folder = OUT / FOLDERS["override"] / "base"
    fresh(folder)
    vm = find_qvms()
    with zipfile.ZipFile(folder / "zc_client_override.pk3", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(vm / "cgame.qvm", "vm/cgame.qvm")
        z.writestr("mv.info", MV_INFO_CODE)
    print(f"  zc_client_override.pk3: cgame.qvm from {vm}")
    return folder.parent


BUILDERS = {"creator": creator, "animations": animations, "saber": saber, "override": override}
FOLDERS = {"creator": "zc-custom-character", "animations": "zc-player-animations", "saber": "zc-saber",
           "override": "zc-client-override"}


# the packages each mod owns in a game folder (and its names before 2026-11-29), replaced on install
OWNS = {"zc-custom-character": ("zc_characters_*.pk3", "zcmod1_*.pk3"),
        "zc-player-animations": ("zc_player_animations.pk3",),
        "zc-saber": ("zc_saber.pk3",),
        "zc-client-override": ("zc_client_override.pk3",)}


def install(mod_dir, gamedata, link=False):
    """Copy a built mod into a game folder, replacing earlier copies of its packages. link: hard
    links instead of copies where the folder is on the same drive (a throwaway test folder: the
    parts package alone is 900 MB). A rebuild removes the old packages and writes new files (see
    fresh), so a link never changes under a running game."""
    for sub in mod_dir.iterdir():
        dest = gamedata / sub.name
        dest.mkdir(parents=True, exist_ok=True)
        for pattern in OWNS[mod_dir.name]:
            for old in dest.glob(pattern):
                old.unlink()
        for pk3 in sub.glob("*.pk3"):
            if link:
                try:
                    os.link(pk3, dest / pk3.name)
                    continue
                except OSError:
                    pass                                         # another drive: copy
            shutil.copy2(pk3, dest / pk3.name)
        print(f"  installed {mod_dir.name} into {dest}")


# What .local/mods/README.txt says about each mod, in the order a player would place them.
GUIDE = [
    ("creator", "Custom Character",
     "The Custom Character creator: its parts, the Zero Company skeleton they are made for, their cloth and hair\n"
     "physics settings, and the Zero Company menus the creator is in (main menu: Settings, Player).",
     "jk2bonsai. Other players see your character only if they have jk2bonsai and this mod too.",
     "Any 1.04 server that is not pure. In game the menus are jk2bonsai's own, except on a server whose mod\n"
     "             brings menus of its own: there the creator is on the main menu only."),
    ("animations", "Player animations",
     "Battlefront II and other games' clips: movement per direction and weapon, idles, weapon poses, the rifle's\n"
     "raise, thrown mines. Hosting a game, jk2bonsai's own server code chooses them; on anyone else's server\n"
     "its client code shows them from what the server sends (nothing the server times changes). Lightsaber\n"
     "swings are JK2's everywhere. Switches: Settings, Game (Animations).",
     "jk2bonsai.",
     "Any 1.04 server that is not pure. Where a server brings its own client code you see JK2's animations\n"
     "             unless you also place the client code override; where its mod brings animations of its own, the\n"
     "             mod's play (mv_baseAnimations 1 puts these in their place)."),
    ("saber", "Saber",
     "The Zero Company lightsaber blade (textures and shader); cg_saberStyle 0 gives JK2's back.",
     "jk2bonsai.",
     "Any 1.04 server that is not pure. Where a server brings its own client code: only with the override."),
    ("override", "Client code override (optional)",
     "jk2bonsai's client code once more, marked to be used even where a server brings client code of its own,\n"
     "so that the animations and the saber show there too (that server's own HUD and effects then do not).\n"
     "mv_baseClientCode 0 turns it off without removing it. It is the client code of the engine it was built\n"
     "with: when you update jk2bonsai, build and place it again, or remove it.",
     "jk2bonsai.",
     "Any 1.04 server that is not pure."),
]
# Packages from before, not part of any mod now, that get in the way when found in a game folder: as the
# README names them, why, and the packages in base/ they are (a folder beside base/ is named, not matched).
OBSOLETE = [
    ("base/zc_characters_captainrex.pk3, _clo010, _clonetrooper, _hawks, _mandalorian",
     "the five ready-made characters, no longer built",
     ["zc_characters_captainrex.pk3", "zc_characters_clo010.pk3", "zc_characters_clonetrooper.pk3",
      "zc_characters_hawks.pk3", "zc_characters_mandalorian.pk3"]),
    ("base/zc_visual_animations*.pk3", "Visual and Full animations: Player animations, Saber and the override took their place",
     ["zc_visual_animations*.pk3"]),
    ("base/zc_gameplay_*.pk3, zcgameplay/", "Gameplay animations: Player animations took its place", ["zc_gameplay_*.pk3"]),
    ("base/zc_ingame_menus.pk3", "In-game menus: the engine's own assetsmv2.pk3 has the same menu code", ["zc_ingame_menus.pk3"]),
    ("base/zz_zz_zz_zcsaber.pk3", "the first saber prototype: its cgame.qvm loads last and overrides the mods' client code",
     ["zz_zz_zz_zcsaber.pk3"]),
    ("base/aa_*.pk3", "the old standalone Zero Company character imports", ["aa_*.pk3"]),
    ("base/zcmod1_*.pk3, zcmod2a_*.pk3, zcmod2b_*.pk3", "the mods' names before 2026-11-29",
     ["zcmod1_*.pk3", "zcmod2a_*.pk3", "zcmod2b_*.pk3"]),
]


def obsolete_in(base):
    """The obsolete packages in a game folder's base/, with why: [(path, why)]."""
    return [(p, why) for _name, why, globs in OBSOLETE for g in globs for p in sorted(Path(base).glob(g))]


# The mods in one zip, every package at its top, to unpack straight into a game folder's base/. The optional
# override is not in it: it pins the client code of the build it was made from (see GUIDE), so it is placed
# on purpose, by hand.
ZIP = OUT / "zip-output" / "zc-mods-base.zip"
IN_ZIP = ("creator", "animations", "saber")


def write_zip():
    packages = []
    for key in IN_ZIP:
        folder = OUT / FOLDERS[key] / "base"
        found = sorted(folder.glob("*.pk3")) if folder.exists() else []
        if not found:
            print(f"  {ZIP.name}: {key} is not built, so not in it")
        packages += found
    ZIP.parent.mkdir(exist_ok=True)
    part = ZIP.with_suffix(".zip.part")
    # stored, not compressed: a pk3 is a zip already
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for p in packages:
            z.write(p, p.name)
    part.replace(ZIP)
    print(f"wrote {ZIP} ({len(packages)} packages, {ZIP.stat().st_size / 1048576:.0f} MB)")


def write_guide():
    """.local/mods/README.txt: what to place where, from what is in .local/mods now."""
    lines = ["The private mods, as built by tools/mods/build_mods.py. NEVER share or publish these: they hold",
             "files taken from other games.",
             "",
             "Placing them: copy the packages under each mod's base/ folder into the base folder of the game folder",
             "you play from (an installed jk2bonsai: <install folder>\\base). A mod is all of its packages: place",
             "them together, and when replacing a mod, delete its old packages first. Any of the mods works without",
             "the others; all of them together is the whole set.",
             "",
             f"All at once: zip-output\\{ZIP.name} holds every package of " + ", ".join(t for k, t, *_ in GUIDE if k in IN_ZIP) + ",",
             "with nothing around them: unpack it straight into base\\ (replacing the files there). The client code",
             "override is not in it: place that by hand if you want it.",
             ""]
    for key, title, what, needs, where in GUIDE:
        folder = OUT / FOLDERS[key]
        lines += [f"== {title}    (.local/mods/{FOLDERS[key]}/)", ""]
        lines += [f"   {l}" for l in what.split("\n")]
        lines += ["", f"   Needs:    {needs}", f"   Works on: {where}", "", "   Files:"]
        files = sorted(folder.rglob("*.pk3")) if folder.exists() else []
        if not files:
            lines.append("     (not built yet)")
        for p in files:
            size = p.stat().st_size / 1048576
            lines.append(f"     {p.relative_to(folder).as_posix():50} {size:8.1f} MB")
        lines.append("")
    lines += ["== Remove these if a game folder still has them", ""]
    for name, why, _globs in OBSOLETE:
        lines += [f"   {name}", f"      {why}"]
    lines += ["",
              "archive/ holds the last builds of the mods that are no longer built. Do not place them.",
              "",
              "The servers must not be pure (sv_pure 0): a pure server only lets players load packages it has itself.",
              ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "README.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT / 'README.txt'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mods", default=",".join(BUILDERS), help="the mods to build")
    ap.add_argument("--packages-only", action="store_true", help="no zip of them all and no README (tools/builder)")
    args = ap.parse_args()
    names = [m.strip() for m in args.mods.split(",") if m.strip()]
    for name in names:
        if name not in BUILDERS:
            raise SystemExit(f"unknown mod {name}: {', '.join(BUILDERS)}")
    for name in names:
        print(name)
        BUILDERS[name]()
    if not args.packages_only:
        write_zip()
        write_guide()


if __name__ == "__main__":
    main()
