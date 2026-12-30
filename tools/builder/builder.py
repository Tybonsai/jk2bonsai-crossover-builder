"""Build the full mods from the games a player owns, and put them in their jk2bonsai.

    python tools/builder/builder.py --work D:/jk2bonsai-build            # build, and place in jk2bonsai's base
    python tools/builder/builder.py --work <folder> --base <folder>      # ... in this base folder
    python tools/builder/builder.py --work <folder> --no-place           # build only
    python tools/builder/builder.py --work <folder> --only menus,saber   # these stages, done or not
    --zc FOLDER, --bf2 FOLDER, ...   a game's folder, where it is not found by itself
    --json                           progress as JSON lines, for the builder's window

Each stage is one of this repository's own builders, run on its own; everything they write goes into the
working folder (JK2MODS_LOCAL, tools/jk2paths.py). A stage that is done is not run again, so a build that
was stopped goes on where it was. What a stage was built from is remembered: with another version of a
game, or another set of games, what depends on it is built again.

JSON lines: {"event": "stage", "stage", "title", "number", "of"}, {"event": "progress", "done": 0..1, "text"},
{"event": "waiting", "text"} (for the player to do something), {"event": "log", "text"},
{"event": "error", "text"}, {"event": "finished", "packages", "base", "missing"}.
"""
import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(HERE))
import games  # noqa: E402

MARK = "jk2bonsai-crossover-builder.json"      # says that a working folder is the builder's own, and what it was built from
# What the packages are made for: the number jk2bonsai expects (BONSAI_CONTENT, src/client/cl_addon.cpp). It
# goes up with the engine's, together with whatever had to change here.
CONTENT = 1
SPACE = 25 * games.GB                # free space a first build asks for
ANIMATED = ("bf2", "sf", "js")       # the games whose clips are optional


class Stage:
    """key, title: for the command line and the window; minutes: about how long (half that on a fast PC),
    for the progress bar;
    commands: scripts under tools/ with their arguments; uses: the games it reads (a change of one of
    them builds it again)."""

    def __init__(self, key, title, minutes, uses, *commands):
        self.key, self.title, self.minutes, self.uses, self.commands = key, title, minutes, uses, commands


PHYSICS = ("zc-anim/zc_physics.py", "apply")
ZC, ALL = ("jk2", "zc"), ("jk2", "zc") + ANIMATED
STAGES = [
    Stage("rules", "Reading the character creator's rules and colours", 1, ZC, ("zc-anim/zc_custom.py",)),
    Stage("skeleton", "Fitting the skeleton", 0.5, ZC, ("mods/build_skeletons.py", "character")),
    Stage("animations", "Fitting the animations", 1, ALL, ("mods/build_skeletons.py", "gameplay")),
    Stage("parts", "Building heads, hair and outfits", 44, ZC, ("zc-anim/zc_parts.py", "build", "--lean")),
    Stage("physics", "Adding cloth and hair physics", 9, ZC, PHYSICS, ("zc-anim/zc_parts.py", "pack")),
    Stage("menus", "Building the menus", 0.5, ALL, ("zc-anim/build_zc_creator_menu.py",), ("zc-menu-theme/build_zc_menus.py",)),
    Stage("saber", "Baking the lightsaber", 2, ZC, ("saber-zc/extract_blade.py",), ("saber-zc/bake_zc_saber.py",),
          ("saber-rgb/bake_saber_params.py",)),
    Stage("packages", "Putting the packages together", 2, ALL, ("mods/build_mods.py", "--mods", "creator,animations,saber", "--packages-only")),
]
COUNT = re.compile(r"^(read|building) (\d+) of (\d+) kits")
FAILED = re.compile(r"^(\d+) parts built, (\d+) failed")


class Stop(Exception):
    """An end the player is told about in words."""


class Report:
    def __init__(self, as_json, log):
        self.as_json, self.log = as_json, log

    def __call__(self, event, **what):
        if event == "log":
            self.log.write(what["text"] + "\n")
            self.log.flush()
        if self.as_json:
            print(json.dumps({"event": event, **what}), flush=True)
        elif event == "stage":
            print(f"[{what['number']}/{what['of']}] {what['title']}", flush=True)
        elif event == "progress" and what.get("text"):
            print(f"      {what['done']:4.0%}  {what['text']}", flush=True)
        elif event in ("error", "finished", "waiting"):
            print("\n" + (what.get("text") or json.dumps(what, indent=1)), flush=True)


def signature(game, folder):
    """What tells one version of an installed game from another: its data files' sizes and dates."""
    files = sorted({p for pattern in games.BY_KEY[game].files for p in Path(folder).glob(pattern)})
    return [str(folder)] + [[p.name, p.stat().st_size, int(p.stat().st_mtime)] for p in files]


def working_folder(folder, found):
    """(folder, its record). An empty or new folder becomes the builder's; one with anything else in it is
    refused, since the builder clears what it made from an older version of a game."""
    folder = folder.resolve()
    mark = folder / MARK
    if mark.exists():
        try:
            record = json.loads(mark.read_text(encoding="utf-8"))
        except ValueError:
            record = {}
    elif folder.exists() and any(folder.iterdir()):
        raise Stop(f"{folder} already has other files in it. Choose an empty folder for the builder to work in.")
    else:
        record = {}
    folder.mkdir(parents=True, exist_ok=True)
    now = {key: signature(key, path) for key, path in found.items()}
    before = record.get("games", {})
    if any(key in before and before[key] != now.get(key) for key in ("jk2", "zc")):
        for made in ("out", "store", "assets", "mods"):            # everything is made from these two
            shutil.rmtree(folder / made, ignore_errors=True)
        record = {}
    for key, sub in (("bf2", "bf2-anim"), ("sf", "sf-anim"), ("js", "js-anim")):
        if key in before and key in now and before[key] != now[key]:
            shutil.rmtree(folder / "out" / sub, ignore_errors=True)
            for kept in {"sf": ("starfield",), "js": ("jedi-survivor",)}.get(key, ()):
                shutil.rmtree(folder / "store" / kept, ignore_errors=True)
    record["games"] = now
    record.setdefault("done", {})
    save(folder, record)
    return folder, record


def save(folder, record):
    part = folder / (MARK + ".part")
    part.write_text(json.dumps(record, indent=1), encoding="utf-8")
    part.replace(folder / MARK)


def environment(work, found):
    env = dict(os.environ, JK2MODS_LOCAL=str(work), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               JK2MODS_GAMES=",".join(k for k in ANIMATED if k in found))
    for key, folder in found.items():
        env[games.BY_KEY[key].env] = str(folder)
    # the download brings two built helpers in bin/; run from the sources, they are the repository's own
    natives = "CUE4Parse-Natives.dll"
    for name, helper in (("JK2MODS_MESH_EXPORTER", HERE / "bin" / "export-mesh.exe"), ("ZC_ACL_DLL", HERE / "bin" / natives),
                         ("ZC_ACL_DLL", TOOLS.parent / ".local" / "deps" / "CUE4Parse-Natives" / natives)):
        if name not in env and helper.exists():
            env[name] = str(helper)
    return env


def end_together():
    """Every process this one starts ends with it, however it ends: scripts left running would write into the
    working folder beside the next build's."""
    from ctypes import wintypes
    class Limits(ctypes.Structure):                              # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = [("times", ctypes.c_int64 * 2), ("flags", wintypes.DWORD), ("sets", ctypes.c_size_t * 2),
                    ("processes", wintypes.DWORD), ("affinity", ctypes.c_size_t), ("classes", wintypes.DWORD * 2),
                    ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    limits = Limits(flags=0x2000)                                # KILL_ON_JOB_CLOSE: when our handle goes, with us
    job = kernel.CreateJobObjectW(None, None)
    return bool(job and kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
                and kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()))


def jobs():
    """How many kits to build at a time: a process takes up to 1.5 GB and a processor core."""
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in (
            "total", "free", "total_page", "free_page", "total_virtual", "free_virtual", "extended")]
    memory = Memory(length=ctypes.sizeof(Memory))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    return max(1, min(6, (os.cpu_count() or 2) // 2, memory.free // (3 * games.GB // 2)))


def run(command, env, report, progress):
    """One script; its output goes to the log. Its last lines are what a failure is explained with."""
    if "--lean" in command or command == PHYSICS:
        command = (*command, "--jobs", str(jobs()))
    report("log", text=f"> {' '.join(command)}")
    child = subprocess.Popen([sys.executable, str(TOOLS / command[0]), *command[1:]], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    last, failed = deque(maxlen=12), 0
    try:
        for line in child.stdout:
            line = line.rstrip().rsplit("\r", 1)[-1]
            if not line:
                continue
            last.append(line)
            report("log", text=line)
            count, end = COUNT.match(line), FAILED.match(line)
            if count:
                done = int(count[2]) / int(count[3])
                if count[1] == "read":
                    progress(0.15 * done, f"reading the game's models: {count[2]} of {count[3]}")
                else:
                    progress(0.15 + 0.85 * done, f"{count[2]} of {count[3]} sets of parts built")
            if end:
                failed = int(end[2])
    except BaseException:
        child.kill()
        raise
    if child.wait():
        raise Stop("\n".join(last) or f"{command[0]} stopped with code {child.returncode}")
    return failed


def build(args, report, found, work, record):
    env = environment(work, found)
    only = set(args.only.split(",")) if args.only else None
    unknown = (only or set()) - {s.key for s in STAGES}
    if unknown:
        raise Stop(f"no such stage: {', '.join(sorted(unknown))}")
    total, before, rebuilt = sum(s.minutes for s in STAGES), 0, False
    for number, stage in enumerate(STAGES, 1):
        inputs = {key: record["games"].get(key) for key in stage.uses}
        wanted = stage.key in only if only else record["done"].get(stage.key) != inputs or (stage.key == "packages" and rebuilt)
        if wanted:
            report("stage", stage=stage.key, title=stage.title, number=number, of=len(STAGES))
            record["done"].pop(stage.key, None)
            save(work, record)
            for i, command in enumerate(stage.commands):
                def progress(share, text, i=i):
                    report("progress", done=(before + stage.minutes * (i + share) / len(stage.commands)) / total, text=text)
                failed = run(command, env, report, progress)
                if failed:
                    report("log", text=f"{failed} parts could not be built")
                    record["failed_parts"] = failed
                elif stage.key == "parts":
                    record.pop("failed_parts", None)
            record["done"][stage.key] = inputs
            save(work, record)
            rebuilt = True
        before += stage.minutes
        report("progress", done=before / total, text="")


def replace(part, target, report):
    """part in target's place. The game keeps the packages it has loaded open: wait until it is closed, so that
    a long build does not end in "try again"."""
    told = False
    while True:
        try:
            os.replace(part, target)
            return
        except PermissionError:
            if not in_use(target):
                raise
            if not told:
                report("waiting", text="Close jk2bonsai to finish: it is using the packages this build replaces.")
                told = True
            time.sleep(2)


def in_use(path):
    """Whether another program has the file open (a sharing violation), not that it may not be written."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.CreateFileW(str(path), 0x00010000, 0, None, 3, 0, None)      # DELETE, shared with nobody
    if handle != ctypes.c_void_p(-1).value:
        kernel.CloseHandle(handle)
        return False
    return ctypes.get_last_error() in (32, 33)


def tell_the_game(placed):
    """What was built, for the game (built.txt beside addon.txt, src/client/cl_addon.cpp): it says when the
    packages are for an older version. Nothing to tell when this is not an add-on's folder."""
    if (games.ADDON / "addon.txt").is_file():
        lines = [f"content {CONTENT}"] + [f'package "{name}"' for name in placed]
        (games.ADDON / "built.txt").write_text("\n".join(lines) + "\n", encoding="ascii")


def place(work, base, report):
    """The packages into jk2bonsai's base folder: all copied in full before the first takes its old one's place."""
    env = dict(os.environ, JK2MODS_LOCAL=str(work))
    code = "import json, sys; sys.path.insert(0, sys.argv[1]); import build_mods as b; " \
           "print(json.dumps([[b.FOLDERS[k], b.OWNS[b.FOLDERS[k]]] for k in b.IN_ZIP]))"
    owns = json.loads(subprocess.run([sys.executable, "-c", code, str(TOOLS / "mods")], env=env, capture_output=True,
                                     text=True, check=True).stdout.strip().splitlines()[-1])
    new = {folder: sorted((work / "mods" / folder / "base").glob("*.pk3")) for folder, _patterns in owns}
    placed = [pk3.name for packages in new.values() for pk3 in packages]
    parts = [base / (name + ".part") for name in placed]
    try:
        base.mkdir(parents=True, exist_ok=True)
        for pk3, part in zip((p for packages in new.values() for p in packages), parts):       # all of them beside
            shutil.copyfile(pk3, part)                                                         # the old ones first
        for name, part in zip(placed, parts):
            replace(part, base / name, report)
        for folder, patterns in owns:                              # what an older build had and this one does not
            for old in (o for pattern in patterns if new[folder] for o in base.glob(pattern)):
                if old.name not in placed:
                    old.unlink()
    except OSError as error:
        why = "Close jk2bonsai if it is running, then build again" if isinstance(error, PermissionError) else str(error)
        raise Stop(f"The packages could not be put in {base}. {why}: what is built already is kept.") from error
    finally:
        for part in parts:
            part.unlink(missing_ok=True)
    report("log", text=f"placed in {base}: {', '.join(placed)}")
    try:
        tell_the_game(placed)
    except OSError as error:
        report("log", text=f"built.txt could not be written: {error}")
    return placed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True, help="the builder's working folder")
    ap.add_argument("--base", type=Path, help="the base folder the packages go in (default: the installed jk2bonsai's)")
    ap.add_argument("--no-place", action="store_true")
    ap.add_argument("--only", help="comma separated stages: " + ", ".join(s.key for s in STAGES))
    ap.add_argument("--json", action="store_true")
    for game in games.GAMES:
        ap.add_argument(f"--{game.key}", metavar="FOLDER", help=game.title)
    args = ap.parse_args()
    end_together()
    rows = games.survey({g.key: getattr(args, g.key) for g in games.GAMES if getattr(args, g.key)})
    found = {r["key"]: r["folder"] for r in rows if r["found"]}
    report = Report(args.json, open(os.devnull, "w"))
    try:
        for row in rows:
            if not row["found"] and row["required"]:
                raise Stop(f"{row['title']} is needed: {row['why']}")
        engine = games.engine()
        base = args.base or (engine / "base" if engine else None)
        if base is None and not args.no_place:
            raise Stop("jk2bonsai is not installed. Install it first, or say which base folder the packages go in.")
        work, record = working_folder(args.work, found)
        report.log = open(work / "build.log", "a", encoding="utf-8")
        free = shutil.disk_usage(work).free
        if "parts" not in record["done"] and free < SPACE:
            raise Stop(f"{work.anchor} has {free / games.GB:.0f} GB free: the first build needs {SPACE / games.GB:.0f} GB.")
        build(args, report, found, work, record)
        placed = [] if args.no_place else place(work, base, report)
        report("finished", packages=placed, base=None if args.no_place else str(base), work=str(work),
               failed_parts=record.get("failed_parts", 0), missing=[r["title"] for r in rows if not r["found"]])
    except Stop as stop:
        report("error", text=str(stop))
        sys.exit(1)


if __name__ == "__main__":
    main()
