"""The movement sets' data file, tools/zc-anim/movesets.cfg: which clip plays for which weapon class
or saber style, gait and direction, which way it travels and on which frames its feet land.

    python tools/movesets.py            # what the file holds

tools/bf2-anim/bf2_sets.py decides all that and writes the file (text() here). The gameplay mod
carries it beside its animation.cfg as models/players/_humanoid/movesets.cfg
(tools/mods/build_skeletons.py), and the engine reads it there: src/mvsdk/code/game/bg_movesets.c,
which describes the format. The engine itself names no clip: without the file it moves as JK2 does.
The other tools that need to know a set's clip read the file through this module.
"""
import os
from pathlib import Path

PATH = Path(__file__).resolve().parent / "zc-anim" / "movesets.cfg"
PACKED = "models/players/_humanoid/movesets.cfg"
SETS = ("rifle", "pistol", "saberMedium", "saberStrong", "unarmed", "saberFast")      # bg_public.h moveSet_t, bg_movesets.c
GAITS = ("run", "walk", "crouch")
DIRS = (0, 45, 90, 135, 180, -135, -90, -45)      # JK2's movementDir 0..7: forward, forward-left, left, ...


def text(rows, table, turned_head):
    """The file. rows: (animation, set, gait, heading or None for an idle, first step, frames between
    steps, the clip's name for a comment); table: {(set, gait): nine animations or None, for
    movementDir 0..7 and standing still}; turned_head: the share of a turned walk's turn the head
    takes back (bg_movesets.c)."""
    lines = ["// Movement sets: written by tools/bf2-anim/bf2_sets.py. Do not edit by hand.",
             "// The engine reads this beside the animation table (bg_movesets.c describes the lines).",
             "",
             f"turnedHead {turned_head:g}",
             "",
             "// clip <animation> <set> <gait> <heading, degrees left of forward, or still> <first step> <frames between steps>"]
    for anim, set_name, gait, heading, first, every, clip in rows:
        assert set_name in SETS and gait in GAITS, (set_name, gait)
        lines.append(f"clip {anim} {set_name} {gait} {'still' if heading is None else heading} {first} {every:.2f}\t// {clip}")
    lines += ["", "// dirs <set> <gait>, then the animation for movementDir 0..7 (forward, forward-left, left, back-left, back,",
              "// back-right, right, forward-right) and for standing still; - is JK2's own"]
    for set_name in SETS:
        for gait in GAITS:
            cells = table.get((set_name, gait))
            if cells and any(cells):
                assert len(cells) == 9
                lines.append(f"dirs {set_name} {gait} " + " ".join(c or "-" for c in cells))
    return "\n".join(lines) + "\n"


def read(path=PATH):
    """(rows, table, turned_head) as text() takes them; a row's clip name is its comment."""
    rows, table, turned_head = [], {}, None
    for line in Path(path).read_text(encoding="latin1").splitlines():
        body, _, comment = line.partition("//")
        words = body.split()
        if not words:
            continue
        if words[0] == "turnedHead":
            turned_head = float(words[1])
        elif words[0] == "clip":
            anim, set_name, gait, heading, first, every = words[1:7]
            rows.append((anim, set_name, gait, None if heading == "still" else int(heading), int(first), float(every), comment.strip()))
        elif words[0] == "dirs":
            assert len(words) == 12, line
            table[words[1], words[2]] = [None if w == "-" else w for w in words[3:]]
        else:
            raise SystemExit(f"{path}: not a movement set line: {line}")
    return rows, table, turned_head


def games():
    """The other games a build may take clips from: those JK2MODS_GAMES names ("bf2,sf": the builder's,
    from what the player owns, tools/builder), or all of them."""
    named = os.environ.get("JK2MODS_GAMES")
    return {"bf2", "sf", "js"} if named is None else {g for g in named.split(",") if g}


def game_of(clip):
    """The game a clip is from: "bf2:", "sf:" and "js:" say so; in a movement set a bare name is
    Battlefront II's, in a clips file it is Zero Company's (default)."""
    head = clip.split(":", 1)[0]
    return head if head in ("bf2", "sf", "js") else None


def owned(path=PATH, have=None):
    """(rows, table, turned_head) as read(), with only the clips of the games in have (games()). A set's
    gait is there only with its forward clip: a side step alone would be played for running forward
    too. A direction whose clip is missing plays the nearest one left, forward or back before a side
    step (as bf2_sets.nearest), which the game turns the rest of the way."""
    have = games() if have is None else have
    rows, table, turned_head = read(path)
    left = [r for r in rows if (game_of(r[6]) or "bf2") in have]
    gaits = {(r[1], r[2]) for r in left if r[3] == 0}
    left = [r for r in left if (r[1], r[2]) in gaits]
    names = {r[0] for r in left}
    out = {}
    for key, cells in table.items():
        if key not in gaits:
            continue
        headings = {r[3]: r[0] for r in left if (r[1], r[2]) == key and r[3] is not None}

        def nearest(want):
            turn = lambda a: abs((want - a + 180) % 360 - 180)      # noqa: E731
            return headings[min(headings, key=lambda a: (turn(a), abs(a) % 180))]
        out[key] = [c if c is None or c in names else (nearest(DIRS[i]) if i < 8 else None) for i, c in enumerate(cells)]
    return left, out, turned_head


def clips(path=PATH):
    """{(set, gait, heading or None for an idle): animation}"""
    return {(s, g, h): a for a, s, g, h, _first, _every, _clip in owned(path)[0]}


def slots(path=PATH, sets=None):
    """The animations the sets' clips are in (of the given sets only, if given)."""
    return {a for a, s, *_ in read(path)[0] if sets is None or s in sets}


if __name__ == "__main__":
    rows, table, turned_head = read()
    print(f"{PATH}: {len(rows)} clips, {len(table)} of {len(SETS) * len(GAITS)} set and gait rows, turnedHead {turned_head}")
    for set_name in SETS:
        print(f"  {set_name}: " + ", ".join(f"{g} {sum(1 for r in rows if r[1] == set_name and r[2] == g)}" for g in GAITS))
