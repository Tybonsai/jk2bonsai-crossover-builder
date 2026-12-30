"""Zero Company character-creator parts for JK2: the catalogue and the part library.

    python tools/zc-anim/zc_parts.py catalog                 # scan the install, write/extend parts.json
    python tools/zc-anim/zc_parts.py build [--only <kit,..>] [--slots head,tors] [--install]
    python tools/zc-anim/zc_parts.py pack [--install]        # assemble zcm_parts.pk3 from what is built
    python tools/zc-anim/zc_parts.py export <code> [--name x] # one created character as an ordinary model
    python tools/zc-anim/zc_parts.py skirts                  # the heads' skirts and the torsos' collars again, then pack
    python tools/zc-anim/zc_parts.py materials               # materials read again; the parts they change built again
    python tools/zc-anim/zc_parts.py skins                   # the skin images and their averages again, then pack

Zero Company builds a character from separate skinned meshes on one skeleton: a head, and outfit
parts per slot (HELM, TORS, ARMS, LEGS, BOOT, PACK), with a bare body part (Hum_B00_*) where a slot
is empty. Its creator's options are the customization definitions cpd_h_outfit_<mesh>[...], whose
names also say when a part fills more than its own slot (_msa_ta: torso and arms, _lb: legs and
boots, _talb, _htalb, _l).

parts.json (tracked) is the catalogue: one entry per part with a permanent two-character id (it is
part of every player's model name, so ids are never reused or renumbered), slot, the slots it
covers, a label, the mesh asset and Zero Company's own thumbnail when there is one.

build makes, for every part, files under models/players/_ccparts/ on the hybrid skeleton (native
bind pose and weights, as build_zc_model.py does for whole characters):
    <id>.glm          the part: 3 LODs, no bolt tags
    <id>.skin         its "surface,shader" lines
    <id>.ccm          its slot and, per material group, the kind (plain, paint, hair, cap), the
                      default colours of the four channels and the hair texture's mean grey
    <id>_<group>.jpg  a plain group's baked texture (1024, or 512 for arms, boots and packs); eyes
                      are the iris laid into Zero Company's sclera
    <id>_<group>_b.jpg, _k.png
                      a paintable group: the base without colour and the masks of the colour
                      channels, which the engine mixes with the part's or the player's colours
                      (src/renderer/tr_charcolors.cpp)
    <id>_<group>_b.png hair, eyebrows and facial hair: Zero Company's cards are a grey strand
                      texture whose opacity is the green channel of a mask, over a scalp cap with
                      only a mask; the engine colours them with the hair colour
    thumb_<id>.jpg    menu thumbnail (Zero Company's, else a render)
plus tags.glm (the bolt tags), icon/sounds, shaders/ccparts.shader, ui/ccparts.txt (the part list),
ui/ccrules.txt (slots a part takes over) and ui/ccpalette.txt (outfit and hair palettes). The
engine joins parts into one model at load time (src/qcommon/char_composite.cpp): a player model named
cc_<ids> is the parts with those ids, in SLOTS order, "00" for none.
"""
import argparse
import json
import re
import shutil
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "zc-port"))
import jk2paths  # noqa: E402
import zca_hybrid  # noqa: E402
import zcp_port  # noqa: E402
import build_zc_model as bzm  # noqa: E402
from zcp_common import Paks, char_dir  # noqa: E402
from zcp_glm import plan_surfaces, surface_record, write_glm  # noqa: E402
from zcp_mesh import read_mesh  # noqa: E402
from zcp_retarget import fix_winding, weld  # noqa: E402

CATALOG = HERE / "parts.json"
OUT = jk2paths.out("zc-anim") / "parts"
PK3_NAME = "zcm_parts.pk3"
DIR = "models/players/_ccparts"
# Order of ids in a model name. Slots are only ever appended: the order is in players' model names.
SLOTS = ("head", "hair", "helm", "tors", "arms", "legs", "boot", "pack", "brow", "beard", "feat")
# feat: a species' own part on the head: Devaronian, Ovissian and Zabrak horns, Rodian antennae,
# Togruta and Twi'lek lekku (zc_custom.SPECIES)
HAIRLIKE = ("hair", "brow", "beard")         # cards with an opacity mask, in the hair colour
COLOUR_SLOTS = ("helm", "tors", "arms", "legs", "boot")   # Zero Company's outfit slots with colour channels
SUFFIX = {"tors": "tors", "arms": "arms", "legs": "legs", "boot": "boot", "boots": "boot", "helm": "helm",
          "pack": "pack", "jetpack": "pack", "head": "head"}
COVER = {"h": "helm", "t": "tors", "a": "arms", "l": "legs", "b": "boot"}
SPECIES = ("dev", "deva", "devb", "nem", "nei", "tog", "twi", "weq", "zab", "ovi", "rod", "umb")
SKIP = ("skeleton", "physics", "nullmesh", "undersuit", "helmetless", "volguides", "_full", "_suit", "nobadge",
        "eyebrow", "beard", "_helm", "chipremoved")
HAIR_COLOUR = (0.115, 0.075, 0.045)       # linear RGB the grey hair textures are multiplied with: dark brown
# LOD 0 vertex budget per slot: a whole character stays near what a single Zero Company model uses here.
# Hair takes a finer LOD than its share: at 3000 most styles fell to Zero Company's coarsest, whose
# scalp cap is so faceted that the skull showed through it in patches. At 13000 eleven coiled and
# curly styles still fell to the coarsest (Double Buns, Ponytail, Bob Coiled): for those, and only
# those, FALLBACK gives Zero Company's third LOD.
FALLBACK = {"hair": 21500, "head": 10000}  # (head: Tel'rea's, whose LODs are 37,601 .. 2,727 vertices)
BUDGET = {"head": 7000, "hair": 13000, "helm": 6000, "tors": 9000, "arms": 5500, "legs": 6000, "boot": 3000,
          "pack": 3500, "brow": 1500, "beard": 3000, "feat": 6000}
# Texture size per slot: small parts do not need the full 1024.
TEXTURE = {"head": 1024, "hair": 1024, "helm": 1024, "tors": 1024, "arms": 512, "legs": 1024, "boot": 512, "pack": 512,
           "brow": 512, "beard": 1024, "feat": 1024}
# Skin of other species, which a skin tone scales as it does a human race texture: their heads, and
# the skin of their own parts (lekku, montrals, antennae, the Zabrak crown); horns keep their colour
SPECIES_SKIN = re.compile(r"^mi_(dev|nei|ovi|rod|wee)_[a-z]\d\d_head$", re.I)
EYE = re.compile(r"_eyes$", re.I)           # eyeball materials: sclera and iris are mixed by Unreal's eye shader
IRIS_RADIUS = 0.13                          # the iris texture's radius in the eyeball's UV (centre 0.5, 0.5); the
                                            # renderer takes it from ccpalette.txt (palette_text). Measured against the game's
                                            # own portraits of Visser and Bennic: the iris spans 45-47 % of the eye
                                            # opening there; 0.15 gave 53 % on the same heads here, 0.215 more
HAIRCAP = re.compile(r"haircap", re.I)     # Zero Company names its scalp caps MI_HairCap_*, the strands MI_Hair_*
OWN_HAIR = re.compile(r"hair|eyebrow|eyelash|beard", re.I)     # a head's own hair materials (MI_Bennic_Hair, MI_Eyebrows)
ALPHA_STRENGTH = {"cap": 2.0, "hair": 1.5, "soft": 1.0}   # opacity scale per kind of hair material
CAP_LIFT = 0.3                            # JK2 units (about 8 mm) a scalp cap stands off the skin: caps are
                                          # fitted to Zero Company's average head and some heads bulge past 3 mm
STRAND_LIFT = 0.12                        # the strands, which only touch the scalp where they are a shell
IRIS_BRIGHTNESS = 1.0                      # IrisBrightness when an eye material leaves it to the parent (Kabb)
# The iris's radius in the eyeball texture (ccpalette.txt, an eye colour's last number) for Zero Company's IrisUVRadius of
# the human player colours; other species' are scaled from it: Ovissian 0.93, Weequay 5.12, Rodian 6 to
# 25 fill the eye, which then shows the iris's middle (Rodians: the pupil, black)
IRIS_RADIUS, IRIS_UV_RADIUS = 0.13, 0.17
PUPIL_RADIUS = 0.11                        # of the iris textures (0.5 their edge)


def iris_reach(entry):
    """Zero Company's IrisUVRadius of an eye colour in the eyeball texture (0: not set)."""
    r = entry.get("iris_radius")
    return IRIS_RADIUS * r / IRIS_UV_RADIUS if r and r > 0 else 0.0


def iris_radius(entry):
    """An eye colour's iris radius for the renderer (0: the human one, IRIS_RADIUS). An iris larger than
    the eye (Rodian, Weequay, Ovissian) or of its own over the whole eye (Neimoidian) is 0.5: its image
    is what the eye shows (eye_images), laid over all of it, and the creator's swatch shows the same."""
    return 0.5 if entry.get("mask") else min(iris_reach(entry), 0.5)
SKIN = re.compile(r"(_race0a|_b00_body_0a(_infected)?)$", re.I)  # skin Zero Company tints by tone
RACES = ("0A", "0B", "1A", "1B", "2A", "2B")
# Translucent shells Unreal draws over the eyes (occlusion, tear line, lashes): opaque here, so left out.
OVERLAY = re.compile(r"eyeao|fluid|eyelash|tearline|occlusion", re.I)
BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz"
KEYS = 10                                   # colours in a mixed image's name (CC_KEYS in tr_charcolors.cpp)
# Parts left out of the library (the every-part gallery, 2026-11-28). They stay in parts.json: ids are
# never reused.
EXCLUDE = {
    "b6": "Human 12 is a neck without a head",
    "ad": "the bare \"helmet\" (Hum_B00_HELM) is a head, for bodies without one: over a head it is a second face",
    # (T_Aurelio_Head_D and T_CaptainCorvo_Head_D are one flat grey, 0.906 everywhere: placeholders; and no
    # character wears these heads: cd_char_hero_aurelio is a Rodian, Rodian 01's head; Captain Corvo's
    # definition names Human 04's head)
    "bv": "unused: placeholder texture; the character Aurelio wears Rodian 01's head",
    "c9": "unused: placeholder texture; the character Captain Corvo wears Human 04's head",
    "cz": "Luco's armour is worn over an undersuit mesh, not over a body",
    "d0": "Luco's armour is worn over an undersuit mesh, not over a body",
    "d1": "Luco's armour is worn over an undersuit mesh, not over a body",
    "9o": "Umbaran 001 armour is worn over an undersuit mesh", "9p": "Umbaran 001 armour is worn over an undersuit mesh",
    "9r": "Umbaran 001 armour is worn over an undersuit mesh", "9s": "Umbaran 001 armour is worn over an undersuit mesh",
    # (their main material is MI_Slg003_Temp, a plain colour without textures: nine tenths of the torsos,
    # a third of the legs. Zero Company's own thumbnails show them so: left unfinished there)
    # (T_Coi005_PACK_D is one flat value, 231 everywhere, and the material has no colours of its own)
    "3h": "placeholder texture: a flat white box", "43": "placeholder texture: a flat white box",
    **{i: "Slg003 is unfinished in Zero Company: most of it is one flat colour, without textures"
       for i in ("9c", "9f", "9g", "9h", "9b", "9e")},
    **{i: "Zabrak horns fitted to Hawks' head: the creator wears the general ones (bl, bn, bp, br)"
       for i in ("bk", "bm", "bo", "bq")},
}
# Parts first catalogued as heads that are a species' own part (Togruta lekku and montrals, Zabrak
# horn crowns): never in a model name as heads, so their slot could change (2026-11-28)
RESLOT = {"bg": "feat", "bh": "feat", "bl": "feat", "bn": "feat", "bp": "feat", "br": "feat",
          "bk": "feat", "bm": "feat", "bo": "feat", "bq": "feat"}


# (Short Spiked Wavy's folder is "models")
MESH = re.compile(r"^game/characters/humanoid/(?P<dir>.+)/models?/sk_(?:haa[amf]_)?(?P<name>[a-z0-9_]+)$")


def load_catalog():
    return json.loads(CATALOG.read_text()) if CATALOG.exists() else []


def save_catalog(parts):
    lines = ["["] + [" " + json.dumps(p) + ("," if i < len(parts) - 1 else "") for i, p in enumerate(parts)] + ["]"]
    CATALOG.write_text("\n".join(lines) + "\n")


def next_id(used):
    for a in BASE36:
        for b in BASE36:
            if a + b != "00" and a + b not in used:
                return a + b
    raise SystemExit("out of part ids")


# What the name codes stand for, where that is known. Everything else keeps its code.
KITS = {"clo": "Clone", "man": "Mandalorian", "civ": "Civilian", "jed": "Jedi", "pyk": "Pyke", "umb": "Umbaran",
        "out": "Outlaw", "bsp": "Bespin", "coi": "Coil", "tkt": "Stormtrooper", "b00": "Bare"}
SPECIES_NAMES = {"hm": "Human", "hf": "Human F", "dev": "Devaronian", "nei": "Neimoidian", "ovi": "Ovissian",
                 "rod": "Rodian", "tog": "Togruta", "wee": "Weequay", "zab": "Zabrak", "twi": "Twi'lek"}


def label_for(name, slot, kit=""):
    """A short menu name from a mesh name: clo001b_tors -> Clone 001 B, hum_hm03_head -> Human 03."""
    core = re.sub(r"_(tors|arms|legs|boots?|helm|pack|jetpack|head)(?=_|$)", "", name)
    core = re.sub(r"^(hum|umb)_", "", core)
    core = re.sub(r"(^|_)hair(_|$)", lambda m: "_" if m[1] and m[2] else "", core)
    words = []
    for token in core.split("_"):
        m = re.fullmatch(r"([a-z]+?)(\d+)([a-z]\d?)?", token)
        if token == "b00":
            words.append("Bare")
        elif token in SPECIES_NAMES:
            words.append(SPECIES_NAMES[token])
        elif m and (m[1] in KITS or m[1] in SPECIES_NAMES):
            words.append(f"{KITS.get(m[1]) or SPECIES_NAMES[m[1]]} {m[2]}" + (f" {m[3].upper()}" if m[3] else ""))
        elif m and len(m[1]) == 1:                               # z01 after "zab": just the number
            words.append(m[2] + (f" {m[3].upper()}" if m[3] else ""))
        elif kit and token.startswith(kit) and 0 < len(token) - len(kit) <= 2:
            words.append(f"{kit.capitalize()} {token[len(kit):].upper()}")      # hawksa -> Hawks A
        else:
            words.append(token.capitalize() if len(token) > 3 or slot == "hair" else token.upper())
    return " ".join(words)[:30] or slot.capitalize()


def catalog():
    """Find every male-average (HAAM) part mesh and Zero Company's creator options for it."""
    index = json.loads((jk2paths.out("zc-port") / "index.json").read_text())
    leaves = {key.rsplit("/", 1)[-1]: key for key in index}
    options = [k[len("cpd_h_outfit_"):] for k in leaves if k.startswith("cpd_h_outfit_")]
    parts = load_catalog()
    known = {p["mesh"] for p in parts}
    used = {p["id"] for p in parts}
    found = []
    for key in sorted(index):
        m = MESH.match(key)
        if not m or key in known or "/sk_haam_" not in key:     # other bodies' meshes: species_parts
            continue
        name = m["name"]
        tokens = name.split("_")
        slot = next((SUFFIX[t] for t in reversed(tokens) if t in SUFFIX), None)
        if "hair" in tokens and slot is None:
            slot = "hair"                                       # hair_bob_coiled, hawks_hair, ...
            # (buzzcut_coiled_full and buzzcut_straight_full are hairstyles: "_full" is a whole body elsewhere)
            if any(s in name for s in SKIP if s != "_full") or name.endswith(("a", "b", "c")) and "_helm" in name:
                continue
        elif slot is None or any(s in name.replace("_helm", "") for s in SKIP if s != "_helm") \
                or (slot == "helm" and tokens[0] in SPECIES):
            continue
        if slot == "head" and not re.search(r"_head(_a)?$", name):
            continue
        if "/models/" in key and slot != "hair":                # (the "models" folders: only that hairstyle)
            continue
        mine = [o for o in options if o == name or o.startswith(name + "_")]
        covers = {slot}
        for o in mine:
            for token in o[len(name):].split("_"):
                if token and set(token) <= set(COVER) and token not in ("a", "b", "h", "t"):
                    covers |= {COVER[c] for c in token}
        thumb = next((leaves[t] for t in ["t_thumb_cpd_h_outfit_" + o for o in sorted(mine, key=len)]
                      + [f"t_thumb_cpd_h_head_{name}"] if t in leaves), None)
        found.append({"slot": slot, "covers": sorted(covers, key=SLOTS.index), "label": label_for(name, slot, m["dir"].split("/")[-1]),
                      "kit": m["dir"].split("/")[-1], "mesh": key, "creator": bool(mine), "thumb": thumb})
    found += species_helmets(index, known | {f["mesh"] for f in found})
    for part in parts:                                           # names follow the current rules; ids never change
        part["slot"] = RESLOT.get(part["id"], part["slot"])
        if part["slot"] not in ("brow", "beard", "feat") and not part.get("species") and not part.get("for"):
            part["label"] = label_for(MESH.match(part["mesh"])["name"], part["slot"], part["kit"])
    found += facial_parts(parts + found)
    found += species_parts(parts, found)
    for part in found:
        part = {"id": next_id(used), **part}
        used.add(part["id"])
        parts.append(part)
    female_versions(parts, set(index))
    save_catalog(parts)
    by_slot = {s: sum(p["slot"] == s for p in parts) for s in SLOTS}
    print(f"{len(found)} new parts, {len(parts)} in {CATALOG.name}: {by_slot}")


SPECIES_WORDS = {"dev": "Devaronian", "deva": "Devaronian", "devb": "Devaronian", "nem": "Neimoidian", "nei": "Neimoidian",
                 "tog": "Togruta", "twi": "Twi'lek", "weq": "Weequay", "zab": "Zabrak", "ovi": "Ovissian", "rod": "Rodian",
                 "umb": "Umbaran"}


def species_helmets(index, known):
    """A species' own version of a helmet that every species may wear: the mesh Zero Company's option
    wears in place of its own on that species (the seven Coil masks, Bespin 001 A, the Mtc002
    goggles, the Slugrat bandana: sk_haam_<species>_<kit>_helm, 71 meshes). catalog() leaves helmets
    named for a species out (most are a species' own helmets, which species_parts lists); these are
    the ones an option's mesh fragment names with a Species tag. Not offered on their own: the rules
    wear them as the option's own mesh's variant (zc_custom.rules, "sp="), so a Rodian in a Coil mask
    wears the Rodian's. "for": the species token of the mesh's name."""
    import zc_custom
    custom = zc_custom.load_custom()
    wanted = set()
    for option in custom["options"]:
        for fragment in option.get("variants", []):
            for entry in fragment:
                if entry["body"] != "f" and any(t.startswith("Species.") for t in entry["need"])                         and zc_custom.conditions(entry["need"]) is not None:
                    wanted.add(entry["mesh"])
    new = []
    for key in sorted(wanted - set(known)):
        m = MESH.match(key)
        if not m or key not in index or "/sk_haam_" not in key:
            continue
        tokens = m["name"].split("_")
        if tokens[0] not in SPECIES_WORDS or tokens[-1] != "helm":
            continue
        kit = m["dir"].split("/")[-1]
        label = f"{label_for('_'.join(tokens[1:]), 'helm', kit)} ({SPECIES_WORDS[tokens[0]]})"
        new.append({"slot": "helm", "covers": ["helm"], "label": label[:30], "kit": kit, "mesh": key, "creator": False,
                    "thumb": None, "for": tokens[0]})
    return new


def species_parts(parts, found):
    """A species' own parts (horns, antennae, lekku) in the feat slot, and its hairstyles that are not
    human ones (Weequay braids), from Zero Company's species options (zc_custom.read_species). An
    option with several meshes (a Twi'lek's lekku and the head base they hang from) is one part: its
    first mesh, the rest as "extra". Parts already catalogued (the Zabrak crowns and Togruta montrals,
    first taken for heads) get their label and extra meshes; their ids stay."""
    import zc_custom
    custom = zc_custom.load_custom()
    by_mesh = {p["mesh"]: p for p in parts + found}
    new = []
    for species in custom.get("species", []):
        options = [("feat", o["meshes"]) for o in species["features"]]
        if species["key"] in ("weequay", "twilek"):            # braids; the Twi'lek head base
            options += [("hair", [h["mesh"]]) for h in species["hair"]]
        options += [("helm", [h]) for h in species.get("helmets", [])]
        # heads catalog()'s scan does not find: made for another body (Tel'rea's, Rhy Cesca's), cut from a
        # body (Kabb's), not named *_head (Luco's)
        if species["key"] in zc_custom.AUTHORED:
            options += [("head", [h["mesh"]]) for h in species["heads"] if h.get("named") or h.get("head_only")]
        for n, (slot, meshes) in enumerate(options):
            m = MESH.match(meshes[0])
            if not m:
                continue
            title = {"feat": (species["feature"] or "Hair").title(), "hair": "Braids" if species["key"] == "weequay"
                     else "Head Base", "helm": "Helmet", "head": "Head"}[slot]
            gender = next((o["gender"] for o in species["features"] if o["meshes"] == meshes), "") if slot == "feat" else ""
            number = sum(1 for s, _m in options[:n] if s == slot) + 1
            label = f"{species['label']} {title} {number:02d}" + {"f": " F", "m": " M"}.get(gender, "")
            if slot == "head":                  # a character's head: by its name (Luco, Rhycesca, Telrea, Kabb)
                label = f"{species['label']} ({m['dir'].split('/')[-1].title()})"
            record = {"slot": slot, "covers": [slot], "label": label, "kit": m["dir"].split("/")[-1], "mesh": meshes[0],
                      "creator": True, "thumb": None, "species": species["key"]}
            if len(meshes) > 1:
                record["extra"] = meshes[1:]
            if slot == "head" and any(h.get("head_only") and h["mesh"] == meshes[0] for h in species["heads"]):
                record["head_only"] = True              # cut from a whole body (Kabb's)
            if meshes[0] in by_mesh:
                by_mesh[meshes[0]].update({k: v for k, v in record.items() if k not in ("thumb", "creator")})
                if len(meshes) == 1:
                    by_mesh[meshes[0]].pop("extra", None)      # (the Twi'lek lekku once carried their head base)
            else:
                new.append(record)
                by_mesh[meshes[0]] = record
    return new


# (heads too: the male body's head is wider at the neck than a female collar and showed through it)
FEMALE_SLOTS = ("head", "tors", "arms", "legs", "boot", "pack")


def female_versions(parts, index):
    """The female body's outfit pieces. Zero Company makes most outfit meshes for both bodies
    (SK_HAAM_<x> and SK_HAAF_<x>, with the same material instances; clone armour, Hawks' and a few
    others are male only, and there is no bare female torso, legs or boots). A part whose mesh has a
    female twin gets it as "female": built beside it as <id>_f.glm and <id>_f.skin, fitted to our body
    bone by bone, and worn in its place by a feminine character (char_composite.cpp). No new id: the
    two-character ids (1,296) would not hold them. Heads have female versions too (the same faces on a
    female neck); hair, eyebrows, facial hair and helmets are the same for both: they sit on the head."""
    for p in parts:
        twin = p["mesh"].replace("/sk_haam_", "/sk_haaf_")
        if p["slot"] in FEMALE_SLOTS and "/sk_haam_" in p["mesh"] and twin in index:
            p["female"] = twin


def facial_parts(parts):
    """Eyebrows and facial hair: Zero Company has one mesh per style and head (the head's face). Each
    becomes a part with the style as its label and the head it fits; the creator offers the styles
    and picks the mesh of the chosen head."""
    import zc_custom
    custom = zc_custom.load_custom()
    known = {p["mesh"] for p in parts}
    heads = {p["mesh"].rsplit("/model/", 1)[0]: p["id"] for p in parts if p["slot"] == "head"}
    new = []
    for slot in ("brow", "beard"):
        # the general styles first: a character's own style (Hawks' beard) can reuse their meshes
        for option in sorted(custom[slot], key=lambda o: o["style"].startswith(("hawks", "trick", "clone", "capture"))):
            for mesh in option["meshes"]:
                head = heads.get(mesh.rsplit("/model/", 1)[0])
                m = MESH.match(mesh)
                if not head or not m or mesh in known:
                    continue
                known.add(mesh)
                new.append({"slot": slot, "covers": [slot], "label": zc_custom.style_label(option["style"]),
                            "kit": m["dir"].split("/")[-1], "mesh": mesh, "creator": True, "thumb": None,
                            "style": option["style"], "head": head})
    return new


# ---------------------------------------------------------------- build

def patch_glm(blob, bones):
    glm = bytearray(blob)
    glm[72:136] = bzm.GLA_NAME.ljust(64, b"\0")
    struct.pack_into("<i", glm, 140, bones)
    return bytes(glm)


def choose_lods(mesh, budget, fallback=None):
    """Unreal LOD index for Ghoul2 LOD 0, 1, 2 from one mesh's LOD vertex counts: the finest within
    the budget; when that is the coarsest, the finest within the fallback budget, if any."""
    counts = [len(lod["pos"]) for lod in mesh["lods"]]
    last = len(counts) - 1
    first = next((i for i, c in enumerate(counts) if c <= budget), last)
    if first == last and fallback:
        first = next((i for i, c in enumerate(counts) if c <= fallback), last)
    return [first, min(max(first + 1, 2), last), last]


def material_of(manifest, group):
    return next(m for m, g in manifest["groups"].items() if g == group)


def paint_maps(manifest, group, work, size):
    """(base, masks, default colours) for a material Zero Company lets the player colour, else None.

    Zero Company tints a material's base colour with up to four colours (the outfit slot's Primary,
    Secondary, Tertiary and Visor channels) through the channels of a mask texture:
        colour = base * (1 - sum of masks) + sum of base * mask_k * 2 * colour_k     (linear)
    zcp_textures.composite bakes that with the material's own colours. Here the parts are kept
    apart for the engine (src/renderer/tr_charcolors.cpp), which mixes them with the player's colours:
    the base (with the normal map's crease shading, as composite does) and the masks of the channels
    that have a colour (the others zeroed), and those colours as the defaults."""
    from zcp_textures import load_png, to_linear, to_srgb
    from PIL import Image
    info = manifest["materials"].get(material_of(manifest, group))
    if not info or "D" not in info["textures"] or "TINT" not in info["textures"]:
        return None
    colors = []
    for k in range(1, 5):
        vec = info["vectors"].get(f"Color 0{k}")
        intensity = info["scalars"].get(f"Color 0{k} Intensity", 1.0)
        colors.append(None if vec is None or intensity == 0 else [round(c * intensity, 5) for c in vec[:3]])
    png = work / "png"
    tint = load_png(png / f"{info['textures']['TINT']}.png", size, "RGBA")
    used = [k for k, c in enumerate(colors) if c is not None]
    if 3 in used and np.all(tint[..., 3] > 0.99):
        used.remove(3)                                          # opaque alpha: no fourth mask
    used = [k for k in used if float(tint[..., k].mean()) >= 0.003]
    if not used:
        return None                                             # nothing on this material is painted
    masks = np.zeros(tint.shape[:2] + (4,), np.float32)
    for k in used:
        masks[..., k] = np.clip(tint[..., k], 0.0, 1.0)
    base = to_linear(load_png(png / f"{info['textures']['D']}.png", size))
    if "N" in info["textures"]:
        normal = load_png(png / f"{info['textures']['N']}.png", size)
        nx, ny = normal[..., 0] * 2 - 1, normal[..., 1] * 2 - 1
        base = base * (0.8 + 0.2 * np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1)))[..., None]
    base_image = Image.fromarray((to_srgb(np.clip(base, 0.0, 1.0)) * 255 + 0.5).astype(np.uint8))
    mask_image = Image.fromarray((masks * 255 + 0.5).astype(np.uint8), "RGBA")
    return base_image, mask_image, [colors[k] if k in used else None for k in range(4)]


HAIR_MADE = {}                       # hair_maps' results for one kit


def hair_maps(manifest, group, work, size, slot="hair"):
    """hair_images, each once: a head's 30 beards and eyebrows are different cards with the same few textures."""
    material = material_of(manifest, group)
    textures = manifest["materials"].get(material, {}).get("textures", {})
    key = (str(work), material, tuple(sorted(textures.items())), size, slot)
    if key not in HAIR_MADE:
        if any(kept[0] != key[0] for kept in HAIR_MADE):        # another kit's: done with
            HAIR_MADE.clear()
        HAIR_MADE[key] = hair_images(manifest, group, work, size, slot)
    return HAIR_MADE[key]


def hair_images(manifest, group, work, size, slot):
    """(base, kind, mean grey) for a hair, eyebrow or beard material, None without a mask.

    Cards: the grey strand texture with its opacity (the mask's green channel); the engine
    multiplies the grey, normalised by its mean and given contrast, with the hair colour. Scalp hair
    is alpha tested ("hair": it sorts itself); eyebrows and facial hair are blended ("soft"): their
    strands are so thin that a test at half opacity keeps 2 to 4 % of them and stubble, goatees and
    most eyebrows vanished. The cap (the scalp under the cards, a material without a base colour
    texture): only an opacity, blended, in the hair colour."""
    from PIL import Image
    from zcp_textures import decode_texture, to_srgb
    textures = manifest["materials"].get(material_of(manifest, group), {}).get("textures", {})
    if "MSK" not in textures:
        return None

    def load(stem):
        image, _info = decode_texture(work / "raw" / f"{stem}.uasset")
        return np.asarray(Image.fromarray(image, "RGBA").resize((size, size), Image.LANCZOS), np.float32) / 255.0
    msk = load(textures["MSK"])
    mask = msk[..., 1]
    if HAIRCAP.search(material_of(manifest, group)):           # the cap: the green channel at full strength,
        detail = msk[..., 3]                                    # its alpha a detail around its mean
        rgb, kind = to_srgb(np.clip(detail, 0, 1)), "cap"
        mean = float(detail[mask > 0.1].mean()) if (mask > 0.1).any() else 1.0
    elif "D" in textures:
        grey = load(textures["D"])[..., :3].mean(axis=2)
        rgb, kind, mean = to_srgb(np.clip(grey, 0, 1)), "hair" if slot == "hair" else "soft", float(grey.mean())
    else:                                                       # cards with only a mask: flat hair colour
        rgb, kind, mean = np.ones((size, size)), "hair" if slot == "hair" else "soft", 1.0
    # Zero Company's hair materials scale the mask up ("AlphaStrength") and dither what is left; with
    # the mask as it is, thin caps and sparse cards left skin showing through (Clone, Flat Top Straight)
    mask = np.clip(mask * ALPHA_STRENGTH[kind], 0, 1)
    rgba = np.dstack([rgb, rgb, rgb, mask])
    return Image.fromarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA"), kind, mean


def eye_images(custom):
    """{published name: JPEG bytes}: the sclera, and an iris per eye colour (iris_<n>) for the engine to
    lay into the eyeball (tr_charcolors.cpp). Zero Company's eye shader takes the iris texture, brightened, and
    for the vivid colours tints it with two iris colours; black and grey have no tint of their own."""
    import io
    from PIL import Image
    from zcp_textures import decode_texture, to_linear, to_srgb
    eye_dir = OUT / "_eye"
    eye_dir.mkdir(parents=True, exist_ok=True)
    paks = Paks()

    def jpeg(image):
        out = io.BytesIO()
        image.save(out, "JPEG", quality=90)
        return out.getvalue()
    sclera, _info = decode_texture(paks.extract("game/characters/materials/eye/t_eyesclera_d", eye_dir))
    files = {f"{DIR}/eye_sclera.jpg": jpeg(Image.fromarray(sclera, "RGBA").convert("RGB").resize((512, 512), Image.LANCZOS))}
    yy, xx = np.mgrid[0:256, 0:256]
    radius = np.hypot(xx - 127.5, yy - 127.5)[..., None] / 256.0        # texture UV: 0.5 at the iris's edge
    for n, entry in enumerate(custom["eye_palette"]):
        image, _info = decode_texture(paks.extract(entry["iris"], eye_dir))
        rgb = to_linear(np.asarray(Image.fromarray(image, "RGBA").convert("RGB").resize((256, 256), Image.LANCZOS),
                                   np.float64) / 255.0)
        bright = entry.get("brightness")
        bright = IRIS_BRIGHTNESS if bright is None else bright
        if entry.get("mask"):
            bright = min(bright, 1.5)                  # (8 and 9 on a mask: it clipped to yellow)                          # its own iris over the whole eye, with a slit
            mask, _info = decode_texture(paks.extract(entry["mask"], eye_dir))
            mask = np.asarray(Image.fromarray(mask, "RGBA").resize((256, 256), Image.LANCZOS), np.float64) / 255.0
            rgb = np.dstack([0.35 + 0.65 * mask[..., 0]] * 3) * mask[..., 1:2] ** 2
        elif (entry.get("pupil") or 1.0) != 1.0:      # PupilScale: the pupil grows, the iris moves out
            p, pr = entry["pupil"], PUPIL_RADIUS
            r = np.maximum(radius[..., 0], 1e-6)
            if pr * p < 0.5:
                src = np.where(r < pr * p, r / p, pr + (r - pr * p) * (0.5 - pr) / (0.5 - pr * p))
            else:
                src = r / p
            sx = np.clip(127.5 + (xx - 127.5) * src / r, 0, 255).astype(int)
            sy = np.clip(127.5 + (yy - 127.5) * src / r, 0, 255).astype(int)
            rgb = rgb[sy, sx]
        lum = rgb.mean(axis=2, keepdims=True)
        if entry.get("tint"):
            rgb = lum / max(float(lum.mean()), 1e-3) * np.mean(np.array(entry["tint"]), axis=0) * bright
        else:
            rgb = rgb * bright
        if entry.get("saturation") is not None:
            lum = rgb.mean(axis=2, keepdims=True)
            rgb = lum + (rgb - lum) * entry["saturation"]
        if entry.get("cloudy") and entry.get("cloudy_radius"):
            # CloudyIrisColor over the iris out to CloudyIrisRadius (texture UV): White 01 0.51 and
            # Albino 0.66 cloud all of it, Weequay 0.13 the middle; some of the texture shows through
            cover = np.clip((entry["cloudy_radius"] - radius) / 0.075 + 0.5, 0, 1) * 0.8
            rgb = rgb * (1 - cover) + np.array(entry["cloudy"]) * cover
        iris = Image.fromarray((to_srgb(np.clip(rgb, 0, 1)) * 255 + 0.5).astype(np.uint8))
        reach = iris_reach(entry)
        if not entry.get("mask") and reach > 0.5:      # larger than the eye: the middle the eye shows of it
            half = max(2, round(64 / reach))           # (eyeball 0.5 from the middle: iris 0.25 / reach)
            iris = iris.crop((128 - half, 128 - half, 128 + half, 128 + half)).resize((256, 256), Image.BICUBIC)
        files[f"{DIR}/iris_{n}.jpg"] = jpeg(iris)
        if entry.get("black_sclera"):                  # the renderer lays the iris into this one instead
            dark = np.asarray(Image.fromarray(sclera, "RGBA").convert("L").resize((512, 512), Image.LANCZOS), np.float64)
            dark = np.dstack([dark / 255.0 * 0.012] * 3)   # the sclera's shading, nearly black (0.06 read grey)
            files[f"{DIR}/sclera_{n}.jpg"] = jpeg(Image.fromarray((to_srgb(dark) * 255 + 0.5).astype(np.uint8)))
    return files


def mark_images(custom):
    """{published name: PNG bytes}: each marking or tattoo pattern (zc_custom.read_details) as mark_<n>,
    its mask (the texture's red channel) in the alpha, at 512: the renderer lays it over the skin."""
    import io
    from PIL import Image
    from zcp_textures import decode_texture
    work = OUT / "_marks"
    work.mkdir(parents=True, exist_ok=True)
    paks, files = Paks(), {}
    for n, pattern in enumerate(custom.get("mark_patterns", [])):
        image, _info = decode_texture(paks.extract(pattern["texture"], work))
        mask = Image.fromarray(np.ascontiguousarray(image[..., 0])).resize((512, 512), Image.LANCZOS)
        rgba = Image.merge("RGBA", (Image.new("L", mask.size, 255),) * 3 + (mask,))
        out = io.BytesIO()
        rgba.save(out, "PNG", optimize=True)
        files[f"{DIR}/mark_{n}.png"] = out.getvalue()
    return files


COSMETIC_LETTERS = {"eyeliner": "l", "eyeshadow": "s", "lipstick": "p", "freckles": "f", "scar": "c", "vitiligo": "v"}


def cosmetic_images(custom):
    """{published name: PNG bytes}: each cosmetic option's mask in the human head's UV as cos_<layer
    letter>_<n> (alpha, 512), with its strength baked in. The renderer (tr_charcolors.cpp) lays makeup in its
    colour, darkens by freckles, lightens by scars and vitiligo.
        eyeliner, eyeshadow   the texture's red channel
        lipstick              tile n of the lip atlas (4 x 4, by rows), its lips fitted into the lips'
                              box in the head's UV (T_Cosmetic_Lipstick_Human_Cutin)
        freckles              the skin markings' red channel times the option's intensity
        vitiligo              its blue channel, inverted: patches where it exceeds 1 - intensity
        scar                  the scar texture's blue channel (red and green are its normal)"""
    import io
    from PIL import Image
    from zcp_textures import decode_texture
    work = OUT / "_marks"
    work.mkdir(parents=True, exist_ok=True)
    paks, files = Paks(), {}

    def channel(stem, c, size=512):
        image, _info = decode_texture(paks.extract(stem, work))
        return np.asarray(Image.fromarray(np.ascontiguousarray(image[..., c])).resize((size, size), Image.LANCZOS),
                          np.float64) / 255.0

    def png(mask):
        alpha = Image.fromarray((np.clip(mask, 0, 1) * 255 + 0.5).astype(np.uint8))
        out = io.BytesIO()
        Image.merge("RGBA", (Image.new("L", alpha.size, 255),) * 3 + (alpha,)).save(out, "PNG", optimize=True)
        return out.getvalue()

    def bbox(mask, level=0.1):
        ys, xs = np.nonzero(mask > level)
        return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else None

    cos = custom.get("cosmetics", {})
    marks = None
    for layer, options in cos.items():
        for n, option in enumerate(options):
            try:
                if layer in ("eyeliner", "eyeshadow"):
                    mask = channel(option["texture"], 0)
                elif layer == "scar":
                    mask = channel(option["texture"], 2)
                elif layer in ("freckles", "vitiligo"):
                    if marks is None:
                        image, _info = decode_texture(paks.extract("T_Cosmetic_SkinMarkings_Head_OPC", work))
                        marks = [np.asarray(Image.fromarray(np.ascontiguousarray(image[..., c])).resize((512, 512), Image.LANCZOS),
                                            np.float64) / 255.0 for c in (0, 2)]
                    i = option["intensity"]
                    mask = marks[0] * i if layer == "freckles" else np.clip(((1 - marks[1]) - (1 - i)) * 5, 0, 1)
                else:                                    # lipstick
                    atlas = channel("T_Cosmetic_Lip_Msk", 0, 2048)
                    cutin = channel("T_Cosmetic_Lipstick_Human_Cutin", 0)
                    t = option["tile"] - 1
                    tile = atlas[(t // 4) * 512:(t // 4 + 1) * 512, (t % 4) * 512:(t % 4 + 1) * 512]
                    cutin[:int(cutin.shape[0] * 0.2)] = 0      # it has stray specks at the top edge
                    src, dst = bbox(tile), bbox(cutin, 0.3)
                    mask = np.zeros((512, 512))
                    if src and dst:
                        lips = Image.fromarray((tile[src[1]:src[3], src[0]:src[2]] * 255).astype(np.uint8))
                        lips = lips.resize((dst[2] - dst[0], dst[3] - dst[1]), Image.LANCZOS)
                        mask[dst[1]:dst[3], dst[0]:dst[2]] = np.asarray(lips, np.float64) / 255.0
            except (SystemExit, Exception) as error:          # a texture missing from the install
                print(f"cosmetic {layer} {n + 1}: {error}")
                mask = np.zeros((512, 512))
            files[f"{DIR}/cos_{COSMETIC_LETTERS[layer]}_{n}.png"] = png(mask)
    return files


def default_iris(manifest, group, custom):
    """The eye colour a head comes with: the palette entry with its own iris texture and no tint;
    heads whose iris Zero Company generates from colours get dark brown."""
    own = custom.get("eye_of_material", {}).get(material_of(manifest, group).lower())
    if own is not None:                                        # read from the head's eye material itself
        return own
    textures = manifest["materials"].get(material_of(manifest, group), {}).get("textures", {})
    stem = textures.get("D", "") if textures.get("D", "").lower().startswith("t_iris") else "T_Iris_DarkBrown_D"
    palette = custom["eye_palette"]
    return next((n for n, e in enumerate(palette) if e["iris"].lower() == stem.lower() and not e.get("tint")),
                next((n for n, e in enumerate(palette) if e["key"] == "brown_03"), 0))


def authored_average(data, material):
    """A skin material's "Skin Color Average" (linear RGB), None when it sets none. A tone scales the
    texture by tone over this ("Skin Coloration" over "Skin Color Average"). It is a value Zero Company
    wrote, not the texture's mean: Human 00's first race material and the bare body's both say 0.631
    0.381 0.287, where their textures' means are 0.555 0.336 0.255 and 0.507 0.285 0.218. Dividing by
    the means made a toned body a tenth to a sixth lighter than the face over it."""
    import zc_custom
    found = zc_custom.material_params(data, material, {"Skin Color Average": 4}).get("Skin Color Average")
    return [float(v) for v in found[:3]] if found and all(0.0 < v <= 4.0 for v in found[:3]) else None


def body_seam():
    """The bare torso's skin colour just under its top edge, over its material's average (linear RGB
    ratios): what a head's skirt has to show at its rim to continue the torso's skin. None when the
    bare torso or the first human head is not extracted."""
    if "seam" in _JOINTS:
        return _JOINTS["seam"]
    _JOINTS["seam"] = None
    from zcp_textures import to_linear
    cat = load_catalog()
    torso = next((q for q in cat if q["mesh"].endswith("/sk_haam_hum_b00_tors")), None)
    head = next((q for q in cat if q["mesh"].endswith("/sk_haam_hum_hm00_head")), None)
    try:
        tmesh, _slots, manifest = _mesh_of(torso)
        hmesh, _slots2, _manifest2 = _mesh_of(head)
        group = next(g for m, g in manifest["groups"].items() if SKIN.search(m) and "_infected" not in m.lower())
        _race, image, average = skin_races(manifest, group, char_dir(f"part_{torso['kit']}"), 1024)[0]
    except (SystemExit, StopIteration, TypeError, OSError, KeyError, ValueError, IndexError) as error:
        print(f"  the bare torso's skin at its edge was not read ({error}): heads' skirts keep their own colour")
        return None
    lod = tmesh["lods"][0]
    pos, hpos = np.asarray(lod["pos"], np.float64), np.asarray(hmesh["lods"][0]["pos"], np.float64)
    edge = np.array([v for v in range(len(pos)) if np.abs(hpos - pos[v]).max(axis=1).min() < 1e-3])
    tris = np.asarray(lod["indices"]).reshape(-1, 3)
    away = np.sqrt(((pos[tris].mean(axis=1)[:, None, :] - pos[edge][None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    uv = np.asarray(lod["uv"])[tris[(away > 0.6) & (away < 2.5)]].mean(axis=1)       # 0.6 to 2.5 cm in from the edge
    pixels = to_linear(np.asarray(image.convert("RGB"), np.float64) / 255.0)
    h, w = pixels.shape[:2]
    colour = pixels[np.clip((uv[:, 1] % 1.0) * h, 0, h - 1).astype(int), np.clip((uv[:, 0] % 1.0) * w, 0, w - 1).astype(int)].mean(axis=0)
    _JOINTS["seam"] = [float(c / a) for c, a in zip(colour, average)]
    # ... and along the edge: for every vertex the two meshes share there, where it is across the head's
    # texture (its u) and the body's colour beside it (the triangles within 2.5 cm of it, over the
    # material's average). The head's strip has shading of its own round the chest (its red runs from
    # 0.45 to 0.72 along the rim): matched on average only, the join showed all the way round.
    centres, tuv = pos[tris].mean(axis=1), np.asarray(lod["uv"])[tris].mean(axis=1)
    inner = (away > 0.2) & (away < 1.4)
    huv = np.asarray(hmesh["lods"][0]["uv"])
    along = []
    for v in edge:
        mine = int(np.argmin(np.abs(hpos - pos[v]).max(axis=1)))
        near = inner & (np.linalg.norm(centres - pos[v], axis=1) < 1.8)
        if not near.any():
            continue
        at = tuv[near]
        c = pixels[np.clip((at[:, 1] % 1.0) * h, 0, h - 1).astype(int), np.clip((at[:, 0] % 1.0) * w, 0, w - 1).astype(int)].mean(axis=0)
        along.append([float(huv[mine, 0] % 1.0)] + [float(x / a) for x, a in zip(c, average)])
    _JOINTS["seam_along"] = np.array(sorted(along)) if len(along) >= 8 else None
    _JOINTS["seam_body"] = (pos, np.asarray(lod["uv"], np.float64), tris, edge, pixels, np.array(average, np.float64))
    return _JOINTS["seam"]


def _bilinear(pixels, uv):
    """An image's colours at texture coordinates (n, 2), between its four nearest texels."""
    h, w = pixels.shape[:2]
    x, y = (uv[:, 0] % 1.0) * w - 0.5, (uv[:, 1] % 1.0) * h - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    at = lambda i, j: pixels[np.clip(j, 0, h - 1), np.clip(i, 0, w - 1)]
    return (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy


def rim_mirror(part, size):
    """For the texels of a head's skin texture that its skirt draws within MIRROR_REACH cm of its outer
    rim: (rows, columns, the bare torso's colour over its average mirrored across the rim, its colour
    at the rim itself, a weight that is 1 at the rim and nothing at MIRROR_REACH); None without.

    seam_strip brings the strip to the body's colour along the rim, but smoothed over 64 columns and
    measured a little way into the body: at the rim itself the two still differed by 5 to 10 % from
    place to place (measured at the 55 vertices they share: 0.86 to 1.15), and on a bare chest that
    is a line, the body's own detail ending at it. Here every texel near the rim gets the body's
    own texel: its place on the surface, mirrored across the nearest point of the rim into the
    torso, looked up in the torso's skin. At the rim the two are then the same texel by texel."""
    body_seam()
    data = _JOINTS.get("seam_body")
    if data is None:
        return None
    key = ("mirror", part["id"], size)
    if key in _JOINTS:
        return _JOINTS[key]
    _JOINTS[key] = None
    from scipy.spatial import cKDTree
    if "mirror_body" not in _JOINTS:
        pos, uv, tris, edge, pixels, average = data
        shared = np.zeros(len(pos), bool)
        shared[edge] = True
        segments = [e for e in open_edges(pos, tris) if shared[e[0]] and shared[e[1]]]
        steps = np.linspace(0.0, 1.0, 33)[:, None]
        rim_points = np.vstack([pos[a][None, :] + (pos[b] - pos[a])[None, :] * steps for a, b in segments])
        rim_tree = cKDTree(rim_points)
        near = tris[rim_tree.query(pos[tris].mean(axis=1))[0] < MIRROR_REACH + 4.0]
        grid = np.array([(i / 10.0, j / 10.0) for i in range(11) for j in range(11 - i)])
        a, b, c = near[:, 0], near[:, 1], near[:, 2]
        points = (pos[a][:, None, :] + (pos[b] - pos[a])[:, None, :] * grid[None, :, :1]
                  + (pos[c] - pos[a])[:, None, :] * grid[None, :, 1:]).reshape(-1, 3)
        at = (uv[a][:, None, :] + (uv[b] - uv[a])[:, None, :] * grid[None, :, :1]
              + (uv[c] - uv[a])[:, None, :] * grid[None, :, 1:]).reshape(-1, 2)
        _JOINTS["mirror_body"] = (rim_tree, rim_points, cKDTree(points), _bilinear(pixels, at) / average[None, :])
    rim_tree, rim_points, body_tree, body_colour = _JOINTS["mirror_body"]
    try:
        mesh, _slots, _manifest = _mesh_of(part)
        lod = mesh["lods"][0]
        depth = skirt_depth(mesh, lod)
    except (SystemExit, StopIteration, OSError, KeyError, ValueError):
        return None
    pos, uv = np.asarray(lod["pos"], np.float64), np.asarray(lod["uv"], np.float64)
    tris = np.asarray(lod["indices"]).reshape(-1, 3)
    from_rim = rim_tree.query(pos)[0]
    tris = tris[(depth[tris] > 0).all(axis=1) & (from_rim[tris] < MIRROR_REACH + 2.0).any(axis=1)]
    rows, cols, places = [], [], []
    for a, b, c in tris:
        ta, tb, tc = (uv[i] % 1.0 * size - 0.5 for i in (a, b, c))
        if max(abs(ta[0] - tb[0]), abs(ta[0] - tc[0])) > size / 2:      # (a triangle across the texture's side edge)
            continue
        x0, x1 = int(np.floor(min(ta[0], tb[0], tc[0]))), int(np.ceil(max(ta[0], tb[0], tc[0])))
        y0, y1 = int(np.floor(min(ta[1], tb[1], tc[1]))), int(np.ceil(max(ta[1], tb[1], tc[1])))
        xs, ys = np.meshgrid(np.arange(max(x0, 0), min(x1, size - 1) + 1), np.arange(max(y0, 0), min(y1, size - 1) + 1))
        det = (tb[1] - tc[1]) * (ta[0] - tc[0]) + (tc[0] - tb[0]) * (ta[1] - tc[1])
        if abs(det) < 1e-9 or not xs.size:
            continue
        la = ((tb[1] - tc[1]) * (xs - tc[0]) + (tc[0] - tb[0]) * (ys - tc[1])) / det
        lb = ((tc[1] - ta[1]) * (xs - tc[0]) + (ta[0] - tc[0]) * (ys - tc[1])) / det
        lc = 1.0 - la - lb
        inside = (la >= -0.35) & (lb >= -0.35) & (lc >= -0.35)        # (and a texel's width beyond: filtering reaches there)
        if not inside.any():
            continue
        la, lb, lc = la[inside], lb[inside], lc[inside]
        rows.append(ys[inside])
        cols.append(xs[inside])
        places.append(pos[a][None, :] * la[:, None] + pos[b][None, :] * lb[:, None] + pos[c][None, :] * lc[:, None])
    if not rows:
        return None
    rows, cols, places = np.concatenate(rows), np.concatenate(cols), np.vstack(places)
    _unique, first = np.unique(rows * size + cols, return_index=True)
    rows, cols, places = rows[first], cols[first], places[first]
    away, nearest = rim_tree.query(places)
    keep = away < MIRROR_REACH
    rows, cols, places, away, nearest = rows[keep], cols[keep], places[keep], away[keep], nearest[keep]
    on_rim = rim_points[nearest]
    reach, found = body_tree.query(2.0 * on_rim - places)
    at_rim = body_colour[body_tree.query(on_rim)[1]]
    mirrored = np.where((reach < 1.5)[:, None], body_colour[found], at_rim)
    weight = np.clip(1.0 - away / MIRROR_REACH, 0.0, 1.0)
    _JOINTS[key] = (rows, cols, mirrored, at_rim, weight * weight * (3.0 - 2.0 * weight))
    return _JOINTS[key]


def seam_along(size):
    """(size, 3): per column of a head's skin texture, the bare torso's colour over its average where
    the skirt's rim meets it at that column (body_seam), smoothed along the rim; None without."""
    body_seam()
    rows = _JOINTS.get("seam_along")
    if rows is None:
        return None
    u = (np.arange(size) + 0.5) / size
    out = np.stack([np.interp(u, rows[:, 0], rows[:, 1 + c], period=1.0) for c in range(3)], axis=1)
    reach = max(1, size // 48)
    kernel = np.ones(2 * reach + 1) / (2 * reach + 1)
    return np.stack([np.convolve(np.concatenate([out[-reach:, c], out[:, c], out[:reach, c]]), kernel, mode="valid")
                     for c in range(3)], axis=1)


def skirt_cover(part, size):
    """(size, size) bool: the texels of a head's skin texture that its mesh draws at and below the neck
    (the skirt's strip and what is just above it), from the finest level's triangles; None when the
    mesh is not at hand. What lies outside is not painted (black, white): a triangle's edge that
    samples it drew a sliver of it on a bare chest."""
    from PIL import Image, ImageDraw
    try:
        mesh, slots, manifest = _mesh_of(part)
        lod = mesh["lods"][0]
        depth = skirt_depth(mesh, lod)
    except (SystemExit, StopIteration, OSError, KeyError, ValueError):
        return None
    uv = np.asarray(lod["uv"], np.float64)
    tris = np.asarray(lod["indices"]).reshape(-1, 3)
    tris = tris[(depth[tris] > -6.0).any(axis=1)]
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    for a, b, c in tris:
        draw.polygon([(float(uv[i, 0] % 1.0) * size, float(uv[i, 1] % 1.0) * size) for i in (a, b, c)], fill=255, outline=255)
    return np.asarray(mask) > 0


def head_rim(part):
    """Where a head's skirt ends in its skin texture: the V of its outer rim (the texture's lower edge on
    Zero Company's heads: the skirt is a strip from about 0.93 down to 0.99). None for a head without
    a skirt or with another layout."""
    if part.get("head_only") or re.search(r"/sk_ha(?:af|st|stf)_|/sk_hstf_", part["mesh"]):
        return None
    try:
        mesh, _slots, _manifest = _mesh_of(part)
        lod = mesh["lods"][0]
        depth = skirt_depth(mesh, lod)
    except (SystemExit, StopIteration, OSError, KeyError, ValueError):
        return None
    rim = rim_distance(lod, depth)
    v = np.asarray(lod["uv"])[:, 1]
    at_rim, neck = v[(depth > 0) & (rim < 0.01)], v[(depth <= 0) & (depth > -3)]
    if not len(at_rim) or not len(neck) or at_rim.std() > 0.01 or at_rim.mean() < 0.97 or neck.max() > at_rim.mean() - SEAM_RAMP:
        return None
    return float(at_rim.mean())


def fill_unpainted(base, rim):
    """A head's skin texture (linear) with the part of its skirt's strip that was never painted filled in.

    Zero Company's heads all have the skirt, under an outfit that hides it, and on most of them the
    lower part of its strip is a flat dark fill: two humps along the texture's lower edge, black on
    Hawks' and Trick's heads, dark grey on Bennic's, dark red on the Devaronians' (the human race
    textures and the Rodians' are painted to the edge). Under an open collar and on a bare chest it
    showed as it is: a black bib. What is much darker than the painted neck above it, in one piece
    with the texture's lower edge, takes the last painted colour above it, column by column,
    smoothed sideways."""
    from scipy.ndimage import binary_dilation, label
    size = base.shape[0]
    top = int((rim - 0.16) * size)
    above = slice(max(int((rim - 0.24) * size), 0), top)
    if top <= 8 or above.start >= above.stop:
        return base
    lum = base.mean(axis=2)
    reach = max(1, size // 32)
    ref = np.median(lum[above], axis=0)
    ref = np.convolve(np.concatenate([ref[-reach:], ref, ref[:reach]]), np.ones(2 * reach + 1) / (2 * reach + 1), mode="valid")
    dark = np.zeros(lum.shape, bool)
    dark[top:] = lum[top:] < 0.55 * ref[None, :]
    parts, count = label(dark)
    last = min(int(rim * size), size - 1)
    keep = np.unique(parts[max(last - 3, 0):last + 1])
    keep = keep[keep > 0]
    if not len(keep):
        return base
    mask = binary_dilation(np.isin(parts, keep), iterations=3)
    mask[:top] = False
    if mask[top:].mean() < 0.02:
        return base
    fill = base.copy()
    for y in range(top, size):
        fill[y][mask[y]] = fill[y - 1][mask[y]]
    total = np.cumsum(np.pad(fill[top:], ((0, 0), (reach + 1, reach), (0, 0)), mode="wrap"), axis=1)
    smooth = (total[:, 2 * reach + 1:] - total[:, :-2 * reach - 1]) / (2 * reach + 1)
    out = base.copy()
    out[top:][mask[top:]] = smooth[mask[top:]]
    return out


def seam_strip(base, average, rim, cover, seam, along, mirror=None):
    """A head's skin texture (linear, (size, size, 3)) with the strip its skirt wears made to meet the
    bare torso: texels the mesh does not draw take the nearest it does draw (cover: skirt_cover), and
    the strip is brought, towards its rim, to the torso's colour there (seam, along: body_seam,
    seam_along; average: what a skin tone scales this texture by, so that the two meet in every tone)."""
    size = base.shape[0]
    rows = (np.arange(size) + 0.5) / size
    base = fill_unpainted(base, rim)
    if cover is not None and cover.shape == base.shape[:2]:
        # what the mesh does not draw, from the strip down, takes the nearest texel it does draw
        from scipy.ndimage import distance_transform_edt
        top = int((rim - 0.2) * size)
        _dist, (iy, ix) = distance_transform_edt(~cover[top:], return_indices=True)
        base = base.copy()
        base[top:] = base[top:][iy, ix]
    if seam:
        band = (rows > rim - 0.012) & (rows < rim - 0.002)
        # (from the lower neck to full strength at the skirt's top)
        t = np.clip((rows - (rim - SEAM_START)) / (SEAM_START - SEAM_FULL), 0.0, 1.0)
        t = (t * t * (3 - 2 * t))[:, None, None]
        if along is not None:
            # Row by row, column by column: the skin's own colour there, smoothed (so that its fine detail
            # stays), against the body's at the same place along the edge. Matched at the rim's rows
            # alone, the strip met the body there and was up to 1.4 times lighter two centimetres
            # above: its own shading, a lighter bib in some tones.
            reach = max(1, size // 32)
            kernel = np.ones(2 * reach + 1) / (2 * reach + 1)
            first = max(int((rim - SEAM_START) * size) - 1, 0)
            mine = base[first:].copy()
            for c in range(3):
                wide = np.concatenate([mine[:, -reach:, c], mine[:, :, c], mine[:, :reach, c]], axis=1)
                total = np.cumsum(np.pad(wide, ((0, 0), (1, 0))), axis=1)
                mine[:, :, c] = (total[:, 2 * reach + 1:] - total[:, :-(2 * reach + 1)]) / (2 * reach + 1)
            up = np.cumsum(np.pad(mine, ((3, 2), (0, 0), (0, 0)), mode="edge"), axis=0)
            mine = (up[5:] - up[:-5]) / 5.0                    # ... and over five rows
            # (up to four times: parts of the strip are far darker in a head's second and third race texture)
            wanted = np.clip(along[None, :, :] * np.array(average)[None, None, :] / np.maximum(mine, 1e-4), 0.33, 4.0)
            base = base.copy()
            base[first:] = base[first:] * (1.0 + (wanted - 1.0) * t[first:])
        else:
            strip = base[band].reshape(-1, 3).mean(axis=0)
            wanted = np.clip(np.array(seam) * np.array(average) / np.maximum(strip, 1e-4), 0.6, 1.7)[None, None, :]
            base = base * (1.0 + (wanted - 1.0) * t)
        last = int(rim * size) - 2
        if mirror is not None:
            # ... and, near the rim, the body's own texels mirrored across it (rim_mirror): the body's
            # colour at the rim itself from the row down that is repeated below
            rows_, cols_, mirrored, at_rim, weight = mirror
            scale = np.array(average)[None, :]
            lowest = rows_ >= last
            target = np.where(lowest[:, None], at_rim, mirrored) * scale
            weight = np.where(lowest, 1.0, weight)[:, None]
            base = base.copy()
            base[rows_, cols_] = base[rows_, cols_] * (1.0 - weight) + target * weight
        # below the rim the texture holds nothing (black, white): filtered, it drew a thin line
        # along the rim. The rim's own row, down to the image's edge
        base[last + 1:] = base[last][None, :, :]
    return base


def head_strip(part, image, average=None):
    """A head's skin image that is not one of the six human race textures with its skirt's strip treated
    (seam_strip); the image as it is for a head without a skirt or with another layout.

    average: what a tone scales the image by (another species' skin: its own mean): the strip is
    brought to the bare torso's colour at its rim, as a human head's is, and meets it in every tone.
    None for a head no tone touches (a character's own: Hawks, Bennic): its strip keeps the head's
    colour, which a body in a tone like the head's then continues; only the texels its mesh does not
    draw are filled. (Brought to the untoned body's colour it would meet no body but that one.)"""
    from PIL import Image
    from zcp_textures import to_linear, to_srgb
    rim = head_rim(part)
    if not rim:
        return image
    size = image.size[0]
    base = to_linear(np.asarray(image.convert("RGB"), np.float64) / 255.0)
    seam = body_seam() if average is not None else None
    base = seam_strip(base, average, rim, skirt_cover(part, size), seam, seam_along(size) if seam else None,
                      rim_mirror(part, size) if seam else None)
    return Image.fromarray((to_srgb(np.clip(base, 0, 1)) * 255 + 0.5).astype(np.uint8))


def skirt_materials(part):
    """The material slots a head's mesh draws below the neck's base with (its skirt's skin)."""
    try:
        mesh, slots, _manifest = _mesh_of(part)
        lod = mesh["lods"][0]
        depth = skirt_depth(mesh, lod)
    except (SystemExit, StopIteration, OSError, KeyError, ValueError):
        return set()
    tris = np.asarray(lod["indices"]).reshape(-1, 3)
    out = set()
    for mat, start, count, *_rest in lod["sections"]:
        mine = tris[start // 3:start // 3 + count]
        if len(mine) and (depth[mine] > 0).all(axis=1).sum() >= 20:
            out.add(slots[mat] if mat < len(slots) else slots[0])
    return out


def skin_races(manifest, group, work, size, rim=None, head=None):
    """[(race index, image, linear average)] for a skin material: Zero Company gives each head six race
    materials (MI_<head>_Race0A .. 2B) with their own textures, which a skin tone tints. The bare body
    has only 0A. Each is composited as zcp_textures does (normal-map crease shading), no tint. The
    average is the material's own "Skin Color Average" (authored_average), else the texture's mean.

    rim: a head's (head_rim): the strip of the texture its skirt wears is brought, towards the rim, to
    the colour the bare torso has at its top edge (body_seam), so that the two read as one skin: Zero
    Company's head textures end in a paler, greyer strip there than its body texture begins with
    (0.46 0.31 0.22 against 0.59 0.33 0.24 on Human 00), a line across a bare chest."""
    from PIL import Image
    from zcp_textures import decode_texture, to_linear, to_srgb
    material = material_of(manifest, group)
    textures = manifest["materials"].get(material, {}).get("textures", {})
    normal = None
    if "N" in textures and (work / "png" / f"{textures['N']}.png").exists():
        from zcp_textures import load_png
        n = load_png(work / "png" / f"{textures['N']}.png", size)
        nx, ny = n[..., 0] * 2 - 1, n[..., 1] * 2 - 1
        normal = (0.8 + 0.2 * np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1)))[..., None]
    paks, out, first = Paks(), [], None
    seam = body_seam() if rim else None
    along = seam_along(size) if rim and seam else None
    cover = skirt_cover(head, size) if rim and head else None
    mirror = rim_mirror(head, size) if rim and head and seam else None
    for race, code in enumerate(RACES):
        stem, written = None, None
        if race == 0:
            stem = textures.get("D")
            own = work / "raw" / f"{material}.uasset"
            written = authored_average(own.read_bytes(), material) if own.exists() else None
        elif re.search(r"_race0a$", material, re.I):
            try:
                data = paks.extract(material[:-2] + code, work / "raw").read_bytes()
            except SystemExit:
                continue
            from zcp_common import names_of
            stem = next((n for n in names_of(data) if re.fullmatch(rf"T_\w+_Race{code}_D", n, re.I)), None)
            written = authored_average(data, next((n for n in names_of(data) if n.lower() == (material[:-2] + code).lower()),
                                                  material[:-2] + code))
        if not stem:
            continue
        raw = work / "raw" / f"{stem}.uasset"
        if not raw.exists():
            paks.extract(stem, work / "raw")
        image, _info = decode_texture(raw)
        base = to_linear(np.asarray(Image.fromarray(image, "RGBA").convert("RGB").resize((size, size), Image.LANCZOS),
                                    np.float64) / 255.0)
        if normal is not None:
            base = base * normal
        average = written or [float(v) for v in base.reshape(-1, 3).mean(axis=0)]
        if rim and race == 0:
            first = base.copy()
        elif rim and first is not None and first.shape == base.shape:
            # Zero Company paints the skirt's strip only in a head's first race texture: in the other
            # five it is black (white in places): its own skirts are never seen. Here 46 torsos show
            # it: what is not painted is taken from the first texture, in this one's colours (their
            # ratio over the painted neck just above the strip)
            rows = (np.arange(size) + 0.5) / size
            above = (rows > rim - 0.22) & (rows < rim - 0.16)
            ratio = base[above].reshape(-1, 3).mean(axis=0) / np.maximum(first[above].reshape(-1, 3).mean(axis=0), 1e-4)
            expected = first * ratio
            mine, theirs = base.mean(axis=2), expected.mean(axis=2)
            unpainted = (rows > rim - 0.16)[:, None] & ((mine < 0.45 * theirs) | (mine > 2.0 * theirs))
            grown = unpainted.copy()
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (2, 0), (-2, 0), (0, 2), (0, -2)):
                grown |= np.roll(unpainted, (dy, dx), axis=(0, 1))       # its dark fringe too
            grown &= (rows > rim - 0.16)[:, None]
            # filled as a continuation of this texture's own skin: the last painted colour above, per
            # column, smoothed sideways, with the first texture's fine detail on it (its ratio to its
            # own blur). (The first texture in this one's average colours left the patch's outline
            # showing: it was redder than the skin round it.)
            fill = base.copy()
            for y in range(int((rim - 0.16) * size), size):
                fill[y][grown[y]] = fill[y - 1][grown[y]]

            def blur(image, reach=16):
                total = np.cumsum(np.pad(image, ((0, 0), (reach + 1, reach), (0, 0)), mode="edge"), axis=1)
                return (total[:, 2 * reach + 1:] - total[:, :-2 * reach - 1]) / (2 * reach + 1)
            detail = np.clip(first / np.maximum(blur(first), 1e-4), 0.8, 1.25)
            base[grown] = (blur(fill) * detail)[grown]
        if rim:
            base = seam_strip(base, average, rim, cover, seam, along, mirror)
        out.append((race, Image.fromarray((to_srgb(np.clip(base, 0, 1)) * 255 + 0.5).astype(np.uint8)), average))
    return out


def build_part(part, config, hybrid):
    """Write one part's files into OUT/<id>/; returns its record."""
    work = char_dir(config["name"])
    manifest = zcp_port.load_manifest(config)
    groups = manifest["groups"]
    levels = [{}, {}, {}]
    for key in [part["mesh"]] + part.get("extra", []):          # a Twi'lek's lekku and their head base
        for li, level in enumerate(mesh_levels(part, key, manifest, work, hybrid)):
            for group, value in level.items():
                levels[li].setdefault(group, value)
    record = write_part(part, manifest, work, hybrid, levels)
    if part["slot"] == "head":
        build_skirts(part, manifest, work, hybrid, record)
    return record


def build_skirts(part, manifest, work, hybrid, record, female=False):
    """A head's skirts: <id>_k for torsos with skin of their own, <id>_c for those of cloth alone, and
    <id>_b for the bare torso (the male body's: its coarser levels are fitted to that torso's)."""
    for cloth in (False, True) + (() if female else ("bare",)):
        build_skirt(part, manifest, work, hybrid, record, female, cloth)


def build_skirt(part, manifest, work, hybrid, record, female=False, cloth=False):
    """A head's skirt of chest and shoulder skin, cut off below the neck's base (mesh_levels): worn
    whole it showed through torsos that sit close on it. A torso that leaves the neck's base open
    (collar_open: the bare one, round and V necks) wears it: <id>_k.glm and <id>_k.skin, the head's
    groups, so its images and tone (char_composite.cpp adds it under an "open" torso). female: the
    female body's head's, <id>_kf.glm and <id>_kf.skin, for a feminine character. cloth: <id>_c (and
    <id>_cf), set in under the skin's surface up to its rim: for a torso without skin of its own,
    where the rim lies under cloth (the other, not set in at its rim, stood through a sweater there).
    cloth "bare": <id>_b, for the bare torso, which is skin all along the rim and has no cloth to
    stay under: as <id>_k in the finest level, and in the coarser ones not set in deeper, its rim
    on that torso's edge corner on corner (meet_the_torso)."""
    if part.get("head_only") or re.search(r"/sk_ha(?:af|st|stf)_|/sk_hstf_", part["mesh"]):
        return                                  # not cut: made for another body, or cut from one
    which = {**part, "skirt": "bare" if cloth == "bare" else "cloth" if cloth else True, **({"body": "f"} if female else {})}
    try:
        levels = mesh_levels(which, part["female"] if female else part["mesh"], manifest, work, hybrid)
    except (IndexError, ValueError, StopIteration):     # nothing below the neck (no neck_01 bone)
        return
    if female:                                  # the female skin is drawn as the head's own (build_female)
        for level in levels:
            for group in [g for g in level if g not in record["groups"]]:
                for male in (group.replace("haaf_", "haam_"), re.sub(r"_infected$", "", group.replace("haaf_", "haam_"))):
                    if male in record["groups"] and male not in level:
                        level[male] = level.pop(group)
                        break
    used = [g for g in record["groups"] if g in levels[0]]
    if not used:
        return
    blob, names, shaders, _lods = surfaces_glm(part, used, levels, hybrid)
    tail = ("_b" if cloth == "bare" else "_c" if cloth else "_k") + ("f" if female else "")
    (OUT / part["id"] / f"{part['id']}{tail}.glm").write_bytes(blob)
    (OUT / part["id"] / f"{part['id']}{tail}.skin").write_text("".join(f"{n},{s}\n" for n, s in zip(names, shaders)))


def collar_mark(kinds):
    """What a torso that leaves the neck's base open says in its description: " open", and " cloth" with
    it when the torso has no skin of its own (char_composite.cpp then joins the skirt set in to its rim),
    " bare" when it is skin alone (the bare torso: the skirt fitted to its edge, <head>_b)."""
    values = set(kinds.values())
    return " open" + (" cloth" if "skin" not in values else " bare" if values == {"skin"} else "")


def collar_open(part):
    """Whether a torso leaves the neck's base open somewhere round the neck: in one of twelve
    directions its collar (its vertices within COLLAR_REACH of the neck's axis) ends below the neck's
    base, where heads stop, or it has none there. Such a torso wears the head's skirt (build_skirt):
    Zero Company's heads all come with it, and its round and V necks show it."""
    if "neck" not in _JOINTS:
        head = next(p for p in load_catalog() if p["mesh"].endswith("/sk_haam_hum_hm00_head"))
        mesh, _slots, _manifest = _mesh_of(head)
        names = [b[0].lower() for b in mesh["bones"]]
        _JOINTS["neck"] = bzm.world_pose(mesh["bones"])[names.index("neck_01")][:3, 3]
    neck = _JOINTS["neck"]
    mesh, slots, manifest = _mesh_of(part)
    pos = np.asarray(mesh["lods"][0]["pos"], np.float64)
    used = np.unique(_drawn(mesh, slots, manifest))
    if not len(used):
        return True
    pos = pos[used]
    off = pos[:, :2] - neck[:2]
    near = pos[np.hypot(off[:, 0], off[:, 1]) < COLLAR_REACH]
    sector = (np.degrees(np.arctan2(near[:, 1] - neck[1], near[:, 0] - neck[0])) // 30).astype(int) % 12
    for k in range(12):
        heights = near[sector == k][:, 2]
        if not len(heights) or heights.max() < neck[2] - COLLAR_SLACK:
            return True
    return False


def head_vertices(mesh, lod, share=0.5):
    """Per vertex of a LOD: whether at least `share` of its weight is on the head bone or a bone below it
    (the face's). Cuts the head out of a whole body (Kabb, the one Fel'shi, has no head mesh)."""
    from zcp_mesh import section_map_per_vertex
    names = [b[0] for b in mesh["bones"]]
    parents = [b[1] for b in mesh["bones"]]
    head = names.index("head")
    below = set()
    for i in range(len(names)):
        j = i
        while j >= 0 and j != head:
            j = parents[j]
        if j == head:
            below.add(i)
    maps = section_map_per_vertex(lod)
    keep = np.zeros(len(lod["pos"]), bool)
    for v in range(len(lod["pos"])):
        bones, ws, _wide = lod["infl"][v]
        total = float(sum(ws)) or 1.0
        keep[v] = sum(w for b, w in zip(bones, ws) if maps[v][b] in below) / total >= share
    # and all above the neck's base: Kabb's skull is partly weighted to his neck bones, and taken by
    # weight alone the back of his head was open
    # (from neck_02 up: at neck_01 his hump came along, draped over the shoulders like a hood)
    if "neck_02" in names:
        neck = bzm.world_pose(mesh["bones"])[names.index("neck_02")][:3, 3]
        keep |= np.asarray(lod["pos"])[:, 2] >= neck[2]
    return keep


def skirt_depth(mesh, lod, half=None):
    """Per vertex of a head mesh's LOD, how far (cm) it lies in the skirt's region: positive below the
    neck's base (the neck_01 joint's height), and on the slope of the shoulders beside the neck above
    it: further than NECK_HALF to the side and less than NECK_RISE above the base. The head keeps the
    rest. (A flat cut at the base left the top of that slope on the head: it stood through collars.)"""
    names = [b[0] for b in mesh["bones"]]
    base = bzm.world_pose(mesh["bones"])[names.index("neck_01")][:3, 3]
    pos = np.asarray(lod["pos"], np.float64)
    below = base[2] - pos[:, 2]
    return np.maximum(below, np.minimum(np.abs(pos[:, 0] - base[0]) - (half or NECK_HALF), below + NECK_RISE))


def rim_distance(lod, depth):
    """Per vertex of a head mesh's LOD, how far (cm) it is from the skirt's outer rim: the mesh's open
    edge below the neck's base (edges with one triangle, the vertices welded by place: UV seams are
    not edges of the mesh). 1000 where the mesh has none."""
    pos = np.asarray(lod["pos"], np.float64)
    _places, welded = np.unique(np.round(pos, 3), axis=0, return_inverse=True)
    welded = welded.reshape(-1)
    tris = welded[np.asarray(lod["indices"]).reshape(-1, 3)]
    edges = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    pairs, counts = np.unique(edges, axis=0, return_counts=True)
    open_ids = np.unique(pairs[counts == 1])
    on_rim = np.isin(welded, open_ids) & (depth > 0)
    if not on_rim.any():
        return np.full(len(pos), 1000.0)
    rim = pos[on_rim]
    out = np.empty(len(pos))
    for start in range(0, len(pos), 2000):                      # (32,000 vertices by a few hundred: in pieces)
        block = pos[start:start + 2000]
        out[start:start + 2000] = np.sqrt(((block[:, None, :] - rim[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    return out


def off_the_arm(weights, depth, hybrid):
    """A skirt's own weights without the upper arm: what a vertex below the neck's base has on an upper
    arm bone goes to that side's collarbone.

    Zero Company weights a head's skirt to helper bones of the upper arm (upperarm_out, upperarm_bck)
    that its rig keeps on the shoulder's surface; here a helper moves with the bone it hangs from, so
    a fifth of the skin at the neck's base swung with the arm. Garments lying on it are weighted to the
    collarbone and the chest there (Civilian 001 K's fabric: 2 % arm), and in the idle stance, the
    arms hanging, the skin came through them at the back of the collar, 9 mm out. The bare torso's
    own share of the arm near the rim comes back with its weights (body_weights)."""
    names = [n.lower() for n in hybrid.names]
    to = {}
    for index, name in enumerate(names):
        side = "l" if name.startswith("lhumerus") or re.fullmatch(r"upperarm.*_l", name) else             "r" if name.startswith("rhumerus") or re.fullmatch(r"upperarm.*_r", name) else None
        if side and f"clavicle_{side}" in names:
            to[index] = names.index(f"clavicle_{side}")
    out = list(weights)
    for v in np.where(depth > 0)[0]:
        if any(bone in to for bone, _w in weights[v]):
            merged = {}
            for bone, weight in weights[v]:
                merged[to.get(bone, bone)] = merged.get(to.get(bone, bone), 0.0) + weight
            out[v] = sorted(merged.items(), key=lambda item: -item[1])
    return out


def bare_levels(hybrid, spread=False):
    """The bare torso in each of the three levels of detail it is drawn in: [(pos, weights, normals,
    open edges)], None when it is not extracted. A skirt's level takes its weights from the torso's
    same level. (From the finest for all three, a coarse skirt's rim at the shoulder had the weights
    of a vertex the coarse torso does not have: with the arms down it stood out of the shoulder as a
    point, seen with r_lodbias 2.) spread: with the weights as the bare torso is built with them
    (join_weights), for the skirt that is worn under it (<head>_b)."""
    if "bare" not in _JOINTS:
        _JOINTS["bare"] = None
        torso = next((p for p in load_catalog() if p["mesh"].endswith("/sk_haam_hum_b00_tors")), None)
        if torso:
            try:
                mesh, _slots, _manifest = _mesh_of(torso)
                target, rebind, _worst = bzm.bone_binding(mesh, hybrid, ("root", "pelvis"))
                levels = []
                for index in choose_lods(mesh, BUDGET["tors"], FALLBACK.get("tors")):
                    tpos, tnrm, _uv, tweights, ttris, _mats = bzm.native_lod(mesh["lods"][index], hybrid, target, rebind)
                    tpos = np.asarray(tpos, np.float64)
                    levels.append((tpos, tweights, np.asarray(tnrm, np.float64), open_edges(tpos, np.asarray(ttris))))
                _JOINTS["bare"] = levels
            except (SystemExit, StopIteration, OSError, KeyError, ValueError) as error:
                print(f"  the bare torso's weights were not read ({error}): the skirts keep the heads' own")
    if not spread or not _JOINTS["bare"]:
        return _JOINTS["bare"]
    if "bare_spread" not in _JOINTS:
        _JOINTS["bare_spread"] = [(tpos, join_weights(tpos, tweights, hybrid), tnrm, edges)
                                  for tpos, tweights, tnrm, edges in _JOINTS["bare"]]
    return _JOINTS["bare_spread"]


def join_weights(pos, weights, hybrid, skip=None):
    """A mesh's weights near the bare torso's top edge, spread: within JOIN_REACH units of the edge a
    vertex takes the bare torso's own weights (finest level, as Zero Company made them) averaged
    over the places round it (a bell JOIN_SIGMA wide), fully at the edge and not at all at JOIN_REACH.

    Zero Company weights the torso's top row of vertices to the upper chest (spine_04, as the skin
    above it on the head's mesh) and the row under it, half a unit down, to the bone below
    (spine_03, here upper_lumbar). JK2 turns the upper body in three steps, one of them between
    those two bones, so with every look up or down the chest bends there by some degrees, all of
    it in that one row: lit from the side, a line along the edge (the light on the vertices,
    printed by the engine: 0.037 at the edge, 0.104 one row down, 0.04 to 0.09 above it). The same
    for the torso and for the skirt worn above it: a place has one result, so the two still meet.
    skip: vertices to leave (a skirt's rim, which is given the torso's corners' weights as they are)."""
    from scipy.spatial import cKDTree
    levels = bare_levels(hybrid)
    if not levels:
        return weights
    if "join_field" not in _JOINTS:
        tpos, tweights, _tnrm, edges = levels[0]
        top = tpos[:, 2].max()
        rim = np.array([e for e in edges if (tpos[e, 2] > top - JOIN_TOP).all() and (np.abs(tpos[e, 0]) < JOIN_HALF).all()])
        steps = np.linspace(0.0, 1.0, 17)[:, None]
        samples = np.vstack([tpos[a][None, :] + (tpos[b] - tpos[a])[None, :] * steps for a, b in rim]) if len(rim) else np.zeros((0, 3))
        dense = np.zeros((len(tpos), len(hybrid.names)))
        for v, pairs in enumerate(tweights):
            for bone, weight in pairs:
                dense[v, bone] += weight
        _JOINTS["join_field"] = (cKDTree(samples) if len(samples) else None, cKDTree(tpos), tpos, dense)
    rim_tree, field_tree, field_pos, field = _JOINTS["join_field"]
    if rim_tree is None:
        return weights
    pos = np.asarray(pos, np.float64)
    away = rim_tree.query(pos)[0]
    out = list(weights)
    for v in np.where(away < JOIN_REACH)[0]:
        if skip is not None and skip[v]:
            continue
        near = field_tree.query_ball_point(pos[v], 3.0 * JOIN_SIGMA)
        if not near:
            continue
        bell = np.exp(-((field_pos[near] - pos[v]) ** 2).sum(axis=1) / (2.0 * JOIN_SIGMA ** 2))
        spread = (field[near] * bell[:, None]).sum(axis=0) / bell.sum()
        mix = 1.0 - away[v] / JOIN_REACH
        mix = mix * mix * (3.0 - 2.0 * mix)
        merged = spread * mix
        for bone, weight in weights[v]:
            merged[bone] += weight * (1.0 - mix)
        ranked = np.argsort(-merged)[:4]
        ranked = [int(b) for b in ranked if merged[b] > 1e-4]
        total = float(merged[ranked].sum())
        out[v] = [(b, float(merged[b]) / total) for b in ranked]
    return out


def body_weights(pos, nrm, weights, depth, rim, hybrid, coarse=0, spread=False):
    """A skirt's weights and normals, taken over from the bare torso's towards its outer rim: at the rim
    the torso's own (the two meshes' vertices lie in the same places there), fading to the head mesh's
    own over RIM_BLEND cm. (The normals differ by 4 degrees there, up to 9: lit, a faint crease.)

    Zero Company weights the two meshes differently at their common edge (the head's to upperarm_out
    and upperarm_bck, the body's to clavicle_out: helper bones its rig drives so that both follow the
    same surface). Here helpers move with the bone they hang from, the edge's two sides went different
    ways with the arm, and a dark gap opened at the collarbone."""
    bare_levels(hybrid)
    weights = off_the_arm(weights, depth, hybrid)
    levels = bare_levels(hybrid, spread)
    if not levels:
        return weights, nrm
    tpos, tweights, tnrm, _edges = levels[min(coarse, len(levels) - 1)]
    out, nrm = list(weights), np.array(nrm, np.float64)
    for v in np.where((depth > 0) & (rim < RIM_BLEND))[0]:
        share = 1.0 - rim[v] / RIM_BLEND
        nearest = int(np.argmin(((tpos - pos[v]) ** 2).sum(axis=1)))
        theirs = tweights[nearest]
        mixed = nrm[v] * (1.0 - share) + tnrm[nearest] * share
        nrm[v] = mixed / max(float(np.linalg.norm(mixed)), 1e-8)
        merged = {}
        for bone, weight in weights[v]:
            merged[bone] = merged.get(bone, 0.0) + weight * (1.0 - share)
        for bone, weight in theirs:
            merged[bone] = merged.get(bone, 0.0) + weight * share
        ranked = sorted(merged.items(), key=lambda item: -item[1])[:4]
        total = sum(w for _b, w in ranked)
        out[v] = [(b, w / total) for b, w in ranked]
    return out, nrm


def open_edges(pos, tris):
    """A mesh's open edges as (n, 2) vertex indices: edges with one triangle, the vertices welded by
    place (UV seams are not edges of the mesh)."""
    _places, welded = np.unique(np.round(pos, 3), axis=0, return_inverse=True)
    welded = welded.reshape(-1)
    tris = np.asarray(tris).reshape(-1, 3)
    pairs = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    keys = np.sort(welded[pairs], axis=1)
    _unique, first, counts = np.unique(keys, axis=0, return_index=True, return_counts=True)
    keep = first[(counts == 1)]
    keep = keep[keys[keep, 0] != keys[keep, 1]]
    return pairs[keep]


def meet_the_torso(pos, weights, nrm, depth, rim, coarse, hybrid):
    """A skirt's coarser level with its outer rim laid on the bare torso's top edge at the same level
    of detail: (pos, weights, normals).

    In the finest level the two meshes' vertices lie in the same places there. Each coarser level is
    Zero Company's own reduction of its mesh: the torso's top edge is a polygon of 29 and then 14
    corners, the skirt's rim another, and the skirt for torsos with cloth (<head>_k) is set in deeper
    there besides (SKIRT_RIM_KEEP). Under the bare torso, in the coarsest level, the torso's edge
    stood 1.2 to 1.4 units off that skirt: its highest corner, on the shoulder, stood out of the
    outline as a point, with the wall behind showing beside it. The bare torso's skirt (<head>_b)
    is this one. (The same rim under a tank top came through its coarse cloth in flecks, and cloth
    lifted clear of it triangle by triangle stood up in flaps: hence a skirt of the bare torso's own.)

    Each rim vertex goes to a corner of the torso's edge, the nearer end of the nearest side, and
    takes that corner's weights and its normal: the rim is then the same polygon as the edge in every
    pose, and lit as the edge is (the engine's own print of the light on both meshes' vertices at a
    corner: the same to three places). (Laid
    on the sides between the corners, with weights between the two ends', it left the side by up to
    half a unit with the arms down, a dark slit along the chest: skinning is not linear along a
    side whose ends turn with different bones.) Every corner gets a rim vertex, the nearest pairs
    first. The vertices within SNAP_BAND cm of the rim follow their nearest rim vertex by a share
    that falls to nothing there. A rim vertex further than SNAP_MAX from the edge is left (a head
    whose skirt is not this body's)."""
    levels = bare_levels(hybrid, spread=True)             # (the bare torso as it is built: join_weights)
    if not levels or coarse >= len(levels):
        return pos, weights, nrm
    tpos, tweights, tnrm, edges = levels[coarse]
    on_rim = np.where((depth > 0) & (rim < 0.05))[0]
    if not len(edges) or not len(on_rim):
        return pos, weights, nrm
    a, b = tpos[edges[:, 0]], tpos[edges[:, 1]]
    ab = b - a
    length2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
    # (a place on the rim can hold several vertices, one per side of a seam in the texture: together)
    places, place_of = np.unique(np.round(pos[on_rim], 3), axis=0, return_inverse=True)
    place_of = place_of.reshape(-1)
    corner_of = {}
    for g, at in enumerate(places):
        t = np.clip(((at - a) * ab).sum(axis=1) / length2, 0.0, 1.0)
        d2 = ((a + ab * t[:, None] - at) ** 2).sum(axis=1)
        e = int(np.argmin(d2))
        if d2[e] <= SNAP_MAX ** 2:
            corner_of[g] = int(edges[e, 0] if t[e] < 0.5 else edges[e, 1])
    if not corner_of:
        return pos, weights, nrm
    groups = np.array(sorted(corner_of))
    corners = np.unique(edges)
    apart = np.sqrt(((tpos[corners][:, None, :] - places[groups][None, :, :]) ** 2).sum(axis=2))
    corners, apart = corners[apart.min(axis=1) < SNAP_MAX], apart[apart.min(axis=1) < SNAP_MAX]
    taken_corner, taken_group = set(), set()
    for flat_index in np.argsort(apart, axis=None):
        c, g = divmod(int(flat_index), len(groups))
        if apart[c, g] > SNAP_MAX:
            break
        if c in taken_corner or g in taken_group:
            continue
        taken_corner.add(c)
        taken_group.add(g)
        corner_of[int(groups[g])] = int(corners[c])
    out, new_weights, new_nrm = np.array(pos, np.float64), list(weights), np.array(nrm, np.float64)
    moved, shift = [], []
    for k, v in enumerate(on_rim):
        corner = corner_of.get(int(place_of[k]))
        if corner is None:
            continue
        moved.append(v)
        shift.append(tpos[corner] - pos[v])
        out[v] = tpos[corner]
        new_weights[v] = list(tweights[corner])
        new_nrm[v] = tnrm[corner]
    moved, shift = np.array(moved), np.array(shift)
    band = np.where((depth > 0) & (rim >= 0.05) & (rim < SNAP_BAND))[0]
    for v in band:
        nearest = int(np.argmin(((pos[moved] - pos[v]) ** 2).sum(axis=1)))
        share = 1.0 - rim[v] / SNAP_BAND
        out[v] = pos[v] + shift[nearest] * share * share
    return out, new_weights, new_nrm


def skirt_lip(pos, nrm, uv, weights, tris, mats, depth, coarse=0):
    """A skirt with a lip along its outer rim: a strip SKIRT_LIP wide that goes on from the rim in the
    skirt's own surface and SKIRT_LIP_DROP under it, with the rim's texture, normals and weights.

    The skirt's rim and the bare torso's top edge lie in the same place, but the two are different
    meshes at different levels of detail: where one has a vertex along the edge that the other has
    not, the edge opens in a pose by a hair, and the wall behind showed through (a pale tick on the
    chest, dark dashes across the back; more of them at a distance, where both are coarser). The lip
    lies under the torso's skin there and is what shows through instead."""
    places, welded = np.unique(np.round(pos, 3), axis=0, return_inverse=True)
    welded = welded.reshape(-1)
    count = {}
    for a, b, c in tris:
        for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
            key = (min(welded[x], welded[y]), max(welded[x], welded[y]))
            count.setdefault(key, []).append((x, y, z))
    out_dir, edges = {}, []
    for key, users in count.items():
        if len(users) != 1 or key[0] == key[1]:
            continue
        a, b, c = users[0]
        if depth[a] <= 0 or depth[b] <= 0:
            continue                                # (the cut under the neck is the skirt's other edge)
        along = pos[b] - pos[a]
        face = np.cross(along, pos[c] - pos[a])
        away = np.cross(along, face)                # in the triangle's plane, square to the edge
        if np.dot(away, pos[c] - pos[a]) > 0:
            away = -away
        length = np.linalg.norm(away)
        if length < 1e-9:
            continue
        away /= length
        edges.append((a, b))
        for v in (a, b):
            out_dir[welded[v]] = out_dir.get(welded[v], 0) + away
    if not edges or SKIRT_LIP[coarse] <= 0:
        return pos, nrm, uv, weights, tris, mats
    pos, nrm, uv, weights = list(pos), list(nrm), list(uv), list(weights)
    new_tris, new_mats, twin = [], [], {}
    mat_of = {}
    for t, (a, b, c) in enumerate(tris):
        for v in (a, b, c):
            mat_of.setdefault(v, mats[t])

    def lip(v):
        if v not in twin:
            d = out_dir[welded[v]]
            d = d / max(float(np.linalg.norm(d)), 1e-9)
            n = np.asarray(nrm[v], np.float64)
            n = n / max(float(np.linalg.norm(n)), 1e-9)
            twin[v] = len(pos)
            pos.append(np.asarray(pos[v]) + d * SKIRT_LIP[coarse] - n * SKIRT_LIP_DROP[coarse])
            nrm.append(nrm[v])
            uv.append(uv[v])
            weights.append(weights[v])
        return twin[v]

    for a, b in edges:
        new_tris += [(b, a, lip(a)), (b, lip(a), lip(b))]            # (the edge runs a to b in its triangle: the lip the other way)
        new_mats += [mat_of[a], mat_of[a]]
    return (np.asarray(pos), np.asarray(nrm), np.asarray(uv), weights, np.vstack([tris, np.asarray(new_tris, dtype=tris.dtype)]),
            np.concatenate([mats, np.asarray(new_mats, dtype=mats.dtype)]))


_SKIRT_REF = {}


def skirt_reference(cloth, hybrid):
    """The first human head's skirt as built (its finest level), for torsos to keep clear of:
    (KD tree of its vertices and triangle centres, those points, their outward normals). cloth: the
    one worn under a torso without skin of its own (<head>_c), else <head>_k."""
    from scipy.spatial import cKDTree
    if cloth not in _SKIRT_REF:
        head = next(q for q in load_catalog() if q["mesh"].endswith("/sk_haam_hum_hm00_head"))
        config = {"name": f"part_{head['kit']}", "max_texture_size": 1024}
        level = mesh_levels({**head, "skirt": "cloth" if cloth else True}, head["mesh"], zcp_port.load_manifest(config),
                            char_dir(config["name"]), hybrid)[0]
        pts, nrms = [], []
        for pos, nrm, _uv, _weights, tris in level.values():
            used = np.unique(tris)
            pts += [pos[used], pos[tris].mean(axis=1)]
            nrms += [nrm[used], nrm[tris].mean(axis=1)]
        pts, nrms = np.vstack(pts), np.vstack(nrms)
        nrms = nrms / np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-9)
        _SKIRT_REF[cloth] = (cKDTree(pts), pts, nrms)
    return _SKIRT_REF[cloth]


def clear_of_skirt(pos, cloth, hybrid):
    """A torso's cloth vertices moved clear of the head's skirt it is worn over.

    The skirt and a torso are skinned by different meshes' weights, and in a pose they part by a
    millimetre or two. Cloth lying on the skin (Civilian 001 K's back at the collar, 0.09 units
    under the skirt in the idle stance; Mtc001 C's) then let it through in a spot. Cloth within
    SKIRT_CLEAR above the skirt, or up to SKIRT_UNDER below it, is lifted to SKIRT_CLEAR above along
    the skirt's normal. Cloth further below is a collar's rim tucked into the neck: left alone."""
    tree, pts, nrms = skirt_reference(cloth, hybrid)
    dist, index = tree.query(pos, distance_upper_bound=SKIRT_NEAR)
    near = np.where(np.isfinite(dist))[0]
    if not len(near):
        return pos, 0
    normal = nrms[index[near]]
    above = ((pos[near] - pts[index[near]]) * normal).sum(1)
    move = (above > -SKIRT_UNDER) & (above < SKIRT_CLEAR)
    out = pos.copy()
    out[near[move]] += normal[move] * (SKIRT_CLEAR - above[move])[:, None]
    return out, int(move.sum())


def _first_hit(origins, dirs, a, b, c, reach):
    """Per ray, how far along it the first of the triangles (a, b, c) is met, inf beyond reach."""
    out = np.full(len(origins), np.inf)
    e1, e2 = b - a, c - a
    for start in range(0, len(origins), 256):
        o, d = origins[start:start + 256, None, :], dirs[start:start + 256, None, :]
        h = np.cross(d, e2[None])
        det = (e1[None] * h).sum(-1)
        ok = np.abs(det) > 1e-9
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        t0 = o - a[None]
        u = (t0 * h).sum(-1) * inv
        q = np.cross(t0, e1[None])
        v = (d * q).sum(-1) * inv
        t = (e2[None] * q).sum(-1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4) & (t <= reach)
        out[start:start + 256] = np.where(hit, t, np.inf).min(axis=1)
    return out


def skin_through_cloth(level, skin_groups):
    """How many of a level's skin vertices lie outside the part's own cloth where the cloth should cover
    them: nothing of the cloth within POKE_OVER outside the vertex, and cloth within POKE_UNDER just
    inside it. level: {group: (pos, nrm, uv, weights, tris)} (mesh_levels); skin_groups: its skin's."""
    skin = [v for g, v in level.items() if g in skin_groups and len(v[4])]
    cloth = [v for g, v in level.items() if g not in skin_groups and len(v[4])]
    if not skin or not cloth:
        return 0
    a = np.vstack([v[0][v[4][:, 0]] for v in cloth])
    b = np.vstack([v[0][v[4][:, 1]] for v in cloth])
    c = np.vstack([v[0][v[4][:, 2]] for v in cloth])
    count = 0
    for pos, nrm, _uv, _weights, tris in skin:
        used = np.unique(tris)
        o, d = np.asarray(pos, np.float64)[used], np.asarray(nrm, np.float64)[used]
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        under = _first_hit(o + d * 0.01, -d, a, b, c, POKE_UNDER)
        over = _first_hit(o + d * 0.01, d, a, b, c, POKE_OVER)
        count += int((np.isfinite(under) & ~np.isfinite(over)).sum())
    return count


def cloth_lost(fine, coarse, skin_groups):
    """The share of the cloth that lies on the skin at full detail (points of the finest level's cloth
    within a unit of its skin) that a coarser level's cloth no longer covers (none of its surface within
    0.6 units). Coil 005's and 006's arm wraps and Slugrat 002 F's straps lose 4 to 8 % in a coarse
    level: the band breaks into scattered triangles; clean ones lose 0.1 to 1.7 %."""
    from scipy.spatial import cKDTree

    def points(level, groups):
        out = []
        for g in groups:
            pos, _n, _uv, _w, tris = level[g]
            if len(tris):
                p = np.asarray(pos, np.float64)[tris]
                out += [p.mean(axis=1), p[:, 0], (p[:, 0] + p[:, 1]) / 2, (p[:, 1] + p[:, 2]) / 2, (p[:, 2] + p[:, 0]) / 2]
        return np.vstack(out) if out else np.zeros((0, 3))
    cloth, skin = points(fine, [g for g in fine if g not in skin_groups]), points(fine, [g for g in fine if g in skin_groups])
    other = points(coarse, [g for g in coarse if g not in skin_groups])
    if not len(cloth) or not len(skin) or not len(other):
        return 0.0
    probe = cloth[cKDTree(skin).query(cloth)[0] < 1.0]
    return float((cKDTree(other).query(probe)[0] > 0.6).mean()) if len(probe) else 0.0


def tuck_skin(level, skin_groups):
    """A coarser level with its skin set in under the part's own cloth where the cloth should cover it:
    a copy of level. A skin vertex with cloth less than POKE_UNDER inside it and none within POKE_OVER
    outside it moves in along its normal until it is TUCK_DEPTH under the cloth.

    At full detail a strap wound round an arm (Coil 001, 005 and 006's wraps) lies just outside the
    skin. Zero Company's coarser LODs move both, each by its own reduction, and the skin came out over
    the strap between its corners: the band broke into dark triangles with skin between them. Only
    vertices the skin does not share with the cloth move (a shared one would open a crack)."""
    skin = [g for g in level if g in skin_groups and len(level[g][4])]
    cloth = [g for g in level if g not in skin_groups and len(level[g][4])]
    if not skin or not cloth:
        return level
    a = np.vstack([level[g][0][level[g][4][:, 0]] for g in cloth])
    b = np.vstack([level[g][0][level[g][4][:, 1]] for g in cloth])
    c = np.vstack([level[g][0][level[g][4][:, 2]] for g in cloth])
    out = dict(level)
    for g in skin:
        pos, nrm, uv, weights, tris = level[g]
        pos = np.asarray(pos, np.float64)
        used = np.unique(tris)
        shared = set()
        for h in cloth:
            if level[h][0] is level[g][0]:
                shared |= set(np.unique(level[h][4]).tolist())
        used = np.array([v for v in used if v not in shared], dtype=int)
        if not len(used):
            continue
        d = np.asarray(nrm, np.float64)[used]
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        o = pos[used]
        under = _first_hit(o + d * 0.01, -d, a, b, c, POKE_UNDER)
        over = _first_hit(o + d * 0.01, d, a, b, c, POKE_OVER)
        move = np.isfinite(under) & ~np.isfinite(over)
        if not move.any():
            continue
        new = pos.copy()
        new[used[move]] -= d[move] * (under[move] + 0.01 + TUCK_DEPTH)[:, None]
        out[g] = (new, nrm, uv, weights, tris)
    return out


_BROUGHT = {}


def brought_legs(part):
    """The legs piece a torso always brings (Zero Company's outfit rules: Bennic's tunics their own
    trousers), or None."""
    if "rules" not in _BROUGHT:
        _BROUGHT["rules"] = {}
        try:
            import zc_custom
            _BROUGHT["rules"] = zc_custom.rules(zc_custom.load_custom(), load_catalog()).get("lock", {})
        except (SystemExit, Exception) as error:              # (the rules not at hand: nothing is brought)
            print(f"  the outfit rules were not read ({error}): torsos keep clear of no legs")
    legs = _BROUGHT["rules"].get(part["id"], {}).get("legs")
    return legs if legs and legs != "00" else None


def legs_reference(pid, hybrid):
    """A legs piece as built (its finest level), for a torso that brings it to keep clear of: (KD tree,
    points, outward normals), as skirt_reference."""
    from scipy.spatial import cKDTree
    if pid not in _BROUGHT:
        legs = next(q for q in load_catalog() if q["id"] == pid)
        config = {"name": f"part_{legs['kit']}", "max_texture_size": 1024}
        level = mesh_levels(legs, legs["mesh"], zcp_port.load_manifest(config), char_dir(config["name"]), hybrid)[0]
        pts, nrms = [], []
        for pos, nrm, _uv, _weights, tris in level.values():
            used = np.unique(tris)
            pts += [pos[used], pos[tris].mean(axis=1)]
            nrms += [nrm[used], nrm[tris].mean(axis=1)]
        pts, nrms = np.vstack(pts), np.vstack(nrms)
        nrms = nrms / np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-9)
        _BROUGHT[pid] = (cKDTree(pts), pts, nrms)
    return _BROUGHT[pid]


def neck_reference(hybrid):
    """The first human head as built, finest level, without its skirt (its neck down to the neck's base),
    for torsos' collars to keep clear of: (KD tree, points, outward normals)."""
    from scipy.spatial import cKDTree
    if "neck" not in _BROUGHT:
        head = next(q for q in load_catalog() if q["mesh"].endswith("/sk_haam_hum_hm00_head"))
        config = {"name": f"part_{head['kit']}", "max_texture_size": 1024}
        level = mesh_levels(head, head["mesh"], zcp_port.load_manifest(config), char_dir(config["name"]), hybrid)[0]
        pts, nrms = [], []
        for group, (pos, nrm, _uv, _weights, tris) in level.items():
            if not len(tris):
                continue
            used = np.unique(tris)
            low = pos[used][:, 2] < np.asarray(pos)[:, 2].min() + NECK_LOW    # (the neck, not the face)
            pts += [pos[used][low]]
            nrms += [nrm[used][low]]
        pts, nrms = np.vstack(pts), np.vstack(nrms)
        nrms = nrms / np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-9)
        _BROUGHT["neck"] = (cKDTree(pts), pts, nrms)
    return _BROUGHT["neck"]


def clear_of_neck(pos, movable, hybrid):
    """A torso's cloth vertices moved clear of the head's neck: within NECK_NEAR of it and less than
    NECK_CLEAR above it (or up to NECK_UNDER below), lifted to NECK_CLEAR above along its normal.

    A collar that closes round the neck (Bennic's tunics, at the back) let the neck's skin through in
    an orange fleck in the idle stance: the two meshes are skinned each by its own weights."""
    tree, pts, nrms = neck_reference(hybrid)
    dist, index = tree.query(pos, distance_upper_bound=NECK_NEAR)
    near = np.where(np.isfinite(dist) & movable)[0]
    if not len(near):
        return pos
    normal = nrms[index[near]]
    above = ((pos[near] - pts[index[near]]) * normal).sum(1)
    move = (above > -NECK_UNDER) & (above < NECK_CLEAR)
    out = np.array(pos, np.float64)
    out[near[move]] += normal[move] * (NECK_CLEAR - above[move])[:, None]
    return out


def clear_of_legs(pos, pid, hybrid):
    """A torso's vertices moved clear of the legs piece it brings: within LEGS_NEAR of it and less than
    LEGS_CLEAR above it (or up to LEGS_UNDER below), lifted to LEGS_CLEAR above along its normal.

    Bennic's white tunic hangs over his trousers; the two are skinned each by its own weights, and in
    the idle stance the trousers came through the tunic's skirt in dark patches below the belt, at
    full detail and more at a distance."""
    tree, pts, nrms = legs_reference(pid, hybrid)
    dist, index = tree.query(pos, distance_upper_bound=LEGS_NEAR)
    near = np.where(np.isfinite(dist))[0]
    if not len(near):
        return pos
    normal = nrms[index[near]]
    above = ((pos[near] - pts[index[near]]) * normal).sum(1)
    move = (above > -LEGS_UNDER) & (above < LEGS_CLEAR)
    out = np.array(pos, np.float64)
    out[near[move]] += normal[move] * (LEGS_CLEAR - above[move])[:, None]
    return out


def lying_skeleton(mesh):
    """Whether a mesh's reference skeleton lies on its side while its head bone stands where ours does.

    The 43 versions of the Coil masks for other species (sk_haam_rod_coi001a_helm and the like) are
    stored so: the root is turned a quarter round (its up axis along y, the pelvis at y 95.9), the
    head bone and the mesh itself are upright (the head at z 160.5, as everywhere). Bound by the
    root, as parts are, the mask was turned with it and built lying 60 units in front of the feet:
    in the creator's list and in the package, and on no head. Such a mesh is bound by its head."""
    names = [b[0] for b in mesh["bones"]]
    if "root" not in names or "head" not in names:
        return False
    world = bzm.world_pose(mesh["bones"])
    return abs(float(world[names.index("root")][2, 2])) < 0.7 and float(world[names.index("head")][2, 3]) > 100.0


def mesh_levels(part, key, manifest, work, hybrid):
    """Ghoul2 LOD 0, 1, 2 of one of a part's meshes: [{group: (pos, nrm, uv, weights, tris)}]."""
    groups = manifest["groups"]
    stem = next(s for s in manifest["meshes"] if s.lower() == key.rsplit("/", 1)[-1])
    mesh = read_mesh(work / "mesh" / f"{stem}.mesh")
    # the female body's versions of outfits and heads: fitted to our body bone by bone (bzm.bone_binding
    # per_bone), so a female head's neck meets the female collar
    female = part.get("body") == "f"
    # a head or head part made for another body (short female, female) is moved onto our head as a whole
    other_body = (re.search(r"/sk_ha(?:af|st|stf)_|/sk_hstf_", key) or part.get("head_only")) \
        and part["slot"] in ("head", "feat", "brow") and not female    # (the feminine heads' eyebrows: female body)
    # ... and so is a mesh whose skeleton lies on its side (lying_skeleton: the other species' Coil masks)
    target, rebind, _worst = bzm.bone_binding(mesh, hybrid, ("head",) if other_body or lying_skeleton(mesh) else ("root", "pelvis"),
                                              per_bone=female)
    slots = manifest["meshes"][stem]["slots"]
    neck_half = NECK_HALF_F if female else NECK_HALF
    cache = {}
    # a torso that wears the head's skirt keeps its cloth clear of it (clear_of_skirt); the male body's
    open_torso = part["slot"] == "tors" and not female and not part.get("skirt") and key == part["mesh"] and collar_open(part)
    cloth_only = open_torso and not any(SKIN.search(m) for m in slots if m in groups)
    legs_brought = brought_legs(part) if part["slot"] == "tors" and not female and key == part["mesh"] else None
    bare_torso = part["slot"] == "tors" and not female and not part.get("skirt") and key == part["mesh"] \
        and key.endswith("/sk_haam_hum_b00_tors")

    def unreal_level(index):
        """{group: (pos, nrm, uv, weights, tris)} of one of Zero Company's LODs."""
        if index in cache:
            return cache[index]
        pos, nrm, uv, weights, tris, mats = bzm.native_lod(mesh["lods"][index], hybrid, target, rebind)
        if legs_brought:                        # (the trousers it always brings must not come through it)
            pos = clear_of_legs(pos, legs_brought, hybrid)
        if bare_torso:                          # (its top edge's change of bones spread: join_weights)
            weights = join_weights(pos, weights, hybrid)
        if part.get("skirt") and "neck_01" in [b[0] for b in mesh["bones"]]:
            # set in under the skin: a little where it lies under the head's own neck, SKIRT_INSET from
            # SKIRT_RAMP cm into its own region on
            # ... and not at all at its outer rim, where a torso's own skin meets it edge to edge (the
            # bare torso, vests): set in there, the torso's edge stood off it and a dark line showed
            depth = skirt_depth(mesh, mesh["lods"][index], neck_half)
            rim = rim_distance(mesh["lods"][index], depth)
            # (set in along the mesh's own normals: towards the rim the normals drawn with are the bare
            # torso's nearest vertex's, which at a coarse level's shoulder is somewhere under the arm, and a
            # skirt set in along those went up out of the shoulder as a point)
            own = np.array(nrm, np.float64)
            own /= np.maximum(np.linalg.norm(own, axis=1, keepdims=True), 1e-9)
            # (which of the three levels this one is drawn as: chosen, below)
            coarse = min(chosen.index(index), 2) if index in chosen else 0
            if not female:
                weights, nrm = body_weights(pos, nrm, weights, depth, rim, hybrid, coarse, spread=part["skirt"] == "bare")
            else:
                weights = off_the_arm(weights, depth, hybrid)
            inset = SKIRT_INSET_MIN + ((SKIRT_INSET_F if female else SKIRT_INSET) - SKIRT_INSET_MIN)                 * np.clip(depth / SKIRT_RAMP, 0.0, 1.0)
            # (which of the three levels this one is drawn as: chosen, below)
            coarse = min(chosen.index(index), 2) if index in chosen else 0
            bare = part["skirt"] == "bare"      # (under the bare torso: nothing lies on it, in any level)
            if part["skirt"] != "cloth":        # (under cloth alone the rim meets nothing: set in up to it)
                # ... in the finest level. In the coarser ones the torsos' surfaces cut the corners of
                # the finer ones' (a chord lies inside its arc): the skirt, level with the skin at its rim,
                # came through a tank top and a round neck in patches there. It keeps part of its depth
                # at the rim in the middle level and all of it in the coarsest (SKIRT_RIM_KEEP); its lip
                # goes on under the torso's edge from there
                keep = 0.0 if bare else SKIRT_RIM_KEEP[coarse]
                inset = inset * (keep + (1.0 - keep) * np.clip(rim / SKIRT_RAMP, 0.0, 1.0))
            if not bare:
                inset = np.where(depth > 0, inset * SKIRT_INSET_COARSE[coarse], inset)
            else:
                # Under the bare torso the skirt is the skin itself: not set in at all below the neck's base
                # (only under the head's own neck, and out to nothing within a centimetre below it). Set in
                # 6 mm from 2.5 cm inside its rim, as under cloth, the skin dipped along the torso's edge, and
                # the edge stood over it: a hard line across the chest in any light from the side.
                inset = SKIRT_INSET_MIN * np.clip(1.0 - depth / 1.0, 0.0, 1.0)
            pos = pos - own * inset[:, None]
            if bare and not female:
                pos, weights, nrm = meet_the_torso(pos, weights, nrm, depth, rim, coarse, hybrid)
                # ... and above its rim the change of bones is spread as it is on the torso below it
                weights = join_weights(pos, weights, hybrid, skip=(depth <= 0) | (rim < 0.05))
        if part.get("head_only"):               # the head of a whole-body mesh
            keep = head_vertices(mesh, mesh["lods"][index])[tris].all(axis=1)
            tris, mats = tris[keep], mats[keep]
        elif part["slot"] == "head" and not other_body and "neck_01" in [b[0] for b in mesh["bones"]]:
            # a head's skirt of chest and shoulder skin showed through torsos that sit close on it (the
            # female ones; of the male ones Bespin 002 B, Hawks', the stormtrooper's), whatever the head,
            # worst in a strong tone: a head stops at the neck's base, where the outfits bring their
            # own cloth or skin for open necklines
            # (the skirt is the head's <id>_k: under a torso that leaves the neck's base open)
            depth = skirt_depth(mesh, mesh["lods"][index], neck_half)
            if part.get("skirt"):               # with a band of the neck above it, under the head's own skin:
                # (the two are cut from different LODs; a wider band in the coarser levels, where the
                # head's lower edge and the skirt's upper one left small holes between them)
                band = SKIRT_OVERLAP_COARSE[min(chosen.index(index), 2) if index in chosen else 0]
                keep = (depth > -band)[tris].any(axis=1)
            else:
                keep = (depth <= 0)[tris].all(axis=1)
            tris, mats = tris[keep], mats[keep]
            if part.get("skirt") and part["skirt"] != "bare":
                # (which of the three levels this one is drawn as: chosen, below)
                # (the bare torso's skirt has none: its rim is that torso's edge, corner on corner, in every
                # level, so nothing shows through; and a lip, which keeps its rim vertex's weights, came
                # through the torso's skin beside the edge in a pose: a light band along the join)
                coarse = min(chosen.index(index), 2) if index in chosen else 0
                pos, nrm, uv, weights, tris, mats = skirt_lip(pos, nrm, uv, weights, tris, mats, depth, coarse)
        elif part["slot"] == "head" and other_body and "neck_01" in [b[0] for b in mesh["bones"]]:
            # A head made for another body (Tel'rea's, on the short female body) keeps what it has below the
            # neck's base: her harness and the bottom of her skin, fitted to her body. Moved onto ours they cut
            # through the chest in pieces (dark shards on a bare chest). A material that lies nine tenths or
            # more below the neck's base belongs to that body and is left out (her harness); the head's own
            # skin is cut at the base; anything else (her breathing tube) is kept.
            depth = skirt_depth(mesh, mesh["lods"][index], neck_half)
            below = (depth > 0)[tris].all(axis=1)
            keep = np.ones(len(tris), bool)
            sizes = {m: int((mats == m).sum()) for m in np.unique(mats)}
            largest = max(sizes, key=sizes.get) if sizes else None
            for m in sizes:
                mine = mats == m
                if below[mine].mean() >= 0.9:
                    keep &= ~mine
                elif m == largest or SKIN.search(slots[m] if m < len(slots) else slots[0]):
                    keep &= ~(mine & below)
                else:
                    # ... and of the rest (her tube), the pieces that are wholly below the base and not joined to
                    # anything above it: the tube's end ran into the harness, and alone it hung in the air
                    from scipy.sparse import coo_matrix
                    from scipy.sparse.csgraph import connected_components
                    idx = np.where(mine)[0]
                    _places, welded = np.unique(np.round(pos, 3), axis=0, return_inverse=True)
                    welded = welded.reshape(-1)
                    t = welded[tris[idx]]
                    rows = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
                    cols = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
                    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(welded.max() + 1,) * 2)
                    _count, label = connected_components(graph, directed=False)
                    comp = label[t[:, 0]]
                    above = set(comp[~below[idx]].tolist())
                    keep[idx[~np.isin(comp, list(above))]] = False
            tris, mats = tris[keep], mats[keep]
            if part.get("skirt"):
                tris, mats = tris[:0], mats[:0]
        elif part.get("skirt"):                 # a head not cut (made for another body, cut from one): none
            tris, mats = tris[:0], mats[:0]
        pos, nrm, uv, weights, tris = weld(pos, nrm, uv, weights, tris)
        tris = fix_winding(pos, nrm, tris)
        level = {}
        cleared = None
        if part["slot"] == "tors" and not female and not part.get("skirt") and key == part["mesh"]:
            # (cloth only, every torso: a collar round the neck keeps clear of the head's neck)
            cloth_v = np.zeros(len(pos), bool)
            for m in np.unique(mats):
                material = slots[m] if m < len(slots) else slots[0]
                if material in groups and not OVERLAY.search(material) and not SKIN.search(material):
                    cloth_v[np.unique(tris[mats == m])] = True
            for m in np.unique(mats):
                material = slots[m] if m < len(slots) else slots[0]
                if material in groups and SKIN.search(material):
                    cloth_v[np.unique(tris[mats == m])] = False
            pos = clear_of_neck(pos, cloth_v, hybrid)
        if open_torso:
            # (cloth only: a torso's own skin meets the skirt edge to edge)
            is_cloth = np.zeros(len(pos), bool)
            for m in np.unique(mats):
                material = slots[m] if m < len(slots) else slots[0]
                if material in groups and not OVERLAY.search(material) and not SKIN.search(material):
                    is_cloth[np.unique(tris[mats == m])] = True
            for m in np.unique(mats):
                material = slots[m] if m < len(slots) else slots[0]
                if material in groups and SKIN.search(material):
                    is_cloth[np.unique(tris[mats == m])] = False        # (a vertex both wear stays with the skin)
            cleared, _moved = clear_of_skirt(pos, cloth_only, hybrid)
            pos = np.where(is_cloth[:, None], cleared, pos)
        # a style without a scalp cap (Ponytail Coiled, the Bob and Pixie cuts) covers the scalp with
        # a shell of its strands: lifted only as far as strands, it lost to the skin above the ears
        capless = part["slot"] == "hair" and not any(HAIRCAP.search(s) for s in slots)
        for m in np.unique(mats):
            material = slots[m] if m < len(slots) else slots[0]
            if material in groups and not OVERLAY.search(material):
                # several sections can share one material (a torso and its skirt): keep them all
                mine = tris[mats == m]
                if groups[material] in level:
                    mine = np.vstack([level[groups[material]][4], mine])
                textures = manifest["materials"].get(material, {}).get("textures", {})
                lifted = pos
                if part["slot"] == "hair" or (part["slot"] in HAIRLIKE and HAIRCAP.search(material))                         or (part["slot"] == "head" and re.search(r"hair", material, re.I)):     # (a head's own hair)
                    # (the strands too: on Clone, Flat Top and the spiked cuts they are a shell on the scalp)
                    # a scalp cap lies on the head's skin and lost the depth test to it in patches,
                    # worst on fades, buzzcuts and shaved sides: Zero Company pushes it out ("Normal
                    # Offset", "Camera Offset"); here its vertices move out along their normals
                    lifted = pos + nrm * (CAP_LIFT if HAIRCAP.search(material) or capless else STRAND_LIFT)
                level[groups[material]] = (lifted, nrm, uv, weights, mine)
        cache[index] = level
        return level

    levels = []
    chosen = choose_lods(mesh, BUDGET[part["slot"]], FALLBACK.get(part["slot"]))
    if part.get("skirt") and "neck_01" in [b[0] for b in mesh["bones"]]:
        # the skirt: the finest LOD whose part below the neck's base is within its own budget (the head's
        # LOD is a coarse one, and its faceted skirt showed through torsos built from finer ones)
        below = [int((skirt_depth(mesh, lod, neck_half) > 0).sum()) for lod in mesh["lods"]]
        first = next((i for i, count in enumerate(below) if count <= SKIRT_BUDGET), len(below) - 1)
        chosen = [min(first, chosen[0]), min(max(first + 1, 1), chosen[1]), chosen[2]]
    # A head with hair of its own (Bennic's, Visser's: 40,000 of the mesh's 72,000 vertices are hair cards)
    # fell to Zero Company's coarsest LOD for everything, the budget being the whole mesh's: a face of 300
    # vertices, its teeth standing out under the chin as a grey strip. Its skin, teeth and eyes are chosen
    # by their own share of each LOD, as other heads' whole meshes are; the hair stays the coarser choice.
    face = None
    if part["slot"] == "head" and not part.get("skirt") and any(OWN_HAIR.search(m) for m in slots if m in groups):
        plain = []
        for lod in mesh["lods"]:
            indices, used = np.asarray(lod["indices"]), []
            for m, start, count, *_rest in lod["sections"]:
                if not OWN_HAIR.search(slots[m] if m < len(slots) else slots[0]):
                    used.append(indices[start:start + count * 3])
            plain.append(len(np.unique(np.concatenate(used))) if used else 0)
        last = len(plain) - 1
        first = next((i for i, count in enumerate(plain) if count <= FALLBACK.get("head", BUDGET["head"])), last)
        if first < chosen[0]:
            face = [first, min(max(first + 1, 2), last), last]
    # A torso with skin under its cloth (a tank top, a vest, wraps round bare arms): in Zero Company's coarser
    # LODs the skin can come out over its own cloth (Civilian 001 K: flecks at the shoulders and down the back;
    # Coil 001, 005 and 006: their arm wraps broken into dark triangles; seen with r_lodbias 1 and 2, with or
    # without a head). The coarsest gives way to the middle one where it shows more skin through the cloth
    # than that (and see cloth_lost, below).
    if part["slot"] == "tors" and not part.get("skirt") and len(chosen) == 3:
        skin_groups = {groups[m] for m in slots if m in groups and SKIN.search(m)}
        if skin_groups and len(skin_groups) < len({groups[m] for m in slots if m in groups and not OVERLAY.search(m)}):
            if chosen[2] != chosen[1]:
                coarsest = skin_through_cloth(unreal_level(chosen[2]), skin_groups)
                if coarsest > POKE_ALLOWED and coarsest > skin_through_cloth(unreal_level(chosen[1]), skin_groups):
                    chosen = [chosen[0], chosen[1], chosen[1]]
    # ... and in the coarser levels of any piece with skin and cloth the skin is set in under its own cloth
    tuck = None
    if part["slot"] in ("tors", "arms", "legs", "boot") and not part.get("skirt"):
        skin_groups = {groups[m] for m in slots if m in groups and SKIN.search(m)}
        if skin_groups and len(skin_groups) < len({groups[m] for m in slots if m in groups and not OVERLAY.search(m)}):
            tuck = skin_groups
    # ... and a coarser level that loses more than COVER_LOST of the cloth lying on the skin (straps wound
    # round an arm that break into scattered triangles) is drawn as the level before it
    if tuck:
        for n in (1, 2):
            if n < len(chosen) and chosen[n] != chosen[n - 1]                     and cloth_lost(unreal_level(chosen[0]), unreal_level(chosen[n]), tuck) > COVER_LOST:
                chosen = chosen[:n] + [chosen[n - 1]] * (len(chosen) - n)
                break
    for n, index in enumerate(chosen):
        # Zero Company's coarser LODs drop materials the finer ones have: Double Buns Coiled's scalp
        # cap is only in its two finest (42,000 vertices and more), Ponytail Coiled's hair tie
        # likewise. A material missing here comes from the coarsest LOD that has it.
        level = dict(unreal_level(index))
        if tuck and index != chosen[0]:
            level = tuck_skin(level, tuck)
        if face and face[n] != index:
            finer = unreal_level(face[n])
            for material in slots:
                if material in groups and not OWN_HAIR.search(material) and groups[material] in finer:
                    level[groups[material]] = finer[groups[material]]
        if part.get("skirt"):                   # (a skirt is skin: none of the head's own hair that reaches down there)
            for material in slots:
                if material in groups and OWN_HAIR.search(material):
                    level.pop(groups[material], None)
        have = [{s[0] for s in lod["sections"]} for lod in mesh["lods"]]
        for m in sorted(have[0] - have[index]):
            finer = max(i for i in range(index) if m in have[i])
            material = slots[m] if m < len(slots) else slots[0]
            if material in groups and groups[material] in unreal_level(finer):
                level.setdefault(groups[material], unreal_level(finer)[groups[material]])
        levels.append(level)
    return levels


# ---------------------------------------------------------------- fit

FIT = OUT / "fit.json"
ARM_BONES = re.compile(r"^(upperarm|lowerarm|hand|thumb|index|middle|ring|pinky).*_l$", re.I)
LEG_BONES = re.compile(r"^(thigh|calf|foot|ball).*_l$", re.I)
LIMB = {"tors": ("upperarm_l", "lowerarm_l", "hand_l", ARM_BONES), "arms": ("upperarm_l", "lowerarm_l", "hand_l", ARM_BONES),
        "legs": ("thigh_l", "calf_l", "foot_l", LEG_BONES), "boot": ("thigh_l", "calf_l", "foot_l", LEG_BONES)}
FIT_GAP = 0.04              # a break in a limb's cover narrower than this is none (of the forearm's or the calf's length)
FIT_SLACK = 0.02            # how far a glove's cuff may stay below a sleeve's end and still meet it
HANDS, FEET = 1.4, 1.15     # a torso reaching this far along the forearm has the hands, legs the feet
OPEN_BACK = 0.5             # a helmet covering less of the back of the head than this leaves the hair room
# The head's skirt (chest and shoulder skin below the neck's base, <head>_k.glm): worn under a torso
# that leaves the neck's base open. Built from a finer LOD than the head (its share of that LOD within
# SKIRT_BUDGET vertices) and set in under the skin's surface, by SKIRT_INSET (JK2 units, about 6 mm; at
# 4 mm it stood through a vest's shoulder straps), but not at its outer rim (rim_distance)
# from SKIRT_RAMP cm below the neck's base on, so that it stays under cloth that lies on the body and
# under the bare torso's own skin, and still closes an open collar.
SKIRT_BUDGET, SKIRT_INSET, SKIRT_RAMP = 3000, 0.22, 2.5
SKIRT_INSET_MIN, SKIRT_OVERLAP = 0.05, 1.5  # under the head's own neck: units set in, cm of overlap
RIM_BLEND = 4.0                             # cm from the skirt's outer rim over which it takes the body's weights
SEAM_RAMP = 0.057                           # of the head texture's height: the neck above the skirt ends this far
                                            # above the rim (at 0.934) on the heads whose strip is treated
MIRROR_REACH = 4.0                          # cm from the skirt's rim over which its skin takes the body's own texels,
                                            # mirrored across the rim (rim_mirror)
SEAM_START, SEAM_FULL = 0.15, 0.085         # ... the skin comes to the body's colour from this far above the rim to
                                            # this far above it: on the lower neck, so that the whole strip has the
                                            # body's colour (ending inside the strip, at 0.04, a head's second and
                                            # third race textures, whose strips are paler, left it a lighter bib)
NECK_HALF_F, SKIRT_INSET_F = 5.6, 0.3       # the female body's: its neck is 5.3 wide from 3 cm up, and its outfits,
                                            # fitted to our body bone by bone, lie a little closer on the skirt
NECK_HALF, NECK_RISE = 7.0, 5.0             # cm: the neck's half width at its base; how high the shoulders' slope
                                            # beside it reaches above the base (measured on the heads: 6.7 wide
                                            # from 4 cm up, 8 to 13 below that)
# skirt_lip (JK2 units) per level of detail: a centimetre wide and 2 mm under the surface in the finest; narrower
# and deeper in the middle one; none in the coarsest, whose few large triangles send a lip out of a garment's
# shoulder (the bare torso's skirt, <head>_b, meets its edge corner on corner there and needs none)
SKIRT_LIP, SKIRT_LIP_DROP = (0.4, 0.25, 0.0), (0.07, 0.2, 0.0)
# the skirt in the three levels of detail a part has: how many times deeper it is set in below the neck's
# base, how much of that it keeps at its rim (a torso with skin of its own), and how wide (cm) the band is
# that it laps under the head's own neck (3 cm in the finest level too: the head is cut along whole triangles of a
# coarser LOD than the skirt's, and at 1.5 cm a triangle taken out reached above the band here and there: a black
# speck on the side of the neck, on a feminine head on the male body a patch)
SKIRT_INSET_COARSE, SKIRT_RIM_KEEP, SKIRT_OVERLAP_COARSE = (1.0, 2.0, 4.0), (0.0, 0.5, 1.0), (3.0, 3.0, 5.0)
# join_weights (JK2 units): how far from the bare torso's top edge weights are spread, how wide the bell is that they
# are averaged over; the edge is that mesh's open edge within JOIN_TOP of its top and JOIN_HALF of its middle
JOIN_REACH, JOIN_SIGMA, JOIN_TOP, JOIN_HALF = 3.0, 1.2, 4.0, 8.5
# skin_through_cloth (JK2 units): a skin vertex with cloth this near inside it and none this far outside it stands
# through the cloth; a coarsest level with more than POKE_ALLOWED of them gives way to the level before it
POKE_UNDER, POKE_OVER, POKE_ALLOWED = 0.6, 2.0, 2
COVER_LOST = 0.025                          # cloth_lost: the share a coarser level may lose before the finer one is drawn
# clear_of_legs (JK2 units): a torso's vertices this near the legs piece it brings are looked at, lifted to LEGS_CLEAR
# above it if less than that above or at most LEGS_UNDER below
LEGS_NEAR, LEGS_CLEAR, LEGS_UNDER = 2.5, 0.5, 2.0
# clear_of_neck (JK2 units): the neck is the head's lowest NECK_LOW; collar cloth this near it is lifted to NECK_CLEAR
# above it if less than that above or at most NECK_UNDER below
NECK_LOW, NECK_NEAR, NECK_CLEAR, NECK_UNDER = 6.0, 2.5, 0.4, 1.5
TUCK_DEPTH = 0.08                           # tuck_skin: how far (JK2 units, 2 mm) under the cloth the skin is set
# meet_the_torso: a rim vertex goes at most this far (JK2 units) to the bare torso's top edge; the vertices within
# this many cm of the rim follow it
SNAP_MAX, SNAP_BAND = 2.5, 4.0
# clear_of_skirt (JK2 units; one is 2.6 cm): cloth this near the skirt is looked at, lifted to SKIRT_CLEAR above
# it if it is less than that above or at most SKIRT_UNDER below
SKIRT_NEAR, SKIRT_CLEAR, SKIRT_UNDER = 1.0, 0.25, 0.12
COLLAR_REACH = 9.5          # cm from the neck's axis: a torso's vertices this near are its collar
COLLAR_SLACK = 0.6          # cm a collar may end below the neck's base and still meet the head
_JOINTS = {}                # joints by name, from the meshes that have them: a torso has no hand bone


def _mesh_of(part):
    work = char_dir(f"part_{part['kit']}")
    manifest = zcp_port.load_manifest({"name": f"part_{part['kit']}"})
    stem = next(s for s in manifest["meshes"] if s.lower() == part["mesh"].rsplit("/", 1)[-1])
    return read_mesh(work / "mesh" / f"{stem}.mesh"), manifest["meshes"][stem]["slots"], manifest


def _drawn(mesh, slots, manifest):
    """LOD 0's triangles in the sections the part draws (mesh_levels leaves the others out)."""
    lod = mesh["lods"][0]
    tris = np.asarray(lod["indices"]).reshape(-1, 3)
    keep = [tris[base // 3:base // 3 + count] for mat, base, count, *_rest in lod["sections"]
            if (slots[mat] if mat < len(slots) else slots[0]) in manifest["groups"]
            and not OVERLAY.search(slots[mat] if mat < len(slots) else slots[0])]
    return np.vstack(keep) if keep else tris[:0]


def limb_cover(part):
    """Where along the left arm (torso, arms) or leg (legs, boots) the part's cover ends, counted from
    the far end for gloves and boots (their top edge) and from the body for sleeves and trouser
    legs (their end): -1 shoulder or hip, 0 elbow or knee, 1 wrist or ankle, beyond 1 the hand or
    foot. Unbroken cover only: a strap further on does not count. None without any."""
    from zcp_mesh import section_map_per_vertex
    mesh, slots, manifest = _mesh_of(part)
    names = [b[0].lower() for b in mesh["bones"]]
    pose = bzm.world_pose(mesh["bones"])
    top, mid, end, bones = LIMB[part["slot"]]
    for name in (top, mid, end):
        if name in names:
            _JOINTS.setdefault(name, pose[names.index(name)][:3, 3])
    if not all(n in _JOINTS for n in (top, mid, end)):
        return None
    a, b, c = (pose[names.index(n)][:3, 3] if n in names else _JOINTS[n] for n in (top, mid, end))
    lod = mesh["lods"][0]
    maps = section_map_per_vertex(lod)
    pos = np.asarray(lod["pos"], np.float64)
    on_limb = np.zeros(len(pos), bool)
    for v in range(len(pos)):
        vbones, weights, _wide = lod["infl"][v]
        on_limb[v] = bool(bones.match(names[maps[v][vbones[int(np.argmax(weights))]]]))
    lower, upper = c - b, b - a
    t_lower = (pos - b) @ lower / (lower @ lower)
    t = np.where(t_lower >= 0, t_lower, np.minimum((pos - b) @ upper / (upper @ upper), 0))
    tris = _drawn(mesh, slots, manifest)
    tris = tris[on_limb[tris].all(axis=1)]
    if not len(tris):
        return None
    spans = sorted(zip(t[tris].min(axis=1), t[tris].max(axis=1)))
    if part["slot"] in ("tors", "legs"):                        # from the elbow or knee out
        # (a break at the joint is not a sleeve's end: Pyke 002's trousers are open below the knee, under its robe)
        reach = max((hi for lo, hi in spans if lo <= 0.15), default=None)
        if reach is None:
            return None
        for lo, hi in spans:
            if lo <= reach + FIT_GAP:
                reach = max(reach, hi)
        return round(float(reach), 3)
    reach = None                                                # from the hand or foot in
    for lo, hi in sorted(spans, key=lambda s: -s[1]):
        if reach is None:
            if hi < 0.9:
                return None                                     # nothing at the wrist or ankle
            reach = lo
        elif hi >= reach - FIT_GAP:
            reach = min(reach, lo)
    return round(float(reach), 3)


def _skull():
    """(middle of the skull, forward) from the first human head: where rays to the scalp start."""
    if "skull" not in _JOINTS:
        head = next(p for p in load_catalog() if p["mesh"].endswith("/sk_haam_hum_hm00_head"))
        mesh, _slots, _manifest = _mesh_of(head)
        names = [b[0].lower() for b in mesh["bones"]]
        bone = bzm.world_pose(mesh["bones"])[names.index("head")][:3, 3]
        pos = np.asarray(mesh["lods"][0]["pos"], np.float64)
        skull = pos[pos[:, 2] > bone[2] + 3.0]
        centre = np.array([skull[:, 0].mean(), skull[:, 1].mean(), (skull[:, 2].min() + skull[:, 2].max()) / 2 + 1.0])
        forward = np.array([centre[0] - bone[0], centre[1] - bone[1], 0.0])     # the skull's middle is in front of the neck
        _JOINTS["skull"] = (centre, forward / np.linalg.norm(forward))
    return _JOINTS["skull"]


def _ray_reach(pos, tris, centre, direction):
    """How far from `centre` along `direction` the mesh's furthest surface is (0: none in that direction)."""
    a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    e1, e2, t0 = b - a, c - a, centre - a
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-9
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    u = np.einsum("ij,ij->i", t0, p) * inv
    v = (np.cross(t0, e1) @ direction) * inv
    w = np.einsum("ij,ij->i", e2, np.cross(t0, e1)) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (w > 0)
    return float(w[hit].max()) if hit.any() else 0.0


def helmet_back(part):
    """The share of the back of the head a helmet covers: rays from the skull's middle, backwards
    within 60 degrees to either side, from 10 degrees below level to 40 above, that meet the helmet
    at the scalp or outside it (at least nine tenths as far out as the first human head's own
    surface in that direction). A closed helmet, a hood or a cap: 0.74 to 1; face masks, goggles and
    headbands: 0 to 0.33.

    (Any surface on the ray counted at first: the Slugrat bandanas have a small dome inside the skull,
    which made a headband with nothing over the crown a closed helmet.)"""
    mesh, slots, manifest = _mesh_of(part)
    pos = np.asarray(mesh["lods"][0]["pos"], np.float64)
    tris = _drawn(mesh, slots, manifest)
    if not len(tris):
        return 0.0
    centre, forward = _skull()
    side = np.cross([0, 0, 1.0], forward)
    rays = []
    for elevation in range(-10, 41, 10):
        for azimuth in range(120, 241, 15):
            e, z = np.radians(elevation), np.radians(azimuth)
            rays.append(np.cos(e) * (np.cos(z) * forward + np.sin(z) * side) + np.sin(e) * np.array([0, 0, 1.0]))
    if "scalp" not in _JOINTS:
        head = next(q for q in load_catalog() if q["mesh"].endswith("/sk_haam_hum_hm00_head"))
        hmesh, _slots, _manifest = _mesh_of(head)
        hpos = np.asarray(hmesh["lods"][-1]["pos"], np.float64)            # (its coarsest LOD: 1,800 vertices)
        htris = np.asarray(hmesh["lods"][-1]["indices"]).reshape(-1, 3)
        _JOINTS["scalp"] = [_ray_reach(hpos, htris, centre, d) for d in rays]
    hits = sum(_ray_reach(pos, tris, centre, d) >= 0.9 * scalp > 0 for d, scalp in zip(rays, _JOINTS["scalp"]))
    return round(hits / len(rays), 3)


FIT_VERSION = 2            # (2: helmet_back counts only surface at the scalp or outside it)


def fits(parts):
    """{part id: number}: limb_cover for torsos, arms, legs and boots, helmet_back for helmets. Kept
    in out/parts/fit.json by mesh; measured again only for parts not in it."""
    known = json.loads(FIT.read_text()) if FIT.exists() else {}
    if known.get("version") != FIT_VERSION:
        known = {"version": FIT_VERSION, **{k: v for k, v in known.items() if "_helm" not in k and k != "version"}}
    out, changed = {}, False
    # arms and boots first: their meshes have the hand and foot bones the torsos and legs lack
    for part in sorted(parts, key=lambda p: (p["slot"] not in ("arms", "boot"), p["id"])):
        if part["slot"] not in LIMB and part["slot"] != "helm":
            continue
        if part["mesh"] not in known:
            try:
                known[part["mesh"]] = helmet_back(part) if part["slot"] == "helm" else limb_cover(part)
            except (SystemExit, StopIteration, OSError, KeyError, ValueError) as error:
                print(f"  no fit measured for {part['id']} {part['label']}: {error}")
                known[part["mesh"]] = None
            changed = True
        out[part["id"]] = known[part["mesh"]]
    if changed:
        FIT.write_text(json.dumps(known, indent=0, sort_keys=True))
    return out


def surfaces_glm(part, used, levels, hybrid, owners=None):
    """(GLM bytes, surface names, shaders, LOD records) of a part's groups: surfaces "<id>_<group>_<n>".
    owners: {group: the id of another part whose group it is drawn as} (a female outfit's bare skin)."""
    names, shaders, lods = [], [], [[] for _ in levels]
    for group in used:
        pid = (owners or {}).get(group, part["id"])
        donor = levels[0][group]
        for level in levels[1:]:
            donor = level.setdefault(group, donor)
        per_lod, count = plan_surfaces([lv[group] for lv in levels])
        for k in range(count):
            names.append(f"{pid}_{group}_{k}"[:63])
            shaders.append(f"{DIR}/{pid}_{group}")
            for li, pieces in enumerate(per_lod):
                p, n, u, w, t = levels[li][group]
                lods[li].append(surface_record(p, n, u, w, t[pieces[k]]))
    return patch_glm(write_glm(DIR, names, [0] * len(names), shaders, lods), len(hybrid.names)), names, shaders, lods


def build_female(part, config, hybrid):
    """A part's female-body version (female_versions): <id>_f.glm and <id>_f.skin beside it. Its
    surfaces carry the part's group names, so the part's shaders, images and colour description
    serve both: the meshes use the same materials. Returns its LOD vertex counts."""
    work = char_dir(config["name"])
    manifest = zcp_port.load_manifest(config)
    record = json.loads((OUT / part["id"] / "part.json").read_text())
    levels = mesh_levels({**part, "body": "f"}, part["female"], manifest, work, hybrid)
    # the one material the bodies do not share: their bare skin (MI_HAAF_Hum_B00_Body_0A against
    # MI_HAAM_...): the female skin is drawn as the part's male skin, which takes the tone the same way
    for level in levels:
        for group in [g for g in level if g not in record["groups"]]:
            # (28 female outfits show the "_infected" skin where the male ones show the plain one)
            for male in (group.replace("haaf_", "haam_"), re.sub(r"_infected$", "", group.replace("haaf_", "haam_"))):
                if male in record["groups"] and male not in level:
                    level[male] = level.pop(group)
                    break
    # bare skin where the male part shows none (two outfits): drawn as the bare arms' skin, one body
    # texture for the whole body, which takes the tone; its surfaces carry that part's id
    owners = {}
    bare = next((p for p in load_catalog() if p["mesh"].endswith("/sk_haam_hum_b00_arms")), None)
    bare_groups = json.loads((OUT / bare["id"] / "part.json").read_text())["groups"] if bare else []
    for level in levels:
        for group in [g for g in level if g not in record["groups"]]:
            skin = re.sub(r"_infected$", "", group.replace("haaf_", "haam_"))
            if skin in bare_groups and skin not in level:
                level[skin] = level.pop(group)
                owners[skin] = bare["id"]
    dropped = sorted({g for level in levels for g in level if g not in record["groups"] and g not in owners})
    if any(re.search(r"_(tors|legs|arms|boot|pack|helm)[a-z]?$", g) for g in dropped):
        # its main material is one the male part does not have (Coil 005 and 007 torsos, a Pyke pack):
        # better none than one drawn in part
        for ext in ("glm", "skin"):
            (OUT / part["id"] / f"{part['id']}_f.{ext}").unlink(missing_ok=True)
        raise RuntimeError(f"female version: its own material {dropped}: not built")
    if dropped:
        print(f"  {part['id']} female version: left out (no image in the part) {dropped}")
    used = [g for g in record["groups"] if g in levels[0]] + [g for g in owners if g in levels[0]]
    if not used:
        raise RuntimeError("female version: none of the part's materials")
    blob, names, shaders, lods = surfaces_glm(part, used, levels, hybrid, owners)
    dest = OUT / part["id"]
    (dest / f"{part['id']}_f.glm").write_bytes(blob)
    (dest / f"{part['id']}_f.skin").write_text("".join(f"{n},{s}\n" for n, s in zip(names, shaders)))
    if part["slot"] == "head":
        build_skirts(part, manifest, work, hybrid, record, female=True)
    return [sum(len(r["pos"]) for r in level) for level in lods]


def write_part(part, manifest, work, hybrid, levels):
    """The part's model, skin, images and colour description from its levels; returns its record."""
    groups = manifest["groups"]
    used = [g for g in dict.fromkeys(groups.values()) if g in levels[0]]
    if not used:
        raise RuntimeError("no textured sections")
    glm_blob, names, shaders, lods = surfaces_glm(part, used, levels, hybrid)
    textures = {group: work / "final" / f"{group}.jpg" for group in used}
    dest = OUT / part["id"]
    dest.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    for stale in dest.glob("*"):
        if stale.name != "thumb.jpg":
            stale.unlink()
    import zc_custom
    custom = zc_custom.load_custom()
    # "open": a torso that leaves the neck's base open (collar_open): the head's skirt is worn under it
    kinds, zcm, races = {}, [f"slot {part['slot']}" + (" open" if part["slot"] == "tors" and collar_open(part) else "")], []
    for gi, (group, path) in enumerate(textures.items()):
        stem_name = f"{part['id']}_{gi}"         # by number: group names made paths pass JK2's 63 characters
        size = TEXTURE[part["slot"]]
        defaults, mean = [None] * 4, 0.0
        material = material_of(manifest, group)
        base = re.search(r"_helmbase$", material, re.I)         # the Twi'lek head base: skin, in the hair slot
        # a head's own hair, scalp cap and eyebrows (Bennic's and Visser's hair, five heads' eyebrows) are cards
        # with an opacity mask like the hair slots' pieces: drawn as plain textures they were opaque grey
        # rectangles (a ragged dark band of beard cards under Bennic's chin, slabs for his eyebrows, hair with
        # the scalp cap fighting the skin). Zero Company colours them at run time: here the hair colour
        own_hair = OWN_HAIR.search(material) if part["slot"] == "head" and not base else None
        made = hair_maps(manifest, group, work, size, part["slot"] if not own_hair else "hair" if "hair" in own_hair.group(0).lower() else "brow")             if (part["slot"] in HAIRLIKE or own_hair) and not base else None
        skin = skin_races(manifest, group, work, min(size, 1024), head_rim(part) if part["slot"] == "head" else None,
                          part if part["slot"] == "head" else None) \
            if not made and SKIN.search(material) else []
        if made:
            made[0].save(dest / f"{stem_name}_b.png")
            kinds[group], mean = made[1], made[2]
            defaults[0] = list(HAIR_COLOUR)
        elif part["slot"] == "head" and EYE.search(material):
            kinds[group], mean = "eye", default_iris(manifest, group, custom)   # the engine lays in the iris
        elif skin:
            for race, image, average in skin:
                image.save(dest / f"{stem_name}_s{race}.jpg", quality=90)
                races.append(f"s {gi} {race} " + " ".join(f"{v:.5f}" for v in average))
            kinds[group] = "skin"
        elif SPECIES_SKIN.search(material) or base or part["slot"] == "feat" and not re.search(r"eye|teeth", material, re.I):
            # (Zero Company spells the Devaronian horns' material "Horrns")
            # another species' skin: its own look as it is now is the one "race" a tone scales, as a
            # human race texture is (Zero Company tints these materials with the tone's colour)
            from zcp_textures import to_linear
            image = Image.open(path).convert("RGB")
            if image.size[0] > min(size, 1024):
                image = image.resize((min(size, 1024),) * 2, Image.LANCZOS)
            average = to_linear(np.asarray(image, np.float64) / 255.0).reshape(-1, 3).mean(axis=0)
            if part["slot"] == "head" and material in skirt_materials(part):
                # its skirt's strip meets the bare torso as a human head's does, in every tone
                image = head_strip(part, image, [float(v) for v in average])
            image.save(dest / f"{stem_name}_s0.jpg", quality=90)
            races.append(f"s {gi} 0 " + " ".join(f"{v:.5f}" for v in average))
            # horns take a horn colour the same way ("Skin Coloration" of the horn colour options)
            kinds[group] = "horn" if re.search(r"hor+ns?", material, re.I) else "skin"
        else:
            image = Image.open(path).convert("RGB")
            size = min(image.size[0], size)
            try:
                maps = paint_maps(manifest, group, work, size)
            except (OSError, KeyError, ValueError) as error:
                print(f"  {part['id']} {group}: not paintable ({error})")
                maps = None
            if maps:
                maps[0].save(dest / f"{stem_name}_b.jpg", quality=90)
                maps[1].save(dest / f"{stem_name}_k.png", optimize=True)
                kinds[group], defaults = "paint", maps[2]
            else:
                if image.size[0] != size:
                    image = image.resize((size, size), Image.LANCZOS)
                if part["slot"] == "head" and material in skirt_materials(part):
                    # a character's own head (Hawks, Bennic): no tone touches it; its skirt's strip keeps
                    # its colour (head_strip)
                    image = head_strip(part, image)
                image.save(dest / f"{stem_name}.jpg", quality=88)
                kinds[group] = "plain"
        zcm.append(f"g {kinds[group]} {group} {mean:.5f} "
                   + " ".join("-" if c is None else ",".join(f"{v:.5f}" for v in c) for c in defaults))
    (dest / f"{part['id']}.glm").write_bytes(glm_blob)
    (dest / f"{part['id']}.skin").write_text("".join(f"{n},{s}\n" for n, s in zip(names, shaders)))
    if part["slot"] == "tors" and zcm[0].endswith(" open"):
        zcm[0] = "slot tors" + collar_mark(kinds)
    (dest / f"{part['id']}.ccm").write_text("\n".join(zcm + races) + "\n")
    verts = [sum(len(r["pos"]) for r in level) for level in lods]
    channels = 0
    for line in zcm[1:]:
        if line.split()[1] not in ("paint", "hair", "cap", "soft") or part["slot"] == "head":
            continue                            # (a head's own hair takes the hair colour: no channel of the head's)
        for k, c in enumerate(line.split()[4:8]):
            if c != "-":
                channels |= 1 << k
    record = {"id": part["id"], "surfaces": len(names), "verts": verts, "groups": list(textures), "kinds": kinds,
              "channels": channels}
    (dest / "part.json").write_text(json.dumps(record))
    return record


def tolerant_textures():
    """One texture that cannot be decoded should not cost a whole kit: use flat grey for it."""
    original = zcp_port.decode_texture

    def decode(path):
        try:
            return original(path)
        except (SystemExit, Exception) as error:
            print(f"  {Path(path).name} could not be decoded ({error}); flat grey instead")
            return (np.full((64, 64, 4), (128, 128, 128, 255), np.uint8),
                    {"format": "flat", "width": 64, "height": 64, "virtual": False})
    zcp_port.decode_texture = decode


def kit_config(kit, members):
    """(the port's config for a kit, its meshes): every mesh its parts are made of."""
    meshes = [m for p in members for m in [p["mesh"]] + p.get("extra", []) + ([p["female"]] if p.get("female") else [])]
    return {"name": f"part_{kit}", "meshes": ["/" + m for m in meshes], "max_texture_size": 1024}, meshes


def prepare(kits):
    """These kits' meshes and materials, without their textures. Parts are fitted to pieces of other kits (the
    first human head's neck, the bare torso, the legs a torso brings), so in a first build all of these
    have to be there before the first part is built."""
    for kit, members in sorted(kits.items()):
        config, _meshes = kit_config(kit, members)
        if prepared(kit):
            continue
        try:
            zcp_port.stage_extract(config, textures=False)
            zcp_port.stage_export(config)
            zcp_port.stage_groups(config)
        except (SystemExit, Exception) as error:
            print(f"FAILED kit {kit}: {error}")
            zcp_port.manifest_path(config).unlink(missing_ok=True)


def chosen(args):
    """--only's kits (all without it): {kit: its parts}."""
    kits = {}
    for part in load_catalog():
        if not args.only or part["kit"] in args.only.split(","):
            kits.setdefault(part["kit"], []).append(part)
    return kits


def prepared(kit):
    manifest = zcp_port.manifest_path({"name": f"part_{kit}"})
    return manifest.exists() and "groups" in json.loads(manifest.read_text())


def share_out(command, kits, jobs, word, first=None):
    """A step of a lean build over several processes of this script, a kit at a time (a kit's files are
    its own), <first> alone before the others, then the kits with the most parts first; their output as each
    ends, and "<word> n of m kits".
    Returns {kit: its output, or None if its process stopped}."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    lock, out = Lock(), {}

    def one(kit):
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), command, "--lean", "--worker", "--only", kit],
                                capture_output=True, text=True, encoding="utf-8", errors="replace",
                                stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        with lock:
            print(result.stdout, end="")
            if result.returncode:
                print(f"FAILED kit {kit}: {result.stderr[-1500:]}")
            out[kit] = None if result.returncode else result.stdout
            print(f"{word} {len(out)} of {len(kits)} kits", flush=True)
    if first:
        one(first)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, sorted((k for k in kits if k != first), key=lambda k: (-len(kits[k]), k))))
    return out


def tidy(kit):
    """A built kit's textures away again (its manifest and meshes stay: other kits are fitted to them). The
    whole library's take 55 GB."""
    work = char_dir(f"part_{kit}")
    shutil.rmtree(work / "png", ignore_errors=True)
    for path in (work / "raw").glob("T_*"):
        path.unlink()


def build(args):
    tolerant_textures()
    hybrid = zca_hybrid.load()
    parts = load_catalog()
    slots = set(args.slots.split(",")) if args.slots else set(SLOTS)
    kits = {}
    for part in parts:                                          # a kit's work folder always holds all its meshes
        kits.setdefault(part["kit"], []).append(part)
    only = set(args.only.split(",")) if args.only else None
    ids = set(args.ids.split(",")) if getattr(args, "ids", None) else None      # these parts, built or not
    done = failed = 0
    lean = getattr(args, "lean", False)
    worker = getattr(args, "worker", False)
    if lean and not worker:
        share_out("prepare", {k: v for k, v in kits.items() if not prepared(k)}, max(1, args.jobs), "read")
        # heads take the colour of their neck's rim from the bare torso (body_seam): its textures stay till the end
        bare = next(p["kit"] for p in parts if p["mesh"].endswith("/sk_haam_hum_b00_tors"))
        config, _meshes = kit_config(bare, kits[bare])
        config["temporary"] = True
        zcp_port.fetch_textures(config)
        zcp_port.stage_textures(config)
        # and it goes first: female versions read what its arms were built with (build_female)
        for kit, text in share_out("build", kits, max(1, args.jobs), "building", bare).items():
            end = re.search(r"^(\d+) parts built, (\d+) failed", text or "", re.M)
            done += int(end[1]) if end else 0
            failed += int(end[2]) if end else len(kits[kit])
        tidy(bare)
        kits = {}
    for kit, members in sorted(kits.items()):
        if only and kit not in only:
            continue
        todo = [p for p in members if p["slot"] in slots
                and (args.force or not (OUT / p["id"] / "part.json").exists())]
        if ids is not None:
            todo = [p for p in members if p["id"] in ids and (OUT / p["id"] / "part.json").exists()]
        # and female versions not built yet (a part rebuilt above loses its own: write_part clears the folder)
        female = [p for p in members if p["slot"] in slots and p.get("female") and p["id"] not in EXCLUDE
                  and (p in todo or (args.force and ids is None) or not (OUT / p["id"] / f"{p['id']}_f.glm").exists())]
        if ids is not None:
            female = [p for p in female if p in todo]
        if not todo and not female:
            continue
        config, meshes = kit_config(kit, members)
        config["temporary"] = lean
        try:
            manifest = zcp_port.manifest_path(config)
            have = json.loads(manifest.read_text()) if manifest.exists() else {}
            stems = {s.lower() for s in have.get("meshes", {})}
            if "groups" not in have or any(m.rsplit("/", 1)[-1] not in stems for m in meshes):
                zcp_port.stage_extract(config)
                zcp_port.stage_export(config)
                zcp_port.stage_textures(config)
            elif lean:
                zcp_port.fetch_textures(config)
                zcp_port.stage_textures(config)
        except (SystemExit, Exception) as error:                  # one bad kit must not stop the library
            print(f"FAILED kit {kit}: {error}")
            failed += len(todo)
            continue
        for part in todo:
            try:
                record = build_part(part, config, hybrid)
                print(f"built {part['id']} {part['slot']} {part['label']}: {record['surfaces']} surfaces,"
                      f" LOD verts {record['verts']}")
                done += 1
            except (SystemExit, Exception) as error:
                print(f"FAILED part {part['id']} {part['label']}: {error}")
                failed += 1
        for part in female:
            if not (OUT / part["id"] / "part.json").exists():
                continue
            try:
                verts = build_female(part, config, hybrid)
                print(f"built {part['id']} {part['slot']} {part['label']} (female body): LOD verts {verts}")
                done += 1
            except (SystemExit, Exception) as error:
                print(f"FAILED female version of {part['id']} {part['label']}: {error}")
                failed += 1
        if lean and not any(p["mesh"].endswith("/sk_haam_hum_b00_tors") for p in members):
            tidy(kit)                                          # (the bare torso's: when all are built)
    print(f"{done} parts built, {failed} failed")
    if not lean:                                                # (a lean build's parts are packed with their physics)
        pack(args)


def materials(args):
    """After a change to how material parameters are read (zcp_common.material_params,
    zcp_port.flat_colour): read every kit's materials again, bake those kits' textures, and build
    again the built outfit parts that wear a material the change concerns: one with a tint channel
    switched off (an intensity of zero, once read as garbage), or one without a base colour texture
    that has a colour of its own (glass, a plain colour, a liquid). Then the package."""
    kits = {}
    for part in load_catalog():
        kits.setdefault(part["kit"], []).append(part)
    again = []
    for kit, members in sorted(kits.items()):
        config = {"name": f"part_{kit}", "max_texture_size": 1024}
        if not zcp_port.manifest_path(config).exists():
            continue
        zcp_port.refresh_materials(config)
        manifest = zcp_port.load_manifest(config)
        concerned = set()
        for name, info in manifest["materials"].items():
            off = any(f"Color 0{k}" in info["vectors"] and info["scalars"].get(f"Color 0{k} Intensity", 1.0) == 0 for k in range(1, 5))
            flat = "D" not in info["textures"] and zcp_port.flat_colour(info) != [0.5, 0.5, 0.5]
            if off or flat:
                concerned.add(name)
        groups = {manifest.get("groups", {}).get(m) for m in concerned} - {None}
        mine = [p["id"] for p in members if p["slot"] in COLOUR_SLOTS + ("pack",) and p["id"] not in EXCLUDE
                and (OUT / p["id"] / "part.json").exists()
                and groups & set(json.loads((OUT / p["id"] / "part.json").read_text())["groups"])]
        if mine:
            zcp_port.stage_textures(config)
            again += mine
            print(f"{kit}: {sorted(m for m in concerned if manifest.get('groups', {}).get(m) in groups)} -> parts {mine}")
    print(f"{len(again)} parts to build again")
    if again:
        args.ids, args.force = ",".join(again), True
        build(args)
    else:
        pack(args)


def _decode_again(job):
    """(stem, share of texels that differ) for one cached texture decoded again; the cache is replaced
    if any does."""
    raw, png = job
    from PIL import Image
    import zcp_textures
    try:
        image, _info = zcp_textures.decode_texture(Path(raw))
    except (SystemExit, Exception):
        return Path(png).stem, 0.0
    old = np.asarray(Image.open(png).convert("RGBA"))
    if old.shape != image.shape:
        return Path(png).stem, 0.0
    differ = float((np.abs(old.astype(np.int16) - image.astype(np.int16)).max(-1) > 2).mean())
    if differ > 0:
        Image.fromarray(image, "RGBA").save(png)
    return Path(png).stem, differ


def textures(args):
    """After a change to how textures are decoded (zcp_textures): decode every cached texture of every
    kit again, and where the result differs keep it, bake that kit's textures and build again the
    built parts that wear a material with such a texture. Then the package. --only: these kits.
    Prints the textures that changed, by how much."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    kits = {}
    for part in load_catalog():
        kits.setdefault(part["kit"], []).append(part)
    only = set(args.only.split(",")) if args.only else None
    jobs, owner = [], {}
    for kit in sorted(kits):
        if only and kit not in only:
            continue
        work = char_dir(f"part_{kit}")
        for png in sorted((work / "png").glob("*.png")):
            raw = work / "raw" / f"{png.stem}.uasset"
            if raw.exists() and raw.with_suffix(".ubulk").exists():
                jobs.append((str(raw), str(png)))
                owner[str(png)] = kit
    print(f"{len(jobs)} cached textures of {len(set(owner.values()))} kits to decode again", flush=True)
    changed = {}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("ZC_JOBS", "6"))) as pool:
        for (raw, png), (stem, differ) in zip(jobs, pool.map(_decode_again, jobs, chunksize=4)):
            if differ > 0:
                changed.setdefault(owner[png], {})[stem] = differ
    again = []
    for kit, stems in sorted(changed.items()):
        config = {"name": f"part_{kit}", "max_texture_size": 1024}
        if not zcp_port.manifest_path(config).exists():
            continue
        manifest = zcp_port.load_manifest(config)
        concerned = {name for name, info in manifest["materials"].items() if set(info["textures"].values()) & set(stems)}
        groups = {manifest.get("groups", {}).get(m) for m in concerned} - {None}
        mine = [p["id"] for p in kits[kit] if p["id"] not in EXCLUDE and (OUT / p["id"] / "part.json").exists()
                and groups & set(json.loads((OUT / p["id"] / "part.json").read_text())["groups"])]
        print(f"{kit}: " + ", ".join(f"{s} {d:.2%}" for s, d in sorted(stems.items(), key=lambda kv: -kv[1])) + f" -> parts {mine}",
              flush=True)
        if mine:
            zcp_port.stage_textures(config)
            again += mine
    # heads, hair, eyebrows and facial hair read their textures themselves, without the cache: all of them again
    direct = [p["id"] for members in kits.values() for p in members if p["slot"] in ("head",) + HAIRLIKE
              and p["id"] not in EXCLUDE and (OUT / p["id"] / "part.json").exists() and (not only or p["kit"] in only)]
    again = sorted(set(again) | set(direct))
    print(f"{sum(len(v) for v in changed.values())} textures changed in {len(changed)} kits; {len(again)} parts to build again "
          f"({len(direct)} of them heads and hair, which decode their own)", flush=True)
    if again:
        args.ids, args.force, args.only = ",".join(again), True, None
        build(args)
    else:
        pack(args)


def recut_head(part, manifest, work, hybrid, record):
    """A built head's model again (where it is cut from its skirt changed), its images as they are."""
    levels = [{}, {}, {}]
    for key in [part["mesh"]] + part.get("extra", []):
        for li, level in enumerate(mesh_levels(part, key, manifest, work, hybrid)):
            for group, value in level.items():
                levels[li].setdefault(group, value)
    used = [g for g in record["groups"] if g in levels[0]]
    blob, names, shaders, lods = surfaces_glm(part, used, levels, hybrid)
    dest = OUT / part["id"]
    (dest / f"{part['id']}.glm").write_bytes(blob)
    (dest / f"{part['id']}.skin").write_text("".join(f"{n},{s}\n" for n, s in zip(names, shaders)))
    record["surfaces"], record["verts"] = len(names), [sum(len(r["pos"]) for r in level) for level in lods]
    (dest / "part.json").write_text(json.dumps(record))


def skins(args):
    """Every built part's skin images and their averages again (skin_races), without building the part:
    after a change to how skin is baked. Then the package."""
    count = 0
    for part in load_catalog():
        folder = OUT / part["id"]
        if not (folder / "part.json").exists() or part["id"] in EXCLUDE:
            continue
        record = json.loads((folder / "part.json").read_text())
        mine = [(gi, g) for gi, g in enumerate(record["groups"]) if record.get("kinds", {}).get(g) == "skin"]
        if not mine:
            continue
        config = {"name": f"part_{part['kit']}"}
        try:
            manifest, work = zcp_port.load_manifest(config), char_dir(config["name"])
            lines = (folder / f"{part['id']}.ccm").read_text().split("\n")
            for gi, group in mine:
                if not SKIN.search(material_of(manifest, group)):
                    continue                    # another species' skin: one image, as it is
                races = skin_races(manifest, group, work, min(TEXTURE[part["slot"]], 1024),
                                   head_rim(part) if part["slot"] == "head" else None,
                                   part if part["slot"] == "head" else None)
                if not races:
                    continue
                lines = [line for line in lines if not line.startswith(f"s {gi} ")]
                while lines and not lines[-1]:
                    lines.pop()
                for race, image, average in races:
                    image.save(folder / f"{part['id']}_{gi}_s{race}.jpg", quality=90)
                    lines.append(f"s {gi} {race} " + " ".join(f"{v:.5f}" for v in average))
                count += 1
            (folder / f"{part['id']}.ccm").write_text("\n".join(lines) + "\n")
        except (SystemExit, Exception) as error:
            print(f"FAILED {part['id']} {part['label']}: {error}")
    print(f"{count} skin materials baked again")
    pack(args)


def skirts(args):
    """Every built head again where it is cut from its skirt, its skirt (and the female body's head
    and skirt), and every built torso's "open" mark (collar_open), without baking any image again;
    then the package."""
    hybrid = zca_hybrid.load()
    heads = opened = 0
    for part in load_catalog():
        folder = OUT / part["id"]
        if not (folder / "part.json").exists() or part["id"] in EXCLUDE:
            continue
        try:
            if part["slot"] == "head":
                config = {"name": f"part_{part['kit']}"}
                manifest, work = zcp_port.load_manifest(config), char_dir(config["name"])
                record = json.loads((folder / "part.json").read_text())
                recut_head(part, manifest, work, hybrid, record)
                build_skirts(part, manifest, work, hybrid, record)
                if part.get("female") and (folder / f"{part['id']}_f.glm").exists():
                    build_female(part, config, hybrid)             # its head and its skirt
                heads += (folder / f"{part['id']}_k.glm").exists()
            elif part["slot"] == "tors":
                zcm = folder / f"{part['id']}.ccm"
                lines = zcm.read_text().split("\n")
                kinds = json.loads((folder / "part.json").read_text()).get("kinds", {})
                lines[0] = "slot tors" + (collar_mark(kinds) if collar_open(part) else "")
                zcm.write_text("\n".join(lines))
                opened += lines[0].endswith("open")
        except (SystemExit, Exception) as error:
            print(f"FAILED {part['id']} {part['label']}: {error}")
    print(f"{heads} heads with a skirt, {opened} torsos that wear it")
    pack(args)


def join_glms(blobs):
    """Join part GLMs into one model: the same steps as the engine's CC_BuildModel (char_composite.cpp).

    Every part is skinned to the same skeleton, so joining is listing all surfaces under the first
    one as root and renumbering them; vertices, weights and bone references are copied untouched.
    Used by the tests and by `export`, which writes a created character as an ordinary model."""
    surfaces, lod_count = [], 8
    for blob in blobs:
        num_lods, ofs_lods, num = struct.unpack_from("<iii", blob, 144)
        lod_count = min(lod_count, num_lods)
        first = len(surfaces)
        for i in range(num):
            at = 164 + struct.unpack_from("<i", blob, 164 + i * 4)[0]
            surfaces.append({"info": blob[at:at + 132], "lods": []})
        lod = ofs_lods
        for _ in range(num_lods):
            for i in range(num):
                at = lod + 4 + struct.unpack_from("<i", blob, lod + 4 + i * 4)[0]
                surfaces[first + i]["lods"].append(blob[at:at + struct.unpack_from("<i", blob, at + 36)[0]])
            lod += struct.unpack_from("<i", blob, lod)[0]
    num = len(surfaces)
    out = bytearray(blobs[0][:164]) + bytearray(num * 4)
    for i, surf in enumerate(surfaces):
        struct.pack_into("<i", out, 164 + i * 4, len(out) - 164)
        out += surf["info"] + struct.pack("<iii", 0, 0 if i else -1, 0 if i else num - 1)
        if not i:
            out += struct.pack(f"<{num - 1}i", *range(1, num))
    ofs_lods = len(out)
    for level in range(lod_count):
        lod = len(out)
        out += bytearray(4 + num * 4)
        for i, surf in enumerate(surfaces):
            at = len(out)
            struct.pack_into("<i", out, lod + 4 + i * 4, at - (lod + 4))
            out += surf["lods"][level]
            struct.pack_into("<ii", out, at + 4, i, -at)
        struct.pack_into("<i", out, lod, len(out) - lod)
    struct.pack_into("<iiiii", out, 144, lod_count, ofs_lods, num, 164 + num * 4, len(out))
    return bytes(out)


def export(args):
    """Write a created character as an ordinary player model pk3 (for engines without the join)."""
    hybrid = zca_hybrid.load()
    code = args.code[3:] if args.code.startswith("cc_") else args.code
    ids = [code[i:i + 2] for i in range(0, len(code) - len(code) % 2, 2)]
    ids = [i for i in ids if i != "00"]
    name = args.name or f"zc_{''.join(ids)}"[:24]
    model_dir = f"models/players/{name}"
    blobs, skin = [tags_glm(hybrid)[0]], []
    for part in ids:
        folder = OUT / part
        if not (folder / f"{part}.glm").exists():
            raise SystemExit(f"part {part} is not built")
        blobs.append((folder / f"{part}.glm").read_bytes())
        skin.append((folder / f"{part}.skin").read_text())
    pk3 = OUT / f"zcm_{name}.pk3"
    with zipfile.ZipFile(pk3, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{model_dir}/model.glm", join_glms(blobs))
        for kind in ("default", "red", "blue"):
            z.writestr(f"{model_dir}/model_{kind}.skin", "".join(skin))
            z.writestr(f"{model_dir}/icon_{kind}.jpg", icon(kind))
    print(f"wrote {pk3}: the parts' textures and shaders still come from {PK3_NAME}")


def tags_glm(hybrid):
    """The bolt tags as their own part, so every joined model starts with the same root surface."""
    tags, extra = bzm.hybrid_tags(hybrid, "stormtrooper")
    names = [name for name, _rec in tags]
    lods = [[rec for _name, rec in tags] for _ in range(3)]
    blob = write_glm(DIR, names, [1] * len(names), ["[nomaterial]"] * len(names), lods)
    return patch_glm(blob, len(hybrid.names)), extra


def icon(skin):
    """The scoreboard portrait of a created character: a plain badge in the team colour."""
    import io
    from PIL import Image, ImageDraw
    colour = {"default": (70, 110, 150), "red": (150, 60, 50), "blue": (50, 80, 160)}[skin]
    image = Image.new("RGB", (128, 128), (12, 18, 26))
    draw = ImageDraw.Draw(image)
    draw.rectangle((4, 4, 123, 123), outline=colour, width=3)
    draw.ellipse((44, 22, 84, 62), fill=colour)                 # head and shoulders
    draw.pieslice((20, 66, 108, 154), 180, 360, fill=colour)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=90)
    return out.getvalue()


def thumbnail(part, paks, dest):
    """Zero Company's own thumbnail for the part, as a 128 px JPEG."""
    from PIL import Image
    from zcp_textures import decode_texture
    raw = OUT / "_thumbs"
    raw.mkdir(parents=True, exist_ok=True)
    image, _info = decode_texture(paks.extract("/" + part["thumb"], raw))
    Image.fromarray(image, "RGBA").convert("RGB").resize((128, 128)).save(dest, quality=88)


def pack(args):
    hybrid = zca_hybrid.load()
    import zc_custom
    parts = [p for p in load_catalog() if (OUT / p["id"] / "part.json").exists() and p["id"] not in EXCLUDE]
    OUT.mkdir(parents=True, exist_ok=True)
    custom = zc_custom.load_custom()
    fit = fits(parts)
    rules = measured_rules(zc_custom.rules(custom, parts), fit, parts)
    paks = None
    listing, shader = [], []
    pk3 = OUT / PK3_NAME
    with zipfile.ZipFile(pk3, "w", zipfile.ZIP_DEFLATED) as z:
        blob, extra = tags_glm(hybrid)
        z.writestr(f"{DIR}/tags.glm", blob)
        for name, data in extra.items():
            z.writestr(f"{DIR}/{name}", data)
        # a feminine character's voice (char_composite.cpp): Jan's, the female player sounds; "f" its gender
        z.writestr(f"{DIR}/sounds_f.cfg", "chars/jan/misc\r\nf")
        for skin in ("default", "red", "blue"):                 # every created character shares one portrait
            z.writestr(f"{DIR}/icon_{skin}.jpg", icon(skin))
        for part in parts:
            folder = OUT / part["id"]
            record = json.loads((folder / "part.json").read_text())
            for path in sorted(folder.iterdir()):
                if path.name not in ("part.json", "thumb.jpg"):
                    z.write(path, f"{DIR}/{path.name}", zipfile.ZIP_STORED if path.suffix == ".jpg" else None)
            for gi, group in enumerate(record["groups"]):
                name = f"{DIR}/{part['id']}_{group}"
                kind = record.get("kinds", {}).get(group, "plain")
                if kind == "plain":
                    image, stage = f"{DIR}/{part['id']}_{gi}", ""
                else:                                           # mixed by the engine (tr_charcolors.cpp) in the part's own colours
                    image = f"cc/{part['id']}{BASE36[gi]}_{'-' * 2 * KEYS}"
                    stage = {"hair": "\t\talphaFunc GE128\n\t\tdepthWrite\n",            # cards: both sides, cut out
                             "cap": "\t\tblendFunc GL_SRC_ALPHA GL_ONE_MINUS_SRC_ALPHA\n",  # scalp: soft edge
                             "soft": "\t\tblendFunc GL_SRC_ALPHA GL_ONE_MINUS_SRC_ALPHA\n",  # brows, beards: blended
                             }.get(kind, "")
                # as the engine's own (tr_charcolors.cpp): strands cut out where dense, then their thin rest
                # blended; the cap drawn in front of the skin it lies on
                second = (f"\t{{\n\t\tmap {image}\n\t\tblendFunc GL_SRC_ALPHA GL_ONE_MINUS_SRC_ALPHA\n"
                          f"\t\trgbGen lightingDiffuse\n\t}}\n") if kind == "hair" else ""
                shader.append(f"{name}\n{{\n" + ("\tcull disable\n" if kind in ("hair", "cap", "soft") else "")
                              + ("\tpolygonOffset\n" if kind == "cap" else "")
                              + f"\t{{\n\t\tmap {image}\n{stage}\t\trgbGen lightingDiffuse\n\t}}\n{second}}}\n")
            thumb = folder / "thumb.jpg"
            if part.get("thumb") and not thumb.exists():
                paks = paks or Paks()
                try:
                    thumbnail(part, paks, thumb)
                except (SystemExit, Exception) as error:
                    print(f"no thumbnail for {part['id']}: {error}")
            if thumb.exists():
                z.write(thumb, f"{DIR}/thumb_{part['id']}.jpg", zipfile.ZIP_STORED)
            channels = record.get("channels", 0) & ~sum(1 << k for k in rules["off"].get(part["id"], ()))
            # marks: "f" the part has a female-body version (<id>_f.glm), "o" a torso without a neck of
            # its own (the head's skirt <head>_k.glm is worn under it; "c" with it: the torso has no skin of
            # its own and wears <head>_c.glm; "b" with it: skin alone, <head>_b.glm), "l" a long torso, "g" a hairstyle
            # that leaves the forehead no room for goggles, "k" headwear that keeps the hair, "x" not
            # listed: worn only with the piece that brings it or as a variant (ccrules.txt); else "-".
            # Then the fit in hundredths (limb_cover: a sleeve's or trouser leg's end, a glove's or
            # boot's top edge), "-" without: gloves are offered whose top edge a sleeve's end reaches
            marks = ("f" if (folder / (part["id"] + "_f.glm")).exists() else "") \
                + ("o" if (folder / f"{part['id']}.ccm").read_text().startswith("slot tors open") else "") \
                + ("c" if (folder / f"{part['id']}.ccm").read_text().startswith("slot tors open cloth") else "") \
                + ("b" if (folder / f"{part['id']}.ccm").read_text().startswith("slot tors open bare") else "") \
                + ("l" if part["id"] in rules["long"] else "") + ("g" if part["id"] in rules["nogoggles"] else "") \
                + ("k" if part["id"] in rules["open"] else "") + ("" if part["id"] in rules["pick"] else "x")
            reach = fit.get(part["id"]) if part["slot"] in LIMB else None
            listing.append(f"{part['id']} {part['slot']} {'+'.join(part['covers'])} {int(thumb.exists())}"
                           f" \"{part['label']}\" {channels} {part.get('head', '00')} {marks or '-'}"
                           f" {'-' if reach is None else round(reach * 100)}")
        z.writestr("shaders/ccparts.shader", "\n".join(shader))
        z.writestr("ui/ccparts.txt", "\n".join(listing) + "\n")
        z.writestr("ui/ccpalette.txt", palette_text(custom))
        z.writestr(f"{DIR}/defaults.cfg", defaults_text())
        for name, data in eye_images(custom).items():
            z.writestr(name, data)
        for name, data in mark_images(custom).items():
            z.writestr(name, data)
        for name, data in cosmetic_images(custom).items():
            z.writestr(name, data)
        z.writestr("ui/ccrules.txt", rules_text(rules, {p["id"] for p in parts}))
        z.writestr("ui/ccspecies.txt", species_text(custom, parts))
    by_slot = {s: sum(p["slot"] == s for p in parts) for s in SLOTS}
    print(f"packed {len(parts)} parts {by_slot} -> {pk3} ({pk3.stat().st_size / 1e6:.1f} MB)")
    if args.install:
        dest = jk2paths.GAMEDATA / args.fs_game / PK3_NAME
        shutil.copy2(pk3, dest)
        print("installed", dest)


# What a new character wears (the first human head, short hair, natural eyebrows, Hawks' outfit) and
# the head whose skirt of chest skin a head without one of its own wears (Human 00). The engine has
# no part's id built in: the menu and the join read models/players/_ccparts/defaults.cfg.
DEFAULT_WEAR = {"head": "av", "hair": "ec", "tors": "co", "arms": "cl", "legs": "cn", "boot": "cm", "brow": "Natural 01"}
SKIRT_HEAD = "av"


def defaults_text():
    lines = ["// what a new character wears, per slot: a part's id, or a style's name (eyebrows, facial hair)"]
    lines += [f'wear {slot} "{what}"' for slot, what in DEFAULT_WEAR.items()]
    lines += ["// the head whose skirt of chest skin a head without one of its own wears", f"skirt {SKIRT_HEAD}"]
    return "\n".join(lines) + "\n"


def palette_text(custom):
    """ui/ccpalette.txt: per line the palette ("o" outfit, "h" hair, "s" skin tones, "e" eye colours:
    its iris is iris_<index>), the index the colour codes use, linear RGB, the family (a column of
    the creator's grid) and the name; skin tones then the skin set (race texture) they tint (the 18
    human tones are six races times three shades), eye colours the iris's radius (iris_radius; the
    human one where it has none of its own). The engine has neither number built in."""
    lines = []
    for which, key in (("o", "outfit_palette"), ("h", "hair_palette"), ("s", "skin_palette"), ("e", "eye_palette"),
                       ("k", "detail_palette"), ("u", "makeup_palette")):   # k: horn, marking and tattoo colours
        for i, c in enumerate(custom.get(key, [])):
            lines.append(f"{which} {i} {c['rgb'][0]:.5f} {c['rgb'][1]:.5f} {c['rgb'][2]:.5f}"
                         f" \"{c['family']}\" \"{c['label']}\"" + (f" {c.get('race', i // 3)}" if which == "s" else "")
                         + (f" {iris_radius(c) or IRIS_RADIUS:.4f}" if which == "e" else ""))
    return "\n".join(lines) + "\n"


# A named character's head keeps its own hair: Zero Company offers it no hairstyle but its own
# (Bennic's, Visser's and Palpatine's heads have their hair modelled in). Head kit: hair kits.
NAMED_HAIR = {"hawks": ("hawks",), "femhawks": ("femhawks",), "trick_ct7284": ("trick", "rex", "clone")}


def species_text(custom, parts):
    """ui/ccspecies.txt, what each species may wear (zc_custom.read_species):
        g <group> <part ids>                          a list of parts, named once
        s <species> "<name>" "<title of its own part>" <flags>   b eyebrows, f facial hair,
                                                      n its own part can be none, t needs a skin tone
        d <species> <skin tone>                       the tone a new character of it starts with
        h <species> <head id> <hair group> <feature group> <head flags>   per head ("-": none); head
                                                      flags: b eyebrows, f facial hair, t skin tone and
                                                      makeup, e eye colour; w a feminine face, m a
                                                      masculine one (the creator's gender picks)
        t <species> <skin tone indices>               e <species> <eye colour indices>
        n <species> <horn colours>                    m <species> <helmet group>
        p <species> <h|f> "<title>" <patterns>        q <species> <h|f> <their colours>
                                                      (detail palette; h the head, f its own part)
    A head can be in several species (the human heads in Mirialan, Togruta, Twi'lek, Zabrak)."""
    by_mesh = {p["mesh"]: p for p in parts}
    groups, lines = {}, []
    # what a head takes: b eyebrows, f facial hair (meshes made for it), t a skin tone and makeup (its skin
    # is a race material), e an eye colour (its eyes are an eye group). Bennic's, Visser's and Palpatine's
    # heads have none of the first three; Ovissian 01's eyes are part of its head texture.
    head_flags = {}
    for p in parts:
        if p["slot"] == "head":
            record = OUT / p["id"] / "part.json"
            kinds = set(p["kinds"].values()) if "kinds" in p else \
                set(json.loads(record.read_text()).get("kinds", {}).values()) if record.exists() else set()
            head_flags[p["id"]] = "".join(f for f, have in (
                ("b", any(q["slot"] == "brow" and q.get("head") == p["id"] for q in parts)),
                ("f", any(q["slot"] == "beard" and q.get("head") == p["id"] for q in parts)),
                ("t", "skin" in kinds), ("e", "eye" in kinds)) if have) or "-"

    def group(ids):
        ids = tuple(dict.fromkeys(i for i in ids if i))
        if not ids:
            return "-"
        if ids not in groups:
            groups[ids] = f"g{len(groups)}"
        return groups[ids]

    for sp in custom.get("species", []):
        heads = []
        for h in sp["heads"]:
            part = by_mesh.get(h["mesh"])
            if part and part["slot"] == "head" and part["id"] not in [x[0]["id"] for x in heads]:
                heads.append((part, h))
        if not heads:
            continue
        # species whose look is their tone on a human head need one (else they read as human)
        # r: its hair slot is never empty (the Twi'lek head base); c: makeup, freckles, scars (human heads)
        # (and every species whose face appearance names a tone: its body would otherwise stay human)
        flags = ("b" if sp["brow"] else "") + ("f" if sp["beard"] else "") + ("n" if sp["feature_none"] else "") \
            + ("t" if sp["key"] in ("mirialan", "togruta", "twilek", "zabrak", "umbaran")
               or sp.get("default_tone") is not None else "") \
            + ("r" if any(h.get("base") for h in sp["hair"]) else "") + ("c" if sp.get("cosmetics") else "")
        lines.append(f"s {sp['key']} \"{sp['label']}\" \"{sp['feature'] or '-'}\" {flags or '-'}")
        if sp.get("default_tone") is not None:
            lines.append(f"d {sp['key']} {sp['default_tone']}")
        for part, h in heads:
            if h.get("named"):
                kits = NAMED_HAIR.get(part["kit"], ())
                hair = [p["id"] for p in parts if p["slot"] == "hair" and p["kit"] in kits]
            else:
                hair = [by_mesh[x["mesh"]]["id"] for x in sp["hair"] if x["mesh"] in by_mesh
                        and (not x["gender"] or x["gender"] == h["gender"])]
            feats = [by_mesh[f["meshes"][0]]["id"] for f in sp["features"] if f["meshes"][0] in by_mesh
                     and (not f["gender"] or not h["gender"] or f["gender"] == h["gender"])]
            # w a feminine face, m a masculine one (neither: either gender wears it)
            flags = head_flags.get(part["id"], "-").strip("-") + {"f": "w", "m": "m"}.get(h.get("face", ""), "")
            lines.append(f"h {sp['key']} {part['id']} {group(hair)} {group(feats)} {flags or '-'}")
        lines.append(f"t {sp['key']} " + " ".join(str(t) for t in sp["tones"]))
        lines.append(f"e {sp['key']} " + " ".join(str(e) for e in sp["eyes"]))
        if sp.get("horn_colours"):
            lines.append(f"n {sp['key']} " + " ".join(str(c) for c in sp["horn_colours"]))
        if sp.get("helmets"):                   # Togruta and Twi'lek wear only theirs; no one else does
            lines.append(f"m {sp['key']} {group([by_mesh[h]['id'] for h in sp['helmets'] if h in by_mesh])}")
        for layer, entry in sorted(sp.get("patterns", {}).items()):
            # a pattern drawn for one own part only (a Togruta's lekku): <pattern>@<part id>
            patterns = [str(p["index"]) + (f"@{by_mesh[p['mesh']]['id']}" if p.get("mesh") in by_mesh else "")
                        for p in entry["patterns"]]
            lines.append(f"p {sp['key']} {layer} \"{entry['title']}\" " + " ".join(patterns))
            lines.append(f"q {sp['key']} {layer} " + " ".join(str(c) for c in entry["colours"]))
    # x <layer> <count>: how many options each cosmetic layer has (the same for every species with "c")
    lines += [f"x {layer} {len(options)}" for layer, options in custom.get("cosmetics", {}).items()]
    return "\n".join([f"g {name} {' '.join(ids)}" for ids, name in groups.items()] + lines) + "\n"


def measured_rules(rules, fit, parts):
    """What the meshes add to Zero Company's rules (zc_custom.rules), for pieces its creator does not
    offer and so has no rule for: a torso whose mesh has the hands closes the arms, legs with the feet
    close the boots (where the kit has no arms or boots of its own to wear over them); and a helmet
    whose option leaves the hair in place keeps it only if it leaves the back of the head bare (Zero
    Company's own characters wear the closed ones over short hair: helmet_back)."""
    kits = {}
    for p in parts:
        kits.setdefault(p["kit"], set()).add(p["slot"])
    for p in parts:
        reach = fit.get(p["id"])
        for slot, over, least in (("tors", "arms", HANDS), ("legs", "boot", FEET)):
            if p["slot"] == slot and reach is not None and reach >= least and over not in kits[p["kit"]] \
                    and over not in rules["lock"].get(p["id"], {}):
                rules["lock"].setdefault(p["id"], {})[over] = "00"
    # ... and a piece of Zero Company's own characters that leaves it bare keeps the hair whatever its
    # option says: Slg001 A is the bandana Slg002 C with the hair slot taken over (its character's bald
    # head), the same mesh but for its colours
    rules["open"] = {p["id"] for p in parts if p["slot"] == "helm" and fit.get(p["id"]) is not None
                     and fit[p["id"]] < OPEN_BACK and (p["id"] in rules["open"] or p["id"] in rules["authored"])}
    for part in rules["open"]:
        rules["lock"].get(part, {}).pop("hair", None)
    return rules


def rules_text(rules, built):
    """ui/ccrules.txt (zc_custom.rules):
        <id> <slot> <id or 00>          a part takes a slot over: it then wears that part (00: nothing)
                                        and cannot be changed while this part is worn
        <id> if <id worn instead> <condition> ...
                                        the part is worn as another mesh while every condition holds:
                                        long (a long torso is worn), nogoggles (the hairstyle leaves the
                                        forehead no room), sp=<species>|<species> (one of these species)"""
    lines = []
    for part, lock in sorted(rules["lock"].items()):
        for slot, other in sorted(lock.items()):
            if part in built and slot in SLOTS and (other == "00" or other in built):
                lines.append(f"{part} {slot} {other}")
    for part, atoms, other in rules["variant"]:
        if part in built and other in built:
            lines.append(f"{part} if {other} " + " ".join(atoms))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("catalog", "prepare", "build", "pack", "export", "skirts", "materials", "skins", "textures"))
    ap.add_argument("code", nargs="?", help="export: a created character's code (cc_...)")
    ap.add_argument("--name", help="export: model folder name")
    ap.add_argument("--only", help="comma separated kit folder names")
    ap.add_argument("--ids", help="build: comma separated part ids to build again")
    ap.add_argument("--slots", help="comma separated slots")
    ap.add_argument("--force", action="store_true", help="rebuild parts that are already built")
    ap.add_argument("--lean", action="store_true", help="build: a first build from the game alone that keeps no "
                                                        "textures it is done with (tools/builder)")
    ap.add_argument("--jobs", type=int, default=3, help="build --lean: how many kits at a time")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--fs-game", default="zcmv")
    args = ap.parse_args()
    {"catalog": lambda: catalog(), "prepare": lambda: prepare(chosen(args)), "build": lambda: build(args), "pack": lambda: pack(args),
     "export": lambda: export(args), "skirts": lambda: skirts(args), "materials": lambda: materials(args),
     "skins": lambda: skins(args), "textures": lambda: textures(args)}[args.command]()


if __name__ == "__main__":
    main()
