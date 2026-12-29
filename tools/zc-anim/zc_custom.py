"""Zero Company's character-creator definitions: palettes, outfit rules, eyebrows and facial hair.

    python tools/zc-anim/zc_custom.py            # read them from the install into out/parts/custom.json

Zero Company's creator is driven by customization definitions (cpd_h_*), cooked data assets with
unversioned properties. What is used here, read without type mappings:

- names: every asset's name table lists the tags, meshes and materials it refers to, so the meshes
  of an option (SK_HAAM_* for the male-average body), its slot tags and its colour are found there;
- CustomizationPartFragment_MaterialColor: one FLinearColor after the 2-byte unversioned header
  (outfit palette cpd_h_outfit_color_<family>_<n>, hair palette cpd_h_human_hair_color*);
- CustomizationFragmentOverrideSlots: three FGameplayTagContainers (count, then name index and
  number per tag) after an unversioned header whose low 7 bits are the number of properties
  skipped. Property 0 is the slots the option takes over (an outfit piece that brings its own arms
  or boots, a helmet that hides the hair), 1 the rows its menu hides, 2 the colour channels it does
  not use. Read on 797 outfit options; helmets can carry a second fragment, merged.
- BitReactorUIDataFragment: the localisation key of the display name (Customization_Color_Black).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jk2paths  # noqa: E402  (.local: the tools' outputs, mods, deps and the game folder)
import json
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "zc-port"))
sys.path.insert(0, str(HERE.parent / "zc-menu-theme"))
from zcp_common import Paks, imported_packages, names_of  # noqa: E402
from zen_exports import exports  # noqa: E402

OUT = jk2paths.out("zc-anim") / "parts"
CUSTOM = OUT / "custom.json"
RAW = OUT / "_custom"
ROOT = "game/customizations/characters/"
# hue order of the outfit palette's families, as columns of the creator's colour grid
FAMILIES = ("red", "vermilion", "orange", "amber", "yellow", "lime", "green", "aqua", "blue", "indigo", "violet",
            "purple", "pink", "brown", "warmgrey", "neutralgrey", "coolgrey")
SPECIAL = {"black": "Black", "clone_white": "Clone White"}
HAIR_ORDER = ("black", "umber", "brown", "red", "orange", "red", "amber", "yellow", "lime", "green", "teal", "blue",
              "indigo", "violet", "purple", "fuchsia", "pink")
SLOT_TAGS = {"Outfit.Helmet": "helm", "Outfit.Torso": "tors", "Outfit.Arms": "arms", "Outfit.Legs": "legs",
             "Outfit.Boots": "boot", "Outfit.Pack": "pack", "Hair.Hair": "hair", "Hair.Facial": "beard",
             "Appearance.Humanoid.Head.Eyebrow": "brow", "Appearance.Humanoid.Head.Face": "head",
             "Horns": "feat", "Lekku": "feat", "Antennae": "feat"}     # a species' own part: one slot
CHANNELS = ("Primary", "Secondary", "Tertiary", "Visor")
SUFFIX_SLOT = {"helm": "helm", "tors": "tors", "arms": "arms", "legs": "legs", "boot": "boot", "boots": "boot",
               "pack": "pack", "jetpack": "pack"}


def _export(data, prefix):
    for e in exports(data):
        if e["name"].startswith(prefix):
            yield data[e["start"]:e["start"] + e["size"]]


def linear_colour(data):
    for blob in list(_export(data, "CustomizationPartFragment_MaterialColor")) + list(
            _export(data, "CustomizationFragmentMaterialColor")):
        if len(blob) >= 18:
            return [round(v, 5) for v in struct.unpack_from("<3f", blob, 2)]
    return None


def display_key(data):
    for blob in _export(data, "BitReactorUIDataFragment"):
        m = re.search(rb"Customization_[A-Za-z0-9_]+", blob)
        if m:
            return m[0].decode()
    return None


PARAM_TAIL = b"\0\0\0\0\x02\xff\xff\xff\xff"


def material_params(data, material, wanted):
    """{name: value} of a material instance's parameters: in its export each set parameter is its name
    index (u32), four zero bytes, 02 ff ff ff ff, then the value (a float, or RGBA floats). A scalar
    set to zero is written without its value: the next parameter starts 33 or 34 bytes on instead
    of 37 (Black and White 01 eyes: IrisBrightness 0). Read on the eye materials."""
    names = names_of(data)
    found = {}
    for blob in _export(data, material):
        for at in range(len(blob) - 29):
            if blob[at + 4:at + 13] != PARAM_TAIL:
                continue
            idx, = struct.unpack_from("<I", blob, at)
            if idx < len(names) and names[idx] in wanted and names[idx] not in found:
                count = wanted[names[idx]]
                if count == 1 and PARAM_TAIL in (blob[at + 37:at + 46], blob[at + 38:at + 47]):
                    found[names[idx]] = [0.0]
                else:
                    found[names[idx]] = [round(v, 4) for v in struct.unpack_from(f"<{count}f", blob, at + 13)]
    return found


EYE_PARAMS = {"IrisColor1": 4, "IrisColor2": 4, "IrisBrightness": 1, "IrisSaturation": 1, "CloudyIrisColor": 4,
              "CloudyIrisRadius": 1, "IrisUVRadius": 1, "PupilScale": 1}


def eye_params(data, material):
    """{tint, brightness, saturation, cloudy, cloudy_radius, iris_radius, pupil} of an eye material, as
    set on it (left out: the parent material's default). The tint is IrisColor1 and IrisColor2 when set
    to a colour (white is no tint). The third colour vector is ScleraTint: a head with a darker sclera
    (Visser, Femhawks) is not a tinted iris. White and Albino eyes are a cloud colour over the iris."""
    p = material_params(data, material, EYE_PARAMS)
    one = lambda k: p[k][0] if k in p else None                                       # noqa: E731
    # a sclera of flat black instead of T_EyeSclera_D: the Rodians' eyes
    black = any(i.endswith("/T_Flat_Black") for i in imported_packages(data)) and \
        not any(i.endswith("/T_EyeSclera_D") for i in imported_packages(data))
    # an iris of its own over the whole eye: the Neimoidians' (T_Nei_N01_Iris_MSK: the iris pattern in
    # red, the horizontal slit of the pupil dark in green)
    mask = next((i.rsplit("/", 1)[1] for i in imported_packages(data) if re.search(r"(?i)/T_\w+_Iris_MSK$", i)), None)
    return {"black_sclera": black, "mask": mask,
            "tint": [p[k][:3] for k in ("IrisColor1", "IrisColor2") if k in p and p[k][:3] != [1.0, 1.0, 1.0]],
            "brightness": one("IrisBrightness"), "saturation": one("IrisSaturation"),
            "cloudy": p["CloudyIrisColor"][:3] if "CloudyIrisColor" in p else None,
            "cloudy_radius": one("CloudyIrisRadius"), "iris_radius": one("IrisUVRadius"), "pupil": one("PupilScale")}


def override_slots(data):
    """[taken over, hidden, unused] tag lists, merged over all OverrideSlots fragments."""
    names = names_of(data)
    merged = [set(), set(), set()]
    for blob in _export(data, "CustomizationFragmentOverrideSlots"):
        header, = struct.unpack_from("<H", blob, 0)
        skip, zeroes, count = header & 0x7F, header >> 7 & 1, header >> 9
        if zeroes:                                   # zero-valued properties are left out; not met so far
            continue
        at = 2
        for prop in range(skip, min(skip + count, 3)):
            if at + 4 > len(blob):
                break
            n, = struct.unpack_from("<I", blob, at)
            at += 4
            if n > 64 or at + 8 * n > len(blob):
                break
            for i in range(n):
                index, _number = struct.unpack_from("<II", blob, at + 8 * i)
                if index < len(names):
                    merged[prop].add(names[index])
            at += 8 * n
    return [sorted(s) for s in merged]


def _header(blob, at=0):
    """An unversioned property header: (indices of the properties that follow, where they start).
    Each 16-bit fragment skips some properties and then lists how many are present; bit 8 ends it.
    A fragment with a zero mask (bit 7) is not met in these assets."""
    present, index = [], 0
    while True:
        v, = struct.unpack_from("<H", blob, at)
        at += 2
        if v & 0x80:
            raise ValueError("unversioned header with a zero mask")
        index += v & 0x7F
        for _ in range(v >> 9):
            present.append(index)
            index += 1
        if v & 0x100:
            return present, at


def _tags(blob, at, names):
    """A gameplay tag container at `at`: (tag names, where it ends)."""
    n, = struct.unpack_from("<I", blob, at)
    at += 4
    return [names[struct.unpack_from("<I", blob, at + 8 * i)[0]] for i in range(n)], at + 8 * n


BODY_TAGS = ("Appearance.Body.Height.", "Appearance.Humanoid.Body.Type.", "Character.Weight.", "Character.Rig.")


def short_tag(tag):
    return tag.replace("br.Customization.", "").replace("Part.Character.", "")


def provided_tags(data):
    """The tags an option gives the character that wears it (CustomizationFragmentGameplayTags):
    Outfit.Torso.Long, Outfit.Torso.TallGlove, Appearance.Humanoid.Hair.NoForeheadGoggles, ... Other
    options' meshes are chosen by them (mesh_variants)."""
    names = names_of(data)
    out = []
    for blob in _export(data, "CustomizationFragmentGameplayTags"):
        present, at = _header(blob)
        if present and present[0] == 0:
            out += [short_tag(t) for t in _tags(blob, at, names)[0]]
    return sorted(set(out))


def mesh_variants(data):
    """The meshes of an option with what each needs (CustomizationFragmentMesh): a list per mesh
    fragment of {"mesh": index key, "body": "m" | "f" | "", "need": tags besides the body's}.

    A fragment is an array of (tag container, soft path to a skeletal mesh) and, in some, a second
    path (property 2) and the slot its mesh follows (property 3: the face, for helmets). Zero
    Company wears, of a fragment's entries, the one all of whose tags the character has: the body
    type's, and tags other options provide (a long torso, a hairstyle that leaves no room for
    goggles on the forehead) or the head's species. That is how one option is a pair of trousers
    cut for a long coat or for a short jacket."""
    names = names_of(data)
    out = []
    for blob in _export(data, "CustomizationFragmentMesh"):
        try:
            present, at = _header(blob)
            entries = []
            for prop in present:
                if prop == 0:
                    count, = struct.unpack_from("<I", blob, at)
                    at += 4
                    for _ in range(count):
                        inner, at = _header(blob, at)
                        tags = []
                        if 0 in inner:
                            tags, at = _tags(blob, at, names)
                        package, _n, _asset, _m, length = struct.unpack_from("<IIIII", blob, at)
                        at += 20 + max(length, 0)
                        path = names[package]
                        body = "f" if any(t.endswith("Body.Type.Feminine") for t in tags) else \
                            "m" if any(t.endswith("Body.Type.Masculine") for t in tags) else ""
                        entries.append({"mesh": path[len("/Game/"):].lower() if path.startswith("/Game/") else path.lower(),
                                        "body": body,
                                        "need": sorted(short_tag(t) for t in tags if not any(b in t for b in BODY_TAGS))})
                elif prop == 2:
                    length, = struct.unpack_from("<I", blob, at + 16)
                    at += 20 + max(length, 0)
                elif prop == 3:
                    _inner, at = _header(blob, at)
                    at += 8
                else:
                    break                               # (property 1: droids' meshes, not read)
            if entries:
                out.append(entries)
        except (ValueError, struct.error, IndexError):
            continue
    return out


def slot_of_tag(tag):
    """('arms', None) for ...Outfit.Arms.Mesh and for ...Outfit.Arms (the whole slot, its colours with
    it: 16 options are written so), ('tors', 2) for ...Outfit.Torso.Color.Tertiary."""
    rest = tag.replace("br.Customization.Slot.Character.", "")
    for key, slot in SLOT_TAGS.items():
        if rest == key + ".Mesh" or rest == key:
            return slot, None
        if rest.startswith(key + ".Color."):
            channel = rest[len(key) + 7:]
            return slot, CHANNELS.index(channel) if channel in CHANNELS else 0
    return None, None


def mesh_paths(names, any_body=False):
    """Male-average meshes an asset refers to, as index keys (game/characters/...); with any_body also
    the meshes made for every body (SK_HAAA_: Devaronian and Ovissian horns)."""
    kinds = ("/SK_HAAM_", "/SK_HAAA_") if any_body else ("/SK_HAAM_",)
    return [n[len("/Game/"):].lower() for n in names if n.startswith("/Game/Game/") and any(k in n for k in kinds)]


# Zero Company's species as its creator offers them: (key, customization folder, name, title of the
# species' own part). Species whose folder has no heads wear the human heads (Togruta HM03, Twi'lek
# HM05, Zabrak HM02 by default) with their own part on top. Umbaran, Fel'shi, Tognath and Clone have
# no creator appearance of their own.
SPECIES = (("human", "human", "Human", None), ("devaronian", "devaronian", "Devaronian", "HORNS"),
           ("mirialan", "mirialan", "Mirialan", None), ("neimoidian", "niemoidian", "Neimoidian", None),
           ("ovissian", "ovissian", "Ovissian", "HORNS"), ("rodian", "rodian", "Rodian", "ANTENNAE"),
           ("togruta", "togruta", "Togruta", "LEKKU"), ("twilek", "twilek", "Twi'lek", "LEKKU"),
           ("weequay", "weequay", "Weequay", None), ("zabrak", "zabrak", "Zabrak", "HORNS"),
           # Umbaran is authored-only in Zero Company (Accepts.AuthoredOnly), but has what a creator needs:
           # its tones (Race 0A), its eyebrows and eyes, on human heads. Fel'shi and Tognath have no meshes.
           ("umbaran", "umbaran", "Umbaran", None),
           # Tognath is authored-only too: Tel'rea's head (short female body, fitted to ours by its bones,
           # worst bind 6.7 units) is its only one. Fel'shi is only Kabb: one body mesh on a skeleton of
           # 1,016 bones that does not bind to the humanoid one (worst 86 units), no head of its own.
           ("tognath", "tognath", "Tognath", None),
           # Fel'shi likewise: Kabb alone, whose head is part of his one body mesh (SK_Kabb_Body, named
           # by his CPD_H_Outfit_KabbA_TORS): the builder cuts it out (zc_parts head_vertices)
           ("felshi", "felshi", "Fel'shi", None))
AUTHORED_HEADS = {"tognath": "cpd_h_head_telrea"}
SPECIES_TAGS = {"neimoidian": "Neimodian"}         # Part.Character.Species.<tag>, where not the key titled
AUTHORED_ONLY = "br.Customization.Accepts.AuthoredOnly"   # an option Zero Company's creator does not offer
AUTHORED = ("umbaran", "tognath", "felshi")       # Accepts.AuthoredOnly: what their characters wear


def authored_options(key, index, load, entry, skin, generic):
    """An authored-only species' heads and skin tones as its characters wear them (Zero Company's
    creator has none for it): every character definition of the species (cd_char_*, cd_cine_*), and
    for Umbaran also Rhy Cesca, whose head is an Umbaran's (SK_HAAF_Umb_RhyCesca_Head) though her
    definition names no species. Adds heads other than the generic human ones (Luco's, Rhy Cesca's)
    and tones not yet listed (Luco's CPD_H_SkinTone_Human_Luco); appended to the skin palette."""
    known = {m["mesh"] for m in entry["heads"]} | set(generic)
    tone_keys = {skin[t]["key"] for t in entry["tones"]}
    for cd in sorted(k for k in index if re.match(r"cd_(char|cine)_", k.rsplit("/", 1)[-1])):
        try:
            names = [n.rsplit("/", 1)[-1].lower() for n in names_of(load(cd)) if n.startswith("/Game/")]
        except BaseException:  # noqa: BLE001 - a definition the install cannot read
            continue
        heads = [n for n in names if n.startswith("cpd_h_head_")]
        meshes = []
        for h in heads:
            cpd = next((k for k in index if k.endswith("/" + h)), None)
            if cpd:
                meshes += [n[len("/Game/"):].lower() for n in names_of(load(cpd))
                           if n.startswith("/Game/Game/Characters/") and re.search(r"/SK_\w+$", n)
                           and not re.search(r"(?i)/SK_HAAF_Hum_|_nullmesh", n)]
        if f"cpd_h_species_{key}" not in names and not (key == "umbaran" and any("_umb_" in m for m in meshes)):
            continue
        for m in meshes:
            if m not in known and "/sk_haaf_hum_" not in m:
                entry["heads"].append({"mesh": m, "gender": "", "named": True})
                known.add(m)
        for t in (n for n in names if re.match(r"cpd_[hu]_skintone_", n)):
            if t in tone_keys:
                continue
            tk = next((k for k in index if k.endswith("/" + t)), None)
            c = skin_coloration(load(tk)) if tk else None
            if c:
                tone_keys.add(t)
                entry["tones"].append(len(skin))
                skin.append({"key": t, "family": entry["label"], "race": 0,
                             "label": f"{entry['label'][:12]} {len(entry['tones']):02d}", "rgb": c})
AUTHORED_BODIES = {"felshi": "game/characters/humanoid/kabb/model/sk_kabb_body"}
# Which species' creator has an eyebrow and a facial hair section (CPD_H_Appearance_*_Eyebrow_<species>,
# *_Hair_Facial_<species>)
BROWS = {"human", "devaronian", "mirialan", "twilek", "zabrak", "umbaran"}
# Species on human heads: makeup, freckles, scars and vitiligo are masks in the human head's UV
COSMETICS = {"human", "mirialan", "togruta", "twilek", "zabrak", "umbaran"}
BEARDS = {"human", "devaronian", "mirialan"}
FEATURE_FOLDERS = {"devaronian": "horns", "ovissian": "horns", "rodian": "antennae", "togruta": "lekkustyles",
                   "twilek": "lekuustyles", "zabrak": "horns"}
HAIR_FOLDERS = {"devaronian": "hairstyles", "rodian": "hair", "weequay": "hair"}


def skin_coloration(data):
    """A skin tone's colour: its "Skin Coloration", or the first material colour that has no other
    parameter name ("Scar HSV Shift" is not the skin)."""
    for e in exports(data):
        if "MaterialColor" not in e["name"]:
            continue
        blob = data[e["start"]:e["start"] + e["size"]]
        if len(blob) < 18:
            continue
        named = re.search(rb"\x00([A-Za-z][A-Za-z0-9 ]{2,})\x00", blob[18:])
        if named is None or named[1] == b"Skin Coloration":
            return [round(v, 5) for v in struct.unpack_from("<3f", blob, 2)]
    return None


def named_colour(data, accept=("Skin Coloration", "Tattoo Color")):
    """The colour of a horn, marking or tattoo colour option: the material colour named one of accept,
    else the first without a parameter name."""
    for e in exports(data):
        if "MaterialColor" not in e["name"]:
            continue
        blob = data[e["start"]:e["start"] + e["size"]]
        if len(blob) < 18:
            continue
        named = re.search(rb"\x00([A-Za-z][A-Za-z0-9 ]{2,})\x00", blob[18:])
        if named is None or named[1].decode() in accept:
            return [round(v, 5) for v in struct.unpack_from("<3f", blob, 2)]
    return None


# A species' patterns (zc_parts ships each as mark_<n>, the renderer lays it over the skin in a colour of
# the detail palette): (species, layer, title, folder of patterns, folder of their colours). Layer h:
# the head (the human head's UV: Togruta markings, tattoos); f: the species' own part (lekku).
PATTERNS = (("human", "h", "TATTOO", "humanoid/facialcosmetics/tattoo/cpd_h_tattoo_", "tattoo"),
            ("mirialan", "h", "TATTOO", "mirialan/tattoos/cpd_mirialan_tattoo_", "tattoo"),
            ("zabrak", "h", "TATTOO", "zabrak/tattoos/cpd_h_zabrak_tattoo_", "tattoo"),
            ("togruta", "h", "MARKINGS", "togruta/markings/cpd_h_togruta_marking_head_", "togruta"),
            ("togruta", "f", "LEKKU MARKINGS", "togruta/lekkumarkings/cpd_h_togruta_marking_lekku_", "togruta"),
            ("twilek", "f", "LEKKU MARKINGS", "twilek/markings/cpd_h_twilek_marking_lekku_", "twilek"))
DETAIL_COLOURS = {"tattoo": ("Tattoo", r"humanoid/facialcosmetics/tattoo/cpd_h_tattoo_color_\d+$"),
                  "togruta": ("Togruta Markings", r"togruta/markings/cpd_h_marking_color_head_togruta_\d+$"),
                  "twilek": ("Twi'lek Markings", r"twilek/markings/cpd_h_marking_color_\d+$"),
                  "devaronian": ("Devaronian Horns", r"devaronian/horns/colors/cpd_h_hornscolor_devaronian_\d+$"),
                  "ovissian": ("Ovissian Horns", r"ovissian/horns/colors/cpd_h_hornscolor_ovissian_\d+$"),
                  "zabrak": ("Zabrak Horns", r"zabrak/horns/horrnscolor/cpd_h_hornscolor_zabrak_\d+$")}


def read_details(index, load, out):
    """out["detail_palette"] (horn, marking and tattoo colours), out["mark_patterns"] (their masks'
    textures) and per species its "horn_colours" and "patterns" {layer: {title, patterns, colours}}.
    A Togruta's lekku marking is drawn for its own lekku (G01, G03, G05): "mesh" ties it to one."""
    out["detail_palette"], out["mark_patterns"] = [], []
    ranges = {}
    for key, (label, pattern) in DETAIL_COLOURS.items():
        first = len(out["detail_palette"])
        for k in sorted(index, key=lambda k: (len(k), k)):
            if re.search(ROOT + pattern, k):
                c = named_colour(load(k))
                if c:
                    out["detail_palette"].append({"key": k.rsplit("/", 1)[-1], "family": label,
                                                  "label": f"{label[:14]} {len(out['detail_palette']) - first + 1:02d}", "rgb": c})
        ranges[key] = list(range(first, len(out["detail_palette"])))
    species = {s["key"]: s for s in out["species"]}
    for key in ("devaronian", "ovissian", "zabrak"):
        species[key]["horn_colours"] = ranges[key]
    for key, layer, title, prefix, colours in PATTERNS:
        entry = {"title": title, "patterns": [], "colours": ranges[colours]}
        for k in sorted(index):
            if not k.startswith(ROOT + prefix) or not re.search(r"_(\d+|blacksun_\d+|crimsondawn_\d+|deathwatch_\d+|hutt_\d+|pyke_\d+)$", k) \
                    or "_color_" in k:
                continue
            names = names_of(load(k))
            texture = next((n.rsplit("/", 1)[-1] for n in names if n.startswith("/Game/Game/Characters/") and "/T_" in n), None)
            if not texture:
                continue
            index_of = next((i for i, p in enumerate(out["mark_patterns"]) if p["texture"] == texture), None)
            if index_of is None:
                index_of = len(out["mark_patterns"])
                out["mark_patterns"].append({"texture": texture, "key": k.rsplit("/", 1)[-1]})
            mesh = None
            if key == "togruta" and layer == "f":       # T_Tog_G03_Head_Tattoo: the G03 lekku
                g = re.search(r"T_Tog_(G\d\d)_", texture)
                mesh = next((f["meshes"][0] for f in species[key]["features"] if g and f"_tog_{g[1].lower()}" in f["meshes"][0]), None)
            entry["patterns"].append({"index": index_of, "mesh": mesh})
        species[key].setdefault("patterns", {})[layer] = entry


COSMETIC_LAYERS = ("eyeliner", "eyeshadow", "lipstick", "freckles", "scar", "vitiligo")


def read_cosmetics(index, load, out):
    """out["makeup_palette"] (Zero Company's makeup colours) and out["cosmetics"]: per layer its options
    in the human head's UV, as the creator offers them:
        eyeliner, eyeshadow   a mask texture each (eyeshadow 0N: T_Cosmetic_Eyeshadow_Human_N)
        lipstick              the "Lipstick Pattern" number: a tile of T_Cosmetic_Lip_Msk's 4 x 4
        freckles, vitiligo    an intensity of T_Cosmetic_SkinMarkings_Head_OPC's red, blue channel
        scar                  a mask texture each (its blue channel)"""
    folder = ROOT + "humanoid/facialcosmetics/"
    out["makeup_palette"] = []
    for k in sorted(index, key=lambda k: (len(k), k)):
        if re.fullmatch(folder + r"makeupcolors/cpd_h_makeup_color_\d+", k):
            c = named_colour(load(k))
            if c:
                out["makeup_palette"].append({"key": k.rsplit("/", 1)[-1], "family": "Makeup",
                                              "label": f"Makeup {len(out['makeup_palette']) + 1:02d}", "rgb": c})
    cos = {layer: [] for layer in COSMETIC_LAYERS}

    def scalar(data, name):
        for e in exports(data):
            blob = data[e["start"]:e["start"] + e["size"]]
            if "Scalar" in e["name"] and len(blob) >= 6 and (name is None or name.encode() in blob):
                return round(struct.unpack_from("<f", blob, 2)[0], 4)
        return None

    for layer, sub, prefix in (("eyeliner", "eyeliner", "cpd_h_eyeliner_"), ("eyeshadow", "eyeshadow", "cpd_h_eyeshadow_"),
                               ("lipstick", "lipstick", "cpd_h_lipstick_pattern_"), ("freckles", "freckles", "cpd_h_freckles_"),
                               ("scar", "scars", "cpd_h_scar_"), ("vitiligo", "vitiligo", "cpd_h_vitiligo_")):
        for k in sorted(index):
            m = re.fullmatch(folder + sub + "/" + prefix + r"(\d+)", k)
            if not m:
                continue
            data = load(k)
            texture = next((n.rsplit("/", 1)[-1] for n in names_of(data) if "/T_Cosmetic" in n), None)
            if layer == "eyeshadow":
                texture = f"T_Cosmetic_Eyeshadow_Human_{int(m[1])}"
            if layer in ("eyeliner", "eyeshadow", "scar") and texture:
                if not any(k.endswith("/" + texture.lower()) for k in index):
                    continue                    # scar 12 names T_Cosmetic_Scar, which the game files lack
                cos[layer].append({"texture": texture})
            elif layer == "lipstick":
                tiles = [e for e in exports(data) if "Scalar" in e["name"]]
                tile = int(m[1])
                for e in tiles:                 # the unnamed scalar: Lipstick Pattern, the tile's number
                    blob = data[e["start"]:e["start"] + e["size"]]
                    if blob[:2] == b"\x00\x03":
                        tile = int(round(struct.unpack_from("<f", blob, 2)[0]))
                cos[layer].append({"tile": tile})
            elif layer in ("freckles", "vitiligo"):
                cos[layer].append({"intensity": scalar(data, None) or 1.0})
    out["cosmetics"] = cos


def part_tags(names):
    """The Part tags of an option (br.Customization.Part.Character.X): Species.Rodian, Femanine, ..."""
    return {n[len("br.Customization.Part.Character."):] for n in names if n.startswith("br.Customization.Part.Character.")}


def read_species(index, load, out):
    """out["species"]: per species its heads, hairstyles, own part (horns, antennae, lekku), skin tones
    and eye colours, as Zero Company's creator offers them for the male body. Skin tones and the
    species' own eye colours are appended to the skin and eye palettes (their indices stay put).

    Heads: the species' heads folder, else the human heads every species may wear (those tagged with
    a face, not a named character's). Hairstyles: Species.Human.Hair for Humans and Mirialans; the
    species' own folder for Devaronians (human meshes, only on its feminine heads D02 and D04),
    Rodians and Weequays; none for the others. Named characters' heads keep their own hair (zc_parts)."""
    def leaves(folder, sub):
        prefix = f"{ROOT}{folder}/{sub}/"
        return sorted(k for k in index if k.startswith(prefix) and not k.rsplit("/", 1)[-1].startswith(("t_thumb", "bp_"))
                      and "/colors/" not in k and "/horrnscolor/" not in k and not re.search(r"infected|brute|_capture", k))

    human_heads, named_heads, face_of = [], [], {}
    for key in leaves("human", "heads"):
        names = names_of(load(key))
        tags = {n for n in names if n.startswith("br.Customization.Part.Character.Appearance.Humanoid.Human.Head.Face.")}
        meshes = mesh_paths(names)
        if not meshes or re.search(r"_plague$", key) or AUTHORED_ONLY in names:     # (Human 12: a neck)
            continue
        # its face: Head.Face.Feminine or .Masculine (every head also carries both Body.Type tags: Zero
        # Company puts any face on either body; the creator's gender picks both here)
        for m in meshes:
            face_of[m] = "f" if any(t.endswith(".Face.Feminine") for t in tags) else \
                "m" if any(t.endswith(".Face.Masculine") for t in tags) else face_of.get(m, "")
        if any(n.startswith("br.Customization.Part.Character.Info.Name.") for n in names) or \
                any(t.rsplit(".", 1)[-1] in ("Hawks", "FemHawks", "Trick") for t in tags) or "Species.Clone" in part_tags(names):
            named_heads += meshes
        elif tags:
            human_heads += meshes
    human_hair = []
    for key in leaves("human", "hairstyles"):
        names = names_of(load(key))
        # (Accepts.AuthoredOnly: not in Zero Company's creator: the slugrat hawk variants for wearing under
        # three helmets, Trick's and Rex's own hair, which their named heads keep: NAMED_HAIR)
        if "Species.Human.Hair" in part_tags(names) and AUTHORED_ONLY not in names:
            human_hair += mesh_paths(names)

    out["species"] = []
    skin, eyes = out["skin_palette"], out["eye_palette"]
    # The creator's eye options (human/eyes/cpd_h_eyes_<colour>, naming a cpd_h_eyecolor_<colour>) each
    # carry the species they are NOT offered to: Species.Human on the vivid colours, Rodian and Neimodian
    # on every one (theirs are their own). Read so, every species' default eyes (CPD_H_Appearance_Head_
    # Face_<species>: Weequay Brown 03, Mirialan Vivid Blue, Ovissian Green 02) are among its own; read
    # as the species they are for, none of the three would be.
    eye_keys = {e["key"]: n for n, e in enumerate(eyes) if e["family"] == "Eyes"}
    shared_eyes = []
    for k in leaves("human", "eyes"):
        if not k.rsplit("/", 1)[-1].startswith("cpd_h_eyes_"):
            continue
        names = names_of(load(k))
        colour = next((n.rsplit("/", 1)[-1].lower()[len("cpd_h_eyecolor_"):] for n in names
                       if n.startswith("/Game/") and "/CPD_H_EyeColor_" in n), None)
        if AUTHORED_ONLY not in names and colour in eye_keys:
            shared_eyes.append((eye_keys[colour], {t[len("Species."):] for t in part_tags(names) if t.startswith("Species.")}))
    shared_eyes.sort()
    for key, folder, label, feature in SPECIES:
        entry = {"key": key, "label": label, "feature": feature, "brow": key in BROWS, "beard": key in BEARDS,
                 "heads": [], "hair": [], "features": [], "feature_none": False, "tones": [], "eyes": []}
        heads = leaves(folder, "heads") if key != "human" else []
        if key in AUTHORED_BODIES:              # a head to cut from its one character's body
            if AUTHORED_BODIES[key] in index:
                entry["heads"] = [{"mesh": AUTHORED_BODIES[key], "gender": "", "head_only": True}]
        elif key in AUTHORED_HEADS:             # its one character's head, whatever body it was made for
            cpd = next(k for k in index if k.endswith("/" + AUTHORED_HEADS[key]))
            entry["heads"] = [{"mesh": n[len("/Game/"):].lower(), "gender": "", "named": True} for n in names_of(load(cpd))
                              if n.startswith("/Game/Game/Characters/") and re.search(r"/SK_\w+_Head$", n)]
        elif heads:
            for h in heads:
                if AUTHORED_ONLY in names_of(load(h)):
                    continue                    # (the Ovissian "clev": lips, not a head)
                gender = "f" if re.search(r"_f\d\d$", h) else "m" if re.search(r"_m\d\d$", h) else ""
                entry["heads"] += [{"mesh": m, "gender": gender} for m in mesh_paths(names_of(load(h)))]
        else:
            entry["heads"] = [{"mesh": m, "gender": ""} for m in human_heads]
        if key == "human":
            entry["heads"] += [{"mesh": m, "gender": "", "named": True} for m in named_heads]
        entry["cosmetics"] = key in COSMETICS
        if key in ("human", "mirialan"):
            entry["hair"] = [{"mesh": m, "gender": ""} for m in human_hair]
        elif key in HAIR_FOLDERS:
            for h in leaves(folder, HAIR_FOLDERS[key]):
                tags = part_tags(names_of(load(h)))      # Species.Devaronian.Face.Femanine: D02 and D04 only
                gender = "f" if any(t.endswith(".Femanine") for t in tags) else ""
                entry["hair"] += [{"mesh": m, "gender": gender} for m in mesh_paths(names_of(load(h)))]
        if key in FEATURE_FOLDERS:
            sub = FEATURE_FOLDERS[key]
            if key == "togruta":            # lekku 01 is the base blueprint's mesh
                entry["features"].append({"meshes": mesh_paths(names_of(load(f"{ROOT}togruta/lekkustyles/bp_cpd_h_togruta_lekku_base"))),
                                          "gender": ""})
            for f in leaves(folder, sub):
                leaf = f.rsplit("/", 1)[-1]
                if re.search(r"_(empty|none)", leaf):
                    entry["feature_none"] = "authored" not in leaf
                    continue
                names = names_of(load(f))
                meshes = mesh_paths(names, any_body=True)
                if not meshes:                  # Ovissian horns 01 exist for the female body only: fitted
                    meshes = [n[len("/Game/"):].lower() for n in names     # to the head by its bones here
                              if n.startswith("/Game/Game/Characters/") and "/SK_HAAF_" in n]
                meshes = [m for m in meshes if "_hawks_" not in m]          # Zabrak horns fitted to Hawks' head
                # the Twi'lek head base the lekku hang from is its own part, in the hair slot (Twi'leks have
                # no hair): a helmet hides it, as Zero Company's helmets swap its material for M_HIDDEN
                base = [m for m in meshes if "_helmbase" in m]
                meshes = [m for m in meshes if "_helmbase" not in m]
                for m in base:
                    if m not in [h["mesh"] for h in entry["hair"]]:
                        entry["hair"].append({"mesh": m, "gender": "", "base": True})
                if key == "twilek" and "withhelm" in leaf:
                    continue                                               # lekku coiled under a helmet
                gender = "f" if re.search(r"_f\d\d$", leaf) else "m" if re.search(r"_m\d\d$", leaf) else ""
                if meshes and not any(meshes == e["meshes"] for e in entry["features"]):
                    entry["features"].append({"meshes": meshes, "gender": gender})
        if key in ("togruta", "twilek"):        # helmets made for montrals and lekku: theirs alone
            for h in leaves(folder, "helms"):
                if h.endswith("_base"):
                    continue                    # the Twi'lek head base the lekku hang from, not a helmet
                entry.setdefault("helmets", []).extend(
                    n[len("/Game/"):].lower() for n in names_of(load(h))
                    if n.startswith("/Game/Game/Characters/") and re.search(r"/SK_(HAAM_)?\w+_Helm(_\w)?$", n, re.I))
        if key == "human":
            entry["tones"] = list(range(len(skin)))                         # the 18 read above
        else:
            tone_keys = leaves(folder, "skintones") or sorted(       # Umbaran: cpd_u_skintone_* at its root
                k for k in index if re.fullmatch(ROOT + folder + r"/cpd_\w_skintone_\w+", k))
            for t in tone_keys:
                data = load(t)
                c = skin_coloration(data)
                if not c:
                    continue
                races = [n.rsplit(".", 1)[-1] for n in names_of(data) if n.startswith("br.Customization.Part.Character.Race.")]
                race = RACE_CODES.index(races[0].upper()) if races and races[0].upper() in RACE_CODES else 0
                entry["tones"].append(len(skin))
                skin.append({"key": t.rsplit("/", 1)[-1], "family": label, "race": race,
                             "label": f"{label[:12]} {len(entry['tones']):02d}", "rgb": c})
        if key in AUTHORED:
            authored_options(key, index, load, entry, skin, generic=human_heads)
        own_eyes = leaves(folder, "eyes") if key in ("rodian", "neimoidian") else []
        for e in own_eyes:
            leaf = e.rsplit("/", 1)[-1]
            if not leaf.startswith("cpd_h_eyecolor_"):
                continue
            material = next((n for n in names_of(load(e)) if n.startswith("MI_")), None)
            if not material:
                continue
            data = load(material)
            iris = next((i.rsplit("/", 1)[1] for i in imported_packages(data) if re.search(r"/T_Iris\w*_D$", i)), None)
            params = eye_params(data, material)
            entry["eyes"].append(len(eyes))
            eyes.append({"key": leaf[len("cpd_h_eyecolor_"):], "family": label, "label": f"{label} {leaf[-2:]}",
                         "iris": iris or "T_Iris_Blue_D", **params, "rgb": (params["tint"] or [[1.0, 1.0, 1.0]])[0]})
        if key == "umbaran":                    # its own two among the player colours
            entry["eyes"] = [n for n, e in enumerate(eyes) if e["family"] == "Eyes" and e["key"].startswith("umbaran")]
        if not entry["eyes"] and key not in AUTHORED_HEADS and key not in AUTHORED_BODIES:   # their own eyes only
            tag = SPECIES_TAGS.get(key, key.title())                                     # the player colours
            entry["eyes"] = sorted({n for n, rejects in shared_eyes if tag not in rejects})   # not barred to it
        # the tone a new character of the species starts with (its body would otherwise be human)
        face = next((k for k in index if k.endswith(f"/cpd_h_appearance_head_face_{folder}")), None)
        tone = next((n.rsplit("/", 1)[-1].lower() for n in names_of(load(face))
                     if n.startswith("/Game/") and "/CPD_H_SkinTone_" in n), None) if face else None
        entry["default_tone"] = next((t for t in entry["tones"] if skin[t]["key"] == tone), None)
        out["species"].append(entry)
    # Every head's face ("face": f, m, or "" for either: Rodian, Neimoidian, Weequay, Ovissian heads): the
    # human heads' Face tag, the Devaronians' folder (_f01, _m01), an authored character's body (Rhy
    # Cesca's and Tel'rea's heads are made for female bodies, Luco's and Kabb's male)
    for s in out["species"]:
        for h in s["heads"]:
            h["face"] = face_of.get(h["mesh"]) or h["gender"] or \
                ("f" if re.search(r"/sk_(haaf|hstf)_", h["mesh"]) else "m" if h.get("named") or h.get("head_only") else "")
    # a named head of an authored-only species (Luco's, an Umbaran's) is that species' alone
    theirs = {h["mesh"] for s in out["species"] if s["key"] in AUTHORED for h in s["heads"] if h.get("named")}
    for s in out["species"]:
        if s["key"] not in AUTHORED:
            s["heads"] = [h for h in s["heads"] if h["mesh"] not in theirs]


RACE_CODES = ("0A", "0B", "1A", "1B", "2A", "2B")


def read(paks=None):
    paks = paks or Paks()
    index = paks.index
    RAW.mkdir(parents=True, exist_ok=True)

    def load(key):
        return paks.extract(key, RAW).read_bytes()

    out = {"outfit_palette": [], "hair_palette": [], "skin_palette": [], "eye_palette": [], "options": [], "brow": [],
           "beard": []}

    colours = {}
    for key in index:
        m = re.match(ROOT + r"humanoid/outfit/color/cpd_h_outfit_color_(.+)$", key)
        if m:
            c = linear_colour(load(key))
            if c:
                colours[m[1]] = c
    for family in FAMILIES:
        shades = sorted((k for k in colours if re.fullmatch(rf"{family}_\d+", k)), key=lambda k: int(k.rsplit("_", 1)[1]))
        label = {"warmgrey": "Warm Grey", "neutralgrey": "Neutral Grey", "coolgrey": "Cool Grey"}.get(family, family.title())
        for k in shades:
            out["outfit_palette"].append({"key": k, "family": label, "label": f"{label} {int(k.rsplit('_', 1)[1]):02d}",
                                          "rgb": colours[k]})
    for k, label in SPECIAL.items():
        if k in colours:
            out["outfit_palette"].append({"key": k, "family": "Special", "label": label, "rgb": colours[k]})

    # The player's hair palette: natural and dyed families of shades (cpd_h_human_hair_color_natbrown_03);
    # the plain numbered ones are presets of authored characters.
    hair = {}
    for key in index:
        m = re.match(ROOT + r"human/haircolors/cpd_h_human_hair_color_(nat|dye)([a-z]+)_(\d+)$", key)
        if m:
            c = linear_colour(load(key))
            if c:
                hair[(m[1], m[2], int(m[3]))] = c
    for kind in ("nat", "dye"):
        for family in sorted({f for k, f, _n in hair if k == kind}, key=lambda f: (HAIR_ORDER.index(f) if f in HAIR_ORDER else 99, f)):
            label = ("" if kind == "nat" else "Dye ") + family.title()
            for number in sorted(n for k, f, n in hair if k == kind and f == family):
                out["hair_palette"].append({"key": f"{kind}{family}_{number:02d}", "family": label,
                                            "label": f"{label} {number:02d}", "rgb": hair[(kind, family, number)]})

    # Human skin tones: cpd_h_skintone_human_<race><shade>, a "Skin Coloration" colour for one of the
    # head's six race materials (MI_<head>_Race0A .. 2B), which scales that race's texture so its
    # average ("Skin Color Average") becomes the tone.
    for key in sorted(index):
        m = re.match(ROOT + r"human/skintones/cpd_h_skintone_human_(\d)([ab])(\d)$", key)
        if m:
            c = linear_colour(load(key))
            if c:
                race = (int(m[1]) * 2 + (m[2] == "b"))
                out["skin_palette"].append({"key": f"{m[1]}{m[2]}{m[3]}", "family": "Skin", "race": race,
                                            "label": f"Tone {len(out['skin_palette']) + 1:02d}", "rgb": c})

    # Eye colours: cpd_h_eyecolor_<name> swaps the eye material to MI_Eyes_<name>, whose iris is an
    # iris texture (imported, T_Iris_*_D) and, for the vivid and grey ones, iris colours that tint it.
    for key in sorted(index):
        m = re.match(ROOT + r"human/eyes/colors/cpd_h_eyecolor_([a-z0-9_]+)$", key)
        if not m or m[1] in ("blackout", "fathominfected_01", "coil"):
            continue
        material = next((n for n in names_of(load(key)) if n.startswith("MI_")), None)
        if not material:
            continue
        data = load(material)
        iris = next((i.rsplit("/", 1)[1] for i in imported_packages(data) if re.search(r"/T_Iris\w*_D$", i)), None)
        params = eye_params(data, material)
        name = re.sub(r"_0(\d)$", r" \1", m[1].replace("vivid", "vivid_")).replace("_", " ").title()
        out["eye_palette"].append({"key": m[1], "family": "Eyes", "label": name, "iris": iris or "T_Iris_Blue_D",
                                   **params, "rgb": (params["tint"] or [[1.0, 1.0, 1.0]])[0],
                                   # Rhy Cesca's and Luco's: their characters' (Umbaran), not the creator's
                                   "authored": AUTHORED_ONLY in names_of(load(key))})
    # The eye colour Zero Company's characters give a head: a character definition (game/core/pawns/
    # .../cd_char_*) names its head (CPD_H_Head_<name>) and eye colour (CPD_H_EyeColor_<colour>); Visser
    # wears Brown 01 over his head's blue placeholder. Kept when every character with that head agrees.
    keys = {e["key"]: n for n, e in enumerate(out["eye_palette"])}
    worn = {}
    for key in sorted(index):
        if not key.startswith("game/core/pawns/") or not key.rsplit("/", 1)[-1].startswith("cd_char_"):
            continue
        names = [n.rsplit("/", 1)[-1].lower() for n in names_of(load(key)) if n.startswith("/Game/")]
        heads = {n[len("cpd_h_head_"):] for n in names if n.startswith("cpd_h_head_")}
        eyes = {n[len("cpd_h_eyecolor_"):] for n in names if n.startswith("cpd_h_eyecolor_")}
        if len(heads) == 1 and len(eyes) == 1 and next(iter(eyes)) in keys:
            worn.setdefault(next(iter(heads)), set()).add(keys[next(iter(eyes))])
    out["eye_of_head"] = {h: next(iter(c)) for h, c in sorted(worn.items()) if len(c) == 1}

    # Otherwise a head's own eyes (MI_<head>_Eyes): its iris texture (an import; the texture role reader
    # takes the sclera for it) and parameters. A head wears the player colour with the same iris and
    # parameters, else its own entry, added after the player colours so their indices stay put.
    out["eye_of_material"] = {}
    for key in sorted(index):
        leaf = key.rsplit("/", 1)[-1]
        if not key.startswith("game/characters/humanoid/") or not re.fullmatch(r"mi_[a-z0-9_]+_eyes", leaf) \
                or leaf.startswith("mi_eyes_"):
            continue
        if leaf[3:-5] in out["eye_of_head"]:
            out["eye_of_material"][leaf] = out["eye_of_head"][leaf[3:-5]]
            continue
        data = load(key)
        material = next((n for n in names_of(data) if n.lower() == leaf), None)
        if not material:
            continue
        iris = next((i.rsplit("/", 1)[1] for i in imported_packages(data) if re.search(r"/T_Iris\w*_D$", i)),
                    "T_Iris_Blue_D")
        params = eye_params(data, material)
        word = re.sub(r"^t_iris_?|_d$", "", iris.lower()).split("_")[0]       # T_Iris_Blue_D: blue
        same = [n for n, e in enumerate(out["eye_palette"])
                if e["iris"].lower() == iris.lower() and all(e.get(k) == v for k, v in params.items())]
        match = min(same, key=lambda n: not out["eye_palette"][n]["key"].startswith(word)) if same else None
        if match is None:
            label = material[3:-5].replace("_", " ").title()
            match = len(out["eye_palette"])
            out["eye_palette"].append({"key": leaf, "family": "Own", "label": f"{label} Own"[:22], "iris": iris,
                                       **params, "rgb": (params["tint"] or [[1.0, 1.0, 1.0]])[0]})
        out["eye_of_material"][leaf] = match

    for key in sorted(index):
        leaf = key.rsplit("/", 1)[-1]
        if not key.startswith(ROOT + "humanoid/outfit/") or not leaf.startswith("cpd_h_outfit_") or "/color/" in key:
            continue
        data = load(key)
        names = names_of(data)
        own = next((SUFFIX_SLOT[t] for t in reversed(leaf.split("_")) if t in SUFFIX_SLOT), None)
        out["options"].append({"name": leaf, "slot": own, "meshes": mesh_paths(names),
                               "override": override_slots(data), "tags": provided_tags(data),
                               "variants": mesh_variants(data), "authored": AUTHORED_ONLY in names})
    # hairstyles that leave no room for goggles on the forehead (their GameplayTags fragment): a
    # helmet option then wears another of its meshes (rules)
    out["nogoggles"] = []
    for key in sorted(index):
        if key.startswith(ROOT) and ("/hairstyles/" in key or "/hair/" in key):
            data = load(key)
            if NOGOGGLES in provided_tags(data):
                out["nogoggles"] += [m for m in mesh_paths(names_of(data)) if m not in out["nogoggles"]]

    # (the Devaronian facial hair is the same styles made for its masculine heads D01 and D03: named
    # <style>_devaronian, read as the style itself so the creator offers one list)
    for slot, folder, prefix in (("brow", "human/eyebrow", "cpd_h_eyebrow_"), ("beard", "human/facialhair", "cpd_h_facialhair_"),
                                 ("beard", "devaronian/facialhair", "cpd_h_facialhair_")):
        for key in sorted(index):
            leaf = key.rsplit("/", 1)[-1]
            if key.startswith(ROOT + folder + "/") and leaf.startswith(prefix):
                names = names_of(load(key))
                meshes = mesh_paths(names)
                if slot == "brow":
                    # the feminine heads' eyebrows (Human F 00-10, Femhawks, Devaronian 02 and 04) exist for
                    # the female body only: fitted to the head by its bones (zc_parts mesh_levels). Their
                    # facial hair (also made for them) is left out: no beards on feminine heads.
                    have = {m.rsplit("/model/", 1)[0] for m in meshes}
                    meshes += [m for m in (n[len("/Game/"):].lower() for n in names
                                           if n.startswith("/Game/Game/Characters/") and "/SK_HAAF_" in n)
                               if m.rsplit("/model/", 1)[0] not in have]
                if meshes:
                    out[slot].append({"style": re.sub(r"_devaronian$", "", leaf[len(prefix):]), "meshes": meshes})
    read_species(index, load, out)                  # last: it appends to the skin and eye palettes
    read_details(index, load, out)
    read_cosmetics(index, load, out)
    CUSTOM.parent.mkdir(parents=True, exist_ok=True)
    CUSTOM.write_text(json.dumps(out, indent=1))
    return out


def load_custom():
    return json.loads(CUSTOM.read_text()) if CUSTOM.exists() else read()


def style_label(style):
    """straight_short_goatee1 -> Straight Short Goatee 1, natural_01 -> Natural 01."""
    words = []
    for token in style.split("_"):
        m = re.fullmatch(r"([a-z]+)(\d+)", token)
        words.append(f"{m[1].title()} {m[2]}" if m else token.title())
    return " ".join(words)[:30]


LONG = "Outfit.Torso.Long"
NOGOGGLES = "Appearance.Humanoid.Hair.NoForeheadGoggles"
# Part.Character.Species.<tag>: the creator's species key (ccspecies.txt)
SPECIES_KEYS = {"Human": "human", "Devaronian": "devaronian", "Neimodian": "neimoidian", "Ovissian": "ovissian",
                "Rodian": "rodian", "Togruta": "togruta", "Twilek": "twilek", "Weequay": "weequay", "Zabrak": "zabrak",
                "Mirialan": "mirialan", "Umbaran": "umbaran"}


def conditions(need):
    """(atoms, context) of the tags a mesh entry needs, None for an entry a created character never
    wears here (a feminine face's, one particular head's).

    atoms: what the creator checks, all of them: "long" (a long torso is worn), "nogoggles" (the
    hairstyle leaves no room on the forehead), "sp=<key>|<key>" (the species is one of these).
    context: tags of the game's situation or of one character (Accepts.Hologram, Outfit.Torso.Pack.
    Hidden, Info.Name.Aurelio, a masculine face): entries that differ only by these are different
    looks of the option, each a part of its own."""
    atoms, species, context = [], [], []
    for tag in need:
        if tag == LONG:
            atoms.append("long")
        elif tag == NOGOGGLES:
            atoms.append("nogoggles")
        elif tag.startswith("Species."):
            words = tag.split(".")
            if words[1] not in SPECIES_KEYS or (len(words) > 2 and words[-1] != "Masculine"):
                return None                          # Species.Weequay.02, Species.Devaronian.Face.Femanine
            species.append(SPECIES_KEYS[words[1]])
        elif tag.endswith("Face.Feminine"):
            return None
        else:
            context.append(tag)
    if species:
        atoms.append("sp=" + "|".join(sorted(set(species))))
    return atoms, tuple(sorted(context))


def _is_human(atoms):
    return len(atoms) == 1 and atoms[0].startswith("sp=") and "human" in atoms[0][3:].split("|")


def rules(custom, parts):
    """Zero Company's outfit rules for the catalogue's parts (a part is one mesh; an option of Zero
    Company's creator is a mesh in its own slot, the meshes it brings into other slots, the slots it
    takes over, and the other meshes it wears instead when the character has certain tags):

        "lock"     {part: {slot: part or "00"}}   worn with the part, the slot closed: what the option
                   takes over (CustomizationFragmentOverrideSlots, the whole slot or its mesh), with
                   the mesh it has for that slot or nothing; and the pack a torso always brings
        "off"      {part: colour channels it does not use}
        "variant"  [(part, atoms, part worn instead)], the most particular first: trousers cut for a
                   long torso, clone armour without the neck seal for the species with wide necks,
                   goggles lower down under hair that leaves the forehead no room (conditions)
        "long"     torsos that are long (the tag Outfit.Torso.Long)
        "open"     helmets whose option leaves the hair in place
        "nogoggles" hairstyles without room for goggles on the forehead
        "pick"     parts the creator lists: the mesh an option of the part's own slot wears by default.
                   The rest are worn only with the piece that brings them (Hawks' and Bennic's gloves)
                   or as a variant. Packs brought by a torso option stay listed: Zero Company offers
                   those torsos with and without.
        "authored" parts whose own-slot options are all Accepts.AuthoredOnly: not in Zero Company's
                   creator, worn by its own characters. Listed here all the same.

    Where several options share a part's mesh (tints, bundles, a character's own), the creator's
    come before authored ones and then the one taking over the fewest slots is used; a channel counts
    as unused only when every one of them leaves it out."""
    mesh_to_id = {p["mesh"]: p["id"] for p in parts}
    slot_of = {p["id"]: p["slot"] for p in parts}
    leaf_of = {p["id"]: p["mesh"].rsplit("/", 1)[-1] for p in parts}
    own_part = {p["id"] for p in parts if p.get("species")}      # a species' own helmets: its list's alone
    found, variants, named = {}, {}, set()
    long_parts = set()
    for option in custom["options"]:
        own, authored = option["slot"], bool(option.get("authored"))
        if not own:
            continue
        fragments = {}                               # slot: [(atoms, context, part id or None)]
        for fragment in option.get("variants", []):
            entries, slot = [], None
            for entry in fragment:
                part = mesh_to_id.get(entry["mesh"])
                if part:
                    named.add(part)
                cond = conditions(entry["need"]) if entry["body"] != "f" else None
                if cond is None:
                    continue
                leaf = entry["mesh"].rsplit("/", 1)[-1]
                slot = slot or (slot_of[part] if part else
                                next((SUFFIX_SLOT[t] for t in reversed(leaf.split("_")) if t in SUFFIX_SLOT), None))
                entries.append((cond[0], cond[1], part))
            if slot:
                fragments.setdefault(slot, []).extend(entries)
        if not any(e[2] for e in fragments.get(own, [])):
            # no mesh fragment read (2 options): the meshes its names list, as before fragments were read
            for path in option["meshes"]:
                part = mesh_to_id.get(path)
                if part and SUFFIX_SLOT.get(path.rsplit("_", 1)[-1]) == slot_of[part]:
                    fragments.setdefault(slot_of[part], []).append(([], (), part))
        named.update(e[2] for entries in fragments.values() for e in entries if e[2])
        stem = "sk_haam_" + option["name"][len("cpd_h_outfit_"):]
        looks = {}
        for atoms, context, part in fragments.get(own, []):
            looks.setdefault(context, []).append((atoms, part))
        mains = []
        for context, entries in looks.items():
            plain = [part for atoms, part in entries if part and not atoms]
            human = [part for atoms, part in entries if part and _is_human(atoms)]
            # (several without tags: the one the option is named after: Lar001D_LEGS lists lar001d2_legs first)
            main = max(plain or human or [None], key=lambda part: len(_common(leaf_of[part], stem)) if part else 0)
            if not main:
                continue
            mains.append(main)
            for atoms, part in entries:
                if part and part != main and not atoms and own in ("legs",) and                         leaf_of[part] == re.sub(rf"_({own})$", r"2_", leaf_of[main]):
                    atoms = ["long"]                # Lar001D's cut for a long torso, which lost its tag
                if part and part != main and part not in own_part and atoms and not (not plain and _is_human(atoms)):
                    key = (main, tuple(atoms))
                    if key not in variants or (variants[key][0] and not authored):
                        variants[key] = (authored, part)
        if not mains:
            continue
        taken, hidden, unused = option["override"]
        lock, off = {}, set()
        for tag in taken:
            slot, channel = slot_of_tag(tag)
            if slot and slot != own and channel is None:
                lock[slot] = next((part for atoms, _context, part in fragments.get(slot, []) if part and not atoms), "00")
        # a pack the option always brings (the Mandalorian torsos' jetpack, the Coil torsos' packs)
        pack = [part for atoms, context, part in fragments.get("pack", []) if not atoms and not context]
        if own != "pack" and "pack" not in lock and len(pack) == 1 and pack[0]:
            lock["pack"] = pack[0]
        for tag in taken + hidden + unused:
            slot, channel = slot_of_tag(tag)
            if slot == own and channel is not None:
                off.add(channel)
        for main in mains:
            found.setdefault(main, []).append((authored, lock, off))
        if LONG in option.get("tags", []):
            long_parts.update(mains)
    result = {"lock": {}, "off": {}, "variant": [], "long": set(), "open": set(), "pick": set(), "authored": set()}
    for part, candidates in found.items():
        best = min(candidates, key=lambda c: (c[0], len(c[1])))
        if best[1]:
            result["lock"][part] = best[1]
        result["off"][part] = set.intersection(*(c[2] for c in candidates))
        result["pick"].add(part)
        if all(c[0] for c in candidates):
            result["authored"].add(part)
        if slot_of[part] == "helm" and "hair" not in best[1] and "head" not in best[1]:
            result["open"].add(part)
    result["long"] = {p for p in long_parts if p in found}
    for (part, atoms), (_authored, other) in sorted(variants.items(), key=lambda kv: (kv[0][0], -len(kv[0][1]), kv[0][1])):
        rest = [a for a in atoms if not a.startswith("sp=")]
        same = next((v for v in result["variant"] if v[0] == part and v[2] == other
                     and [a for a in v[1] if not a.startswith("sp=")] == rest), None)
        if same and len(rest) < len(atoms) and len(rest) < len(same[1]):      # two options, the species of both
            species = sorted({k for a in list(atoms) + same[1] if a.startswith("sp=") for k in a[3:].split("|")})
            same[1][:] = rest + ["sp=" + "|".join(species)]
        elif not same:
            result["variant"].append((part, list(atoms), other))
    # a long torso's variants are long too (the clone armour's neckless versions are not long: none is)
    result["long"] |= {other for part, _atoms, other in result["variant"] if part in result["long"]}
    # parts no option of their own slot wears by default: unlisted when a listed part brings them
    # (its lock) or wears them as a variant, or when Zero Company wears them on one head only. The
    # others stay listed: brought by an option that has a twin without (Zero Company offers both: the
    # packs of four torsos, a pair of boots), or in no option at all (two torsos)
    brought = {other for lock in result["lock"].values() for other in lock.values()}
    brought |= {other for _part, _atoms, other in result["variant"]}
    result["pick"] |= {p["id"] for p in parts if p["id"] not in result["pick"] and p["id"] not in brought
                       and (p["id"] not in named or p["slot"] in ("pack", "boot") or p.get("species")
                            or p["slot"] not in ("helm", "tors", "arms", "legs", "boot"))}
    result["nogoggles"] = {mesh_to_id[m] for m in custom.get("nogoggles", []) if m in mesh_to_id}
    return result


def _common(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:n]


if __name__ == "__main__":
    data = read()
    print({k: len(v) for k, v in data.items()})
