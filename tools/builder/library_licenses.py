"""The licences of the .NET libraries inside the mesh exporter, as one text file for the download.

    python tools/builder/library_licenses.py <project.assets.json> <out.txt>

project.assets.json is what a restore of the exporter leaves in its obj folder: every library and version used.
A library states its licence in its package: a short name (MIT), a text of its own, or only an address.
"""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def main():
    assets, out = Path(sys.argv[1]), Path(sys.argv[2])
    data = json.loads(assets.read_text(encoding="utf-8"))
    folders = [Path(f) for f in data["packageFolders"]]
    parts, unknown = [], []
    for name, library in sorted(data["libraries"].items()):
        if library["type"] != "package":
            continue
        folder = next((f / library["path"] for f in folders if (f / library["path"]).is_dir()), None)
        if not folder:
            raise SystemExit(f"{name} is not in {folders}")
        (spec,) = folder.glob("*.nuspec")
        said = {e.tag.rsplit("}", 1)[-1]: e for e in ET.parse(spec).getroot().iter()}
        text = lambda key: (said[key].text or "").strip() if key in said else ""
        licence, body = text("license") or text("licenseUrl"), []
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            if path.stem.lower() in ("license", "licence", "notice", "third-party-notices", "thirdpartynotices") \
                    and path.suffix.lower() in ("", ".txt", ".md"):
                body.append(path.read_text(encoding="utf-8", errors="replace").strip())
        if not licence and not body:
            unknown.append(name)
        lines = [f"{name}: {licence or 'see below' if body else licence or 'NOT STATED'}",
                 text("copyright"), f"by {text('authors')}", text("projectUrl")]
        parts.append("\n".join([line for line in lines if line] + [""] + body))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(("\n\n" + "=" * 80 + "\n\n").join(parts) + "\n", encoding="utf-8")
    print(f"{out}: {len(parts)} libraries" + (f"; no licence stated by {', '.join(unknown)}" if unknown else ""))


if __name__ == "__main__":
    main()
