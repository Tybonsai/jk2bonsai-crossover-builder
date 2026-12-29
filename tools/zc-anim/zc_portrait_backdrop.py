"""The wall behind JK2's player portraits, without a player in front of it.

    python tools/zc-anim/zc_portrait_backdrop.py [out.png] [--sheet sheet.png] [--package]

A picture of the wall at tools/zc-anim/portrait_backdrop.png (or .jpg) is used instead of what
follows, cropped square and matched to the stock portraits' colours (--package shows the result).

JK2 has no image of that wall on its own: every icon_default.jpg (and icon_red.jpg, the same wall
with the Imperial sign in a corner) is a head in front of it. This takes what the portraits agree
on. For every pixel the icons vote: the colour most of them show, within a tolerance, is the wall
(heads differ from icon to icon, the wall does not). Where a head covers the wall in nearly every
icon (the middle and the bottom) there is nothing to agree on: that part is filled in with the
wall's own surface, each row continued across its gap from both sides. A created character's head and
shoulders cover most of the filled part again.

Returns/writes a 256x256 RGB image. Built from the user's retail assets at build time: the result
is retail-derived and goes into the built package, not into the repository.
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import jk2paths  # noqa: E402

SIZE = 256
TOLERANCE = 22          # an icon agrees with the wall when no channel is further off than this
AGREE = 6               # this many icons agreeing make a pixel the wall's


def portraits(kinds=("icon_default.jpg",)):
    found = {}
    for pk3 in sorted(jk2paths.BASE.glob("assets*.pk3")):
        with zipfile.ZipFile(pk3) as z:
            for name in z.namelist():
                low = name.lower()
                if low.startswith("models/players/") and low.rsplit("/", 1)[-1] in kinds:
                    found[low] = np.asarray(Image.open(io.BytesIO(z.read(name))).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS),
                                            dtype=np.float32)
    return [found[k] for k in sorted(found)]


def agreed(icons):
    """(wall estimate, how many icons agree) per pixel."""
    stack = np.stack(icons)
    wall = np.median(stack, axis=0)
    count = np.zeros(stack.shape[1:3], dtype=np.int32)
    for _ in range(5):
        inside = np.abs(stack - wall).max(axis=3) < TOLERANCE
        count = inside.sum(0)
        mean = (stack * inside[..., None]).sum(0) / np.maximum(count, 1)[..., None]
        wall = np.where(count[..., None] >= 3, mean, wall)
    return wall, count


def wall_only(count):
    """Where the icons agree and it is the wall they agree on: agreement that reaches the picture's
    top corners without a gap. Clothes agree too (many are grey), lower down and apart from it."""
    from scipy import ndimage
    agree = ndimage.binary_opening(np.pad(count >= AGREE, 4, mode="edge"), iterations=2)[4:-4, 4:-4]
    labels, _n = ndimage.label(agree)
    keep = {labels[2, 2], labels[2, SIZE - 3], labels[SIZE // 3, 2], labels[SIZE // 3, SIZE - 3]} - {0}
    return ndimage.binary_erosion(np.isin(labels, list(keep)), iterations=2, border_value=1)


def _mirror(index, low, high):
    """index folded back and forth into [low, high): a mirror at each end."""
    span = high - low
    if span <= 1:
        return np.full_like(index, low)
    k = np.mod(index - low, 2 * span)
    return low + np.where(k < span, k, 2 * span - 1 - k)


def fill(wall, known):
    """Fill what is not known with the wall's own surface. The wall is made of level bands (a trim
    of plates on top, rusted panels under it), so each row is continued across its gap: the known
    part on the left mirrored inwards, the one on the right likewise, cross-faded. Rows too far
    down to have a known part (shoulders cover the bottom of every portrait) repeat the rows above
    them, mirrored at the last row that has both sides."""
    out = wall.copy()
    x = np.arange(SIZE)
    last = 0
    for y in range(SIZE):
        row = known[y]
        left = int(np.argmin(row)) if not row.all() else SIZE          # the first unknown pixel
        right = SIZE - int(np.argmin(row[::-1])) if not row.all() else SIZE   # one past the last unknown
        if left >= SIZE:
            last = y
            continue
        if left < 16 or SIZE - right < 16:
            if y > SIZE // 2:
                break                                                    # no wall on one side from here down
            left, right = max(left, 16), min(right, SIZE - 16)           # a stray gap at the edge, higher up
        last = y
        gap = x[left:right]
        t = ((gap - left + 0.5) / (right - left))[:, None]
        t = t * t * (3 - 2 * t)
        # a narrow known part mirrors into stripes: the wider side reaches further across
        bias = min(SIZE - right, 64) / (min(left, 64) + min(SIZE - right, 64))
        t = np.clip(t * 2 * bias, 0, 1) if bias < 0.5 else 1 - np.clip((1 - t) * 2 * (1 - bias), 0, 1)
        from_left = wall[y, _mirror(2 * left - 1 - gap, 0, left)]
        from_right = wall[y, _mirror(2 * right - 1 - gap, right, SIZE)]
        out[y, left:right] = from_left * (1 - t) + from_right * t
    for y in range(last + 1, SIZE):
        out[y] = out[int(_mirror(np.array(2 * last - y), min(SIZE // 4, last), last + 1))]
    soft = np.asarray(Image.fromarray(out.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
    weight = np.asarray(Image.fromarray((known * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)), dtype=np.float32) / 255
    blend = np.clip(1.0 - weight, 0, 1)[..., None]
    return (out * (1 - blend) + soft * blend).clip(0, 255)


def backdrop():
    icons = portraits()
    if len(icons) < 8:
        raise SystemExit(f"only {len(icons)} stock portraits found in {jk2paths.BASE}: the backdrop needs the retail assets")
    wall, count = agreed(icons)
    known = wall_only(count)
    return Image.fromarray(fill(wall, known).astype(np.uint8)), known, len(icons)


SUPPLIED = [HERE / "portrait_backdrop.png", HERE / "portrait_backdrop.jpg"]


def supplied(path):
    """A picture of the wall given to the project (tools/zc-anim/portrait_backdrop.png): its middle
    square, at the portraits' size, with each colour channel's level and contrast brought to what
    the stock portraits show of the wall (measured where they agree), so it sits behind a created
    character as it does behind Kyle."""
    image = Image.open(path).convert("RGB")
    w, h = image.size
    side = min(w, h)
    image = image.crop(((w - side) // 2, 0, (w - side) // 2 + side, side)).resize((SIZE, SIZE), Image.LANCZOS)
    mine = np.asarray(image, dtype=np.float32)
    icons = portraits()
    if len(icons) >= 8:
        wall, count = agreed(icons)
        known = wall_only(count)
        for c in range(3):
            a, b = mine[..., c][known], wall[..., c][known]
            gain = float(np.clip(b.std() / max(a.std(), 1e-3), 0.7, 1.4))
            mine[..., c] = (mine[..., c] - a.mean()) * gain + b.mean()
    return Image.fromarray(mine.clip(0, 255).astype(np.uint8))


def for_package():
    """(image, where it is from) for the menu package: the picture given to the project if there
    is one, else the wall worked out from the stock portraits."""
    for path in SUPPLIED:
        if path.exists():
            return supplied(path), f"{path.name}, matched to the stock portraits' colours"
    image, known, n = backdrop()
    return image, f"worked out from {n} stock portraits ({known.mean() * 100:.0f}% agreed on, the rest filled in)"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0]) if args else jk2paths.out("zc-anim") / "creator" / "portrait_backdrop.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    image, known, n = backdrop()
    if "--package" in sys.argv:                 # what the menu package gets
        image, source = for_package()
        image.save(out)
        print(f"{out}: {source}")
        return
    image.save(out)
    print(f"{out}: from {n} portraits, {known.mean() * 100:.0f}% of the wall agreed on, the rest filled in")
    if "--sheet" in sys.argv:
        sheet = Image.new("RGB", (SIZE * 2, SIZE))
        sheet.paste(image, (0, 0))
        sheet.paste(Image.fromarray((known * 255).astype(np.uint8)).convert("RGB"), (SIZE, 0))
        target = Path(sys.argv[sys.argv.index("--sheet") + 1])
        sheet.resize((SIZE * 4, SIZE * 2), Image.LANCZOS).save(target)
        print(target)


if __name__ == "__main__":
    main()
