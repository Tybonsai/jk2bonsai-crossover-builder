"""Decode Zero Company textures and composite JK2 diffuse maps.

Character textures are cooked as streaming virtual textures: the .uasset holds
FVirtualTextureBuiltData and the .ubulk holds the chunks. Each chunk is a run
of tiles of (TileSize + 2 * Border)^2 pixels in the layer's GPU format,
ordered by Morton address within each mip.

The character materials (M_CH_Customizable*) tint the grayscale base color by
up to four masks (Tint R, G, B, A) with the instance colors "Color 01..04".
"""
import struct

import numpy as np
import texture2ddecoder
from PIL import Image

from zcp_common import header_size

def bc3_colours(blob, width, height):
    """The colour half of DXT5 (BC3) blocks as (height, width, 3) RGB.

    A DXT5 block's two colours always span four: the two, and the two thirds between them. DXT1 has
    a second mode, chosen by storing the smaller colour first, with three colours and the fourth
    index transparent black. texture2ddecoder 1.0.6 applies that mode to DXT5 as well: a DXT5 block
    whose first colour is not the larger came out with black texels (and its third colour as the
    midpoint). Zero Company's compressor stores flat blocks as colour, same colour, index 3 often
    enough: 128 pixel tiles of colour masks came out black or peppered, and the outfit showed its
    unpainted base in a square there (the "square patches": 2026-11-30)."""
    bw, bh = max(1, (width + 3) // 4), max(1, (height + 3) // 4)
    blocks = np.frombuffer(blob, np.uint8)[: bw * bh * 16].reshape(bh * bw, 16)
    ends = blocks[:, 8:12].astype(np.uint32)
    packed = np.stack([ends[:, 0] | (ends[:, 1] << 8), ends[:, 2] | (ends[:, 3] << 8)], axis=1)       # (n, 2) 565
    r, g, b = (packed >> 11) & 31, (packed >> 5) & 63, packed & 31
    two = np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], axis=-1)          # (n, 2, 3)
    palette = np.stack([two[:, 0], two[:, 1], (2 * two[:, 0] + two[:, 1] + 1) // 3, (two[:, 0] + 2 * two[:, 1] + 1) // 3],
                       axis=1).astype(np.uint8)                                                    # (n, 4, 3)
    bits = blocks[:, 12:16].astype(np.uint32)
    bits = bits[:, 0] | (bits[:, 1] << 8) | (bits[:, 2] << 16) | (bits[:, 3] << 24)
    index = (bits[:, None] >> (2 * np.arange(16, dtype=np.uint32))[None, :]) & 3                      # (n, 16), row by row
    texels = palette[np.arange(len(blocks))[:, None], index]                                          # (n, 16, 3)
    image = texels.reshape(bh, bw, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 3)
    return image[:height, :width]


DECODERS = {
    "PF_DXT1": texture2ddecoder.decode_bc1,
    "PF_DXT5": texture2ddecoder.decode_bc3,
    "PF_BC5": texture2ddecoder.decode_bc5,
    "PF_BC4": texture2ddecoder.decode_bc4,
    "PF_BC7": texture2ddecoder.decode_bc7,
}
BLOCK_BYTES = {"PF_DXT1": 8, "PF_BC4": 8, "PF_DXT5": 16, "PF_BC5": 16, "PF_BC7": 16}
INLINE_TAIL = 24        # bytes after an inline texture's pixels (decode_texture)


class Reader:
    def __init__(self, data, pos):
        self.data = data
        self.pos = pos

    def u32(self):
        value = struct.unpack_from("<I", self.data, self.pos)[0]
        self.pos += 4
        return value

    def i32(self):
        value = struct.unpack_from("<i", self.data, self.pos)[0]
        self.pos += 4
        return value

    def u8(self):
        value = self.data[self.pos]
        self.pos += 1
        return value

    def array_u32(self):
        count = self.i32()
        values = list(struct.unpack_from(f"<{count}I", self.data, self.pos))
        self.pos += count * 4
        return values

    def fstring(self):
        length = self.i32()
        text = self.data[self.pos : self.pos + length].rstrip(b"\0").decode()
        self.pos += length
        return text


def morton_decode(address):
    def compact(value):
        value &= 0x55555555
        value = (value | (value >> 1)) & 0x33333333
        value = (value | (value >> 2)) & 0x0F0F0F0F
        value = (value | (value >> 4)) & 0x00FF00FF
        value = (value | (value >> 8)) & 0x0000FFFF
        return value

    return compact(address), compact(address >> 1)


def parse(asset):
    body = asset[header_size(asset):]
    at = body.find(b"PF_")
    reader = Reader(body, at - 4)
    fmt = reader.fstring()
    first_mip = reader.i32()
    mip_count = reader.i32()
    if mip_count != 0:
        sx, sy = struct.unpack_from("<ii", body, at - 16)
        return {"virtual": False, "format": fmt, "width": sx, "height": sy, "mips": mip_count, "first": first_mip}
    if reader.u32() != 1:
        raise SystemExit("texture is not virtual")
    vt = {"virtual": True, "format": fmt}
    reader.u32()  # bCooked
    vt["layers"] = reader.u32()
    vt["blocks"] = (reader.u32(), reader.u32())
    vt["tile"] = reader.u32()
    vt["border"] = reader.u32()
    vt["tile_layer_offsets"] = reader.array_u32()
    vt["mips"] = reader.u32()
    vt["width"] = reader.u32()
    vt["height"] = reader.u32()
    vt["chunk_per_mip"] = reader.array_u32()
    vt["base_per_mip"] = reader.array_u32()
    offsets = []
    for _ in range(reader.i32()):
        width, height, max_address = reader.u32(), reader.u32(), reader.u32()
        addresses = reader.array_u32()
        values = reader.array_u32()
        offsets.append((width, height, max_address, addresses, values))
    vt["tile_offsets"] = offsets
    vt["tile_index_per_chunk"] = reader.array_u32()
    vt["tile_index_per_mip"] = reader.array_u32()
    vt["tile_offset_in_chunk"] = reader.array_u32()
    vt["layer_types"] = [reader.fstring() for _ in range(vt["layers"])]
    return vt


def tile_offset(entry, address):
    _width, _height, _max, addresses, values = entry
    block = 0
    for index, start in enumerate(addresses):
        if start <= address:
            block = index
    base = values[block]
    if base == 0xFFFFFFFF:
        return None
    return base + address - addresses[block]


def chunk_starts(bulk, vt):
    """Chunks are packed back to back; each mip's base offset is inside its chunk."""
    per_tile = vt["tile_layer_offsets"][-1]
    starts = {}
    cursor = 0
    for mip in range(vt["mips"]):
        chunk = vt["chunk_per_mip"][mip]
        if chunk in starts:
            continue
        starts[chunk] = cursor
        tiles = 0
        for other in range(vt["mips"]):
            if vt["chunk_per_mip"][other] != chunk:
                continue
            width, height = vt["tile_offsets"][other][0], vt["tile_offsets"][other][1]
            tiles = max(tiles, vt["base_per_mip"][other] + width * height * per_tile)
        cursor += tiles
    if cursor != len(bulk):
        raise SystemExit(f"chunk layout {cursor} != bulk {len(bulk)}")
    return starts


def decode_blocks(fmt, blob, width, height):
    if fmt == "PF_B8G8R8A8":
        return np.frombuffer(blob, dtype=np.uint8)[: width * height * 4].reshape(height, width, 4)[:, :, [2, 1, 0, 3]]
    if fmt not in DECODERS:
        raise SystemExit(f"unsupported pixel format {fmt}")
    raw = DECODERS[fmt](blob, width, height)
    image = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)[:, :, [2, 1, 0, 3]]
    if fmt == "PF_DXT5":
        # the library's alpha is right; its colours are not where a block's first colour is not the larger
        image = image.copy()
        image[..., :3] = bc3_colours(blob, width, height)
    return image


def decode_vt(bulk, vt, mip=0):
    fmt = vt["layer_types"][0]
    tile, border = vt["tile"], vt["border"]
    physical = tile + 2 * border
    per_tile = vt["tile_layer_offsets"][-1]
    starts = chunk_starts(bulk, vt)
    entry = vt["tile_offsets"][mip]
    width_tiles, height_tiles = entry[0], entry[1]
    image = np.zeros((height_tiles * tile, width_tiles * tile, 4), dtype=np.uint8)
    base = starts[vt["chunk_per_mip"][mip]] + vt["base_per_mip"][mip]
    for address in range(entry[2]):
        x, y = morton_decode(address)
        if x >= width_tiles or y >= height_tiles:
            continue
        offset = tile_offset(entry, address)
        if offset is None:
            continue
        at = base + offset * per_tile
        pixels = decode_blocks(fmt, bulk[at : at + per_tile], physical, physical)
        image[y * tile : (y + 1) * tile, x * tile : (x + 1) * tile] = pixels[border : border + tile, border : border + tile]
    scale = 1 << mip
    return image[: max(1, vt["height"] // scale), : max(1, vt["width"] // scale)]


def decode_regular(bulk, info):
    """Streamed 2D texture: the .ubulk starts with the largest streamed mip."""
    fmt, width, height = info["format"], info["width"], info["height"]
    per_block = BLOCK_BYTES.get(fmt, 0)
    for _ in range(8):
        size = (max(1, width // 4) * max(1, height // 4) * per_block) if per_block else width * height * 4
        if size <= len(bulk):
            return decode_blocks(fmt, bulk[:size], width, height)
        width, height = max(1, width // 2), max(1, height // 2)
    raise SystemExit("bulk data too small for any mip")


def decode_texture(uasset_path):
    info = parse(uasset_path.read_bytes())
    bulk_path = uasset_path.with_suffix(".ubulk")
    if not bulk_path.exists():
        # Inline: a small texture's pixels are in the asset itself (Zero Company's menu thumbnails,
        # 128 x 128, one level). Its one level is the last thing in the file before a 24 byte tail.
        data = uasset_path.read_bytes()
        fmt, width, height = info.get("format"), info.get("width", 0), info.get("height", 0)
        per_block = BLOCK_BYTES.get(fmt, 0)
        size = (max(1, width // 4) * max(1, height // 4) * per_block) if per_block else width * height * 4
        if info.get("virtual") or not size or size + INLINE_TAIL > len(data) or (not per_block and fmt != "PF_B8G8R8A8"):
            raise SystemExit(f"{uasset_path.name}: no .ubulk, and not a plain inline texture")
        return decode_blocks(fmt, data[-size - INLINE_TAIL:-INLINE_TAIL], width, height), info
    bulk = bulk_path.read_bytes()
    image = decode_vt(bulk, info) if info["virtual"] else decode_regular(bulk, info)
    return image, info


# ---------------------------------------------------------------- composite

def to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def load_png(path, size, mode="RGB"):
    image = Image.open(path)
    image = image.convert("RGBA").convert(mode) if mode == "RGB" else image.convert(mode)
    if image.size != (size, size):
        # Channel by channel: Pillow scales RGBA premultiplied by alpha, and a tint mask's alpha is a
        # mask of its own, often all zero, which wiped out the other three (78 masks did).
        image = Image.merge(image.mode, [band.resize((size, size), Image.LANCZOS) for band in image.split()])
    return np.asarray(image, dtype=np.float64) / 255.0


def composite(d_png, tint_png, n_png, colors, size, crease=0.2):
    """colors: list of up to 4 linear RGB tuples for Tint R/G/B/A (None = channel unused)."""
    base = to_linear(load_png(d_png, size))
    factor = np.ones(base.shape[:2] + (1,))
    if tint_png is not None:
        tint = load_png(tint_png, size, "RGBA")
        used = [i for i, c in enumerate(colors[:4]) if c is not None]
        if 3 in used and np.all(tint[..., 3] > 0.99):
            used.remove(3)  # opaque alpha means no fourth mask
        masks = np.clip(tint[..., used], 0.0, 1.0)
        total = np.clip(masks.sum(axis=2, keepdims=True), 0.0, 1.0)
        factor = 1.0 - total
        for k, channel in enumerate(used):
            factor = factor + masks[..., k : k + 1] * (2.0 * np.array(colors[channel][:3]))
    albedo = base * factor
    if n_png is not None and crease:
        normal = load_png(n_png, size)
        nx = normal[..., 0] * 2 - 1
        ny = normal[..., 1] * 2 - 1
        nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
        albedo *= ((1 - crease) + crease * nz)[..., None]
    return Image.fromarray((to_srgb(albedo) * 255 + 0.5).astype(np.uint8))
