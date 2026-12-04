"""AF-RC1 FROZEN IMAGE LAYER — deterministic PNG I/O on the stdlib.

Three AF-RC1 modules need pixels (camera calibration, the comparator,
the dry-run harness), so this is frozen with the contract rather than
owned by one of them.

WHY NOT PILLOW / OPENCV / SCIKIT-IMAGE

The project's installed dependency set is numpy 2.2.6 and trimesh
4.12.2; Pillow, OpenCV, SciPy and scikit-image are all absent. A
library that participates in a PASS/FAIL calculation has to be
version-pinned, deterministic for our operations and commercially
licensable, and adding one to read a PNG buys nothing that `zlib` in
the standard library does not already provide. PNG decoding is
lossless and fully specified, so a correct decoder is bit-exact by
construction — there is no filtering, colour management or resampling
policy to drift between versions.

Everything here is therefore stdlib (`zlib`, `struct`) plus numpy for
the array work, and every array it returns is deterministic given the
file bytes.

SCOPE

Read: 8- and 16-bit greyscale / greyscale+alpha / RGB / RGBA,
non-interlaced. That covers Blender's Workbench PNG output and the
tracked reference art. Interlaced (Adam7) and palette images raise a
clear error rather than being silently mis-decoded; nothing in this
project produces them.

Write: 8-bit RGB and greyscale, for overlay and error-map artefacts.
`compress_level` is pinned so a written file's bytes are reproducible.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from factory.rc1.contracts import RC1Error

PNGIO_VERSION = "af-rc1-pngio-0.1.0"

_SIGNATURE = b"\x89PNG\r\n\x1a\n"
#: pinned so identical pixels always produce identical file bytes
WRITE_COMPRESS_LEVEL = 6

_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_COLOUR_NAMES = {0: "greyscale", 2: "RGB", 3: "palette",
                 4: "greyscale+alpha", 6: "RGBA"}


class PngError(RC1Error):
    """A PNG could not be decoded deterministically."""


# ---------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------


def _chunks(data: bytes):
    if not data.startswith(_SIGNATURE):
        raise PngError("not a PNG (bad signature)")
    offset = len(_SIGNATURE)
    end = len(data)
    while offset < end:
        if offset + 8 > end:
            raise PngError("truncated PNG chunk header")
        (length,) = struct.unpack(">I", data[offset:offset + 4])
        kind = data[offset + 4:offset + 8]
        start = offset + 8
        stop = start + length
        if stop + 4 > end:
            raise PngError(f"truncated {kind!r} chunk")
        yield kind, data[start:stop]
        offset = stop + 4


def _undo_filter(raw: bytes, width: int, height: int, channels: int,
                 bit_depth: int) -> np.ndarray:
    """Reverse the five PNG scanline filters (RFC 2083 s6).

    Done in int16 and masked back to the sample width so the additions
    wrap exactly as the specification requires.
    """
    sample_bytes = 1 if bit_depth == 8 else 2
    stride = width * channels * sample_bytes
    bpp = max(1, channels * sample_bytes)
    expected = (stride + 1) * height
    if len(raw) < expected:
        raise PngError(
            f"decompressed PNG data is {len(raw)} bytes; "
            f"{expected} expected for {width}x{height}")
    out = np.zeros((height, stride), dtype=np.uint8)
    previous = np.zeros(stride, dtype=np.uint8)
    position = 0
    for row in range(height):
        filter_type = raw[position]
        position += 1
        line = np.frombuffer(raw, dtype=np.uint8, count=stride,
                             offset=position).copy()
        position += stride
        if filter_type == 0:
            pass
        elif filter_type == 1:            # Sub
            for i in range(bpp, stride):
                line[i] = (int(line[i]) + int(line[i - bpp])) & 0xFF
        elif filter_type == 2:            # Up
            line = ((line.astype(np.int16)
                     + previous.astype(np.int16)) & 0xFF
                    ).astype(np.uint8)
        elif filter_type == 3:            # Average
            for i in range(stride):
                left = int(line[i - bpp]) if i >= bpp else 0
                line[i] = (int(line[i])
                           + ((left + int(previous[i])) >> 1)) & 0xFF
        elif filter_type == 4:            # Paeth
            for i in range(stride):
                left = int(line[i - bpp]) if i >= bpp else 0
                up = int(previous[i])
                upleft = int(previous[i - bpp]) if i >= bpp else 0
                estimate = left + up - upleft
                da, db, dc = (abs(estimate - left), abs(estimate - up),
                              abs(estimate - upleft))
                if da <= db and da <= dc:
                    predictor = left
                elif db <= dc:
                    predictor = up
                else:
                    predictor = upleft
                line[i] = (int(line[i]) + predictor) & 0xFF
        else:
            raise PngError(
                f"unknown PNG filter type {filter_type} on row {row}")
        out[row] = line
        previous = line
    return out


def read_png(path) -> np.ndarray:
    """Decode a PNG to a (H, W, C) uint8/uint16 array.

    Channels are whatever the file carries (1, 2, 3 or 4). No colour
    management, no premultiplication, no resampling — the returned
    array is the file's samples.
    """
    path = Path(path)
    data = path.read_bytes()
    header = None
    idat = bytearray()
    for kind, payload in _chunks(data):
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", payload)
        elif kind == b"IDAT":
            idat += payload
        elif kind == b"IEND":
            break
    if header is None:
        raise PngError(f"{path.name}: no IHDR chunk")
    width, height, bit_depth, colour, compression, filt, interlace = header
    if compression != 0 or filt != 0:
        raise PngError(
            f"{path.name}: unsupported compression/filter method "
            f"({compression}/{filt})")
    if interlace != 0:
        raise PngError(
            f"{path.name}: interlaced (Adam7) PNGs are not supported; "
            f"nothing in this project produces them and a partial "
            f"decoder would mis-measure silently")
    if colour == 3:
        raise PngError(
            f"{path.name}: palette PNGs are not supported; re-export "
            f"as greyscale or RGB")
    if colour not in _CHANNELS:
        raise PngError(f"{path.name}: unknown colour type {colour}")
    if bit_depth not in (8, 16):
        raise PngError(
            f"{path.name}: bit depth {bit_depth} is not supported "
            f"(8 or 16 only); sub-byte depths need bit unpacking that "
            f"nothing here emits")
    if width == 0 or height == 0:
        raise PngError(f"{path.name}: zero-sized image")

    channels = _CHANNELS[colour]
    raw = zlib.decompress(bytes(idat))
    planes = _undo_filter(raw, width, height, channels, bit_depth)
    if bit_depth == 8:
        return planes.reshape(height, width, channels)
    big_endian = planes.reshape(height, width, channels, 2)
    return ((big_endian[..., 0].astype(np.uint16) << 8)
            | big_endian[..., 1].astype(np.uint16))


def read_png_info(path) -> dict:
    """Header-only read: dimensions, bit depth and colour type without
    decompressing the pixels. Reference packages record dimensions,
    and reading 25 bytes to get them beats decoding a 3 MB image."""
    path = Path(path)
    with open(path, "rb") as handle:
        head = handle.read(33)
    if not head.startswith(_SIGNATURE):
        raise PngError(f"{path.name}: not a PNG (bad signature)")
    if head[12:16] != b"IHDR":
        raise PngError(f"{path.name}: first chunk is not IHDR")
    width, height, bit_depth, colour, _c, _f, interlace = \
        struct.unpack(">IIBBBBB", head[16:29])
    return {
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "colour_type": colour,
        "colour_name": _COLOUR_NAMES.get(colour, f"type-{colour}"),
        "channels": _CHANNELS.get(colour),
        "interlaced": bool(interlace),
    }


# ---------------------------------------------------------------------
# Deriving comparable arrays
# ---------------------------------------------------------------------

#: Rec. 709 luma weights, applied in float64 then rounded once.
_LUMA = (0.2126, 0.7152, 0.0722)


def to_luma(image: np.ndarray) -> np.ndarray:
    """Collapse any decoded array to float64 luma in [0, 1].

    Alpha is dropped, not composited: AF-RC1 measures silhouettes and
    landmarks against an opaque render background, and compositing
    against an assumed backdrop would invent pixels.
    """
    array = np.asarray(image)
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3:
        raise PngError(f"expected (H, W, C), got shape {array.shape}")
    maximum = 65535.0 if array.dtype == np.uint16 else 255.0
    channels = array.shape[2]
    values = array.astype(np.float64) / maximum
    if channels in (1, 2):
        return values[:, :, 0]
    return (values[:, :, 0] * _LUMA[0] + values[:, :, 1] * _LUMA[1]
            + values[:, :, 2] * _LUMA[2])


def alpha_channel(image: np.ndarray) -> np.ndarray | None:
    """The alpha plane in [0, 1], or None if the image has none."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] not in (2, 4):
        return None
    maximum = 65535.0 if array.dtype == np.uint16 else 255.0
    return array[:, :, -1].astype(np.float64) / maximum


# ---------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------


def _chunk(kind: bytes, payload: bytes) -> bytes:
    return (struct.pack(">I", len(payload)) + kind + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))


def write_png(path, image: np.ndarray) -> Path:
    """Write an 8-bit greyscale or RGB PNG deterministically.

    Every scanline uses filter type 0 and the compression level is
    pinned, so identical pixels always produce identical bytes — an
    artefact's own SHA-256 is then a usable evidence hash.
    """
    array = np.asarray(image)
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3 or array.shape[2] not in (1, 3):
        raise PngError(
            f"write_png takes (H, W) or (H, W, 3); got {array.shape}")
    if array.dtype != np.uint8:
        if np.issubdtype(array.dtype, np.floating):
            array = np.clip(array, 0.0, 1.0)
            array = np.rint(array * 255.0).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)
    height, width, channels = array.shape
    colour = 0 if channels == 1 else 2
    header = struct.pack(">IIBBBBB", width, height, 8, colour, 0, 0, 0)
    rows = np.zeros((height, width * channels + 1), dtype=np.uint8)
    rows[:, 1:] = array.reshape(height, width * channels)
    body = zlib.compress(rows.tobytes(), WRITE_COMPRESS_LEVEL)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_SIGNATURE + _chunk(b"IHDR", header)
                     + _chunk(b"IDAT", body) + _chunk(b"IEND", b""))
    return path
