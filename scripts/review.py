"""Compare registered orthographic camera normals. No scene access required."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

Bits: TypeAlias = NDArray[np.bool_]
Float: TypeAlias = NDArray[np.float32]
Byte: TypeAlias = NDArray[np.uint8]
Region: TypeAlias = tuple[int, int, int, int]
Shape: TypeAlias = tuple[int, int]
Record: TypeAlias = dict[str, object]

MISSING, EXTRA = (255, 145, 38), (58, 157, 255)
LEVELS = (0, 5, 12, 25, 50)
COLORS = ((15, 25, 78), (30, 98, 225), (0, 205, 176), (255, 215, 54), (217, 47, 23))


def png(path: Path, mode: str, shape: Shape | None) -> Byte:
    with path.open("rb") as stream:
        header = stream.read(26)
        if (len(header) != 26 or header[:8] != b"\x89PNG\r\n\x1a\n"
                or header[12:16] != b"IHDR"
                or (header[24:26] not in ((b"\x08\x02",) if mode == "RGB"
                                           else (b"\x01\x00", b"\x08\x00")))):
            raise ValueError(f"{path}: expected {mode} PNG, RGB8 normals or binary grayscale mask")
        stream.seek(0)
        with Image.open(stream) as im:
            if getattr(im, "is_animated", False) or "transparency" in im.info:
                raise ValueError(f"{path}: use one frame without transparency")
            if shape is not None and (im.height, im.width) != shape:
                raise ValueError(f"{path}: expected height and width {shape}")
            return np.asarray(im.convert(mode), dtype=np.uint8)


def mask(path: Path, shape: Shape | None = None) -> Bits:
    data = png(path, "L", shape)
    if np.any((data != 0) & (data != 255)):
        raise ValueError(f"{path}: mask values must be 0 or 255")
    return data == 255


def normals(path: Path, visible: Bits, green: str, min_z: float) -> tuple[Float, Bits]:
    n = png(path, "RGB", (visible.shape[0], visible.shape[1])).astype(np.float32)
    n /= 127.5
    n -= 1.0
    if green == "down":
        n[..., 1] *= -1
    length: Float = np.sqrt(np.einsum("...i,...i->...", n, n))
    n /= length[..., None]  # RGB8 cannot encode a zero vector.
    valid = visible & (length > 0.8) & (length < 1.2) & (n[..., 2] > min_z)
    return n, valid


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def spread(bits: Bits, radius: int) -> Bits:
    """Dilation by an integer-radius disk, with no wrap across image borders."""
    if radius == 0:
        return bits
    h, w = bits.shape
    pad = np.pad(bits, radius)
    result = np.zeros_like(bits)
    for a in range(-radius, radius + 1):
        half = math.isqrt(radius * radius - a * a)
        for b in range(-half, half + 1):
            y, x = radius + a, radius + b
            result |= pad[y:y+h, x:x+w]
    return result


def interior(bits: Bits, radius: int) -> Bits:
    if radius == 0:
        return bits
    inner = ~spread(~bits, radius)
    inner[:radius] = inner[-radius:] = False
    inner[:, :radius] = inner[:, -radius:] = False
    return inner


def degrees(a: Float, b: Float) -> Float:
    # The half-angle form is accurate even for small deviations and identical inputs.
    d = a - b
    chord: Float = np.sqrt(np.einsum("...i,...i->...", d, d))
    return np.rad2deg(2.0 * np.arcsin(np.minimum(1.0, chord * 0.5)))


def creases(n: Float, support: Bits, threshold: float) -> Bits:
    marks = np.zeros_like(support)
    for axis in (0, 1):
        p = np.swapaxes(n, 0, axis)
        s = np.swapaxes(support, 0, axis)
        m = np.swapaxes(marks, 0, axis)
        hit = s[:-1] & s[1:] & (degrees(p[:-1], p[1:]) >= threshold)
        m[:-1] |= hit
        m[1:] |= hit
    return marks


def heat(angle: Float, valid: Bits) -> Byte:
    rgb = np.zeros((*valid.shape, 3), dtype=np.uint8)
    for i, colors in enumerate(zip(*COLORS)):
        rgb[..., i] = np.rint(np.interp(angle, LEVELS, colors)).astype(np.uint8)
    rgb[~valid] = 0
    return rgb


def mono(intensity: Float, valid: Bits) -> Byte:
    pixels = np.rint(20 + np.clip(intensity, 0, 1) * 235).astype(np.uint8)
    pixels[~valid] = 0
    return pixels


def region_slice(rect: Region) -> tuple[slice, slice]:
    x, y, w, h = rect
    return slice(y, y+h), slice(x, x+w)


def stats(field: Float, valid: Bits) -> Record:
    values = field[valid]
    result: Record = {"n": int(values.size)}
    for key, p in (("median", 50), ("p90", 90), ("p95", 95), ("max", 100)):
        result[key] = float(np.percentile(values, p)) if values.size else None
    return result


def compare(args: argparse.Namespace) -> None:
    out = Path(args.out)
    if out.exists():
        raise ValueError(f"{out}: output already exists")
    if not (0 <= args.min_z < 1 and 0 < args.edge_deg <= 180 and 0 < args.cycles <= 100):
        raise ValueError("Require 0 <= min-z < 1, 0 < edge-deg <= 180, 0 < cycles <= 100")
    if not (0 <= args.radius <= 12 and 0 <= args.inset <= 12):
        raise ValueError("radius and inset must be in 0..12")
    ref = mask(args.ref_mask)
    h, w = ref.shape
    model = mask(args.model_mask, (h, w))
    regions: list[Region] = [(0, 0, w, h)]
    for x, y, rw, rh in args.region:
        if min(x, y) < 0 or min(rw, rh) <= 0 or x+rw > w or y+rh > h:
            raise ValueError("region must fit inside the image")
        regions.append((x, y, rw, rh))
    if any(not (0 <= x < w and 0 <= y < h) for x, y in args.pick):
        raise ValueError("pick outside image")
    overlap = ref & model
    layer = mask(args.same_layer, (h, w)) if args.same_layer else None
    common = overlap if layer is None else overlap & layer
    face: NDArray[np.int64] | None = None
    if args.face_ids:
        data: object = np.load(args.face_ids, allow_pickle=False, mmap_mode="r")
        if not isinstance(data, np.ndarray):
            raise ValueError("face-ids must be a single NPY array")
        ids = cast(NDArray[Any], data)
        if (ids.shape != (h, w)
                or ids.dtype.kind not in "iu" or int(ids.min()) < -1 or int(ids.max()) > 2**53 - 1):
            raise ValueError("face-ids must be an H x W integer NPY with IDs in -1..2^53-1")
        face = ids.astype(np.int64, copy=False)

    sources: dict[str, Path] = {
        k: Path(getattr(args, k)) for k in (
            "reference", "geometry", "shading", "ref_mask", "model_mask", "same_layer", "face_ids"
        ) if getattr(args, k)
    }
    samples = {
        k: normals(sources[k], ref if k == "reference" else model, args.green, args.min_z)
        for k in ("reference", "geometry", "shading")
    }
    coverage = {
        "overlap": overlap, "ref_only": ref & ~model, "model_only": model & ~ref,
        "neither": ~(ref | model), "layer_excluded": overlap & ~common,
    }
    valid = np.copy(common)
    for name, (_, keep) in samples.items():
        coverage["invalid_" + name] = (ref if name == "reference" else model) & ~keep
        valid &= keep
    inside = interior(valid, args.inset)
    coverage.update(valid=valid, interior=inside)
    records: list[Record] = []
    for box in regions:
        roi = region_slice(box)
        records.append({"xywh": box, "coverage": {
            k: int(np.count_nonzero(v[roi])) for k, v in coverage.items()
        }})
    picks: list[Record] = []
    for x, y in args.pick:
        sample: Record = {"xy": [x, y], "coverage": [k for k, v in coverage.items() if v[y, x]],
                          "face_id": int(face[y, x]) if face is not None and model[y, x]
                          and face[y, x] >= 0 else None}
        picks.append(sample)

    report: Record = {
        "input_sha256": {k: digest(v) for k, v in sources.items()},
        "settings": {k: getattr(args, k) for k in
                     ("green", "min_z", "edge_deg", "inset", "radius", "cycles")},
        "layer_basis": "provided_mask" if layer is not None else "unverified",
        "regions": records, "picks": picks,
        "state": "measured" if inside.any() else "no_interior" if valid.any() else "no_overlap_samples",
    }
    out.mkdir(parents=True, exist_ok=False)
    tw = max(1, round(w * min(1.0, 340/w, 340/h)))
    th = max(1, round(h * min(1.0, 340/w, 340/h)))
    pitch = max(172, tw) + 8
    board = Image.new("RGB", (4 * pitch, 4 * (th + 30)), (30, 34, 40))
    draw = ImageDraw.Draw(board)

    def save(key: str, img: Byte, col: int, row: int) -> None:
        full = Image.fromarray(img)
        full.save(out / f"{key}.png")
        left, top = col * pitch + 4, row * (th + 30)
        draw.text((left, top + 5), key, fill="white")
        board.paste(full.resize((tw, th), Image.Resampling.NEAREST), (left, top + 24))

    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[overlap] = (150, 150, 150)
    canvas[coverage["ref_only"]] = MISSING
    canvas[coverage["model_only"]] = EXTRA
    canvas[coverage["layer_excluded"]] = (190, 84, 210)
    save("coverage", canvas, 3, 0)
    canvas.fill(0)
    canvas[common & ~valid] = (230, 90, 60)
    canvas[valid] = (140, 140, 140)
    canvas[inside] = (90, 214, 166)
    save("support", canvas, 3, 3)
    light = np.array([-0.78, 0.45, 0.43], dtype=np.float32)
    light /= np.linalg.norm(light)
    for col, (key, (n, keep)) in enumerate(samples.items()):
        save(f"{key}_light", mono(n @ light, keep), col, 0)
        for axis, letter in enumerate(("x", "y")):
            reflected = 2.0 * n[..., 2] * n[..., axis]
            wave = 0.5 + 0.5 * np.sin(math.tau * args.cycles * reflected)
            save(f"{key}_stripe_{letter}", mono(wave, keep), col, 1+axis)

    ref_n = samples["reference"][0]
    ref_edges = creases(ref_n, valid, args.edge_deg) & inside
    around_ref = spread(ref_edges, args.radius)
    for col, (first, second) in enumerate((
            ("reference", "geometry"), ("reference", "shading"), ("geometry", "shading"))):
        key = ("geometry_error", "shading_error", "gap")[col]
        angle = degrees(samples[first][0], samples[second][0])
        if not np.isfinite(angle).all() or angle.min() < 0 or angle.max() > 180:
            raise ValueError(f"invalid {key} degrees")
        save(key, heat(angle, valid), col, 3)
        for sample, (x, y) in zip(picks, args.pick):
            sample[key] = float(angle[y, x]) if valid[y, x] else None
        for row, box in zip(records, regions):
            roi = region_slice(box)
            row[key] = stats(angle[roi], inside[roi])
        angle[~valid] = np.nan
        np.save(out / f"{key}.npy", angle, allow_pickle=False)
        if first == "geometry":
            continue
        other = creases(samples[second][0], valid, args.edge_deg) & inside
        around_other = spread(other, args.radius)
        missing = ref_edges & ~around_other
        extra = other & ~around_ref
        matched = (ref_edges | other) & ~(missing | extra)
        smooth = inside & ~(around_ref | around_other)
        canvas.fill(0)
        canvas[matched] = (255, 255, 255)
        canvas[missing] = MISSING
        canvas[extra] = EXTRA
        save(f"{second}_edges", canvas, 3, col+1)
        for row, box in zip(records, regions):
            roi = region_slice(box)
            row[f"{second}_edges"] = {
                "ref_only": int(missing[roi].sum()), "model_only": int(extra[roi].sum()),
                "nearby_union": int(matched[roi].sum()),
            }
            row[f"{second}_away_from_edges"] = stats(angle[roi], smooth[roi])
    board.save(out / "overview.png")
    (out / "stats.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "geometry", "shading", "ref-mask", "model-mask", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--green", choices=("up", "down"), required=True)
    parser.add_argument("--same-layer", type=Path, help="Binary mask of verified same-surface pixels")
    parser.add_argument("--face-ids", type=Path, help="First-hit face IDs, H x W integer .npy")
    parser.add_argument("--pick", nargs=2, metavar=("X", "Y"), action="append", type=int, default=[])
    parser.add_argument("--region", nargs=4, metavar=("X", "Y", "W", "H"), action="append", type=int, default=[])
    parser.add_argument("--min-z", type=float, default=0.2)
    parser.add_argument("--inset", type=int, default=2, help="Interior erosion radius in pixels (0..12)")
    parser.add_argument("--radius", type=int, default=2, help="Edge proximity in pixels (0..12)")
    parser.add_argument("--edge-deg", type=float, default=20.0)
    parser.add_argument("--cycles", type=float, default=6.0, help="Stripe cycles per reflection component unit")
    args = parser.parse_args()
    try:
        compare(args)
    except (OSError, ValueError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

