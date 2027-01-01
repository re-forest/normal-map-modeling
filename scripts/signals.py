"""Orthographic normal measurements. Coordinates are column/right, row/down, height/toward camera."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Literal, overload

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw


Float = NDArray[np.float32]
Byte = NDArray[np.uint8]
Bits = NDArray[np.bool_]
Report = dict[str, object]


STATUS = ("outside", "invalid", "untested", "weak", "agree", "conflict")
EDGE = ("invalid", "smooth", "convex", "concave", "unsigned", "step", "possible_step")
STATE_RGB = [(0, 0, 0), (186, 92, 210), (91, 102, 123), (249, 211, 97),
             (67, 196, 160), (255, 92, 60)]
EDGE_RGB = [(0, 0, 0), (32, 39, 51), (255, 160, 64), (85, 190, 255),
            (246, 239, 191), (235, 73, 194), (169, 142, 247)]


@overload
def read_png(path: Path, kind: Literal["normal", "depth"], hashes: dict[str, str]) -> Float: ...
@overload
def read_png(path: Path, kind: Literal["mask"], hashes: dict[str, str]) -> Bits: ...
def read_png(path: Path, kind: str, hashes: dict[str, str]) -> Float | Bits:
    data = path.read_bytes()
    hashes[kind] = hashlib.sha256(data).hexdigest()
    fmt = {"normal": [(8, 2)], "mask": [(1, 0), (8, 0)], "depth": [(8, 0), (16, 0)]}
    with Image.open(io.BytesIO(data)) as image:
        if (image.format != "PNG" or getattr(image, "n_frames", 1) != 1 or "transparency" in image.info
                or tuple(data[24:26]) not in fmt[kind]):
            raise ValueError(f"{kind}: expected single opaque PNG, (bit depth, color type) in {fmt[kind]}")
        if kind == "mask":
            pixels = np.asarray(image.convert("L"))
            if np.any((pixels != 0) & (pixels != 255)):
                raise ValueError("Expected a binary mask (0, 255)")
            return pixels > 0
        pixels = np.array(image, dtype=np.float32)
        if kind == "depth":
            pixels /= (1 << data[24]) - 1
            return pixels
        return pixels / 127.5 - 1


def edge_maps(n: Float, ok: Bits, depth: Float | None, args: argparse.Namespace) -> tuple[Byte, Float, Float]:
    """Each column of the output represents the half pixel to its right. Transpose for rows."""
    shape = (ok.shape[0], ok.shape[1] - 1)
    angle = np.empty(shape, np.float32)
    turn = np.empty_like(angle)
    kind = np.empty(shape, np.uint8)
    for i in range(0, len(ok), 128):
        s = slice(i, i + 128)
        a, b = n[s, :-1], n[s, 1:]
        # Chord lengths give the full angle even for nearly parallel normals.
        phi = np.degrees(2 * np.arctan2(np.linalg.norm(b - a, axis=-1),
                                         np.linalg.norm(b + a, axis=-1)))
        delta = np.diff(np.degrees(np.arctan2(n[s, :, 0], n[s, :, 2])), axis=1)
        code = np.select([phi < args.crease, abs(delta) < .25 * phi, delta > 0], [1, 4, 2], 3)
        if depth is not None:
            dz = np.diff(depth[s], axis=1)
            valid = ok[s, :-1] & ok[s, 1:]
            ramps = np.pad(np.where(valid, dz, 0), ((0, 0), (1, 1)))
            left = np.sign(dz) * ramps[:, :-2]
            right = np.sign(dz) * ramps[:, 2:]
            jump = abs(dz)
            # A near-adjacent second step can mimic continuation on just one side.
            code[(jump >= args.step) & (jump - np.minimum(left, right) >= args.step)] = 6
            code[jump - np.maximum(0, np.maximum(left, right)) >= args.step] = 5
        code[~(ok[s, :-1] & ok[s, 1:])] = 0
        kind[s] = code
        angle[s] = np.where(code > 0, phi, np.nan)
        turn[s] = np.where((code > 0) & (code < 5), delta, np.nan)
    return kind, angle, turn


def geometry(n: Float, status: Byte, depth: Float | None, smooth: Bits,
             pitch: list[float], green: int) -> tuple[Float, Float, Report]:
    """Symmetric shape operator in an orthonormal frame of the sloped graph z(x,y)."""
    h, w = status.shape
    sx, sy = pitch
    curvature = np.empty((h, w, 2), np.float32)
    axes = np.empty((h, w, 2, 2), np.float32)
    curvature.fill(np.nan)
    axes.fill(np.nan)
    curl, cosine = np.zeros(2), np.zeros(2)
    count = voters = 0
    for start in range(1, h - 1, 96):
        rows, cols = np.nonzero(smooth[start - 1:start + 95])
        rows += start
        cols += 1
        if not len(rows):
            continue
        def slopes(y: int, x: int) -> Float:
            samples = n[rows + y, cols + x]
            return -samples[:, :2] / samples[:, 2:]

        center = slopes(0, 0)
        horizontal = (slopes(0, 1) - slopes(0, -1)) / (2 * sx)
        vertical = (slopes(1, 0) - slopes(-1, 0)) / (2 * sy)
        p, q = center[:, 0], center[:, 1]
        px, qx = horizontal[:, 0], horizontal[:, 1]
        py, qy = vertical[:, 0], vertical[:, 1]
        count += len(rows)
        for j, sign in enumerate((green, -green)):
            curl[j] += np.square(py - sign * qx).sum(dtype=np.float64)
        if depth is not None:
            dx = (depth[rows, cols + 1] - depth[rows, cols - 1]) / (2 * sx)
            dy = (depth[rows + 1, cols] - depth[rows - 1, cols]) / (2 * sy)
            scale = np.hypot(dx, dy) * np.hypot(p, q)
            tested = (scale > 0) & (np.hypot(p, q) > .01)
            voters += int(tested.sum())
            for j, sign in enumerate((green, -green)):
                c = (p * dx + sign * q * dy)[tested] / scale[tested]
                cosine[j] += c.sum(dtype=np.float64)
                if sign == 1:
                    status[rows[tested], cols[tested]] = np.select([c > .25, c < -.25], [4, 5], 3)

        # Columns of B = [[u, v], [0, t]] lift to orthonormal surface tangents.
        # K = -nz B.T Hessian(z) B, positive for a dome facing the viewer.
        nz = n[rows, cols, 2]
        u = 1 / np.hypot(1, p)
        v, t = -p * q * u * nz, nz / u
        mixed = (py + qx) * .5
        a = -nz * u * u * px
        b = -nz * u * (v * px + t * mixed)
        d = -nz * (px * v * v + 2 * mixed * v * t + qy * t * t)
        separation = np.hypot(a - d, 2 * b)
        curvature[rows, cols, 0] = (a + d + separation) * .5
        curvature[rows, cols, 1] = (a + d - separation) * .5
        reliable = separation > np.maximum(abs(py - qx) * nz**2, .5 / (127.5 * min(pitch)))
        theta = .5 * np.arctan2(2 * b, a - d)
        for j, alpha in enumerate((theta, theta + math.pi / 2)):
            x = (u * np.cos(alpha) + v * np.sin(alpha)) / sx
            y = t * np.sin(alpha) / sy
            vec = np.stack((x, y), axis=1) / np.hypot(x, y)[:, None]
            axes[rows[reliable], cols[reliable], j] = vec[reliable]

    error = np.sqrt(curl / max(1, count))
    mean = cosine / max(1, voters)
    cv = None if count < 24 or min(error) >= .7 * max(error) else ("up", "down")[error.argmin()]
    dv = None if voters < 24 or max(mean) < .25 or abs(mean[0]-mean[1]) < .2 else ("up", "down")[mean.argmax()]
    supplied = "up" if green == 1 else "down"
    info: Report = dict(supplied=supplied, order=["up", "down"], curl_count=count,
                curl_rms=error.tolist() if count else None, curl_hint=cv,
                depth_count=voters, mean_cos=mean.tolist() if voters else None, depth_hint=dv,
                warning=any(v and v != supplied for v in (cv, dv))
                or bool(voters and np.count_nonzero(status == 5) > .8 * voters))
    return curvature, axes, info


def section(points: list[int], n: Float, status: Byte, depth: Float | None,
            ex: Byte, ey: Byte, args: argparse.Namespace) -> Report:
    x0, y0, x1, y1 = points
    count = max(abs(x1 - x0), abs(y1 - y0))
    a, b = (x1 - x0) * args.pitch[0], (y1 - y0) * args.pitch[1]
    length = math.hypot(a, b)
    tilt: list[float] = []
    values: list[float] = []
    gaps: list[list[str]] = []
    sites: list[tuple[int, int, int, int]] = []
    for j in range(count + 1):
        x, rx = divmod(x0 * count + j * (x1 - x0), count)
        y, ry = divmod(y0 * count + j * (y1 - y0), count)
        sites.append((x, y, x + bool(rx), y + bool(ry)))
        weights = [(i, k, wx * wy / count**2) for i, wx in ((x, count-rx), (x+1, rx))
                   for k, wy in ((y, count-ry), (y+1, ry)) if wx and wy]
        if (any(status[k, i] <= 1 for i, k, _ in weights)
                or (rx and np.any(ex[y:y+1+bool(ry), x] != 1))
                or (ry and np.any(ey[y, x:x+1+bool(rx)] != 1))):
            tilt.append(math.nan)
            values.append(math.nan)
        else:
            vec = np.sum([float(w) * n[k, i] for i, k, w in weights], axis=0)
            tilt.append(math.atan2((a * vec[0] + b * vec[1]) / length, vec[2]))
            values.append(math.nan if depth is None else sum(w * float(depth[k, i]) for i, k, w in weights))
        if j:
            # Include both traversals of a diagonal and every bilinear support site.
            before, after = sites[-2:]
            l, top = min(before[0], after[0]), min(before[1], after[1])
            r, bottom = max(before[2], after[2]), max(before[3], after[3])
            states = np.unique(status[top:bottom+1, l:r+1])
            reasons = {STATUS[int(z)] for z in states if z in (0, 1, 5)}
            for grid in (ex[top:bottom+1, l:r], ey[top:bottom, l:r+1]):
                for z in np.unique(grid):
                    if z >= 2:
                        reasons.add("crease" if z < 5 else EDGE[int(z)])
            gaps.append(sorted(reasons))

    windows: list[Report] = []
    spans: list[int] = args.spans
    for span in sorted(set(spans)):
        for start in range(count + 1 - span):
            stop = start + span
            blocks = sorted(set[str]().union(*gaps[start:stop]))
            row: Report = dict(start=start, stop=stop, blocked=blocks)
            if not blocks or blocks == ["conflict"]:
                angles = tilt[start:stop+1]
                sec = [1 / math.cos(t) for t in angles]
                arc = (sum(sec) - (sec[0] + sec[-1]) * .5) * length / count
                change = angles[-1] - angles[0]
                row["normal_only" if blocks else "measurement"] = dict(
                    turn_deg=math.degrees(change), arc=arc, curvature=change / arc)
            windows.append(row)
    chords: list[Report] = []
    if depth is not None and (a == 0 or b == 0):
        for i in range(3, count - 3):
            if "crease" not in gaps[i]:
                continue
            reasons = set[str]().union(*gaps[i-3:i+4]) - {"crease"}
            if reasons:
                chords.append(dict(after=i, blocked=sorted(reasons)))
            else:
                mid = (values[i] + values[i+1]) * .5
                chords.append(dict(after=i, inner=mid-(values[i-1]+values[i+2])*.5,
                                   outer=mid-(values[i-3]+values[i+4])*.5))
    return dict(endpoints=points, intervals=count, gaps=gaps, chords=chords,
                tilt_deg=[math.degrees(t) if math.isfinite(t) else None for t in tilt],
                near_depth=[v if math.isfinite(v) else None for v in values] if depth is not None else None,
                windows=windows)


def render(out: Path, status: Byte, ex: Byte, ey: Byte, k: Float, axes: Float) -> None:
    Image.fromarray(np.array(STATE_RGB, np.uint8)[status]).save(out / "status.png")
    h, w = status.shape
    colors = np.array(EDGE_RGB, np.uint8)
    # Stack rightward and downward comparisons to preserve adjacent folds and both orientations.
    image = Image.new("RGB", (w, h * 2))
    image.paste(Image.fromarray(colors[ex]), (0, 0))
    image.paste(Image.fromarray(colors[ey]), (0, h))
    image.save(out / "edges.png")
    image = Image.fromarray(np.array(STATE_RGB, np.uint8)[status] // 3)
    draw = ImageDraw.Draw(image)
    stride = max(5, min(24, min(h, w) // 12))
    for y in range(stride//2, h, stride):
        for x in range(stride//2, w, stride):
            if not np.isfinite(axes[y, x]).all():
                continue
            for i, color in zip(np.argsort(abs(k[y, x])), ("#73fff4", "#f9ba77")):
                dx, dy = axes[y, x, i] * stride * .38
                draw.line((x-dx, y-dy, x+dx, y+dy), fill=color)
    image.save(out / "axes.png")


def run(args: argparse.Namespace) -> None:
    hashes: dict[str, str] = {}
    n = read_png(args.normal, "normal", hashes)
    mask = read_png(args.mask, "mask", hashes)
    depth = read_png(args.depth, "depth", hashes) if args.depth else None
    h, w = mask.shape
    if min(h, w) < 3 or n.shape[:2] != (h, w) or (depth is not None and depth.shape != (h, w)):
        raise ValueError("Images must be aligned and equally sized, at least 3x3")
    for x0, y0, x1, y1 in args.section:
        if ((x0, y0) == (x1, y1) or min(x0, x1, y0, y1) < 0 or max(x0, x1) >= w or max(y0, y1) >= h):
            raise ValueError("Section endpoints must be distinct and inside the image")
    if depth is not None and args.near == "dark":
        depth = 1 - depth
    green = 1 if args.green == "up" else -1
    n[..., 1] *= -green
    norm = np.linalg.norm(n, axis=2)
    n /= norm[..., None]  # RGB8 cannot encode (0,0,0) exactly in signed space.
    ok = mask & (abs(norm - 1) < args.norm_tol) & (n[..., 2] > args.min_z)
    if not ok.any():
        raise ValueError("No usable foreground normals")
    status = mask.astype(np.uint8) + ok
    ex, phi_x, turn_x = edge_maps(n, ok, depth, args)
    swapped = np.moveaxis(n[:, :, [1, 0, 2]], 0, 1)
    ydepth = None if depth is None else np.transpose(depth)
    yc, ya, yt = edge_maps(swapped, np.transpose(ok), ydepth, args)
    ey, phi_y, turn_y = np.transpose(yc), np.transpose(ya), np.transpose(yt)
    del swapped
    smooth = ((ex[1:-1, :-1] == 1) & (ex[1:-1, 1:] == 1)
              & (ey[:-1, 1:-1] == 1) & (ey[1:, 1:-1] == 1))
    k, axes, info = geometry(n, status, depth, smooth, args.pitch, green)
    conflict = status == 5
    halo = conflict.copy()
    for axis in (0, 1):
        halo |= np.roll(conflict, 1, axis) | np.roll(conflict, -1, axis)
    k[halo] = np.nan
    axes[halo] = np.nan
    tilt_x = np.degrees(np.arctan2(n[..., 0], n[..., 2]))
    tilt_y = np.degrees(np.arctan2(n[..., 1], n[..., 2]))
    tilt_x[~ok] = np.nan
    tilt_y[~ok] = np.nan
    numeric = (k, axes, phi_x, phi_y, turn_x, turn_y, tilt_x, tilt_y)
    if any(np.isinf(a).any() for a in numeric) or np.any(np.isnan(k[1:-1, 1:-1][smooth & ~halo[1:-1, 1:-1]])):
        raise ValueError("Nonfinite geometry on a supported patch")
    sections = [section(points, n, status, depth, ex, ey, args) for points in args.section]
    report: Report = dict(schema=1, size=[w, h], sha256=hashes, orientation=info,
                  settings={key: value for key, value in vars(args).items()
                            if key not in ("normal", "mask", "out", "depth", "section")},
                  status=dict(zip(STATUS, np.bincount(status.ravel(), minlength=len(STATUS)).tolist())),
                  edge_codes=EDGE, status_codes=STATUS, sections=sections)
    for name, grid in (("edges_x", ex), ("edges_y", ey)):
        report[name] = dict(zip(EDGE, np.bincount(grid.ravel(), minlength=len(EDGE)).tolist()))
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "field.npz", status=status, edge_x=ex, edge_y=ey,
                        angle_x=phi_x, angle_y=phi_y, turn_x=turn_x, turn_y=turn_y,
                        tilt_x=tilt_x, tilt_y=tilt_y, curvature=k, axes=axes)
    digest = hashlib.sha256()
    with (args.out / "field.npz").open("rb") as record:
        for block in iter(lambda: record.read(1024 * 1024), b""):
            digest.update(block)
    report["field_sha256"] = digest.hexdigest()
    content = json.dumps(report, allow_nan=False, separators=(",", ":"))
    render(args.out, status, ex, ey, k, axes)
    (args.out / "signals.json").write_text(content + "\n", encoding="utf-8")
    print(json.dumps(info))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("normal", "mask", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--depth", type=Path)
    parser.add_argument("--green", choices=["up", "down"], required=True)
    parser.add_argument("--near", choices=["bright", "dark"], default="bright")
    parser.add_argument("--pitch", type=float, nargs=2, default=[1., 1.], metavar=("SX", "SY"))
    parser.add_argument("--section", type=int, nargs=4, action="append", default=[],
                        metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--spans", type=int, nargs="+", default=[1, 5, 11])
    parser.add_argument("--min-z", type=float, default=.2)
    parser.add_argument("--norm-tol", type=float, default=.2)
    parser.add_argument("--crease", type=float, default=20., help="adjacent angle in degrees")
    parser.add_argument("--step", type=float, default=.055, help="relative depth change in [0,1]")
    args = parser.parse_args()
    if not (0 < args.min_z < 1 and 0 < args.norm_tol < 1 and 0 < args.crease <= 180
            and 0 < args.step <= 1 and min(args.spans) > 0
            and all(1e-12 <= x <= 1e12 for x in args.pitch)):
        parser.error("Invalid thresholds, spans or pitch")
    if args.out.exists():
        parser.error("Choose a new output directory")
    try:
        run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
