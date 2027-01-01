"""Trace per-view half-pixel edges, tilt extrema and optional direction-field seeds."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Iterator

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

Grid = NDArray[np.uint8]
Float = NDArray[np.float32]
Point = tuple[int, int]
Vector = tuple[float, float]
KINDS = ("invalid", "smooth", "convex", "concave", "unsigned", "step", "possible_step")
COLORS = ("black", "black", "#ffa040", "#55beff", "#f6efbf", "#eb49c2", "#a98ef7")


def paths(ex: Grid, ey: Grid, status: Grid) -> Iterator[tuple[int, bool, list[Point]]]:
    # Vertices use twice the pixel-center coordinate. Keep degree across all edge kinds.
    graph: dict[Point, list[Point]] = defaultdict(list)
    remaining: dict[tuple[Point, Point], tuple[int, bool]] = {}
    for axis, grid in enumerate((ex, ey)):
        for row, col in zip(*np.nonzero(grid >= 2)):
            y, x = int(row), int(col)
            if axis == 0:
                a, b = (2*x+1, 2*y-1), (2*x+1, 2*y+1)
            else:
                a, b = (2*x-1, 2*y+1), (2*x+1, 2*y+1)
            graph[a].append(b)
            graph[b].append(a)
            conflict = bool(status[y, x] == 5 or status[y+axis, x+1-axis] == 5)
            remaining[a, b] = int(grid[y, x]), conflict

    nodes = {p for p, ends in graph.items() if len(ends) != 2
             or remaining[min(p, ends[0]), max(p, ends[0])] != remaining[min(p, ends[1]), max(p, ends[1])]}
    for at_node in (True, False):
        for start, adjacent in graph.items():
            if at_node and start not in nodes:
                continue
            for other in adjacent:
                key = remaining.get((min(start, other), max(start, other)))
                if key is None:
                    continue
                line = [start]
                a, b = start, other
                while remaining.get((min(a, b), max(a, b))) == key:
                    del remaining[min(a, b), max(a, b)]
                    line.append(b)
                    if b in nodes or b == start:
                        break
                    a, b = b, next(k for k in graph[b] if k != a)
                yield key[0], key[1], line


def extrema(tilt: Float, edges: Grid, status: Grid, widths: list[int]) -> Iterator[tuple[int, int, int, int, str, float]]:
    """Odd centered moving means within contiguous smooth runs. Preserve plateau limits."""
    for y in range(len(tilt)):
        good = (status[y] >= 2) & (status[y] != 5)
        linked = (edges[y] == 1) & good[1:] & good[:-1]
        starts = np.flatnonzero(good & ~np.r_[False, linked])
        stops = np.flatnonzero(good & ~np.r_[linked, False]) + 1
        for a, b in zip(starts, stops):
            if b - a < 3:
                continue
            raw = tilt[y, a:b].astype(np.float64)
            for width in widths:
                if len(raw) < width + 2:
                    continue
                total = np.concatenate((np.zeros(1), np.cumsum(raw)))
                vals = raw if width == 1 else (total[width:] - total[:-width])/width
                delta = np.diff(vals)
                # Ignore convolution roundoff around a plateau.
                nz = np.flatnonzero(np.abs(delta) > 1e-9)
                turns = np.flatnonzero((delta[nz[:-1]] > 0) != (delta[nz[1:]] > 0))
                for idx in turns:
                    left, right = int(nz[idx])+1, int(nz[idx+1])
                    kind = "max" if delta[left-1] > 0 else "min"
                    offset = int(a) + width // 2
                    yield y, left+offset, right+offset, width, kind, float(vals[left])


def follow(axes: Float, curv: Float, seed: Point, sign: int, limit: int) -> tuple[list[Vector], str]:
    h, w = axes.shape[:2]
    x0, y0 = seed
    if not (0 <= x0 < w and 0 <= y0 < h):
        raise ValueError("Seed outside image")
    if not np.isfinite(axes[y0, x0]).all():
        return [], "ambiguous_or_blocked"
    vec = axes[y0, x0, int(np.argmin(np.abs(curv[y0, x0])))] * sign
    current = (float(x0), float(y0))
    line = [current]
    visited = {seed}
    last = seed

    def sample(pos: Vector, direction: Float) -> Float | None:
        x, y = (math.floor(a + 0.5) for a in pos)
        if not (0 <= x < w and 0 <= y < h):
            return None
        field = axes[y, x]
        if not np.isfinite(field).all():
            return None
        dots = field @ direction
        k = int(np.argmax(np.abs(dots)))
        return field[k] * np.sign(dots[k]) if abs(dots[k]) > .80 else None

    def move(pos: Vector, direction: Float, dt: float) -> Vector:
        return pos[0]+dt*float(direction[0]), pos[1]+dt*float(direction[1])

    for _ in range(limit):
        start = sample(current, vec)
        if start is None:
            return line, "stopped"
        mid = sample(move(current, start, .375), start)
        if mid is None:
            return line, "midpoint_blocked"
        nxt = move(current, mid, .75)
        x, y = (math.floor(a + .5) for a in nxt)
        if sample(nxt, mid) is None:
            return line, "end_blocked"
        if x != last[0] and y != last[1]:
            if not (np.isfinite(axes[last[1], x]).all() and np.isfinite(axes[y, last[0]]).all()):
                return line, "corner_blocked"
        if (x, y) != last and (x, y) in visited:
            return line, "revisit"
        last = x, y
        visited.add(last)
        current, vec = nxt, mid
        line.append(current)
    return line, "limit"


def run(args: argparse.Namespace) -> None:
    src, out = Path(args.signals), Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    widths = sorted(set(int(n) for n in args.widths))
    if any(n < 1 or n % 2 == 0 for n in widths) or not 1 <= args.limit <= 100000:
        raise ValueError("Widths must be positive odd integers and limit in 1..100000")
    record = json.loads((src / "signals.json").read_text(encoding="utf-8"))
    if record["schema"] != 1 or record["edge_codes"] != list(KINDS):
        raise ValueError("Unsupported signals schema")
    field = src / "field.npz"
    digest = hashlib.sha256()
    with field.open("rb") as binary:
        while data := binary.read(1024**2):
            digest.update(data)
    if record.get("field_sha256") != digest.hexdigest():
        raise ValueError("Field file does not match signals.json")
    w, h = record["size"]
    with np.load(field, allow_pickle=False) as f:
        ex, ey, status = f["edge_x"], f["edge_y"], f["status"]
        tx, ty = f["tilt_x"], f["tilt_y"]
        if (ex.shape != (h, w-1) or ey.shape != (h-1, w)
                or any(a.shape != (h, w) for a in (tx, ty, status))
                or any(a.dtype != np.uint8 for a in (ex, ey, status))
                or max(ex.max(), ey.max()) >= len(KINDS) or status.max() > 5
                or any(not np.isfinite(t[status >= 2]).all() for t in (tx, ty))):
            raise ValueError("Invalid field shapes or codes")
        traces: list[dict[str, object]] = []
        streams: list[list[Vector]] = []
        if args.seed:
            axes, k = f["axes"], f["curvature"]
            if axes.shape != (h, w, 2, 2) or k.shape != (h, w, 2):
                raise ValueError("Invalid direction field")
            for x, y in args.seed:
                for sign in (-1, 1):
                    pts, reason = follow(axes, k, (x, y), sign, args.limit)
                    streams.append(pts)
                    traces.append(dict(seed=[x, y], direction=sign, points=pts, stop=reason))
    out.mkdir(parents=True, exist_ok=False)
    image = Image.new("RGB", (2*w+1, 2*h+1), "#151e28")
    draw = ImageDraw.Draw(image)
    count = peaks = 0
    with (out / "lines.jsonl").open("x", encoding="utf-8") as stream:
        for code, conflict, pts2 in paths(ex, ey, status):
            count += 1
            stream.write(json.dumps(dict(id=count, kind=KINDS[code], conflict=conflict,
                                         vertices_x2=pts2)) + "\n")
            draw.line([(x+1, y+1) for x, y in pts2], fill=COLORS[code])
    for line in streams:
        if len(line) > 1:
            draw.line([(2*x+1, 2*y+1) for x, y in line], fill="#73fff4")
    with (out / "extrema.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("axis", "fixed", "start", "end", "width", "kind", "tilt_deg"))
        for axis, t, edge, s in (("x", tx, ex, status), ("y", ty.T, ey.T, status.T)):
            for entry in extrema(t, edge, s, widths):
                writer.writerow((axis, *entry))
                peaks += 1
    image.save(out / "traces.png")
    summary = dict(field_sha256=digest.hexdigest(), orientation=record["orientation"],
                   widths=widths, lines=count, extrema=peaks, traces=traces)
    (out / "trace.json").write_text(json.dumps(summary, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", nargs=2, type=int, action="append", default=[])
    parser.add_argument("--widths", nargs="+", type=int, default=[1, 5, 11])
    parser.add_argument("--limit", type=int, default=4096)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
