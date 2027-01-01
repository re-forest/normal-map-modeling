"""Find connected visible regions and local depth-order contradictions in one survey."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image

Byte = NDArray[np.uint8]
Labels = NDArray[np.int32]
Pair = tuple[int, int]
Record = dict[str, object]


def digest(stream: BinaryIO) -> str:
    sha = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024**2), b""):
        sha.update(chunk)
    stream.seek(0)
    return sha.hexdigest()


def label(status: Byte, ex: Byte, ey: Byte) -> Labels:
    """Label horizontal runs, then union those joined by at least one vertical edge."""
    active = status >= 2
    starts = np.copy(active)
    starts[:, 1:] &= ~((ex >= 1) & (ex <= 4) & active[:, :-1])
    runs = np.reshape(np.cumsum(starts, dtype=np.int32), status.shape)
    parent = list(range(int(runs[-1, -1]) + 1))
    runs[~active] = 0

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for y, edges in enumerate(ey):
        valid = (edges >= 1) & (edges <= 4) & active[y] & active[y+1]
        valid[1:] &= ~valid[:-1] | starts[y, 1:] | starts[y+1, 1:]
        for col in np.flatnonzero(valid):
            a = root(int(runs[y, col]))
            b = root(int(runs[y+1, col]))
            parent[max(a, b)] = min(a, b)
    compact = np.zeros(len(parent), dtype=np.int32)
    total = 0
    for i in range(1, len(parent)):
        if parent[i] == i:
            total += 1
            compact[i] = total
        else:
            compact[i] = compact[root(i)]
    return compact[runs]


def cycles(pairs: list[Pair]) -> list[list[int]]:
    """Strongly connected groups, without falsely including downstream regions."""
    adj: dict[int, list[int]] = defaultdict(list)
    rev: dict[int, list[int]] = defaultdict(list)
    for a, b in pairs:
        if a != b:
            adj[a].append(b)
            rev[b].append(a)
    seen: set[int] = set()
    order: list[int] = []
    for source in sorted(set(adj) | set(rev)):
        stack = [source]
        while stack:
            node = stack.pop()
            if node < 0:
                order.append(-node)
            elif node not in seen:
                seen.add(node)
                stack.append(-node)
                stack.extend(adj[node])
    groups: list[list[int]] = []
    for source in reversed(order):
        stack = [source]
        component: list[int] = []
        while stack:
            node = stack.pop()
            if node in seen:
                seen.remove(node)
                component.append(node)
                stack.extend(rev[node])
        if len(component) > 1:
            groups.append(sorted(component))
    return sorted(groups)


def analyze(src: Path, depth: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    report = json.loads((src / "signals.json").read_text(encoding="utf-8"))
    near = report["settings"]["near"]
    if (report["schema"] != 1 or near not in ("bright", "dark")
            or report["edge_codes"] != ["invalid", "smooth", "convex", "concave", "unsigned", "step", "possible_step"]
            or report["status_codes"] != ["outside", "invalid", "untested", "weak", "agree", "conflict"]):
        raise ValueError("Unsupported survey format or depth polarity")
    raw = io.BytesIO(depth.read_bytes())
    sha = digest(raw)
    if report["sha256"].get("depth") != sha:
        raise ValueError("This survey has no matching depth. Re-run signals with the original depth")
    w, h = report["size"]
    with Image.open(raw) as image:
        if (image.size != (w, h) or image.format != "PNG" or image.mode not in ("L", "I;16", "I")
                or "transparency" in image.info or getattr(image, "is_animated", False)):
            raise ValueError("Expected the original single grayscale depth PNG")
        z = np.asarray(image, dtype=np.int32)
    if near == "dark":
        z = -z
    with (src / "field.npz").open("rb") as stream:
        field_hash = digest(stream)
        if field_hash != report["field_sha256"]:
            raise ValueError("Survey field hash mismatch")
        with np.load(stream, allow_pickle=False) as f:
            status, ex, ey = f["status"], f["edge_x"], f["edge_y"]
    if (status.shape != (h, w) or ex.shape != (h, w-1) or ey.shape != (h-1, w)
            or any(m.dtype != np.uint8 for m in (ex, ey, status))
            or status.max() > 5 or max(ex.max(), ey.max()) > 6):
        raise ValueError("Invalid survey grids")
    labels = label(status, ex, ey)
    contacts: dict[Pair, list[int]] = defaultdict(lambda: [0, 0])
    examples: dict[Pair, list[int]] = {}
    for axis, grid in enumerate((ex, ey)):
        for row, col in zip(*np.nonzero(grid >= 5)):
            x, y = int(col), int(row)
            i, j = y+axis, x+1-axis
            a, b = int(labels[y, x]), int(labels[i, j])
            if min(a, b) <= 0 or z[y, x] == z[i, j]:
                raise ValueError("Unsupported cut endpoint or zero depth jump")
            forward = z[y, x] > z[i, j]
            pair = (a, b) if forward else (b, a)
            contacts[pair][int(grid[y, x])-5] += 1
            examples.setdefault(pair, [x, y, j, i] if forward else [j, i, x, y])
    links: list[Record] = []
    for a, b in sorted(contacts):
        step, possible = contacts[a, b]
        state = "local" if a == b else "opposed" if (b, a) in contacts else "one_way"
        links.append(dict(near=a, far=b, state=state, step=step, possible_step=possible,
                          sample_xy=examples[a, b]))
    counts = np.bincount(labels.ravel())
    result = dict(schema=1, field_sha256=field_hash, depth_sha256=sha, near=near, size=[w, h],
                  orientation=report["orientation"], pixels_by_id=counts.tolist(), relations=links,
                  cyclic_groups=cycles(list(contacts)),
                  step_only_cyclic_groups=cycles([p for p, n in contacts.items() if n[0]]))
    palette = np.random.default_rng(123).integers(58, 245, (len(counts), 3), dtype=np.uint8)
    palette[0] = 0
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / "labels.npy", labels, allow_pickle=False)
    Image.fromarray(palette[labels]).save(out / "layers.png")
    (out / "layers.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("signals", "depth", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    try:
        analyze(args.signals, args.depth, args.out)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
