# pyright: strict
"""Integrate orthographic camera normals over separate, visible height patches."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

Float = NDArray[np.float64]
Index = NDArray[np.int64]
Mask = NDArray[np.bool_]
Byte = NDArray[np.uint8]


def read_png(path: Path, mode: str, hashes: dict[str, str], key: str) -> Byte:
    data = path.read_bytes()
    hashes[key] = hashlib.sha256(data).hexdigest()
    # Pillow can expose a 16-bit RGB PNG as mode RGB with silently reduced precision.
    with Image.open(io.BytesIO(data)) as image:
        if (image.format != "PNG" or image.mode != mode or data[24] != 8
                or image.width * image.height > 4_000_000
                or getattr(image, "n_frames", 1) != 1 or "transparency" in image.info):
            raise ValueError(f"{key}: expected an opaque single-frame 8-bit {mode} PNG up to 4 MP")
        return np.array(image, dtype=np.uint8)


def components(valid: Mask, right: Mask, down: Mask) -> Index:
    """Join 4-neighbours along accepted edges only. Label zero is reserved."""
    node: Index = np.reshape(np.arange(valid.size, dtype=np.int64), valid.shape)
    a = np.concatenate((node[:, :-1][right], node[:-1][down]))
    b = np.concatenate((node[:, 1:][right], node[1:][down]))
    parent: Index = np.copy(np.ravel(node))
    while a.size:
        np.minimum.at(parent, np.maximum(a, b), np.minimum(a, b))
        while not np.array_equal(parent, parent[parent]):
            parent = parent[parent]
        a, b = parent[a], parent[b]
        keep = a != b
        a, b = a[keep], b[keep]
    labels = np.zeros_like(node)
    _, ids = np.unique(parent[np.ravel(valid)], return_inverse=True)
    labels[valid] = np.ravel(ids) + 1
    return labels


def centered(field: Float, ids: Index) -> Float:
    bins = np.ravel(ids)
    means = np.bincount(bins, weights=np.ravel(field)) / np.maximum(1, np.bincount(bins))
    return np.where(ids > 0, field - means[ids], 0.0)


def divergence(x: Float, y: Float) -> Float:
    """Transpose of the forward differences along columns and rows."""
    out = np.zeros((x.shape[0], y.shape[1]), dtype=np.float64)
    out[:, 1:] += x
    out[:, :-1] -= x
    out[1:] += y
    out[:-1] -= y
    return out


def edges(n: Float, region: Index, dz: Float, angle: float, prior: Float,
          cut: float) -> tuple[Float, Float]:
    # First axis neighbours. A hard boundary and a small confidence differ.
    link = (region[1:] > 0) & (region[1:] == region[:-1])
    if cut > 0:
        link &= np.abs(np.diff(prior, axis=0)) < cut
    weight = link.astype(np.float64)
    if angle > 0:
        chord2 = (2 * np.sin(np.deg2rad(angle) / 2)) ** 2
        weight /= 1 + (np.sum(np.diff(n, axis=0)**2, axis=2) / chord2)**2
    return weight, (dz[:-1] + dz[1:]) * 0.5


def solve(wx: Float, wy: Float, tx: Float, ty: Float, ids: Index, prior: Float,
          lam: float, tol: float, steps: int) -> tuple[Float, int, float]:
    """Jacobi-PCG on a graph Laplacian, with optional centred height fidelity."""
    diagonal = np.full_like(prior, lam)
    diagonal[:, 1:] += wx
    diagonal[:, :-1] += wx
    diagonal[1:] += wy
    diagonal[:-1] += wy
    diagonal[diagonal == 0] = 1  # Outside the graph, where RHS is also zero.
    rhs = centered(divergence(wx*tx, wy*ty) + lam * centered(prior, ids), ids)

    def apply(v: Float) -> Float:
        return divergence(wx*np.diff(v, axis=1), wy*np.diff(v, axis=0)) + lam*v

    h = np.zeros_like(rhs)
    r = np.copy(rhs)
    p = r / diagonal
    rr = float(np.sum(r * p))
    norm = float(np.sqrt(np.sum(rhs**2)))
    if norm == 0:
        return h, 0, 0.0
    for k in range(1, steps+1):
        ap = apply(p)
        denom = float(np.sum(p * ap))
        if denom <= 0 or rr <= 0:
            raise ValueError("PCG breakdown. Check scales and disconnected regions.")
        alpha = rr / denom
        h += alpha * p
        r -= alpha * ap
        if float(np.sum(r*r)) <= (tol*norm)**2 or k == steps:
            # Recurrence residuals can drift. Re-evaluate the equations from h.
            h = centered(h, ids)
            r = rhs - apply(h)
            rel = float(np.sqrt(np.sum(r**2))) / norm
            if rel <= tol:
                return h, k, rel
            if k == steps:
                raise ValueError(f"PCG did not converge in {steps} iterations (relative residual {rel:.5g})")
            p = r / diagonal
            rr = float(np.sum(r*p))
            continue
        z = r / diagonal
        new = float(np.sum(z*r))
        p = z + (new/rr)*p
        rr = new
    raise ValueError("Invalid iteration limit")


def rms_error(h: Float, wx: Float, wy: Float, tx: Float, ty: Float) -> Float:
    """Local unweighted RMS of incident neighbour increment errors."""
    x = (np.diff(h, axis=1) - tx)**2 * (wx > 0)
    y = (np.diff(h, axis=0) - ty)**2 * (wy > 0)
    count = np.zeros_like(h)
    square = np.zeros_like(h)
    for ix, err, w in ((np.s_[:, 1:], x, wx), (np.s_[:, :-1], x, wx),
                       (np.s_[1:], y, wy), (np.s_[:-1], y, wy)):
        count[ix] += w > 0
        square[ix] += err
    return np.sqrt(square / np.maximum(count, 1))


def save_preview(path: Path, values: Float, ok: Mask, signed: bool) -> float:
    scale = float(np.abs(values[ok]).max())
    image = np.zeros((*values.shape, 2), dtype=np.uint8)
    ratio = values[ok] / (scale if scale else 1)
    image[ok, 0] = np.rint((127.5*(1+ratio)) if signed else (255*ratio)).astype(np.uint8)
    image[ok, 1] = 255
    Image.fromarray(image).save(path)
    return scale


def run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    if out.exists():
        raise ValueError("--out must be a new directory")
    dx, dy = map(float, args.pitch)
    lam, cut = float(args.prior_weight), float(args.step_cut)
    if not all(1e-9 <= t <= 1e9 for t in (dx, dy)):
        raise ValueError("pitch must be in [1e-9,1e9] for each axis")
    if not (0 <= args.min_z < 1 and 0 <= args.normal_angle <= 180
            and (args.normal_angle == 0 or args.normal_angle >= 0.1)):
        raise ValueError("min-z must be in [0,1), normal-angle must be 0 or in [0.1,180]")
    if not (1e-13 <= args.tol < 1 and args.steps > 0):
        raise ValueError("tol must be in [1e-13,1) and steps must be positive")
    if not (0 <= lam <= 1e9 and 0 <= cut <= 1e12 and bool(args.prior) == (lam > 0 or cut > 0)):
        raise ValueError("--prior requires --prior-weight or --step-cut and vice versa. Check scale.")

    hashes: dict[str, str] = {}
    rgb = read_png(Path(args.normal), "RGB", hashes, "normal")
    mask = read_png(Path(args.mask), "L", hashes, "mask")
    region: Index = np.ones(mask.shape, dtype=np.int64)
    if args.labels:
        path = Path(args.labels)
        if path.suffix.lower() == ".npy":
            data = path.read_bytes()
            hashes["labels"] = hashlib.sha256(data).hexdigest()
            if not data.startswith(b"\x93NUMPY"):
                raise ValueError("--labels expects a single NPY grid or L8 PNG")
            grid: Any = np.load(io.BytesIO(data), allow_pickle=False)
            if (grid.shape != mask.shape or grid.dtype.kind not in "iu"
                    or int(grid.min()) < 0 or int(grid.max()) > 2**63-1):
                raise ValueError("--labels must contain nonnegative integer IDs fitting int64 and the mask shape")
            region = grid.astype(np.int64)
        else:
            region = read_png(path, "L", hashes, "labels").astype(np.int64)
    if rgb.shape[:2] != mask.shape or mask.shape != region.shape:
        raise ValueError("normal, mask and labels must have identical image dimensions")
    rows, cols = mask.shape
    if any(not 0 <= y < rows for y in args.row) or any(not 0 <= x < cols for x in args.column):
        raise ValueError("profile coordinate outside input image")
    n = rgb.astype(np.float64) / 127.5 - 1.0
    length = np.sqrt(np.sum(n*n, axis=2))
    n /= length[..., None]
    if args.green == "down":
        n[..., 1] *= -1
    active = (mask > 127) & (region > 0)
    unit = active & (length > 0.8) & (length < 1.2)
    good = unit & (n[..., 2] > args.min_z)
    if not good.any():
        raise ValueError("no front-facing usable normals")
    region[~good] = 0
    prior = np.zeros(mask.shape, dtype=np.float64)
    if args.prior:
        data = Path(args.prior).read_bytes()
        hashes["prior"] = hashlib.sha256(data).hexdigest()
        if not data.startswith(b"\x93NUMPY"):
            raise ValueError("--prior must be a floating-point NPY file")
        raw: Any = np.load(io.BytesIO(data), allow_pickle=False)
        if raw.shape != mask.shape or raw.dtype.kind != "f":
            raise ValueError("--prior must be a floating-point plane matching the mask")
        prior[good] = raw[good]
        if not np.isfinite(prior).all() or np.max(np.abs(prior)) > 1e12:
            raise ValueError("prior must be finite within [-1e12,1e12] throughout usable samples")

    nz = np.where(good, n[..., 2], 1)
    wx_t, tx_t = edges(np.transpose(n, (1, 0, 2)), np.transpose(region), np.transpose(-dx*n[..., 0]/nz),
                       args.normal_angle, np.transpose(prior), cut)
    wx, tx = np.transpose(wx_t), np.transpose(tx_t)
    wy, ty = edges(n, region, dy*n[..., 1]/nz, args.normal_angle, prior, cut)
    linked = np.zeros_like(good)
    linked[:, 1:] |= wx > 0
    linked[:, :-1] |= wx > 0
    linked[1:] |= wy > 0
    linked[:-1] |= wy > 0
    if not linked.any():
        raise ValueError("no connected sample pairs after masking and cuts")
    ids = components(linked, wx > 0, wy > 0)
    h, k, rel = solve(wx, wy, tx, ty, ids, prior, lam, args.tol, args.steps)
    err = rms_error(h, wx, wy, tx, ty)
    if not np.isfinite(h).all() or not np.isfinite(err).all():
        raise ValueError("nonfinite integration result")
    h[~linked] = np.nan
    err[~linked] = np.nan
    bounds = np.argwhere(linked)
    mid_y, mid_x = map(int, bounds[len(bounds)//2])
    selected_rows: list[int] = args.row or [mid_y]
    selected_cols: list[int] = args.column or [mid_x]
    report: dict[str, Any] = {
        "input_sha256": hashes, "pitch": [dx, dy], "green": args.green,
        "width": cols, "height": rows, "min_z": args.min_z, "normal_angle": args.normal_angle,
        "prior_weight": lam, "step_cut": cut, "gauge": "mean zero per connected component",
        "counts": {"active": int(active.sum()), "invalid_length": int((active & ~unit).sum()),
                   "below_z": int((unit & ~good).sum()), "isolated": int((good & ~linked).sum()),
                   "solved": int(linked.sum()), "components": int(ids.max())},
        "pcg": {"iterations": k, "limit": args.steps, "tolerance": args.tol, "relative_residual": rel},
        "local_rms_percentiles_50_95_100": np.percentile(err[linked], [50, 95, 100]).tolist(),
        "rows": selected_rows, "columns": selected_cols,
    }
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out/"surface.npz", height=h, residual=err, component=ids, valid=linked,
                        weight_right=wx, weight_down=wy)
    report["height_abs_max"] = save_preview(out/"height.png", h, linked, True)
    report["residual_max"] = save_preview(out/"residual.png", err, linked, False)
    with (out/"profiles.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["axis", "x", "y", "component", "height", "rms", "linked_previous"])
        for y in selected_rows:
            for x in range(cols):
                writer.writerow(["row", x, y, ids[y,x], h[y,x], err[y,x], int(x > 0 and wx[y,x-1] > 0)])
        for x in selected_cols:
            for y in range(rows):
                writer.writerow(["column", x, y, ids[y,x], h[y,x], err[y,x], int(y > 0 and wy[y-1,x] > 0)])
    (out/"report.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normal", required=True, help="RGB8 PNG, red right, blue toward camera")
    parser.add_argument("--mask", required=True, help="grayscale 8-bit PNG, foreground >127")
    parser.add_argument("--green", choices=("up", "down"), required=True)
    parser.add_argument("--out", required=True, help="new output directory")
    parser.add_argument("--labels", help="grayscale 8-bit PNG or integer NPY, zero excluded, split unequal labels")
    parser.add_argument("--pitch", nargs=2, type=float, default=(1., 1.), metavar=("SX", "SY"))
    parser.add_argument("--min-z", type=float, default=0.2, help="exclude unit Nz at or below this value")
    parser.add_argument("--normal-angle", type=float, default=0., help="half-weight angle in degrees, 0 disables")
    parser.add_argument("--prior", help="calibrated heights towards camera, floating-point NPY")
    parser.add_argument("--prior-weight", type=float, default=0., help="height fidelity weight")
    parser.add_argument("--step-cut", type=float, default=0., help="cut prior jumps at this height or above")
    parser.add_argument("--row", type=int, action="append", default=[], help="zero-based y, repeatable")
    parser.add_argument("--column", type=int, action="append", default=[], help="zero-based x, repeatable")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--tol", type=float, default=1e-7)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            run(parser.parse_args())
    except (ValueError, OSError, ArithmeticError, EOFError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
