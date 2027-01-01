"""Generate small, original numerical fixtures for the three analysis commands."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

FloatArray = NDArray[np.float64]


def encode(p: FloatArray, q: FloatArray) -> NDArray[np.uint8]:
    """Image rows point down, height points towards the camera."""
    n = np.stack((-p, q, np.ones_like(p)), axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.rint((1.0 + n) * 127.5).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=False)
    y, x = np.indices((97, 161), dtype=np.float64)
    # A small tilted saddle crosses a convex roof and a recessed channel.
    p = 0.002 * (y - 48)
    q = 0.002 * (x - 80)
    h = (x - 80) * p
    d = x - 39.5
    e = x - 115.5
    roof = np.where(np.abs(d) < 10, -0.65 * np.sign(d), 0.0)
    channel = np.where(np.abs(e) < 9, 0.55 * np.sign(e), 0.0)
    h += 0.65 * np.maximum(10 - np.abs(d), 0) - 0.55 * np.maximum(9 - np.abs(e), 0)
    mask = (x >= 6) & (x <= 154) & (y >= 6) & (y <= 90)
    model = mask & ~((x >= 142) & (y <= 24))
    ref = encode(p + roof + channel, q)
    # Geometry misses the channel. Shading softens the left roof as well.
    geo = encode(p + roof, q)
    shade = encode(p + 0.25 * roof, q)
    ref[~mask] = 0
    geo[~model] = 0
    shade[~model] = 0
    for name, image in (("normal", ref), ("geometry", geo), ("shading", shade)):
        Image.fromarray(image).save(out / f"{name}.png")
    Image.fromarray(np.uint8(255) * mask).save(out / "mask.png")
    Image.fromarray(np.uint8(255) * model).save(out / "model.png")
    depth = np.rint(128 + 6 * h)
    if not (np.isfinite(depth).all() and depth.min() >= 0 and depth.max() <= 255):
        raise ArithmeticError("Depth outside the sample encoding")
    Image.fromarray(depth.astype(np.uint8)).save(out / "depth.png")
    np.save(out / "truth.npy", np.where(mask, h, np.nan), allow_pickle=False)


if __name__ == "__main__":
    main()
