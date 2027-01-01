"""Read evaluated meshes in Blender's current view layer using an orthographic camera.

Run inside Blender, with -- before the script arguments. No scene edits or saves.
The output describes opaque mesh surfaces, not the material or render engine.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from importlib import import_module
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any
import zlib

import numpy as np
from numpy.typing import NDArray


def chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


def png(path: Path, array: NDArray[np.uint8]) -> None:
    h, w = array.shape[:2]
    head = struct.pack(">IIBBBBB", w, h, 8, 0 if array.ndim == 2 else 2, 0, 0, 0)
    raw = b"".join(b"\0" + row.tobytes() for row in array)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@dataclass
class Triangle:
    face: int
    corners: tuple[Any, Any, Any]
    normals: tuple[Any, Any, Any]
    geometric: Any

    def shading(self, point: Any) -> Any:
        a, b, c = self.corners
        u, v, t = b - a, c - a, point - a
        # Use oriented areas. The dot with the same cross product cancels winding.
        k = u.cross(v)
        s = t.cross(v).dot(k) / k.length_squared
        r = u.cross(t).dot(k) / k.length_squared
        na, nb, nc = self.normals
        return (na * (1 - s - r) + nb * s + nc * r).normalized()


def gather(graph: Any, view: Any, attr: str | None) -> tuple[list[Triangle], list[tuple[int, str, int, int | None]]]:
    triangles: list[Triangle] = []
    faces: list[tuple[int, str, int, int | None]] = []
    for instance in graph.object_instances:
        obj = instance.object
        if not instance.show_self or obj.hide_render:
            continue
        if obj.type in {"CAMERA", "LIGHT", "EMPTY", "ARMATURE", "LATTICE", "SPEAKER", "LIGHT_PROBE"}:
            continue
        if instance.is_instance or obj.type != "MESH":
            raise ValueError(f"Unsupported instance or non-mesh surface: {obj.name}")
        m = view @ instance.matrix_world
        normal_matrix = m.to_3x3().inverted().transposed()
        mesh = obj.data
        ids = mesh.attributes.get(attr) if attr else None
        if attr and (ids is None or ids.domain != "FACE" or ids.data_type != "INT"):
            raise ValueError(f"{obj.name}: missing FACE INT attribute {attr}")
        mesh.calc_loop_triangles()
        base = len(faces) + 1
        for poly in mesh.polygons:
            value = int(ids.data[poly.index].value) if ids is not None else None
            faces.append((base + poly.index, obj.name, poly.index, value))
        verts = [m @ v.co for v in mesh.vertices]
        normals = [(normal_matrix @ n.vector).normalized() for n in mesh.corner_normals]
        for tri in mesh.loop_triangles:
            a, b, c = (verts[i] for i in tri.vertices)
            if (b - a).cross(c - a).length_squared == 0:
                raise ValueError(f"Degenerate triangle on {obj.name} polygon {tri.polygon_index}")
            i, j, k = tri.loops
            # Preserve exterior normals under reflected object transforms.
            geometric = (normal_matrix @ tri.normal).normalized()
            triangles.append(Triangle(base + tri.polygon_index, (a, b, c),
                                      (normals[i], normals[j], normals[k]), geometric))
    if not triangles:
        raise ValueError("No evaluated mesh triangles")
    return triangles, faces


def rgb(n: Any) -> tuple[int, int, int]:
    if not math.isfinite(n.length) or abs(n.length - 1) > 0.001:
        raise ValueError("Invalid normal at a hit")
    return round(127.5 * (1 + n.x)), round(127.5 * (1 + n.y)), round(127.5 * (1 + n.z))


def capture(out: Path, attr: str | None) -> None:
    bpy = import_module("bpy")
    vector = import_module("mathutils").Vector
    tree = import_module("mathutils.bvhtree").BVHTree
    if out.exists():
        raise FileExistsError(out)
    context = bpy.context
    scene = context.scene
    rend = scene.render
    if not scene.camera or scene.camera.type != "CAMERA" or rend.use_border or rend.use_multiview:
        raise ValueError("Use one active camera, no render border or multiview")
    graph = context.evaluated_depsgraph_get()
    camera = scene.camera.evaluated_get(graph)
    data = camera.data
    if data.type != "ORTHO" or rend.resolution_percentage != 100:
        raise ValueError("Use ORTHO projection at 100% resolution")
    frame = data.view_frame(scene=scene)
    left, right = min(float(v.x) for v in frame), max(float(v.x) for v in frame)
    bottom, top = min(float(v.y) for v in frame), max(float(v.y) for v in frame)
    w, h = int(rend.resolution_x), int(rend.resolution_y)
    dx, dy = (right - left) / w, (top - bottom) / h
    start, stop = float(data.clip_start), float(data.clip_end)
    pose = camera.matrix_world.copy()
    orientation = pose.to_3x3()
    if orientation.determinant() <= 0 or not orientation.is_orthogonal:
        raise ValueError("Camera mirror or shear is unsupported")
    view = pose.normalized().inverted()
    triangles, faces = gather(graph, view, attr)
    bvh = tree.FromPolygons([p for t in triangles for p in t.corners],
                            [(i, i + 1, i + 2) for i in range(0, 3 * len(triangles), 3)],
                            all_triangles=True)
    ids = np.zeros((h, w), dtype=np.int32)
    depth = np.empty((h, w), dtype=np.float32)
    depth.fill(np.nan)
    geo = np.zeros((h, w, 3), dtype=np.uint8)
    shade = np.zeros_like(geo)
    direction = vector((0, 0, -1))
    for y in range(h):
        for x in range(w):
            origin = vector((left + (x + 0.5) * dx, top - (y + 0.5) * dy, -start))
            point, _, index, _ = bvh.ray_cast(origin, direction, stop - start)
            if index is not None:
                tri = triangles[int(index)]
                ids[y, x] = tri.face
                geo[y, x] = rgb(tri.geometric)
                shade[y, x] = rgb(tri.shading(point))
                depth[y, x] = point.z
    if not ids.any() or not np.isfinite(depth[ids > 0]).all():
        raise ValueError("Missing or invalid camera hits")
    meta = dict(camera=camera.name, frame=scene.frame_current, view_layer=context.view_layer.name,
                size=[w, h], pitch=[dx, dy], green="up", clip=[start, stop],
                world_to_camera=[list(row) for row in view], left_top=[left, top],
                face_attribute=attr, hit_pixels=int(np.count_nonzero(ids)),
                triangles=len(triangles), blender=bpy.app.version_string)
    out.mkdir(parents=True, exist_ok=False)
    png(out / "geometry.png", geo)
    png(out / "shading.png", shade)
    png(out / "mask.png", (ids > 0).astype(np.uint8) * np.uint8(255))
    np.save(out / "ids.npy", ids, allow_pickle=False)
    np.save(out / "camera_z.npy", depth, allow_pickle=False)
    with (out / "faces.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "object_json", "evaluated_polygon", "attribute"))
        for face, name, poly, value in faces:
            writer.writerow((face, json.dumps(name, ensure_ascii=False), poly, value))
    (out / "capture.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--attribute", help="Optional evaluated FACE INT source key on all meshes")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    capture(Path(args.out), args.attribute)
