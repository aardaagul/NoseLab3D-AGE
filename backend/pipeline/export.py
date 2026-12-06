"""glTF 2.0 binary (GLB) export with a lossless, already lit photograph atlas."""
import json
import struct
from io import BytesIO

import numpy as np


def artifact_url(job_id, name):
    return f"/api/jobs/{job_id}/artifacts/{name}"


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def pad(data, char):
    return data + char * (-len(data) % 4)


def neck_base(positions, triangles, uv, atlas, source):
    """Close the low FLAME opening without adding vertices to the editable mesh."""
    _, first, welded = np.unique(source, return_index=True, return_inverse=True)
    points = positions[first]
    faces = welded[triangles]
    edges, count = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
                             axis=0, return_counts=True)
    lower = np.min(points[:, 1]) + .25 * np.ptp(points[:, 1])
    boundary = edges[(count == 1) & (points[edges, 1] < lower).all(axis=1)]
    neighbors = {}
    for a, b in boundary:
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    if len(neighbors) < 6 or any(len(pair) != 2 for pair in neighbors.values()):
        return None

    start, second = boundary[0]
    order = [start, second]
    while len(order) < len(neighbors):
        next_vertex = next(vertex for vertex in neighbors[order[-1]] if vertex != order[-2])
        if next_vertex == start:
            return None
        order.append(next_vertex)
    if start not in neighbors[order[-1]]:
        return None

    rim = points[order]
    centre = rim.mean(axis=0)
    radial = (rim - centre)[:, [0, 2]]
    following = np.roll(radial, -1, axis=0)
    sectors = radial[:, 0] * following[:, 1] - radial[:, 1] * following[:, 0]
    if np.all(sectors < 0):
        order.reverse()
        rim = rim[::-1]
    elif not np.all(sectors > 0):
        return None

    border = np.arange(len(order))
    cap = np.column_stack((np.full(len(order), len(order)), border, np.roll(border, -1)))
    width, height = atlas.size
    pixel = np.clip((uv[first[order]] * [width, height]).astype(int), [0, 0], [width - 1, height - 1])
    rgb = np.median(np.asarray(atlas)[pixel[:, 1], pixel[:, 0], :3], axis=0) / 255
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return np.vstack((rim, centre)), cap, (linear * .78).tolist()


def textured_glb(positions, triangles, uv, normals, atlas, *, neck_source=None):
    binary = bytearray()
    views = []
    accessors = []

    def add_view(data, target=None):
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        views.append(view)
        binary.extend(pad(data, b"\0"))
        return len(views) - 1

    def add_accessor(array, dtype, component_type, shape, target, **bounds):
        view = add_view(array.astype(dtype).tobytes(), target)
        accessors.append({
            "bufferView": view, "componentType": component_type,
            "count": len(array), "type": shape, **bounds,
        })
        return len(accessors) - 1

    position = add_accessor(positions, "<f4", 5126, "VEC3", 34962,
                            min=positions.min(axis=0).tolist(), max=positions.max(axis=0).tolist())
    normal = add_accessor(normals, "<f4", 5126, "VEC3", 34962)
    texcoord = add_accessor(uv, "<f4", 5126, "VEC2", 34962)
    indices = add_accessor(triangles.ravel(), "<u4", 5125, "SCALAR", 34963)

    png = BytesIO()
    atlas.save(png, format="PNG", compress_level=3)
    image_view = add_view(png.getvalue())
    unlit = "KHR_materials_unlit"
    material = {
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 0.68,
        },
        "extensions": {unlit: {}},
    }

    document = {
        "asset": {"version": "2.0", "generator": "NoseLab 3D"},
        "extensionsUsed": [unlit],
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": position, "NORMAL": normal, "TEXCOORD_0": texcoord},
            "indices": indices, "material": 0,
        }]}],
        "materials": [material],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": image_view, "mimeType": "image/png"}],
        "buffers": [{"byteLength": len(binary)}], "bufferViews": views, "accessors": accessors,
    }
    closure = neck_base(positions, triangles, uv, atlas, neck_source) if neck_source is not None else None
    if closure is not None:
        points, faces, color = closure
        cap_positions = add_accessor(points, "<f4", 5126, "VEC3", 34962,
                                     min=points.min(axis=0).tolist(), max=points.max(axis=0).tolist())
        cap_indices = add_accessor(faces.ravel(), "<u4", 5125, "SCALAR", 34963)
        document["materials"].append({"pbrMetallicRoughness": {"baseColorFactor": [*color, 1],
                                      "metallicFactor": 0, "roughnessFactor": .9}, "extensions": {unlit: {}}})
        document["meshes"].append({"primitives": [{"attributes": {"POSITION": cap_positions},
                                                   "indices": cap_indices, "material": 1}]})
        document["nodes"].append({"name": "NoseLabNeckBase", "mesh": 1})
        document["scenes"][0]["nodes"].append(1)
        document["buffers"][0]["byteLength"] = len(binary)
    encoded = pad(json_bytes(document), b" ")
    return b"".join((
        struct.pack("<4sII", b"glTF", 2, 28 + len(encoded) + len(binary)),
        struct.pack("<I4s", len(encoded), b"JSON"), encoded,
        struct.pack("<I4s", len(binary), b"BIN\0"), binary,
    ))
