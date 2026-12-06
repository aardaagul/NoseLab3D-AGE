import hashlib
import struct
from collections.abc import Mapping

import numpy as np


BASE_TOOLS = (
    "dorsal_hump", "tip_projection", "tip_rotation", "tip_width",
    "alar_base_width", "bridge_width",
)
TOOLS = (*BASE_TOOLS, "radix_height", "nose_length", "columella", "alar_flare", "straightening", "supratip_break")


def topology_id(vertex_count, triangles):
    digest = hashlib.sha256(struct.pack("<I", vertex_count))
    digest.update(triangles.astype("<u4").tobytes())
    return f"sha256:{digest.hexdigest()}"


def validate_mesh(bundle):
    positions = np.asarray(bundle["positions"], dtype="<f4")
    triangles = np.asarray(bundle["triangles"])
    uv = np.asarray(bundle["uv"], dtype="<f4")
    normals = np.asarray(bundle["normals"], dtype="<f4")
    count = len(positions)
    if count < 3 or positions.shape != (count, 3) or normals.shape != (count, 3):
        raise ValueError("Invalid position or normal array.")
    if uv.shape != (count, 2) or not all(np.isfinite(a).all() for a in (positions, normals, uv)):
        raise ValueError("Missing or non-finite UV or mesh data.")
    if np.any((uv < 0) | (uv > 1)):
        raise ValueError("UV coordinates must lie in the atlas.")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or not triangles.size:
        raise ValueError("Missing triangle indices.")
    if triangles.dtype.kind not in "iu" or np.any((triangles < 0) | (triangles >= count)):
        raise ValueError("Invalid triangle indices.")
    if not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-3):
        raise ValueError("Vertex normals must be normalized.")
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    points = positions[triangles]
    faces = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    if np.any(np.linalg.norm(faces, axis=1) <= 1e-12):
        raise ValueError("Degenerate geometry.")
    # At an anatomical crease the adjacent surfaces can pull the average
    # normal inward. The face still needs support from at least one corner.
    if np.any(np.max(np.einsum("ij,ikj->ik", faces, normals[triangles]), axis=1) <= 0):
        raise ValueError("Face winding disagrees with vertex normals.")
    texels = uv[triangles]
    edges = texels[:, 1:] - texels[:, :1]
    uv_area = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
    if np.any(np.abs(uv_area) <= 1e-10):
        raise ValueError("Degenerate UV triangle.")
    if bundle.get("topology_id") != topology_id(count, triangles):
        raise ValueError("Topology identifier does not match exported indices.")
    return positions, triangles, uv, normals


def export_regions(bundle, positions):
    count = len(positions)
    ids = np.asarray(bundle.get("source_vertex_ids", np.arange(count)))
    if ids.shape != (count,) or ids.dtype.kind not in "iu" or np.any(ids < 0):
        raise ValueError("Invalid source vertex mapping.")
    _, first, groups = np.unique(ids, return_index=True, return_inverse=True)
    if not np.allclose(positions, positions[first[groups]], atol=1e-7, rtol=0):
        raise ValueError("UV seam vertices do not share their source position.")
    by_tool = bundle["regions"]
    if not isinstance(by_tool, Mapping) or by_tool.keys() not in (set(BASE_TOOLS), set(TOOLS)):
        raise ValueError("The six base regions are required; advanced regions must be supplied together.")
    regions = {}
    for tool in by_tool:
        region = by_tool[tool]
        indices = np.asarray(region["indices"])
        weights = np.asarray(region["weights"], dtype=float)
        pivot = np.asarray(region["pivot"], dtype=float)
        if (indices.ndim != 1 or indices.dtype.kind not in "iu"
                or np.any((indices < 0) | (indices >= count))
                or len(np.unique(indices)) != len(indices)):
            raise ValueError("Invalid region indices.")
        if (weights.shape != indices.shape or not np.isfinite(weights).all()
                or np.any((weights < 0) | (weights > 1)) or not np.any(weights > 0)
                or pivot.shape != (3,) or not np.isfinite(pivot).all()):
            raise ValueError("Invalid tool weights or pivot.")
        dense = np.zeros(count)
        dense[indices] = weights
        if not np.allclose(dense, dense[first[groups]], atol=1e-7, rtol=0):
            raise ValueError("Tool weights differ at a UV seam.")
        regions[tool] = {"indices": indices.tolist(), "weights": weights.tolist(), "pivot": pivot.tolist()}
    return {
        "schema_version": "1.0", "topology_id": bundle["topology_id"],
        "vertex_count": count, "source_vertex_ids": ids.tolist(), "regions": regions,
    }
