"""Vectorized multi-view UV texture baking with PCF occlusion and chart-safe color harmonization."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree


REQUIRED_VIEWS = {"front", "right45", "left45"}
SRGB = np.arange(256, dtype=np.float32) / 255
LINEAR = np.where(SRGB <= 0.04045, SRGB / 12.92, ((SRGB + 0.055) / 1.055) ** 2.4)


def triangle_pixels(vertices, width, height):
    """Return pixel indices and affine barycentrics, with centres at integer XY."""
    low = np.maximum(np.ceil(vertices.min(axis=0)), 0).astype(int)
    high = np.minimum(np.floor(vertices.max(axis=0)), (width - 1, height - 1)).astype(int)
    if np.any(low > high):
        return None
    a, b, c = vertices
    ab, ac = b - a, c - a
    determinant = ab[0] * ac[1] - ab[1] * ac[0]
    if abs(determinant) < 1e-10:
        return None
    y, x = np.ogrid[low[1]:high[1] + 1, low[0]:high[0] + 1]
    u = ((x - a[0]) * ac[1] - (y - a[1]) * ac[0]) / determinant
    v = (ab[0] * (y - a[1]) - ab[1] * (x - a[0])) / determinant
    w = 1 - u - v
    row, col = np.nonzero((u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6))
    return row + low[1], col + low[0], np.column_stack((w[row, col], u[row, col], v[row, col]))


@lru_cache(maxsize=2)
def raster_map(triangles_bytes, uv_bytes, size, persist):
    triangles = np.frombuffer(triangles_bytes, dtype="<u4").reshape(-1, 3)
    uv = np.frombuffer(uv_bytes, dtype="<f4").reshape(-1, 2)
    root = Path(__file__).resolve().parents[2] / "weights" / "cache"
    key = sha256(triangles_bytes + uv_bytes).hexdigest()[:20]
    path = root / f"uv-v1-{key}-{size}.npz"
    if persist and path.is_file():
        with np.load(path, allow_pickle=False) as cached:
            return cached["covered"], cached["vertices"], cached["barycentric"]
    owner = np.full((size, size), -1, dtype=np.int32)
    bary = np.zeros((size, size, 3), dtype=np.float32)
    interior = np.zeros((size, size), dtype=bool)
    uv_pixels = uv * size - 0.5
    for index, indices in enumerate(triangles):
        patch = triangle_pixels(uv_pixels[indices], size, size)
        if patch is None:
            continue
        y, x, weights = patch
        inside = np.min(weights, axis=1) > 1e-5
        if np.any(inside & interior[y, x]):
            raise ValueError("Overlapping UV triangle interiors.")
        take = inside | (owner[y, x] == -1)
        y, x = y[take], x[take]
        owner[y, x] = index
        bary[y, x] = weights[take]
        interior[y, x] = inside[take]
    covered = owner >= 0
    if not covered.any():
        raise ValueError("No rasterizable UV surface.")
    vertices, weights = triangles[owner[covered]], bary[covered]
    if persist:
        root.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".pending")
        with pending.open("wb") as handle:
            np.savez(handle, covered=covered, vertices=vertices, barycentric=weights)
        pending.replace(path)
    return covered, vertices, weights


def atlas_surface(positions, triangles, uv, normals, size, persist=False):
    covered, vertices, weights = raster_map(triangles.astype("<u4").tobytes(), uv.astype("<f4").tobytes(), size, persist)
    points = np.einsum("ni,nij->nj", weights, positions[vertices])
    directions = np.einsum("ni,nij->nj", weights, normals[vertices])
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    return covered, points, directions


def camera_transform(pose):
    k, r, t = (np.asarray(pose[key], dtype=np.float32) for key in ("K", "R", "t"))
    if (pose["convention"] != "opencv_world_to_camera" or k.shape != (3, 3)
            or r.shape != (3, 3) or t.shape != (3,)
            or not all(np.isfinite(value).all() for value in (k, r, t))
            or not np.allclose(k[2], (0, 0, 1)) or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(r @ r.T, np.eye(3), atol=1e-3) or np.linalg.det(r) < 0):
        raise ValueError("Invalid calibrated photo camera.")
    return k, r, t


def upscale_projection(pose, size, full_size, mask, semantic, prediction):
    """Keep the calibrated rays and learned evidence aligned with the sharper photo."""
    sx, sy = np.asarray(full_size, dtype=np.float64) / size
    k = np.array(pose["K"], dtype=np.float64)
    k[:2] *= np.array([[sx], [sy]])
    k[:2, 2] += np.array([sx, sy]) * .5 - .5
    if mask is not None:
        mask = cv2.resize(mask, full_size, interpolation=cv2.INTER_LINEAR).clip(0, 1)
    if semantic is not None:
        semantic = tuple(cv2.resize(layer, full_size, interpolation=cv2.INTER_LINEAR) for layer in semantic)
    if prediction is not None:
        maps, (x, y, width, height) = prediction
        prediction = maps, (x * sx, y * sy, width * sx, height * sy)
    return {**pose, "K": k}, mask, semantic, prediction


def project(points, k, r, t):
    camera_points = points @ r.T + t
    depth = camera_points[:, 2]
    if np.any(depth <= 1e-4):
        raise ValueError("Mesh intersects the near plane of a photo camera.")
    pixels = camera_points @ k.T
    return pixels[:, :2] / depth[:, None], depth


def depth_image(pixels, depth, triangles, width, height):
    scale = min(1.0, 1280 / max(width, height))
    small = (pixels + 0.5) * scale - 0.5
    dw, dh = int(np.ceil(width * scale)), int(np.ceil(height * scale))
    zbuffer = np.full((dh, dw), np.inf, dtype=np.float32)
    corners = small[triangles]
    lo = np.maximum(np.ceil(corners.min(axis=1)), 0).astype(np.int32)
    hi = np.minimum(np.floor(corners.max(axis=1)), [dw - 1, dh - 1]).astype(np.int32)
    box = np.maximum(hi - lo + 1, 0)
    a, b, c = corners.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    determinant = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    area = box.prod(axis=1)
    area[np.abs(determinant) < 1e-10] = 0
    valid = np.flatnonzero(area)
    if not valid.size:
        return zbuffer, scale
    running = np.r_[0, np.cumsum(area[valid])]
    inverse = 1 / depth[triangles]
    start = 0
    while start < len(valid):
        end = max(start + 1, np.searchsorted(running, running[start] + 140_000, side="right") - 1)
        indexes = valid[start:end]
        count = area[indexes]
        take = np.repeat(indexes, count)
        offset = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        x = lo[take, 0] + offset % box[take, 0]
        y = lo[take, 1] + offset // box[take, 0]
        dx, dy = x - a[take, 0], y - a[take, 1]
        u = (dx * ac[take, 1] - dy * ac[take, 0]) / determinant[take]
        v = (ab[take, 0] * dy - ab[take, 1] * dx) / determinant[take]
        w = 1 - u - v
        inside = (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
        ids = take[inside]
        depth_values = 1 / (w[inside] * inverse[ids, 0] + u[inside] * inverse[ids, 1] + v[inside] * inverse[ids, 2])
        np.minimum.at(zbuffer, (y[inside], x[inside]), depth_values)
        start = end
    return zbuffer, scale


def masked_color(image, pixels, mask, labels, skin, scalp, neck, hairline=None, *,
                 tap_visibility=None, ear_cutoff=0.26, sub_chin=None, ear_hair=None):
    x, y = pixels.T
    x0, y0 = x.astype(int), y.astype(int)
    x1, y1 = np.minimum(x0 + 1, image.shape[1] - 1), np.minimum(y0 + 1, image.shape[0] - 1)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    color = np.zeros((len(x), 3), dtype=np.float32)
    mass = np.zeros(len(x), dtype=np.float32)
    regions = [(region, np.flatnonzero(labels == region), alpha) for region, alpha in
               ((1, scalp), (2, neck), (3, skin))] if labels is not None else ()
    for px, py, blend in (
        (x0, y0, (1 - fx) * (1 - fy)), (x1, y0, fx * (1 - fy)),
        (x0, y1, (1 - fx) * fy), (x1, y1, fx * fy),
    ):
        if mask is not None:
            blend *= _smoothstep((mask[py, px] - .45) / .35)
        if tap_visibility is not None:
            tap_visibility(px, py, blend)
        for region, selected, alpha in regions:
            if alpha is None:
                blend[selected] = 0
            else:
                evidence = alpha[py[selected], px[selected]]
                if region == 1 and scalp is not skin and skin is not None and hairline is not None:
                    transition = hairline[selected]
                    idx = selected[transition]
                    evidence[transition] = np.minimum(evidence[transition] + skin[py[idx], px[idx]], 1)
                if region == 2 and scalp is not None and sub_chin is not None:
                    # Smoothly preserve natural beard hair wrapping under the chin/jawline without a hard step!
                    beard_w = sub_chin[selected].astype(np.float32)
                    nz = beard_w > 0
                    if np.any(nz):
                        idx = selected[nz]
                        evidence[nz] = np.minimum(evidence[nz] + beard_w[nz] * scalp[py[idx], px[idx]], 1)
                if region == 3 and scalp is not None and scalp is not skin:
                    eh = ear_hair[selected] if ear_hair is not None else np.zeros(len(selected), dtype=bool)
                    if np.any(eh):
                        idx = selected[eh]
                        h_conf = scalp[py[idx], px[idx]]
                        evidence[eh] = np.maximum(evidence[eh], h_conf * _smoothstep((h_conf - .64) / .22))
                    # Reject dark hair pixels bleeding onto the outer ear helix/earlobe rim (~eh)!
                    outer = ~eh
                    if np.any(outer):
                        idx_o = selected[outer]
                        h_out = scalp[py[idx_o], px[idx_o]]
                        evidence[outer] *= 1.0 - _smoothstep((h_out - .32) / .28)
                cutoff = ear_cutoff if region == 3 else .50
                ramp_lo = max(0.05, cutoff - 0.08)
                blend[selected] *= np.where(evidence > cutoff, _smoothstep((evidence - ramp_lo) / .33), 0)
        color += LINEAR[image[py, px]] * blend[:, None]
        mass += blend
    return color / np.maximum(mass[:, None], 1e-8), mass


def _smoothstep(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def nasal_region(points):
    x, y, z = points.T
    return (_smoothstep((.033 - np.abs(x)) / .014) * _smoothstep((z - .015) / .018)
            * _smoothstep((y + .057) / .015) * _smoothstep((.013 - y) / .015))


def prefer_front_photo(colors, points, directions, labels, front_colors, front_weight, *, bottom_weight=None):
    """Keep registered skin detail from one camera on the visible front of the face."""
    selected = np.flatnonzero((front_weight > .08) & np.isin(labels, (0, 4)))
    if not len(selected):
        return
    # On steep nasal sidewalls, let high-resolution oblique 45° views stay sharp instead of stretching grazing front pixels.
    nose_side = nasal_region(points[selected])
    face_facing = _smoothstep((directions[selected, 2] - .22) / .53)
    nose_facing = _smoothstep((directions[selected, 2] - .56) / .28)
    facing = face_facing * (1.0 - nose_side) + nose_facing * nose_side
    central = _smoothstep((.064 - np.abs(points[selected, 0])) / .027)
    strength = facing * central * _smoothstep((front_weight[selected] - .08) / .34)
    if bottom_weight is not None:
        # Preserve dedicated basal (bottom) photo sharpness on downward-facing nostrils, under-lip, and under-chin.
        basal_keep = _smoothstep((-directions[selected, 1] - .18) / .30) * _smoothstep(bottom_weight[selected] / .12)
        strength *= 1.0 - 0.90 * basal_keep
    colors[selected] += (front_colors[selected] - colors[selected]) * strength[:, None]


def correspondence_weight(pixels, expected, view):
    maps, (x, y, width, height) = view
    h, w = maps.shape[1:]
    col = (pixels[:, 0] + .5 - x) * (w / width) - .5
    row = (pixels[:, 1] + .5 - y) * (h / height) - .5
    coord = np.vstack((row, col))
    predicted = np.column_stack([map_coordinates(band, coord, order=1) for band in maps[:2]])
    mask = map_coordinates(maps[2], coord, order=1)
    error = np.linalg.norm(predicted - expected, axis=1)
    return 1 - .88 * _smoothstep((mask - .40) / .35) * _smoothstep((error - .05) / .14)


def surface_tap_weight(zbuffer, scale, inverse_k, normals, plane, x, y):
    """Compare a photo tap with the local tangent plane at the same depth-buffer pixel."""
    row = np.clip(np.rint((y + .5) * scale - .5).astype(int), 0, zbuffer.shape[0] - 1)
    col = np.clip(np.rint((x + .5) * scale - .5).astype(int), 0, zbuffer.shape[1] - 1)
    observed = zbuffer[row, col]
    photo = np.column_stack(((col + .5) / scale - .5, (row + .5) / scale - .5, np.ones(len(row))))
    ray = photo @ inverse_k.T
    denominator = (ray * normals).sum(axis=1)
    valid = np.isfinite(observed) & (np.abs(denominator) > 1e-5)
    expected = np.divide(plane, denominator, out=np.zeros_like(plane), where=valid)
    return np.where(valid & (expected > 0), _smoothstep((.0045 - np.abs(observed - expected)) / .003), 0)


def sample_photo(image, pose, vertices, triangles, points, normals, mask, confidence, *,
                 labels=None, skin_alpha=None, scalp_alpha=None, neck_alpha=None, hairline=None,
                 canonical_uv=None, predicted_uv=None, return_confidence=False):
    width, height = image.size
    k, r, t = camera_transform(pose)
    vertex_pixels, vertex_depth = project(vertices, k, r, t)
    zbuffer, scale = depth_image(vertex_pixels, vertex_depth, triangles, width, height)
    pixels, depth = project(points, k, r, t)
    view = -r.T @ t - points
    facing = np.sum(normals * view, axis=1) / np.linalg.norm(view, axis=1)
    x, y = pixels.T
    inside = (x >= 0) & (y >= 0) & (x <= width - 1) & (y <= height - 1)
    lateral = (labels == 3) if labels is not None else np.zeros(len(points), dtype=bool)
    scalp_or_neck = np.isin(labels, (1, 2)) if labels is not None else np.zeros(len(points), dtype=bool)
    is_eye = (labels == 4) if labels is not None else np.zeros(len(points), dtype=bool)
    angle_limit = np.where(lateral, .16, np.where(scalp_or_neck, .22, .16))
    slot_ok = np.ones(len(points), dtype=bool) if pose["slot"] == "front" else ~is_eye
    if pose.get("profile_texture"):
        # Silhouette-aligned ±90° profile contributes crisp ears, temples, side-cheeks, side-jaw, neck, and side hair!
        slot_ok &= lateral | scalp_or_neck | ((labels == 0) & (np.abs(normals[:, 0]) > .26))
    elif pose.get("texture_only"):
        slot_ok &= lateral | (scalp_or_neck & (normals[:, 2] < .38))
    indices = np.flatnonzero(inside & slot_ok & (facing > angle_limit))
    if not len(indices):
        empty = (indices, np.empty(0, dtype=np.float32), np.empty((0, 3), dtype=np.float32))
        return (*empty, np.empty(0, dtype=np.float32)) if return_confidence else empty

    # 2x2 bilinear PCF visibility check eliminates nearest-neighbor z-buffer staircase pixelation on the nasal bridge.
    zf = (pixels[indices] + 0.5) * scale - 0.5
    dh, dw = zbuffer.shape
    zx0 = np.clip(np.floor(zf[:, 0]).astype(int), 0, dw - 1)
    zy0 = np.clip(np.floor(zf[:, 1]).astype(int), 0, dh - 1)
    zx1 = np.minimum(zx0 + 1, dw - 1)
    zy1 = np.minimum(zy0 + 1, dh - 1)
    fx = np.clip(zf[:, 0] - zx0, 0.0, 1.0)
    fy = np.clip(zf[:, 1] - zy0, 0.0, 1.0)
    d = depth[indices]
    eye_sel = is_eye[indices]
    z_bias = np.where(eye_sel, 0.0018, 0.0045)
    z_span = np.where(eye_sel, 0.0014, 0.0025)

    def _vis(zy, zx):
        nearest = zbuffer[zy, zx]
        return np.where(np.isfinite(nearest), np.clip((nearest + z_bias - d) / z_span, 0.0, 1.0), 0.0)

    visibility = (
        (1.0 - fx) * (1.0 - fy) * _vis(zy0, zx0)
        + fx * (1.0 - fy) * _vis(zy0, zx1)
        + (1.0 - fx) * fy * _vis(zy1, zx0)
        + fx * fy * _vis(zy1, zx1)
    )
    contributing = visibility > 0
    indices, visibility = indices[contributing], visibility[contributing]

    edge = np.minimum.reduce((x[indices] + 0.5, y[indices] + 0.5,
                              width - 0.5 - x[indices], height - 0.5 - y[indices]))
    # High smooth selectivity on central face/nose kills multi-view ghosting; softer on sides/scalp.
    front_zone = _smoothstep((0.060 - np.abs(points[indices, 0])) / 0.024) * _smoothstep((points[indices, 2] + 0.015) / 0.035)
    exponent = 2.8 + 2.7 * front_zone
    taper_span = np.where(lateral[indices], 0.22, np.where(scalp_or_neck[indices], 0.14, 0.22))
    taper = _smoothstep((facing[indices] - angle_limit[indices]) / taper_span)
    edge_span = 28.0 if min(width, height) >= 256 else 12.0
    edge_w = np.minimum(edge / edge_span, 1.0)
    weights = (facing[indices] ** exponent) * edge_w * confidence * taper * visibility
    # Decoupled linear observation confidence: prevents facing**5.5 from wiping out visible under-lip/nose/chin/ear detail!
    obs_conf = taper * edge_w * confidence * visibility
    is_side90 = pose["slot"] in ("right90", "left90")
    is_bottom = pose["slot"] == "bottom"
    if pose.get("profile_texture") and labels is not None:
        face_sel = labels[indices] == 0
        if np.any(face_sel):
            # Smooth feather on cheek/jaw (eliminates sharp diagonal seam line from ±90° silhouette fallback!)
            side_fade = _smoothstep((np.abs(normals[indices[face_sel], 0]) - .26) / .34)
            weights[face_sel] *= side_fade
            obs_conf[face_sel] *= side_fade
    elif pose.get("texture_only") and labels is not None:
        sn_sel = scalp_or_neck[indices]
        if np.any(sn_sel):
            rear_fade = _smoothstep((.38 - normals[indices[sn_sel], 2]) / .28)
            weights[sn_sel] *= rear_fade
            obs_conf[sn_sel] *= rear_fade
    tap_visibility = None
    if labels is not None:
        nose = nasal_region(points[indices]) * (labels[indices] == 0)
        if not is_bottom:
            underside = nose * _smoothstep((-normals[indices, 1] - .18) / .36)
            under_keep = 1 - underside * (1 - _smoothstep((facing[indices] - .34) / .34) * visibility)
            weights *= under_keep
            if predicted_uv is not None:
                valid_uv = np.isfinite(canonical_uv[indices, 0]) & (nose > .05)
                selected = indices[valid_uv]
                agree = correspondence_weight(pixels[selected], canonical_uv[selected], predicted_uv)
                uv_keep = 1 - nose[valid_uv] * (1 - agree)
                weights[valid_uv] *= uv_keep
                obs_conf[valid_uv] *= uv_keep
            near_nose = np.flatnonzero(nose > .05)
            if len(near_nose):
                selected = indices[near_nose]
                inverse_k = np.linalg.inv(k)
                local_normals = normals[selected] @ r.T
                camera_points = points[selected] @ r.T + t
                plane = (camera_points * local_normals).sum(axis=1)

                def tap_visibility(px, py, blend):
                    same_surface = surface_tap_weight(zbuffer, scale, inverse_k, local_normals, plane,
                                                      px[near_nose], py[near_nose])
                    blend[near_nose] *= 1 - nose[near_nose] * (1 - same_surface)

    if mask is not None:
        mask = np.asarray(mask, dtype=np.float32)
        if (mask.shape != (height, width) or not np.isfinite(mask).all()
                or np.any((mask < 0) | (mask > 1))):
            raise ValueError("Invalid photo mask.")
    pts_i = points[indices]
    real_head = labels is not None and len(points) > 100
    sub_chin = (_smoothstep((pts_i[:, 1] + 0.128) / 0.022) * _smoothstep((pts_i[:, 2] + 0.022) / 0.024)) if real_head else None
    # Strictly inner ear-temple root (|x| < 0.077), NEVER outer protruding ear helix -> zero floating brown arc above ear!
    ear_hair = ((np.abs(pts_i[:, 0]) < 0.077) & ((pts_i[:, 1] > -0.018) | ((pts_i[:, 1] > -0.030) & (pts_i[:, 2] > -0.068)))) if real_head else None
    colors, support = masked_color(np.asarray(image), pixels[indices], mask,
                                  labels[indices] if labels is not None else None,
                                  skin_alpha, scalp_alpha, neck_alpha,
                                  hairline[indices] if hairline is not None else None,
                                  tap_visibility=tap_visibility,
                                  ear_cutoff=0.22 if is_side90 else 0.34,
                                  sub_chin=sub_chin,
                                  ear_hair=ear_hair)
    weights *= support
    obs_conf *= support

    # Dedicated view specialization: ±90° dominates ears; bottom dominates nostrils, columella, under-lip & under-chin!
    if is_side90 and labels is not None:
        weights *= np.where(lateral[indices], 2.8, 1.0)
    elif is_bottom and labels is not None:
        pts_b = points[indices]
        nrm_b = normals[indices]
        nostril_zone = nasal_region(pts_b) * _smoothstep((-nrm_b[:, 1] - .05) / .35)
        under_chin = _smoothstep((-pts_b[:, 1] - .052) / .028) * _smoothstep((.22 - nrm_b[:, 1]) / .35)
        upper_face = _smoothstep((pts_b[:, 1] + .018) / .028) * _smoothstep((nrm_b[:, 1] + .05) / .30)
        weights *= (1.0 + 2.4 * nostril_zone + 1.6 * under_chin) * (1.0 - 0.85 * upper_face)

    # Gentle front preference on eyes/brows/lips/dorsum; side preference on cheeks/sidewalls/ears.
    centrality = np.clip(1.0 - np.abs(points[indices, 0]) / 0.052, 0.0, 1.0)
    weights *= 1.0 + 0.45 * (centrality if pose["slot"] == "front" else 1.0 - centrality)
    kept = weights > 1e-5
    if return_confidence:
        return indices[kept], weights[kept].astype(np.float32), colors[kept], obs_conf[kept].astype(np.float32)
    return indices[kept], weights[kept].astype(np.float32), colors[kept]


def exposure_gain(colors, baseline):
    luminance = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    current, reference = colors @ luminance, baseline @ luminance
    midtone = (current > 0.08) & (reference > 0.08) & (current < 0.65) & (reference < 0.65)
    for sample in (colors, baseline):
        midtone &= (sample[:, 0] < 1.8 * sample[:, 1]) & (sample.max(axis=1) < 0.9)
    if np.count_nonzero(midtone) < 64:
        return 1.0
    lum_gain = float(np.clip(np.median(reference[midtone] / np.maximum(current[midtone], 0.015)), 0.78, 1.28))
    ch_gain = np.median(baseline[midtone] / np.maximum(colors[midtone], 0.015), axis=0)
    # Tightly damp per-channel chroma shift around scalar luminance gain to prevent green/magenta blotches.
    chroma = np.clip(ch_gain / max(lum_gain, 1e-4), 0.94, 1.06)
    return np.clip(lum_gain * chroma, 0.76, 1.30).astype(np.float32)


def spread(texels, valid, allowed, steps):
    for _ in range(steps):
        new_valid = valid.copy()
        for target, source in (
            (np.s_[1:, :], np.s_[:-1, :]), (np.s_[:-1, :], np.s_[1:, :]),
            (np.s_[:, 1:], np.s_[:, :-1]), (np.s_[:, :-1], np.s_[:, 1:]),
        ):
            take = valid[source] & allowed[target] & ~new_valid[target]
            texels[target][take] = texels[source][take]
            new_valid[target][take] = True
        if np.array_equal(new_valid, valid):
            break
        valid = new_valid
    return valid


def fill_gutter(texels, covered):
    """Extend chart edge colors outside the UV surface before generating mipmaps."""
    outside = ~covered
    if outside.any() and covered.any():
        row, col = distance_transform_edt(outside, return_distances=False, return_indices=True)
        texels[outside] = texels[row[outside], col[outside]]


def diffuse(texels, observed, covered, *, padding=True):
    if not observed.any() or not covered.any():
        return
    resolution = min(512, texels.shape[0])
    small = cv2.resize(np.where(observed[..., None], texels, 0), (resolution, resolution), interpolation=cv2.INTER_AREA)
    mass = cv2.resize(observed.astype(np.float32), (resolution, resolution), interpolation=cv2.INTER_AREA)
    result = np.broadcast_to(texels[observed].mean(axis=0), small.shape).copy()
    for sigma in (48, 14, 3):
        amount = cv2.GaussianBlur(mass, (0, 0), sigma)
        color = cv2.GaussianBlur(small, (0, 0), sigma) / np.maximum(amount[..., None], 1e-6)
        blend = np.clip(amount * 35, 0, 1)[..., None]
        result = result * (1 - blend) + color * blend
    neighborhood = cv2.resize(result, (texels.shape[1], texels.shape[0]), interpolation=cv2.INTER_LINEAR)
    filled = spread(texels, observed, covered, 3)
    texels[covered & ~filled] = neighborhood[covered & ~filled]
    if padding:
        spread(texels, covered, np.ones_like(covered), 3)


def surface_color(points, samples, colors, weights, targets, *, fallback=None, scales=(12, 4, 1.5)):
    """Interpolate donor colors in metres, independently of UV chart placement."""
    origin = points.min(axis=0)
    voxels = ((points - origin) / .004).astype(np.float32)
    shape = tuple(np.ceil(voxels.max(axis=0)).astype(int) + 1)
    indices = tuple(np.rint((samples - origin) / .004).astype(int).clip(0, np.array(shape) - 1).T)
    bins = np.ravel_multi_index(indices, shape)
    count = int(np.prod(shape))
    channels = [np.bincount(bins, weights=weights * channel, minlength=count) for channel in colors.T]
    channels.append(np.bincount(bins, weights=weights, minlength=count))
    components = colors.shape[1]
    grid = np.column_stack(channels).reshape(*shape, components + 1).astype(np.float32)
    grid /= np.maximum(grid[..., -1, None], 1.0)
    result = (np.broadcast_to(np.average(colors, axis=0, weights=weights), (len(targets), components)).copy()
              if fallback is None else fallback.copy())
    coord = voxels[targets].T
    for sigma in scales:
        broad = gaussian_filter(grid, (sigma, sigma, sigma, 0), mode="constant")
        mass = map_coordinates(broad[..., -1], coord, order=1, mode="nearest")
        blend = _smoothstep(mass * 16)[:, None]
        color = np.column_stack([map_coordinates(broad[..., band], coord, order=1, mode="nearest")
                                 for band in range(components)])
        result += (color / np.maximum(mass[:, None], 1e-8) - result) * blend
    return result


def front_hairline(points, labels):
    x, y, z = points.T
    return ((_smoothstep((y - .018) / .023) * _smoothstep((z + .084) / .031))
            * _smoothstep((.092 - np.abs(x)) / .024) * np.isin(labels, (0, 1)))


def observed_hairline(points, membership, zone, hair_w, skin_w):
    """Let the learned hair/skin evidence replace the template in the visible hairline."""
    total = hair_w + skin_w
    donors = np.flatnonzero((zone > .05) & (total > .006))
    if not len(donors):
        return membership
    targets = np.flatnonzero(zone > 0)
    prior = membership[targets, 1] / np.maximum(membership[targets, :2].sum(axis=1), 1e-7)
    ratio = hair_w / np.maximum(total, 1e-7)
    local = surface_color(points, points[donors], ratio[donors, None], total[donors] * 8, targets,
                          fallback=prior[:, None], scales=(2.5, 1.2))[:, 0]
    reliability = _smoothstep(total[targets] / .055)
    inferred = local + (ratio[targets] - local) * reliability
    hair = prior + zone[targets] * (inferred - prior)
    result = membership.copy()
    total_share = membership[targets, :2].sum(axis=1)
    result[targets, 0] = (1 - hair) * total_share
    result[targets, 1] = hair * total_share
    return result


def hair_exemplar(image, alpha):
    distance = cv2.distanceTransform((alpha > .60).astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(distance.argmax(), alpha.shape)
    radius = min(36, int(distance[y, x] / 1.7), x, y, alpha.shape[1] - x - 1, alpha.shape[0] - y - 1)
    if radius < 7:
        return None
    crop = np.asarray(image)[y-radius:y+radius+1, x-radius:x+radius+1]
    luma = LINEAR[crop] @ np.array([.2126, .7152, .0722], dtype=np.float32)
    base = cv2.GaussianBlur(luma, (0, 0), 2.1)
    detail = np.clip((luma - base) / np.maximum(base, .025), -.22, .22)
    return detail - detail.mean()


def posterior_detail(points, exemplar):
    # Dual-phase non-mirrored wrap eliminates diamond/chevron reflection tiling on the back of the head!
    h, w = exemplar.shape
    wy = np.hanning(h).astype(np.float32)[:, None]
    wx = np.hanning(w).astype(np.float32)[None, :]
    tile = exemplar * np.sqrt(np.maximum(wy * wx, 0.02))
    x, y, z = points.T
    angle = np.arctan2(x, -(z + .062))
    coord_a = np.vstack((np.mod(y * 1080.0, h), np.mod(angle * 88.0, w)))
    coord_b = np.vstack((np.mod(y * 1540.0 + angle * 19.0 + h * 0.41, h), np.mod(angle * 134.0 - y * 240.0 + w * 0.63, w)))
    return 0.62 * map_coordinates(tile, coord_a, order=1, mode="wrap") + 0.38 * map_coordinates(tile, coord_b, order=1, mode="wrap")


def semantic_fill(texels, covered, seen, points, labels, hair, skin, *, confidence=None, memberships=None,
                  hairline=None, exemplar=None, directions=None, nostril_ao=None, ear_ao=None, clothing_color=None):
    output = texels[covered].copy()
    hair_rgb, hair_w = hair
    skin_rgb, skin_w = skin
    skin_colors = skin_rgb / np.maximum(skin_w[:, None], 1e-9)
    hair_colors = hair_rgb / np.maximum(hair_w[:, None], 1e-9)
    side = seen & (labels == 3) & (skin_w > 0)
    hair_seeds = seen & (hair_w > 0) & ((labels == 1) | (points[:, 1] > .04))
    scalp_skin = seen & (labels == 1) & (skin_w > 0)
    neck = seen & (labels == 2) & (skin_w > 0)
    cheek = seen & (labels == 0) & (skin_w > 0) & (np.abs(points[:, 0]) > .034)
    cheek &= (points[:, 1] > -.055) & (points[:, 1] < .027)
    direct = seen.astype(np.float32) if confidence is None else confidence.copy()
    luma_w = np.array([.2126, .7152, .0722], dtype=np.float32)
    if neck.any():
        luminance = skin_colors @ luma_w
        ref_lum = float(np.median(luminance[neck]))
        if cheek.any():
            # Anchor neck brightness to clean lower-cheek/jaw skin so lower neck never turns darker muddy brown!
            cheek_lum = float(np.median(luminance[cheek]))
            ref_lum = max(ref_lum, cheek_lum * 0.92)
        # Apply shadow suppression to vertical throat (preserve real dark beard under the chin y > -0.112!)
        throat_only = neck & (points[:, 1] <= -0.112)
        if not throat_only.any():
            throat_only = neck
        relative = luminance[throat_only] / max(ref_lum, 1e-6)
        direct[throat_only] *= _smoothstep((relative - .48) / .34)
        neck &= direct > .25
    # Heal isolated dark specks on forward/side-facing outer alar wings (leaves recessed nostril cavities dark!)
    if directions is not None:
        alar_rim = seen & (labels == 0) & (nasal_region(points) > .20) & (directions[:, 1] > -.38)
        if alar_rim.any():
            out_luma = output @ luma_w
            speck = alar_rim & (out_luma < .072)
            if speck.any():
                direct[speck] *= _smoothstep((out_luma[speck] - .015) / .055)
    n_classes = max(5, int(labels.max()) + 1) if memberships is None else memberships.shape[1]
    if memberships is None:
        memberships = np.eye(n_classes, dtype=np.float32)[labels]
    if hairline is not None:
        memberships = observed_hairline(points, memberships, hairline, hair_w, skin_w)
    is_full_head = directions is not None and len(points) > 1000
    if is_full_head:
        memberships = memberships.copy()
        px, py, pz = points.T
        # 1) Inner upper ear-temple root: where strong real hair meets skull root, let hair replace pink ear-skin fill!
        ear_top = (labels == 3) & (np.abs(px) < 0.077) & (py > -0.018) & (hair_w > 1.8 * skin_w) & (hair_w > 0.04)
        if np.any(ear_top):
            h_share = _smoothstep((hair_w[ear_top] / np.maximum(hair_w[ear_top] + skin_w[ear_top], 1e-6) - 0.55) / 0.30)
            tot_eh = memberships[ear_top, 1] + memberships[ear_top, 3]
            memberships[ear_top, 1] = tot_eh * h_share
            memberships[ear_top, 3] = tot_eh * (1.0 - h_share)
        # 2) Continuous 1.6 cm 3D nape hairline curve on unobserved posterior head (kills jagged hair spikes behind ears!)
        post_nape = (pz < -0.042) & ((memberships[:, 1] + memberships[:, 2]) > 0.50) & (direct < 0.85)
        if np.any(post_nape):
            nape_curve = -0.074 + 0.017 * _smoothstep((np.abs(px[post_nape]) - 0.028) / 0.030)
            hair_prob = _smoothstep((py[post_nape] - (nape_curve - 0.008)) / 0.016)
            blend_nape = 1.0 - direct[post_nape]
            sn_tot = memberships[post_nape, 1] + memberships[post_nape, 2]
            cur_h = memberships[post_nape, 1] / np.maximum(sn_tot, 1e-6)
            new_h = cur_h + blend_nape * (hair_prob - cur_h)
            memberships[post_nape, 1] = sn_tot * new_h
            memberships[post_nape, 2] = sn_tot * (1.0 - new_h)
        # 3) Seamless unobserved under-chin transition strictly BEHIND chin tip (preserves solid front/bottom chin goatee!)
        submental = (py < -0.108) & (pz < 0.015) & (directions[:, 1] < -0.52) & ((memberships[:, 0] + memberships[:, 2]) > 0.50) & (direct < 0.65)
        if np.any(submental):
            neck_share = _smoothstep((-py[submental] - 0.108) / 0.018) * _smoothstep((-directions[submental, 1] - 0.52) / 0.34)
            neck_share *= _smoothstep((0.015 - pz[submental]) / 0.016) * (1.0 - direct[submental])
            fn_tot = memberships[submental, 0] + memberships[submental, 2]
            cur_n = memberships[submental, 2] / np.maximum(fn_tot, 1e-6)
            new_n = np.maximum(cur_n, neck_share)
            memberships[submental, 2] = fn_tot * new_n
            memberships[submental, 0] = fn_tot * (1.0 - new_n)
    uniform = _smoothstep((memberships.max(axis=1) - .50) / .46)
    if hairline is not None:
        uniform = np.maximum(uniform, hairline * _smoothstep((hair_w + skin_w) / .075))
    # Preserve crisp observed ear/face/sub-chin borders instead of replacing them with blurry fill halos!
    if directions is not None:
        uniform = np.maximum(uniform, np.isin(labels, (0, 2, 3)) * _smoothstep((direct - .18) / .28))
    direct *= uniform
    fill = np.zeros_like(output)
    mirrored = 0
    face = seen & (labels == 0)
    if hairline is not None:
        face |= seen & (hairline > .25) & (skin_w > 2 * hair_w)
        face &= (hairline < .25) | (skin_w >= hair_w)
    if is_full_head:
        # Prevent dark under-jaw shadow (behind chin tip, z < 0.012) from bleeding across unobserved neck skin!
        out_lum = output @ luma_w
        chin_dark = face & (points[:, 1] < -0.108) & (points[:, 2] < 0.012) & (out_lum < 0.14)
        if np.any(face & ~chin_dark):
            face = face & ~chin_dark
    eye_seen = seen & (labels == 4)
    categories = (
        (face, output, np.array([.36, .28, .24])),
        (hair_seeds if hair_seeds.any() else scalp_skin, hair_colors if hair_seeds.any() else skin_colors,
         np.array([.18, .18, .18])),
        (neck if neck.any() else cheek, skin_colors, np.array([.27, .25, .23])),
        (side if side.any() else cheek if cheek.any() else neck, skin_colors, np.array([.27, .25, .23])),
        (eye_seen, output, np.array([.66, .62, .59])),
    )[:memberships.shape[1]]
    for region, (donors, donor_colors, neutral) in enumerate(categories):
        targets = np.flatnonzero((direct < .999) & (memberships[:, region] > 0))
        if not len(targets):
            continue
        color = neutral
        if donors.any():
            samples, colors = points[donors], donor_colors[donors]
            weights = np.maximum(direct[donors], .05)
            trusted_side = side & (direct > .25) & (np.abs(points[:, 0]) > .025)
            if region == 2 and cheek.any() and neck.any():
                # Blend clean cheek/jaw skin tone gently with observed neck so unobserved lower neck matches skin naturally!
                samples = np.concatenate((samples, points[cheek]))
                colors = np.concatenate((colors, skin_colors[cheek]))
                weights = np.r_[weights, np.maximum(direct[cheek], .05) * .45]
            if region == 3 and trusted_side.any():
                other = points[trusted_side] * np.array([-1, 1, 1], dtype=np.float32)
                distance, _ = cKDTree(other).query(points[targets], workers=1)
                mirrored = int(np.count_nonzero(~seen[targets] & (distance < .014)))
                samples = np.concatenate((samples, other))
                colors = np.concatenate((colors, skin_colors[trusted_side]))
                weights = np.r_[weights, direct[trusted_side] * (.72 if is_full_head else .35)]
            scales = (4.5, 2.0, 1.0) if (is_full_head and region == 3) else (12, 4, 1.5)
            color = surface_color(points, samples, colors, weights, targets, scales=scales)
            if is_full_head and region == 1 and hair_seeds.sum() > 500:
                # Anchor posterior filled hair brightness to core 38th-percentile dark hair (prevents washed-out brown back!)
                core_lum = float(np.percentile(hair_colors[hair_seeds] @ luma_w, 38))
                fill_lum = float(np.median(color @ luma_w))
                if fill_lum > 1e-4 and core_lum < fill_lum:
                    color = np.clip(color * float(np.clip(core_lum / fill_lum, 0.70, 1.0)), 0.0, 1.0)
        fill[targets] += color * memberships[targets, region, None]
    if exemplar is not None and hair_seeds.any():
        rear = np.flatnonzero((points[:, 2] < -.052) & (memberships[:, 1] > .70) & (direct < .75))
        if len(rear):
            detail = posterior_detail(points[rear], exemplar)
            fade = _smoothstep((-.052 - points[rear, 2]) / .036) * _smoothstep((.75 - direct[rear]) / .75)
            fill[rear] *= 1 + (.52 * fade * detail)[:, None]
    mix = np.where(direct >= .999, 1, direct)[:, None]
    blended = np.clip(output * mix + fill * (1 - mix), 0, 1)
    # Keep nostrils 100% natural from photo evidence (no synthetic black paint inside nostrils!).
    _ = nostril_ao
    if ear_ao is not None and len(ear_ao) == len(points):
        # Subtle warm anatomical ambient occlusion inside ear concha/scapha/fossa (eliminates flat beige patches inside ears!)
        e_cav = _smoothstep((ear_ao - 0.42) / 0.46) * (labels == 3)
        e_shade = 1.0 - (0.12 + 0.22 * (1.0 - direct)) * e_cav
        blended *= e_shade[:, None]
    if clothing_color is not None:
        # Finish the lower unobserved bust collar/shoulders with the subject's photographed garment color + crew-neck trim!
        c_col = np.asarray(clothing_color, dtype=np.float32).reshape(1, 3)
        px, py, pz = points.T
        collar_y = (
            -0.146
            - 0.014 * _smoothstep((pz + 0.065) / 0.055)
            + 0.011 * _smoothstep((np.abs(px) - 0.044) / 0.038)
        )
        below_collar = _smoothstep((collar_y - py) / 0.008)
        unobs_collar = np.maximum(1.0 - _smoothstep((direct - 0.25) / 0.45), _smoothstep((collar_y - 0.014 - py) / 0.010))
        cloth_w = below_collar * unobs_collar * (labels == 2)
        if np.any(cloth_w > 0.005):
            weave = (
                0.5 * np.sin(px * 420.0 + pz * 160.0) * np.cos(py * 460.0)
                + 0.5 * np.sin(px * 210.0 - py * 230.0)
            )
            hem_band = np.exp(-0.5 * ((py - (collar_y - 0.0045)) / 0.0038) ** 2)
            shade = 0.88 + 0.14 * _smoothstep((pz + 0.15) / 0.12) - 0.10 * hem_band + 0.032 * weave
            fabric = np.clip(c_col * shade[:, None], 0.0, 1.0)
            blended = blended * (1.0 - cloth_w[:, None]) + fabric * cloth_w[:, None]
    texels[covered] = np.clip(blended, 0, 1)
    return {"mirrored_lateral_texels": mirrored, "observed_hair_texels": int(hair_seeds.sum()),
            "unobserved_scalp_without_hair": int((~seen & (labels == 1)).sum()) if not hair_seeds.any() else 0}


def _low_freq_field(atlas_indices, indices, colors, weights, size, low_res=256, sigma=5.0):
    """Fast chart-safe normalized low-pass color field at low_res for seamless illumination matching."""
    uv_idx = atlas_indices[indices]
    wy = (uv_idx // size) * (low_res / size)
    wx = (uv_idx % size) * (low_res / size)
    iy = np.clip(wy.astype(np.int32), 0, low_res - 1)
    ix = np.clip(wx.astype(np.int32), 0, low_res - 1)
    flat_idx = iy * low_res + ix
    cells = low_res * low_res
    w_grid = np.bincount(flat_idx, weights=weights, minlength=cells).astype(np.float32)
    c_grid = np.column_stack([np.bincount(flat_idx, weights=weights * channel, minlength=cells)
                             for channel in colors.T]).astype(np.float32)
    w_img = cv2.GaussianBlur(w_grid.reshape(low_res, low_res), (0, 0), sigma)
    c_img = cv2.GaussianBlur(c_grid.reshape(low_res, low_res, 3), (0, 0), sigma)
    return c_img / np.maximum(w_img[..., None], 1e-6), w_img


def bake_texture(mesh, images, camera_poses, *, masks=None, qualities=None, size=1024, persist=False,
                 vertex_labels=None, semantics=None, correspondence=None, nostril_ao=None, ear_ao=None, clothing_color=None):
    positions, triangles, uv, normals = mesh
    poses = {pose["slot"]: pose for pose in camera_poses}
    if set(poses) != set(images) or len(poses) != len(camera_poses) or not REQUIRED_VIEWS <= poses.keys():
        raise ValueError("Each uploaded view must have exactly one photo camera.")
    covered, points, directions = atlas_surface(positions, triangles, uv, normals, size, persist)
    label = None
    has_hair = False
    hairline = canonical_uv = exemplar = atlas_nostril_ao = atlas_ear_ao = None
    if vertex_labels is not None and semantics:
        _, corners, bary = raster_map(triangles.astype("<u4").tobytes(), uv.astype("<f4").tobytes(), size, persist)
        corner_labels = np.asarray(vertex_labels)[corners]
        membership = np.column_stack([np.sum(bary * (corner_labels == code), axis=1) for code in range(5)])
        membership = np.maximum(membership, 0)
        membership /= membership.sum(axis=1, keepdims=True)
        label = membership.argmax(axis=1)
        if nostril_ao is not None:
            atlas_nostril_ao = np.einsum("ni,ni->n", bary, np.asarray(nostril_ao, dtype=np.float32)[corners])
        if ear_ao is not None:
            atlas_ear_ao = np.einsum("ni,ni->n", bary, np.asarray(ear_ao, dtype=np.float32)[corners])
        hair_rgb, skin_rgb = np.zeros_like(points), np.zeros_like(points)
        hair_w, skin_w = np.zeros(len(points), dtype=np.float32), np.zeros(len(points), dtype=np.float32)
        # A view with weak hair segmentation cannot paint scalp skin over hair
        # confirmed by another view. Subjects without hair may use observed scalp skin.
        has_hair = any(np.count_nonzero(hair > .52) >= max(16, hair.size // 500)
                       for hair, *_ in semantics.values())
        if has_hair:
            hairline = front_hairline(points, label)
            patches = [hair_exemplar(images[slot], semantic[0]) for slot, semantic in semantics.items()]
            exemplar = max((patch for patch in patches if patch is not None), key=lambda patch: patch.size,
                           default=None)
        if correspondence is not None:
            source_uv, valid, _ = correspondence
            supported = valid[corners].all(axis=1) & (nasal_region(points) > .05)
            canonical_uv = np.full((len(points), 2), np.nan, dtype=np.float32)
            canonical_uv[supported] = np.einsum("ni,nij->nj", bary[supported], source_uv[corners[supported]])

    front_colors = np.full_like(points, np.nan)
    front_weight = np.zeros(len(points), dtype=np.float32)
    bottom_weight = np.zeros(len(points), dtype=np.float32)
    strongest = np.zeros_like(front_weight)
    strongest_obs = np.zeros_like(front_weight)
    photo_weight = np.zeros_like(front_weight)
    contributions = {}
    views = []

    for slot in sorted(images, key=lambda name: (name != "front", name.startswith("video_"))):
        confidence = float((qualities or {}).get(slot, 1))
        if not 0 < confidence <= 1:
            raise ValueError("Invalid photo confidence.")
        semantic = (semantics or {}).get(slot)
        if semantic is None:
            scalp_map = None
        elif has_hair:
            # Rear 180° photos can fool front-trained selfie hair segmentation into body-skin; keep foreground head!
            rear_no_hair = (poses[slot].get("texture_only") and not poses[slot].get("profile_texture")
                            and np.count_nonzero(semantic[0] > .45) < max(64, semantic[0].size // 400))
            scalp_map = np.maximum(semantic[0], semantic[1]) if rear_no_hair else semantic[0]
        else:
            scalp_map = semantic[1]
        indices, weight, colors, obs_c = sample_photo(
            images[slot], poses[slot], positions, triangles, points, directions,
            (masks or {}).get(slot), confidence, labels=label,
            skin_alpha=semantic[1] if semantic is not None else None,
            scalp_alpha=scalp_map,
            neck_alpha=semantic[2] if semantic is not None and len(semantic) > 2 else None,
            hairline=(hairline > .18) if hairline is not None else None,
            canonical_uv=canonical_uv,
            predicted_uv=correspondence[2].get(slot) if canonical_uv is not None else None,
            return_confidence=True,
        )
        contributions[slot] = len(indices)
        if slot in REQUIRED_VIEWS and len(indices) == 0:
            raise ValueError("A required view contributes no visible texels.")
        if not len(indices):
            continue
        if slot.startswith("video_"):
            weight *= 1 - .98 * _smoothstep(photo_weight[indices] / .15)
        else:
            photo_weight[indices] += weight
        if slot == "front":
            front_colors[indices] = colors
            front_weight[indices] = weight
        else:
            baseline = front_colors[indices]
            overlap = np.isfinite(baseline[:, 0])
            colors = np.clip(colors * exposure_gain(colors[overlap], baseline[overlap]), 0.0, 1.0)
            if slot == "bottom":
                bottom_weight[indices] = np.maximum(bottom_weight[indices], obs_c)
            if label is not None:
                x, y, z = points[indices].T
                nose = nasal_region(points[indices])
                eye_band = (
                    _smoothstep((np.abs(x) - .013) / .008)
                    * _smoothstep((.052 - np.abs(x)) / .010)
                    * _smoothstep((.016 - np.abs(y)) / .006)
                    * _smoothstep((z + .005) / .012)
                )
                front_ok = _smoothstep(front_weight[indices] / .15)
                nose_front = 0.0 if slot == "bottom" else nose * _smoothstep((directions[indices, 2] - .48) / .30)
                weight *= 1 - np.maximum(.85 * nose_front, .92 * eye_band) * front_ok
                if hairline is not None:
                    weight *= 1 - .72 * hairline[indices] * front_ok
        strongest[indices] = np.maximum(strongest[indices], weight)
        strongest_obs[indices] = np.maximum(strongest_obs[indices], obs_c)
        if label is not None and semantic is not None:
            pixel, _ = project(points[indices], *camera_transform(poses[slot]))
            coord = pixel[:, ::-1].T
            h_cut = np.where(hairline[indices] > 0, .20, .62) if hairline is not None else .62
            s_cut = np.where(hairline[indices] > 0, .20, .50) if hairline is not None else .50
            for idx_sem, (alpha, acc, sums, cut) in enumerate(zip(semantic[:2], (hair_rgb, skin_rgb), (hair_w, skin_w), (h_cut, s_cut))):
                conf = map_coordinates(alpha, coord, order=1, mode="nearest")
                pwr = 3 if idx_sem == 0 else 2
                amount = np.where(conf > cut, (conf ** pwr) * obs_c, 0.0)
                acc[indices] += colors * amount[:, None]
                sums[indices] += amount
        views.append((indices, weight, colors))

    # Chart-safe smooth illumination harmonization + single-consistent-weight sharp blend (zero ringing/halos!).
    use_harmonize = size >= 256 and len(views) > 1
    acc = np.zeros_like(points)
    total_w = np.zeros(len(points), dtype=np.float32)
    if use_harmonize:
        low_res = 256
        atlas_indices = np.flatnonzero(covered)
        # Soft global reference lighting field (sqrt weights blend directional lamp shading smoothly)
        ref_acc = np.zeros((low_res, low_res, 3), dtype=np.float32)
        ref_w = np.zeros((low_res, low_res), dtype=np.float32)
        view_lows = []
        for indices, weight, colors in views:
            face_chart = (atlas_indices[indices] % size) < size * .605
            c_low, w_low = _low_freq_field(atlas_indices, indices[face_chart], colors[face_chart],
                                           np.sqrt(weight[face_chart]), size, low_res=low_res, sigma=5.0)
            ref_acc += c_low * w_low[..., None]
            ref_w += w_low
            view_lows.append((c_low, w_low))
        ref_low = ref_acc / np.maximum(ref_w[..., None], 1e-6)
        # Apply gentle low-frequency shading equalization inside the face island only (U < 0.61), keeping detail 100% crisp.
        for (indices, weight, colors), (v_low, v_w) in zip(views, view_lows):
            uv_idx = atlas_indices[indices]
            uy = (uv_idx // size).astype(np.float32) * (low_res / size)
            ux = (uv_idx % size).astype(np.float32) * (low_res / size)
            # Restrict harmonization to the continuous face island so separate xatlas charts never influence each other
            in_face = (ux < (low_res * 0.605))
            if np.any(in_face):
                diff_grid = np.clip((ref_low - v_low) * np.clip(v_w[..., None] * 10.0, 0.0, 1.0), -0.10, 0.10)
                diff_full = cv2.resize(diff_grid, (size, size), interpolation=cv2.INTER_LINEAR).reshape(-1, 3)
                delta = diff_full[uv_idx] * 0.55
                delta[~in_face] = 0.0
                if hairline is not None:
                    delta *= (1 - .8 * hairline[indices, None])
                colors = np.clip(colors + delta, 0.0, 1.0)
            acc[indices] += colors * weight[:, None]
            total_w[indices] += weight
    else:
        for indices, weight, colors in views:
            acc[indices] += colors * weight[:, None]
            total_w[indices] += weight

    observed = total_w > 0
    colors = np.clip(acc[observed] / total_w[observed, None], 0.0, 1.0)
    if label is not None:
        prefer_front_photo(colors, points[observed], directions[observed], label[observed],
                           front_colors[observed], front_weight[observed],
                           bottom_weight=bottom_weight[observed] if np.any(bottom_weight) else None)

    texels = np.zeros((size, size, 3), dtype=np.float32)
    mapped = covered.copy()
    mapped[covered] = observed
    texels[mapped] = colors
    extra = {}
    if label is None:
        diffuse(texels, mapped, covered, padding=False)
    else:
        conf_scale = np.where(label == 0, .42, np.where(label == 1, .65, .48))
        confidence = _smoothstep(strongest_obs / conf_scale)
        extra = semantic_fill(texels, covered, observed, points, label, (hair_rgb, hair_w), (skin_rgb, skin_w),
                              confidence=confidence, memberships=membership, hairline=hairline, exemplar=exemplar,
                              directions=directions, nostril_ao=atlas_nostril_ao, ear_ao=atlas_ear_ao, clothing_color=clothing_color)
        posterior = (label == 1) & (directions[:, 2] < -.35)
        if posterior.any():
            extra["rear_scalp_observed_fraction"] = float((strongest[posterior] >= .06).mean())
    fill_gutter(texels, covered)
    if size >= 1024 and label is not None:
        # Subtle photographic micro-clarity restores sub-pixel bilinear softness on observed face/eyes without halos.
        face_obs = np.zeros((size, size), dtype=np.float32)
        face_obs[covered] = (observed & np.isin(label, (0, 4))).astype(np.float32)
        face_obs = cv2.erode(face_obs, np.ones((5, 5), np.uint8))
        face_obs = cv2.GaussianBlur(face_obs, (0, 0), 2.5)
        blurred = cv2.GaussianBlur(texels, (0, 0), 1.05)
        luma = 0.2126 * texels[..., 0] + 0.7152 * texels[..., 1] + 0.0722 * texels[..., 2]
        # Protect dark nostril rims/creases from negative sharpening so black speckles never form!
        dark_guard = _smoothstep((luma - 0.07) / 0.14)[..., None]
        raw_detail = (texels - blurred) * 0.24
        detail = np.where(raw_detail < 0, raw_detail * dark_guard, raw_detail).clip(-0.045, 0.055)
        texels = np.clip(texels + detail * face_obs[..., None], 0.0, 1.0)
    srgb = np.where(texels <= 0.0031308, 12.92 * texels, 1.055 * texels ** (1 / 2.4) - 0.055)
    coverage = {
        "atlas_size": size, "observed_fraction": float(observed.mean()),
        "unobserved_texels": int(np.count_nonzero(~observed)), "view_texels": contributions,
        **extra,
    }
    return Image.fromarray(np.rint(srgb * 255).clip(0, 255).astype(np.uint8)), coverage
