from pathlib import Path
from hashlib import file_digest
from collections import Counter
from functools import lru_cache
from time import perf_counter

import cv2
import mediapipe as mp
import numpy as np

from backend.app.worker import AdapterError
from backend.pipeline.meshqa import topology_id


WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
MODEL = WEIGHTS / "face_landmarker.task"
TEMPLATE = WEIGHTS / "canonical_face_model.obj"
ASSET_DIGESTS = {
    MODEL: "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    TEMPLATE: "8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618",
}
POSE_ANCHORS = [10, 33, 133, 362, 263, 168, 6, 127, 356, 152, 54, 284, 93, 323, 234, 454]
LABELS = {"front": "Ön", "right45": "Sağ 45°", "left45": "Sol 45°",
          "right90": "Sağ profil", "left90": "Sol profil", "bottom": "Alt (Bazal)",
          "extra_1": "Ek fotoğraf 1", "extra_2": "Ek fotoğraf 2", "extra_3": "Ek fotoğraf 3"}
CENTRES = {
    "dorsal_hump": (6, 0.012), "tip_projection": (1, 0.023),
    "tip_rotation": (1, 0.024), "tip_width": (1, 0.021),
    "alar_base_width": ((98, 327), 0.016), "bridge_width": (168, 0.019),
}


def check_ready():
    if mp.__version__ != "0.10.21":
        raise AdapterError("adapter_invalid")
    for path, expected in ASSET_DIGESTS.items():
        with path.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != expected:
                raise AdapterError("invalid_weights")
    detector()
    return "cpu"


def canonical_mesh():
    vertices, uvs, faces = [], [], []
    for line in TEMPLATE.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        kind, *values = fields
        if kind == "v":
            vertices.append(tuple(map(float, values[:3])))
        elif kind == "vt":
            u, v = map(float, values[:2])
            uvs.append((u, 1 - v))
        elif kind == "f":
            faces.append([tuple(int(i) - 1 for i in vertex.split("/")[:2]) for vertex in values])
    # Keep detector indices stable while assigning UVs, splitting vertices at seams.
    remap = {}
    indices, texcoords, triangles = [], [], []
    for face in faces:
        triangle = []
        for pair in face:
            if pair not in remap:
                remap[pair] = len(indices)
                indices.append(pair[0])
                texcoords.append(uvs[pair[1]])
            triangle.append(remap[pair])
        triangles.append(triangle)
    points = np.asarray(vertices, dtype=np.float64) / 100
    return points, np.asarray(indices), np.asarray(triangles, dtype=np.uint32), np.asarray(texcoords)


def face_vectors(points, triangles):
    a, b, c = points[triangles].transpose((1, 0, 2))
    return np.cross(b - a, c - a)


def normals_for(points, triangles):
    normals = np.zeros_like(points)
    sums = face_vectors(points, triangles)
    unit = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)
    for i, corner in enumerate(triangles.T):
        a = points[triangles[:, (i + 1) % 3]] - points[corner]
        b = points[triangles[:, (i + 2) % 3]] - points[corner]
        cosine = np.sum(a * b, axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
        np.add.at(normals, corner, unit * np.arccos(cosine.clip(-1, 1))[:, None])
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def fit_camera(shape, pixels, k, slot, previous=None):
    anchors = np.asarray(POSE_ANCHORS)
    object_points, image_points = shape[anchors], pixels[anchors]
    if previous is None:
        ok, rv, tv = cv2.solvePnP(object_points, image_points, k, None, flags=cv2.SOLVEPNP_SQPNP)
    else:
        rv = cv2.Rodrigues(previous["R"])[0]
        tv = previous["t"].reshape(3, 1).copy()
        ok, rv, tv = cv2.solvePnP(object_points, image_points, k, None, rv, tv, True)
    if not ok or tv[2, 0] <= 0.08:
        raise AdapterError("invalid_pose")
    r, t = cv2.Rodrigues(rv)[0], tv.ravel()
    return {"slot": slot, "K": k, "R": r, "t": t, "convention": "opencv_world_to_camera"}


@lru_cache(maxsize=1)
def detector():
    base_options = mp.tasks.BaseOptions(model_asset_path=str(MODEL), delegate=mp.tasks.BaseOptions.Delegate.CPU)
    options = mp.tasks.vision.FaceLandmarkerOptions(base_options=base_options, num_faces=2)
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


@lru_cache(maxsize=1)
def sensitive_detector():
    base_options = mp.tasks.BaseOptions(model_asset_path=str(MODEL), delegate=mp.tasks.BaseOptions.Delegate.CPU)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options, num_faces=2,
        min_face_detection_confidence=0.18, min_face_presence_confidence=0.18,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def _extract_faces(det, rgb):
    frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = det.detect(frame)
    faces = [np.array([(point.x, point.y) for point in face[:468]]) for face in result.face_landmarks]
    return [face for face in faces if face.shape == (468, 2) and np.isfinite(face).all()]


def detect_points(rgb, *, sensitive=False):
    faces = _extract_faces(detector(), rgb)
    if not faces and sensitive:
        # Try lower confidence threshold on raw frame, then border-padded frame (helps ±90° profiles & basal shots!)
        faces = _extract_faces(sensitive_detector(), rgb)
        if not faces:
            h, w = rgb.shape[:2]
            pad_y, pad_x = max(24, round(h * 0.22)), max(24, round(w * 0.22))
            padded = cv2.copyMakeBorder(rgb, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
            ph, pw = padded.shape[:2]
            padded_faces = _extract_faces(sensitive_detector(), padded)
            faces = [
                np.column_stack(((f[:, 0] * pw - pad_x) / w, (f[:, 1] * ph - pad_y) / h))
                for f in padded_faces
            ]
        if not faces:
            # Steep upward basal (bottom) shots foreshorten vertical face proportions; mild Y stretch restores detection.
            h, w = rgb.shape[:2]
            sh = max(h + 16, round(h * 1.28))
            stretched = cv2.resize(rgb, (w, sh), interpolation=cv2.INTER_LINEAR)
            pad_y, pad_x = max(24, round(sh * 0.18)), max(24, round(w * 0.18))
            padded = cv2.copyMakeBorder(stretched, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
            ph, pw = padded.shape[:2]
            padded_faces = _extract_faces(sensitive_detector(), padded)
            faces = [
                np.column_stack(((f[:, 0] * pw - pad_x) / w, (f[:, 1] * ph - pad_y) / sh))
                for f in padded_faces
            ]
    if not faces:
        raise AdapterError("face_not_found")
    faces.sort(key=lambda face: np.prod(np.ptp(face, axis=0)), reverse=True)
    if len(faces) > 1 and np.prod(np.ptp(faces[1], axis=0)) > 0.65 * np.prod(np.ptp(faces[0], axis=0)):
        raise AdapterError("multiple_faces")
    return faces[0], len(faces) > 1


def face_landmarks(images, warnings):
    for slot, image in images.items():
        image.thumbnail((1120, 1120))
        rgb = np.asarray(image)
        points, multiple = detect_points(rgb)
        if multiple:
            warnings.append("Fotoğrafta birden fazla yüz algılandı; en büyük yüz kullanıldı.")
        yield slot, rgb, points


def pose_warnings(yaws):
    required = [yaws[slot] for slot in ("front", "right45", "left45") if slot in yaws]
    if len(required) == 3 and max(required) - min(required) < 18:
        raise AdapterError("invalid_pose")
    warnings = []
    if yaws.get("right45", 0) > 14 and yaws.get("left45", 0) < -14 and all(
        abs(yaws[slot]) <= 80 for slot in ("right45", "left45")
    ):
        warnings.append("Sağ/sol çapraz açı işareti beklenenle ters görünüyor; gerçek kamera pozları görüntülerden otomatik hesaplandı.")
    for slot, yaw in yaws.items():
        if slot not in ("front", "right45", "left45", "right90", "left90"):
            continue
        low, high = (0, 28) if slot == "front" else ((14, 80) if slot.endswith("45") else (52, 105))
        if not low <= abs(yaw) <= high:
            warnings.append(f"{LABELS[slot]} fotoğrafında yaklaşık {abs(yaw):.0f}° yüz açısı algılandı.")
    return warnings


def validate(images):
    template, _, _, _ = canonical_mesh()
    observations, cameras, warnings, masks, qualities = {}, {}, [], {}, {}
    yaws = {}
    for slot, rgb, points in face_landmarks(images, warnings):
        height, width = rgb.shape[:2]
        pixels = points * (width, height)
        focal = max(width, height) * 1.25
        k = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
        camera = fit_camera(template, pixels, k, slot)
        centre = -camera["R"].T @ camera["t"]
        yaws[slot] = np.degrees(np.arctan2(centre[0], centre[2] - template[:, 2].mean()))
        lo, hi = pixels.min(axis=0).astype(int), pixels.max(axis=0).astype(int)
        if min(hi - lo) < 60:
            raise AdapterError("poor_image_quality")
        x0, y0 = np.maximum(lo, 0)
        x1, y1 = np.minimum(hi, (width, height))
        if x1 <= x0 or y1 <= y0:
            raise AdapterError("face_not_found")
        crop = cv2.resize(rgb[y0:y1, x0:x1], (192, 192), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        light = gray.mean()
        quality = 1.0
        if sharpness < 22 or light < 35 or light > 228:
            warnings.append(f"{LABELS[slot]} görüntüde ışık veya netlik düşük.")
            quality = 0.65
        elif np.any(lo < 2) or np.any(hi >= np.array([width, height]) - 2):
            warnings.append(f"{LABELS[slot]} fotoğrafta yüz kadraja yakın.")
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(pixels.round().astype(np.int32)), 255)
        masks[slot] = cv2.GaussianBlur(mask, (7, 7), 0).astype(np.float32) / 255
        qualities[slot] = quality
        observations[slot], cameras[slot] = pixels, camera
    return {"landmarks": observations, "cameras": cameras, "warnings": [*warnings, *pose_warnings(yaws)],
            "masks": masks, "qualities": qualities, "yaws": yaws}


def stable_shape(template, proposed, triangles):
    reference = face_vectors(template, triangles)
    updated = proposed.copy()
    for _ in range(18):
        vectors = face_vectors(updated, triangles)
        bad = np.sum(reference * vectors, axis=1) < 0.22 * np.sum(reference ** 2, axis=1)
        if not np.any(bad):
            return updated
        affected = np.unique(triangles[bad])
        updated[affected] = (template[affected] + updated[affected]) * 0.5
    raise AdapterError("invalid_mesh")


def fit_shape(template, source_triangles, observations, cameras, refine=lambda: None):
    edges = np.unique(np.concatenate([source_triangles[:, [i, j]] for i, j in
                                      ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2))]), axis=0)
    adjacency = np.zeros((len(template), len(template)))
    adjacency[edges[:, 0], edges[:, 1]] = 1
    adjacency /= np.maximum(adjacency.sum(axis=1, keepdims=True), 1)
    nose_distance = np.linalg.norm(template - template[1], axis=1)
    prior = 0.045 + 0.14 * np.clip((nose_distance - 0.012) / 0.035, 0, 1)
    identity = np.eye(3)
    positions = template.copy()
    for iteration in range(3):
        if iteration == 2:
            refine()
        normals = normals_for(positions, source_triangles)
        a = prior[:, None, None] * identity
        b = prior[:, None] * template
        for slot, camera in cameras.items():
            k, r, t = (camera[key] for key in ("K", "R", "t"))
            centre = -r.T @ t
            rays = np.column_stack((observations[slot], np.ones(len(template)))) @ np.linalg.inv(k).T @ r
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            projected = (positions @ r.T + t) @ k.T
            residual = np.linalg.norm(projected[:, :2] / projected[:, 2:3] - observations[slot], axis=1)
            facing = np.clip(np.sum(normals * -rays, axis=1), 0, 1)
            weights = np.clip(12 / np.maximum(residual, 1), 0.15, 1) * facing ** 1.6
            projector = (identity - rays[:, :, None] * rays[:, None, :]) * weights[:, None, None]
            a += projector
            b += projector @ centre
        candidate = np.linalg.solve(a, b[..., None])[..., 0]
        displacement = (candidate - template).clip(-0.017, 0.017)
        blend = np.where(nose_distance < 0.025, 0.16 if iteration == 2 else 0.25, 0.35)[:, None]
        displacement = (1 - blend) * displacement + blend * (adjacency @ displacement)
        positions = stable_shape(template, template + displacement, source_triangles)
        for slot, camera in cameras.items():
            cameras[slot] = fit_camera(positions, observations[slot], camera["K"], slot, camera)
    return positions


def make_regions(template, positions, source):
    regions = {}
    for tool, (centre, radius) in CENTRES.items():
        anchors = np.atleast_1d(centre)
        distance = np.linalg.norm(template[:, None, :] - template[anchors], axis=2).min(axis=1)
        weights = (1 - distance / radius).clip(0, 1)
        weights = (weights ** 2 * (3 - 2 * weights))[source]
        indices = np.flatnonzero(weights > 0)
        pivot = positions[2] if tool == "tip_rotation" else positions[anchors].mean(axis=0)
        regions[tool] = {"indices": indices, "weights": weights[indices], "pivot": pivot}
    return regions


def boundary_order(triangles):
    directed = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    counts = Counter(tuple(sorted(edge)) for edge in directed)
    successor = {a: b for a, b in directed if counts[tuple(sorted((a, b)))] == 1}
    order = [10]
    while successor[order[-1]] != order[0]:
        order.append(successor[order[-1]])
        if len(order) > len(successor):
            raise AdapterError("invalid_mesh")
    if len(order) != len(successor):
        raise AdapterError("invalid_mesh")
    return np.array(order)


def head_vertices(points, boundary):
    rim = points[boundary]
    xy = (rim[:, :2].min(axis=0) + rim[:, :2].max(axis=0)) / 2
    z = np.median(rim[:, 2])
    rings = [points]
    for scale, rise, back, follow in ((1.01, 0.013, 0.036, 0.62), (0.77, 0.024, 0.077, 0.25),
                                      (0.40, 0.028, 0.102, 0.08)):
        ring_xy = xy + scale * (rim[:, :2] - xy) + [0, rise]
        ring_z = z - back + (rim[:, 2] - z) * follow
        rings.append(np.column_stack((ring_xy, ring_z)))
    rings.append(np.array([[xy[0], xy[1] + 0.029, z - 0.116]]))
    return np.concatenate(rings)


def head_shell(points, source, face_triangles, uv, boundary):
    count = len(boundary)
    shell_sources = np.concatenate((boundary, np.arange(len(points), len(points) + 3 * count + 1)))
    rings = np.arange(len(source), len(source) + 4 * count).reshape(4, count)
    pole = len(source) + 4 * count
    shell_triangles = []
    for front, rear in zip(rings[:-1], rings[1:]):
        for a, b, c, d in zip(front, np.roll(front, -1), rear, np.roll(rear, -1)):
            shell_triangles.extend(((b, a, c), (b, c, d)))
    for a, b in zip(rings[-1], np.roll(rings[-1], -1)):
        shell_triangles.append((b, a, pole))
    theta = np.arange(count) * (2 * np.pi / count)
    offset = np.column_stack((0.145 * np.cos(theta), 0.44 * np.sin(theta)))
    shell_uv = np.concatenate([offset * scale + [0.837, 0.5] for scale in (1, 0.76, 0.50, 0.23)]
                              + [np.array([[0.837, 0.5]])])
    return (np.concatenate((source, shell_sources)), np.vstack((face_triangles, shell_triangles)),
            np.vstack((uv * [0.67, 1], shell_uv)))


def reconstruct(images, landmarks, cameras, config):
    started = perf_counter()
    template, source, triangles, uv = canonical_mesh()
    original_triangles = source[triangles]
    positions = fit_shape(template, original_triangles, landmarks, cameras, config["report_refine"])
    boundary = boundary_order(original_triangles)
    source, triangles, uv = head_shell(positions, source, triangles, uv, boundary)
    positions = head_vertices(positions, boundary)
    template = head_vertices(template, boundary)
    normals = normals_for(positions, source[triangles])
    return {
        "positions": positions[source], "triangles": triangles, "uv": uv, "normals": normals[source],
        "topology_id": topology_id(len(source), triangles), "source_vertex_ids": source,
        "camera_poses": list(cameras.values()), "backend_id": "mediapipe-multiview-cpu",
        "scale": {"meters_per_unit": 1, "method": "nominal_canonical_face", "absolute_verified": False},
        "regions": make_regions(template, positions, source),
        "landmarks": {"nose_tip": positions[1], "nose_root": positions[168], "subnasale": positions[2]},
        "quality_warnings": ["Başın arkası tahmini bir yüzeydir. Saç ve kulak ayrıntıları üretilmez."],
        "timings_ms": {"fit": (perf_counter() - started) * 1000},
    }
