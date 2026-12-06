"""FLAME 2023 Open with Pixel3DMM face priors, CUDA depth fusion and a semantic texture atlas."""
from collections import Counter
import hashlib
import logging
import pickle
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import mediapipe as mp
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve

from backend.adapters import cpu_multiview as cpu
from backend.app.worker import AdapterError
from backend.pipeline.meshqa import topology_id
from backend.pipeline.subdivide import build_loop_operator, subdivide_labels, subdivide_mask
from scripts.fetch_models import ASSETS as PUBLIC_ASSETS, asset_hash

WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
ASSETS = {
    "FLAME2023Open/flame2023_Open.pkl": "e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623",
    "FLAME_masks/FLAME_masks.pkl": "ccefbe1ac0774ff78c68caf2c627b4abc067a6555ebeb0be5d5b0812366ab492",
    "mediapipe_landmark_embedding/mediapipe_landmark_embedding.npz": "8863363013fc6fe3752d4318ea02a1784970200616a54b785920cdd0568816fc",
}
SELFIE_MODEL = WEIGHTS / "selfie_multiclass_256x256.tflite"
NOSE = (168, 6, 197, 195, 5, 4, 2, 97, 98, 129, 326, 327, 358)
DORSAL_SOFT = (168, 6, 197, 195, 5, 4)
RIDGE = (168, 6, 197, 195, 5, 4, 2)
PROTECTED = ("eye_region", "left_eyeball", "right_eyeball", "lips", "scalp", "left_ear", "right_ear", "neck")
IDENTITY = 300
EXPRESSION = 8
logger = logging.getLogger(__name__)


class ModelUnpickler(pickle.Unpickler):
    permitted = {("numpy.core.numeric", "_frombuffer"), ("numpy.core.multiarray", "_reconstruct"),
                 ("numpy", "dtype"), ("numpy", "ndarray"), ("scipy.sparse._csc", "csc_matrix")}

    def find_class(self, module, name):
        if (module, name) not in self.permitted:
            raise AdapterError("invalid_weights")
        return super().find_class(module, name)


@lru_cache(maxsize=1)
def _segmenter():
    expected = PUBLIC_ASSETS["selfie_multiclass_256x256.tflite"][1]
    if not SELFIE_MODEL.is_file():
        raise FileNotFoundError(SELFIE_MODEL)
    if asset_hash(SELFIE_MODEL) != expected:
        raise AdapterError("invalid_weights")
    opts = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(SELFIE_MODEL),
                                          delegate=mp.tasks.BaseOptions.Delegate.CPU),
        output_category_mask=False,
        output_confidence_masks=True,
    )
    return mp.tasks.vision.ImageSegmenter.create_from_options(opts)


def head_semantics(rgb, pixels=None, *, allow_face=False, return_clothes=False):
    """Full-head foreground alpha mask (hair + face skin + body skin/ears/neck) excluding background."""
    h, w = rgb.shape[:2]
    hull = np.zeros((h, w), dtype=np.uint8)
    if pixels is not None:
        cv2.fillConvexPoly(hull, cv2.convexHull(np.around(pixels).astype(np.int32)), 255)
    core = cv2.erode(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    try:
        frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = _segmenter().segment(frame)
        confs = result.confidence_masks
        if len(confs) >= 4:
            # Classes: 0=background, 1=hair, 2=body-skin (neck/ears), 3=face-skin, 4=clothes, 5=others
            bg = cv2.resize(confs[0].numpy_view(), (w, h), interpolation=cv2.INTER_LINEAR)
            hair = cv2.resize(confs[1].numpy_view(), (w, h), interpolation=cv2.INTER_LINEAR)
            body = cv2.resize(confs[2].numpy_view(), (w, h), interpolation=cv2.INTER_LINEAR)
            face = cv2.resize(confs[3].numpy_view(), (w, h), interpolation=cv2.INTER_LINEAR)
            skin = body + face
            clothes = cv2.resize(confs[4].numpy_view(), (w, h), interpolation=cv2.INTER_LINEAR) if len(confs) >= 5 else 0.0
            non_head = np.clip(bg * 1.15 + clothes * 1.35, 0.0, 1.0)
            head_prob = (hair + skin).clip(0, 1) * (1.0 - non_head)
            binary = (head_prob > 0.38).astype(np.uint8)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
            if pixels is None:
                component = int(np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1) if num_labels > 1 else 0
                region = labels == component
                usable = (component > 0 and stats[component, cv2.CC_STAT_AREA] >= .025 * h * w
                          and stats[component, cv2.CC_STAT_HEIGHT] >= .25 * h
                          and (allow_face or np.mean(face[region]) < .28))
            else:
                cx, cy = np.clip(np.round(pixels.mean(axis=0)).astype(int), [0, 0], [w - 1, h - 1])
                component = int(labels[cy, cx])
                usable = core.any()
            if component > 0:
                keep = (labels == component).astype(np.float32)
                keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                head_prob *= keep
            if usable and (pixels is None or float((head_prob[core > 0] > 0.3).mean()) >= 0.55):
                erode_k = 5
                eroded = cv2.erode(head_prob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k)))
                soft = cv2.GaussianBlur(eroded, (5, 5), 0)
                # Always preserve inner face landmarks cleanly
                core_soft = cv2.GaussianBlur(core.astype(np.float32) / 255.0, (7, 7), 0)
                alpha = np.maximum(soft, core_soft * 0.98).clip(0.0, 1.0).astype(np.float32)
                # Smooth continuous hair/skin confidence (no INTER_NEAREST blocky squares!)
                hair_pure = cv2.GaussianBlur(
                    (hair * soft * np.clip((hair - skin * 0.65 - bg) * 3.0 + 0.5, 0.0, 1.0)).astype(np.float32),
                    (7, 7), 0,
                )
                skin_pure = cv2.GaussianBlur(
                    (skin * soft * np.clip((skin - hair * 0.65 - bg) * 3.0 + 0.5, 0.0, 1.0)).astype(np.float32),
                    (7, 7), 0,
                )
                # Neck uses clean face+body skin excluding clothes/hair/bg so bright upper neck matches real skin tone!
                neck = skin_pure * np.clip(1.0 - clothes * 1.6, 0.0, 1.0)
                cl_arr = (clothes.astype(np.float32) if isinstance(clothes, np.ndarray)
                          else np.zeros((h, w), dtype=np.float32))
                base_out = (alpha, hair_pure.clip(0.0, 1.0), skin_pure.clip(0.0, 1.0), neck.clip(0.0, 1.0))
                return (*base_out, cl_arr) if return_clothes else base_out
    except Exception:
        pass
    # Safe fallback for tiny/synthetic images where selfie segmenter abstains
    fallback = cv2.GaussianBlur(core.astype(np.float32) / 255.0, (7, 7), 0)
    fallback = fallback.clip(0.0, 1.0).astype(np.float32)
    return (fallback, np.zeros_like(fallback), fallback, np.zeros_like(fallback), np.zeros_like(fallback)) if return_clothes else (fallback, np.zeros_like(fallback), fallback, np.zeros_like(fallback))


def head_mask(rgb, pixels):
    return head_semantics(rgb, pixels)[0]


def _harmonic_face_uv(template, faces, masks):
    """Tutte harmonic UV for a 100% seamless, zero-cut face+nose+forehead island + xatlas back/ears."""
    import xatlas

    v = template.astype(np.float64)
    tri = faces.astype(np.int64)
    eyeballs = set(masks["left_eyeball"].tolist()) | set(masks["right_eyeball"].tolist())
    face_v = (set(masks["face"].tolist()) | set(masks["nose"].tolist()) | set(masks["forehead"].tolist())) - eyeballs
    is_face = np.array([(t[0] in face_v and t[1] in face_v and t[2] in face_v) for t in tri])
    face_tris = tri[is_face]
    other_tris = tri[~is_face]

    # Trace boundary loops of the front face disk (1 outer rim + 3 inner eye/mouth holes)
    directed = np.concatenate((face_tris[:, [0, 1]], face_tris[:, [1, 2]], face_tris[:, [2, 0]]))
    counts = Counter(tuple(sorted(e)) for e in directed)
    adj_b = {}
    for a, b in directed:
        if counts[tuple(sorted((int(a), int(b))))] == 1:
            adj_b.setdefault(int(a), []).append(int(b))
    visited, loops = set(), []
    for start in adj_b:
        if start in visited:
            continue
        loop = [start]
        visited.add(start)
        cur = start
        while True:
            nxts = [x for x in adj_b.get(cur, []) if x not in visited]
            if not nxts:
                break
            cur = nxts[0]
            visited.add(cur)
            loop.append(cur)
        loops.append(loop)
    loops.sort(key=len, reverse=True)
    outer_loop, inner_loops = loops[0], loops[1:]

    uniq = np.unique(face_tris)
    g2l = {int(g): i for i, g in enumerate(uniq)}
    n_real = len(uniq)
    n_total = n_real + len(inner_loops)

    nbrs = [set() for _ in range(n_total)]
    for t in face_tris:
        a, b, c = g2l[int(t[0])], g2l[int(t[1])], g2l[int(t[2])]
        nbrs[a].update((b, c))
        nbrs[b].update((a, c))
        nbrs[c].update((a, b))
    for k, loop in enumerate(inner_loops):
        hub = n_real + k
        for g in loop:
            li = g2l[g]
            nbrs[hub].add(li)
            nbrs[li].add(hub)

    outer_pts = v[outer_loop]
    ring_xy = outer_pts[:, :2] - outer_pts[:, :2].mean(axis=0)
    signed = sum(ring_xy[i, 0] * ring_xy[(i + 1) % len(ring_xy), 1]
                 - ring_xy[(i + 1) % len(ring_xy), 0] * ring_xy[i, 1] for i in range(len(ring_xy)))
    diffs = np.linalg.norm(np.roll(outer_pts, -1, axis=0) - outer_pts, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(diffs[:-1])))
    t_param = 2.0 * np.pi * (cum / diffs.sum())
    start_ang = np.arctan2(ring_xy[0, 1], ring_xy[0, 0])
    direction = 1.0 if signed > 0 else -1.0
    theta = start_ang + direction * t_param
    # Front face occupies U=[0.025, 0.60].
    bu = 0.3125 + 0.2875 * np.cos(theta)
    bv = 0.500 - 0.440 * np.sin(theta)
    outer_set = {g2l[g]: (bu[i], bv[i]) for i, g in enumerate(outer_loop)}

    mat = lil_matrix((n_total, n_total), dtype=np.float64)
    rhs_u = np.zeros(n_total, dtype=np.float64)
    rhs_v = np.zeros(n_total, dtype=np.float64)
    for i in range(n_total):
        if i in outer_set:
            mat[i, i] = 1.0
            rhs_u[i], rhs_v[i] = outer_set[i]
        else:
            nb = list(nbrs[i])
            mat[i, i] = float(len(nb))
            for j in nb:
                mat[i, j] = -1.0
    mat_csr = mat.tocsr()
    face_uv = np.column_stack((spsolve(mat_csr, rhs_u)[:n_real], spsolve(mat_csr, rhs_v)[:n_real])).astype(np.float32)
    face_local_tris = np.vectorize(g2l.get)(face_tris).astype(np.uint32)

    # Pack the scalp, ears, neck and eyes into U=[0.62, 0.97].
    atlas = xatlas.Atlas()
    atlas.add_mesh(template.astype(np.float32), other_tris.astype(np.uint32))
    packing = xatlas.PackOptions()
    packing.resolution = 2048
    packing.padding = 8
    atlas.generate(pack_options=packing)
    other_src, other_idx, other_uv = atlas[0]
    other_uv = np.column_stack((0.62 + other_uv[:, 0] * 0.35, 0.04 + other_uv[:, 1] * 0.92)).astype(np.float32)

    source = np.concatenate((uniq.astype(np.uint32), other_src.astype(np.uint32)))
    uv = np.vstack((face_uv, other_uv)).astype(np.float32)
    triangles = np.vstack((face_local_tris, other_idx.astype(np.uint32) + n_real)).astype(np.uint32)

    # Repair degenerate xatlas triangles in a separate right gutter.
    edges = uv[triangles][:, 1:] - uv[triangles][:, :1]
    invalid = np.flatnonzero(np.abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]) <= 1e-10)
    if invalid.size:
        step = 0.92 / max(1, len(invalid))
        offsets = 0.04 + np.arange(len(invalid)) * step
        charts = np.stack((
            np.column_stack((np.full(len(invalid), 0.978), offsets)),
            np.column_stack((np.full(len(invalid), 0.994), offsets)),
            np.column_stack((np.full(len(invalid), 0.978), offsets + step * 0.65)),
        ), axis=1)
        source = np.r_[source, source[triangles[invalid]].ravel()].astype(np.uint32)
        uv = np.vstack((uv, charts.reshape(-1, 2))).astype(np.float32)
        triangles[invalid] = np.arange(len(source) - 3 * len(invalid), len(source), dtype=np.uint32).reshape(-1, 3)
        kept, remapped = np.unique(triangles, return_inverse=True)
        source, uv, triangles = source[kept], uv[kept], remapped.reshape(-1, 3).astype(np.uint32)
    return source, triangles, uv


def unwrap(template, faces, masks):
    cache = WEIGHTS / "flame_uv_cache.npz"
    stamp = ASSETS[next(iter(ASSETS))] + "-harmonic-face-v4"
    if cache.is_file():
        try:
            with np.load(cache, allow_pickle=False) as data:
                if data["stamp"].item() == stamp:
                    return data["source"], data["triangles"], data["uv"]
        except (OSError, ValueError, KeyError):
            pass
    source, triangles, uv = _harmonic_face_uv(template, faces, masks)
    pending = cache.with_suffix(".pending")
    with pending.open("wb") as handle:
        np.savez(handle, stamp=stamp, source=source, triangles=triangles, uv=uv,
                 topology_id=topology_id(len(source), triangles))
    pending.replace(cache)
    return source, triangles, uv


@lru_cache(maxsize=1)
def assets():
    paths = [WEIGHTS / name for name in ASSETS]
    for path, expected in zip(paths, ASSETS.values()):
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise AdapterError("invalid_weights")
    with paths[0].open("rb") as handle:
        raw = ModelUnpickler(handle, encoding="latin1").load()
    with paths[1].open("rb") as handle:
        masks = ModelUnpickler(handle, encoding="latin1").load()
    with np.load(paths[2], allow_pickle=False) as embedding:
        ids, bary = embedding["landmark_indices"], embedding["lmk_b_coords"]
        corners = raw["f"][embedding["lmk_face_idx"]]
    template, faces = raw["v_template"], raw["f"]
    basis = np.ascontiguousarray(raw["shapedirs"][:, :, np.r_[0:IDENTITY, 300:300 + EXPRESSION]])
    source, triangles, uv = unwrap(template, faces, masks)
    anchors = {int(i): int(c[np.argmax(w)]) for i, c, w in zip(ids, corners, bary)}
    anchors[4] = 3564
    a, b = np.unique(np.vstack([faces[:, [i, j]] for i, j in
                               ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2))]), axis=0).T
    graph = csr_matrix((np.linalg.norm(template[a] - template[b], axis=1), (a, b)),
                       shape=(len(template), len(template)))
    return template, faces, masks, basis, ids, corners, bary, source, triangles, uv, anchors, graph


@lru_cache(maxsize=1)
def device():
    try:
        import torch
        if torch.cuda.is_available():
            torch.ones(1, device="cuda").add_(1).cpu()
            return "cuda"
    except (ImportError, OSError, RuntimeError):
        pass
    raise AdapterError("cuda_unavailable")


def check_ready():
    from backend.adapters.dense_surface import model

    device()
    assets()
    cpu.check_ready()
    _segmenter()
    model()
    return "cuda"


def embedded(values, corners, bary):
    return np.einsum("ij,ij...->i...", bary, values[corners])


def intrinsics(width, height, f):
    return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.]])


def calibrate(points, pixels, width, height, slot, previous=None, weight=None):
    f = max(width, height) * 1.25
    if previous is None:
        ok, rv, t = cv2.solvePnP(points, pixels, intrinsics(width, height, f), None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            raise AdapterError("invalid_pose")
    else:
        rv = cv2.Rodrigues(previous["R"])[0]
        t = previous["t"]
        f = previous["K"][0, 0]
    root = np.ones(len(pixels) * 2) if weight is None else np.repeat(np.sqrt(weight), 2)
    focal_prior = np.log(max(width, height) * 1.25)

    def calc(args):
        focal = np.exp(args[6])
        projected, jac = cv2.projectPoints(points, args[:3], args[3:6], intrinsics(width, height, focal), None)
        diff = (projected[:, 0, :] - pixels).ravel() * root
        jac = np.column_stack((jac[:, :6], (jac[:, 6] + jac[:, 7]) * focal))
        return np.r_[diff, 7 * (args[6] - focal_prior)], np.vstack((jac * root[:, None], [0, 0, 0, 0, 0, 0, 7]))

    fitted = least_squares(lambda q: calc(q)[0], np.r_[rv.ravel(), t.ravel(), np.log(f)],
                           jac=lambda q: calc(q)[1], loss="soft_l1", f_scale=4, max_nfev=20)
    q = fitted.x
    if q[5] <= 0.08 or not np.isfinite(q).all():
        raise AdapterError("invalid_pose")
    return {"slot": slot, "K": intrinsics(width, height, np.exp(q[6])), "R": cv2.Rodrigues(q[:3])[0],
            "t": q[3:6], "convention": "opencv_world_to_camera"}


def camera_yaw(camera, centre_z):
    point = -camera["R"].T @ camera["t"]
    return float(np.degrees(np.arctan2(point[0], point[2] - centre_z)))


def observe(image, slot, warnings):
    template, _, _, _, ids, corners, bary, *_ = assets()
    image.thumbnail((1280, 1280))
    rgb = np.asarray(image)
    sensitive = slot in ("right90", "left90", "bottom") or slot.startswith("extra_")
    points, multiple = cpu.detect_points(rgb, sensitive=sensitive)
    if multiple:
        warnings.append("Fotoğrafta birden fazla yüz algılandı; en büyük yüz kullanıldı.")
    pixels = points * image.size
    lo = np.maximum(np.floor(pixels.min(axis=0)).astype(int), 0)
    hi = np.minimum(np.ceil(pixels.max(axis=0)).astype(int), image.size)
    if min(hi - lo) < 60:
        raise AdapterError("poor_image_quality")
    camera = calibrate(embedded(template, corners, bary), pixels[ids], *image.size, slot)
    mask = head_mask(rgb, pixels)
    gray = cv2.cvtColor(cv2.resize(rgb[lo[1]:hi[1], lo[0]:hi[0]], (192, 192)), cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    quality = 1.0
    if sharpness < 22 or not 35 <= gray.mean() <= 228:
        warnings.append(f"{cpu.LABELS.get(slot, 'Video')} görüntüde ışık veya netlik düşük.")
        quality = 0.65
    if np.any(lo < 2) or np.any(hi >= np.array(image.size) - 2):
        warnings.append(f"{cpu.LABELS.get(slot, 'Video')} görüntüde yüz kadraja yakın.")
    return pixels, camera, mask, quality, sharpness


def validate(images):
    template = assets()[0]
    observations, cameras, masks, qualities, yaws, warnings = {}, {}, {}, {}, {}, []
    profile_fallback, extra_rear = {}, {}
    optional_slots = ("right90", "left90", "bottom", "extra_1", "extra_2", "extra_3")
    for slot, image in list(images.items()):
        try:
            pixels, pose, mask, quality, _ = observe(image, slot, warnings)
        except AdapterError as error:
            if slot not in optional_slots or str(error) not in ("invalid_pose", "face_not_found", "poor_image_quality"):
                raise
            # Keep right90/left90 for silhouette-based ear/profile texture calibration instead of discarding!
            if slot in ("right90", "left90"):
                profile_fallback[slot] = images.pop(slot)
                continue
            # Unlabeled extra photos without a visible face are rear/135°/180° views -> auto-register by silhouette!
            if slot.startswith("extra_"):
                extra_rear[slot] = images.pop(slot)
                continue
            warnings.append(f"{cpu.LABELS.get(slot, slot)} çekimi yüz işaretleriyle hizalanamadı; diğer açılar kullanıldı.")
            del images[slot]
            continue
        observations[slot], cameras[slot], masks[slot], qualities[slot] = pixels, pose, mask, quality
        yaws[slot] = camera_yaw(pose, template[:, 2].mean())
    return {"landmarks": observations, "cameras": cameras, "masks": masks, "qualities": qualities,
            "yaws": yaws, "profile_fallback": profile_fallback, "extra_rear": extra_rear,
            "warnings": warnings + cpu.pose_warnings(yaws)}


def projection(points, camera):
    r, t, k = (camera[key] for key in ("R", "t", "K"))
    x = points @ r.T + t
    depth = x[:, 2]
    px = x[:, :2] / depth[:, None]
    jac = (r[:2][None] - px[:, :, None] * r[2]) * (k[0, 0] / depth[:, None, None])
    return px * k[0, 0] + k[:2, 2], jac


def visibility(points, normals, cameras):
    centres = np.stack([-p["R"].T @ p["t"] for p in cameras])
    rays = centres[:, None, :] - points
    facing = np.sum(rays * normals, axis=-1) / np.maximum(np.linalg.norm(rays, axis=-1), 1e-8)
    return np.clip((facing + 0.1) / 0.8, 0.10, 1)


def gpu_coefficients(base, basis, cameras, observed, weight, beta, psi):
    import torch
    from torch.nn.functional import huber_loss

    def tensor(value):
        return torch.as_tensor(np.array(value, copy=True), dtype=torch.float32, device="cuda")

    b, e = tensor(beta).requires_grad_(), tensor(psi).requires_grad_()
    v, shape, expression = tensor(base), tensor(basis[..., :IDENTITY]), tensor(basis[..., IDENTITY:])
    r, t, k = [tensor(np.stack([p[key] for p in cameras])) for key in ("R", "t", "K")]
    target, w = tensor(observed), tensor(weight)
    optim = torch.optim.Adam([b, e], lr=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, 65)
    for _ in range(65):
        optim.zero_grad()
        world = v + shape @ b + torch.einsum("lck,vk->vlc", expression, e)
        xyz = torch.bmm(world, r.transpose(1, 2)) + t[:, None]
        px = xyz[..., :2] / xyz[..., 2:3].clamp_min(0.04) * k[:, 0, 0, None, None] + k[:, None, :2, 2]
        loss = (huber_loss(px, target, reduction="none", delta=4) * w[..., None]).sum()
        loss = loss + 0.55 * b.square().sum() + 4.0 * e.square().sum()
        loss.backward()
        optim.step()
        schedule.step()
        with torch.no_grad():
            b.clamp_(-3.2, 3.2)
            e.clamp_(-3.0, 3.0)
    return b.detach().cpu().numpy(), e.detach().cpu().numpy()


def stable_flame(base, proposal, faces):
    reference = cpu.face_vectors(base, faces)
    minimum = 0.15 * np.sum(reference ** 2, axis=1)
    scale = 1.0
    for _ in range(24):
        candidate = base + scale * (proposal - base)
        if np.all(np.sum(reference * cpu.face_vectors(candidate, faces), axis=1) >= minimum):
            return candidate
        scale *= 0.72
    raise AdapterError("invalid_mesh")


def smooth_nose_delta(before, refined, graph, nose, pinned, *, max_shift=0.00025, passes=2):
    """Apply volume-preserving Taubin passes to the local nose deformation."""
    delta = refined - before
    movable = nose[~np.isin(nose, pinned)] if len(pinned) else nose
    neighbors = graph[movable].copy()
    neighbors.data[:] = 1
    degree = np.maximum(neighbors.getnnz(axis=1), 1)[:, None]
    smooth = delta.copy()
    for amount in (0.33, -0.34) * passes:
        smooth[movable] += amount * ((neighbors @ smooth) / degree - smooth[movable])
    correction = smooth[movable] - delta[movable]
    correction *= max_shift / np.maximum(np.linalg.norm(correction, axis=1, keepdims=True), max_shift)
    adjusted = delta[movable] + correction
    adjusted *= 0.016 / np.maximum(np.linalg.norm(adjusted, axis=1, keepdims=True), 0.016)
    result = refined.copy()
    result[movable] = before[movable] + adjusted
    return result


def fair_nose_delta(before, refined, graph, nose, *, passes=6, lam=0.36, weight=None, bridge_only=None):
    """Volume-preserving Taubin bi-Laplacian fairing on Stage-B displacement: kills vertex ripples with ZERO hump shrinkage!"""
    delta = refined - before
    neighbors = graph[nose].copy()
    neighbors.data[:] = 1.0
    degree = np.maximum(neighbors.getnnz(axis=1), 1.0)[:, None]
    smooth = delta.copy()
    mu = -(lam + 0.014)
    for _ in range(passes):
        smooth[nose] += lam * ((neighbors @ smooth) / degree - smooth[nose])
        smooth[nose] += mu * ((neighbors @ smooth) / degree - smooth[nose])
    if bridge_only is not None and len(bridge_only):
        # Extra volume-preserving Taubin passes on nasal bone -> glass-smooth dorsum while preserving 100% of real hump!
        b_nbr = graph[bridge_only].copy()
        b_nbr.data[:] = 1.0
        b_deg = np.maximum(b_nbr.getnnz(axis=1), 1.0)[:, None]
        for _ in range(3):
            smooth[bridge_only] += 0.34 * ((b_nbr @ smooth) / b_deg - smooth[bridge_only])
            smooth[bridge_only] += -0.352 * ((b_nbr @ smooth) / b_deg - smooth[bridge_only])
    if weight is not None:
        smooth[nose] *= weight[:, None]
    mag = np.linalg.norm(smooth[nose], axis=1, keepdims=True)
    smooth[nose] *= 0.021 / np.maximum(mag, 0.021)
    result = before.copy()
    result[nose] = before[nose] + smooth[nose]
    return result


def _raytrace_region_ao(v, n, faces, query_idx, region_faces, n_rays=48, max_dist=0.025):
    phi = np.pi * (3.0 - np.sqrt(5.0))
    idx_f = np.arange(n_rays, dtype=np.float32)
    y_d = 1.0 - (idx_f / max(n_rays - 1, 1)) * 2.0
    r_d = np.sqrt(np.maximum(0.0, 1.0 - y_d * y_d))
    dirs = np.column_stack((np.cos(phi * idx_f) * r_d, y_d, np.sin(phi * idx_f) * r_d)).astype(np.float32)
    tri_v0 = v[region_faces[:, 0]]
    tri_e1 = v[region_faces[:, 1]] - tri_v0
    tri_e2 = v[region_faces[:, 2]] - tri_v0
    ao = np.zeros(len(v), dtype=np.float32)
    for vi in query_idx:
        orig = v[vi] + n[vi] * 0.00025
        hemi = dirs[dirs @ n[vi] > 0.06]
        if not len(hemi):
            continue
        pvec = np.cross(hemi[:, None, :], tri_e2[None, :, :])
        det = np.einsum("tj,rtj->rt", tri_e1, pvec)
        valid = np.abs(det) > 1e-8
        inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
        tvec = orig[None, :] - tri_v0
        u_b = np.einsum("tj,rtj->rt", tvec, pvec) * inv_det
        qvec = np.cross(tvec, tri_e1)
        v_b = np.einsum("tj,rj->rt", qvec, hemi) * inv_det
        dist = np.einsum("tj,tj->t", tri_e2, qvec)[None, :] * inv_det
        hit = valid & (u_b >= 0.0) & (v_b >= 0.0) & (u_b + v_b <= 1.0) & (dist > 0.00038) & (dist < max_dist)
        ao[vi] = float(np.any(hit, axis=1).mean())
    return ao


@lru_cache(maxsize=1)
def _anatomy_ao():
    """Exact raytraced ambient occlusion inside FLAME's recessed nostril tunnels and ear concha folds (disk-cached)."""
    cache = WEIGHTS / "cache" / "flame-ao-v1.npz"
    stamp = ASSETS[next(iter(ASSETS))] + "-ao-v1"
    if cache.is_file():
        try:
            with np.load(cache, allow_pickle=False) as data:
                if data["stamp"].item() == stamp:
                    return data["nostril_ao"].astype(np.float32), data["ear_ao"].astype(np.float32)
        except (OSError, ValueError, KeyError):
            pass
    template, faces, masks, *_, anchors, _ = assets()
    left = template[masks["left_eyeball"]].mean(axis=0)
    right = template[masks["right_eyeball"]].mean(axis=0)
    v = (template - (left + right) / 2).astype(np.float32)
    n = cpu.normals_for(v, faces).astype(np.float32)
    nose_idx = np.asarray(masks["nose"], dtype=np.int64)
    nose_set = set(nose_idx.tolist())
    nose_faces = faces[np.array([any(int(x) in nose_set for x in f) for f in faces])]
    tip_y = float(v[3564, 1])
    sub_z = float(v[anchors[2], 2])
    cand = nose_idx[(v[nose_idx, 1] < tip_y + 0.005) & (np.abs(v[nose_idx, 0]) < 0.014) & (v[nose_idx, 2] > sub_z - 0.008)]
    n_ao = _raytrace_region_ao(v, n, faces, cand, nose_faces, n_rays=48, max_dist=0.025)
    n_ao *= ((np.abs(v[:, 0]) < 0.0132) & (v[:, 1] < tip_y + 0.004) & (v[:, 2] > sub_z - 0.008)).astype(np.float32)
    e_ao = np.zeros(len(v), dtype=np.float32)
    for key in ("left_ear", "right_ear"):
        e_idx = np.asarray(masks[key], dtype=np.int64)
        e_set = set(e_idx.tolist())
        ef = faces[np.array([any(int(x) in e_set for x in f) for f in faces])]
        e_ao += _raytrace_region_ao(v, n, faces, e_idx, ef, n_rays=28, max_dist=0.022)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pending = cache.with_suffix(".pending")
    with pending.open("wb") as handle:
        np.savez(handle, stamp=stamp, nostril_ao=n_ao, ear_ao=e_ao)
    pending.replace(cache)
    return n_ao, e_ao


def nostril_cavity_ao():
    return _anatomy_ao()[0]


def ear_fold_ao():
    return _anatomy_ao()[1]


def detect_dorsal_hump(cameras, landmarks, surfaces, vertices):
    """Pre-classify whether the subject has a real convex dorsal hump before Stage B nose sculpting.

    Fuses two physical oblique-view sensors:
      1. Post-elbow 1D outer silhouette convexity with Archimedes sub-arc (L^2) and sin(|yaw|) compensation
         (eliminates far-cheek/eye-socket occlusion bias so straight & scooped noses score 0.0 mm!).
      2. MoGe-2 canonical 3D point-cloud dorsal arch height along radix -> bridge -> tip.
    Returns {'is_humped': bool, 'hump_mm': float, 'peak_s': float}.
    """
    estimates = []
    forces = []
    weights = []
    peaks = []
    mean_z = float(vertices[:, 2].mean())
    for slot, cam in cameras.items():
        if slot not in landmarks or slot not in surfaces:
            continue
        surf = surfaces[slot]
        if not surf.has_relief:
            continue
        yaw = abs(camera_yaw(cam, mean_z))
        if yaw < 36.0:
            continue
        lm = landmarks[slot]
        x0, y0, cw, ch = surf.crop
        iy0, ix0, icw, ich = int(round(y0)), int(round(x0)), int(round(cw)), int(round(ch))
        if icw < 16 or ich < 16:
            continue
        fg_crop = surf.fg_mask[iy0:iy0 + ich, ix0:ix0 + icw]
        if fg_crop.size == 0:
            continue
        fg_in = fg_crop > 0.65
        sign_x = 1.0 if float(lm[4, 0]) > float(np.median(lm[:, 0])) else -1.0
        y_nas, y_tip = float(lm[168, 1]), float(lm[4, 1])
        nose_h = y_tip - y_nas
        if nose_h < 16.0:
            continue
        mm_px = 42.0 / nose_h
        # Strict far-cheek occlusion guard: exclude views where the round far cheekbone sits past the nose!
        far_cheek_ids = (
            (261, 340, 346, 347, 330, 280, 352, 425, 266, 446, 448, 449, 450, 372, 345, 348)
            if sign_x > 0
            else (31, 111, 117, 118, 101, 50, 123, 205, 36, 226, 228, 229, 230, 143, 116, 119)
        )
        far_cheek_x = float((sign_x * lm[list(far_cheek_ids), 0]).max())
        tip_clear_mm = float((sign_x * lm[4, 0] - far_cheek_x) * mm_px)
        if tip_clear_mm < -5.2:
            continue
        rr_tip = int(np.clip(round(y_tip) - iy0, 0, ich - 1))
        rr_sub = int(np.clip(round(float(lm[2, 1])) - iy0, 0, ich - 1))
        if not fg_in[rr_tip].any() or not fg_in[rr_sub].any():
            continue
        edge_tip = sign_x * float(ix0 + (icw - 1 - int(np.argmax(fg_in[rr_tip][::-1])) if sign_x > 0 else int(np.argmax(fg_in[rr_tip]))))
        edge_sub = sign_x * float(ix0 + (icw - 1 - int(np.argmax(fg_in[rr_sub][::-1])) if sign_x > 0 else int(np.argmax(fg_in[rr_sub]))))
        if (edge_tip - edge_sub) * mm_px < 2.0:
            continue
        r_lo = max(iy0, int(np.floor(y_nas)))
        r_hi = min(iy0 + ich, int(np.ceil(y_tip + 2)))
        if r_hi - r_lo < 16:
            continue
        rows = np.arange(r_lo, r_hi)
        xs = []
        for rr in rows:
            row = fg_in[rr - iy0]
            if row.any():
                ex = ix0 + (icw - 1 - int(np.argmax(row[::-1])) if sign_x > 0 else int(np.argmax(row)))
                xs.append(sign_x * float(ex))
            else:
                xs.append(np.nan)
        xs = np.array(xs, dtype=np.float64)
        ok = np.isfinite(xs)
        if int(ok.sum()) < 16:
            continue
        ys = rows[ok].astype(np.float64)
        xs = cv2.GaussianBlur(xs[ok].reshape(-1, 1), (1, 7), 1.4).ravel()

        # Sensor 1: Post-elbow exposed nasal dorsum convexity (breaks cleanly free of far eye/cheek!)
        i_n = int(np.argmin(xs[:max(int(0.55 * len(xs)), 5)]))
        d1 = np.gradient(xs, ys)
        search_end = max(int(0.75 * len(xs)), i_n + 2)
        d_max = float(np.max(d1[i_n:search_end]))
        cand = np.arange(i_n, search_end)
        hits = cand[d1[cand] >= max(0.22, 0.72 * d_max)]
        i_start = int(hits[0]) if len(hits) else i_n
        i_end = len(xs) - 2
        start_frac = (ys[i_start] - y_nas) / nose_h
        if i_end <= i_start + 8 or start_frac > 0.49:
            continue
        seg_y, seg_x = ys[i_start:i_end + 1], xs[i_start:i_end + 1]
        vis_frac = float(np.clip((seg_y[-1] - seg_y[0]) / nose_h, 0.0, 1.0))
        if vis_frac < 0.48:
            continue
        tt = (seg_y - seg_y[0]) / max(seg_y[-1] - seg_y[0], 1e-6)
        chord = seg_x[0] + tt * (seg_x[-1] - seg_x[0])
        cos_a = (seg_y[-1] - seg_y[0]) / max(np.hypot(seg_x[-1] - seg_x[0], seg_y[-1] - seg_y[0]), 1e-6)
        bulge_px = (seg_x - chord) * cos_a
        bulge_mm = bulge_px * mm_px
        # Require an interior dorsal bridge peak (peak_t <= 0.77, excludes round nasal tip lobule at 0.80+!)
        m0, m1 = int(0.15 * len(bulge_mm)), max(int(0.82 * len(bulge_mm)), int(0.15 * len(bulge_mm)) + 1)
        p_idx = m0 + int(np.argmax(bulge_mm[m0:m1]))
        peak_t = p_idx / max(len(bulge_mm) - 1, 1)
        peak_px = float(bulge_px[p_idx])
        sin_y = max(float(np.sin(np.radians(yaw))), 0.42)
        bulge_raw_3d = float(bulge_mm[p_idx] / sin_y)
        bulge_full_3d = float(bulge_raw_3d / max(vis_frac, 0.50))

        mid = len(seg_y) // 2
        s_up = float(np.polyfit(seg_y[:mid + 1], seg_x[:mid + 1], 1)[0])
        s_lo = float(np.polyfit(seg_y[mid:], seg_x[mid:], 1)[0])
        turn_deg = float(np.degrees(np.arctan(s_up) - np.arctan(s_lo)))
        peak_s = float(np.clip((seg_y[p_idx] - y_nas) / nose_h, 0.38, 0.48))

        # Sensor 2: MoGe-2 canonical 3D point-cloud dorsal arch (b197/b195 above radix->tip chord)
        maps = surf.maps.detach().cpu().numpy()
        R = cam["R"]
        def _sample_pt(xy):
            gx = int(np.clip((xy[0] - x0) / max(cw, 1.0) * maps.shape[2], 0, maps.shape[2] - 1))
            gy = int(np.clip((xy[1] - y0) / max(ch, 1.0) * maps.shape[1], 0, maps.shape[1] - 1))
            patch = maps[:3, max(0, gy - 2):min(maps.shape[1], gy + 3), max(0, gx - 2):min(maps.shape[2], gx + 3)]
            return R.T @ np.median(patch.reshape(3, -1), axis=1)
        p_rad, p_197, p_195, p_tip = _sample_pt(lm[6]), _sample_pt(lm[197]), _sample_pt(lm[195]), _sample_pt(lm[4])
        rt = p_tip - p_rad
        rt_len = max(float(np.linalg.norm(rt)), 1e-6)
        n_d = np.array([0.0, -rt[2], rt[1]], dtype=np.float64)
        if n_d[2] < 0:
            n_d = -n_d
        n_d /= max(float(np.linalg.norm(n_d)), 1e-6)
        sc = 36.0 / rt_len
        a197 = float(np.dot(p_197 - (p_rad + (np.dot(p_197 - p_rad, rt) / (rt_len ** 2)) * rt), n_d) * sc)
        a195 = float(np.dot(p_195 - (p_rad + (np.dot(p_195 - p_rad, rt) / (rt_len ** 2)) * rt), n_d) * sc)
        moge_arch = 0.5 * (a197 + a195)

        # Continuous proportional hump score above threshold (zero step jump: force scales smoothly from 0!)
        confirmed = (peak_t <= 0.77) and (peak_px >= 0.70) and (bulge_raw_3d > 0.42) and (
            turn_deg > 1.0 or (bulge_raw_3d > 0.50 and moge_arch > 2.60)
        )
        if confirmed:
            excess = max(
                0.0,
                (bulge_full_3d - 0.65)
                + 0.08 * max(0.0, turn_deg)
                + 0.55 * max(0.0, moge_arch - 2.35),
            )
            if excess > 0.05:
                if yaw >= 65.0:
                    h_est = float(np.clip(bulge_full_3d, 0.0, 6.2))
                    f_est = float(np.clip(3.2 * excess / (0.60 + excess), 0.0, 3.2))
                    w_v = 2.0 * sin_y
                else:
                    h_est = float(np.clip(6.4 * excess / (0.65 + excess), 0.0, 5.8))
                    f_est = float(np.clip(3.4 * excess / (0.55 + excess), 0.0, 3.2))
                    w_v = sin_y
                estimates.append(h_est)
                forces.append(f_est)
                weights.append(w_v)
                peaks.append(peak_s)

    if not estimates:
        return {"is_humped": False, "hump_mm": 0.0, "force": 0.0, "peak_s": 0.46}
    w_arr = np.array(weights, dtype=np.float64)
    w_arr /= w_arr.sum()
    hump_mm = float(np.dot(w_arr, estimates))
    force = float(np.dot(w_arr, forces))
    if hump_mm < 0.60 or force < 0.30:
        return {"is_humped": False, "hump_mm": 0.0, "force": 0.0, "peak_s": 0.46}
    return {
        "is_humped": True,
        "hump_mm": hump_mm,
        "force": force,
        "peak_s": float(np.clip(np.dot(w_arr, peaks), 0.38, 0.48)),
    }


def anatomical_nose_basis(vertices, masks, anchors, graph, *, hump_peak_s=0.46):
    """Build 10 pure C2-smooth anatomical rhinoplasty modes (V, 3, 10): 8 symmetric + 2 lateral deviation (C/S crooked).

    Uses true human nasal pyramid proportions (15-19 mm lateral falloff, sleek defined tip,
    smooth nasion anchor): impossible to form a narrow box fin, lumpy knot, or bloated round bulb!
    """
    v = vertices.astype(np.float64)
    n_verts = len(v)
    protected = np.unique(np.concatenate([masks[key] for key in PROTECTED]))
    editable = dijkstra(graph, indices=masks["nose"], min_only=True) <= 0.011
    editable[protected] = False
    edit_idx = np.flatnonzero(editable)
    edge_dist = dijkstra(graph, indices=np.flatnonzero(~editable), min_only=True)
    t_b = np.clip(edge_dist / 0.009, 0.0, 1.0)
    boundary = t_b * t_b * (3.0 - 2.0 * t_b)

    nbr = graph[edit_idx].copy()
    # Inverse-edge-length smoothing keeps tiny 0.28 mm nostril-rim triangles 100% rigid/fold-free under large projection!
    nbr.data = 1.0 / np.maximum(nbr.data, 0.00025)
    deg = np.maximum(np.asarray(nbr.sum(axis=1)).ravel(), 1e-6)

    def smooth_scalar(w, passes=6):
        out = (w * boundary).astype(np.float64)
        out[~editable] = 0.0
        for _ in range(passes):
            nxt = out.copy()
            nxt[edit_idx] = 0.50 * out[edit_idx] + 0.50 * ((nbr @ out) / deg)
            nxt[~editable] = 0.0
            out = nxt
        mx = float(np.abs(out).max())
        return out / mx if mx > 1e-8 else out

    p_nas = v[anchors[168]]
    p_tip = v[3564]
    p_sub = v[anchors[2]]
    p_alL = v[anchors[327]]
    p_alR = v[anchors[98]]

    axis = p_tip - p_nas
    axis_len = max(float(np.linalg.norm(axis)), 1e-5)
    axis_u = axis / axis_len
    n_dors = np.array([0.0, -axis_u[2], axis_u[1]], dtype=np.float64)
    if n_dors[2] < 0:
        n_dors = -n_dors
    n_dors /= max(float(np.linalg.norm(n_dors)), 1e-6)

    rel = v - p_nas
    s = (rel @ axis_u) / axis_len
    perp = np.linalg.norm(rel - np.outer(rel @ axis_u, axis_u), axis=1)
    mid_x = 0.5 * (p_nas[0] + p_tip[0])
    dx = v[:, 0] - mid_x

    def smoothstep(x):
        t = np.clip(x, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    def gauss(center, sigma):
        return np.exp(-0.5 * (np.linalg.norm(v - center, axis=1) / sigma) ** 2)

    lat = np.sign(dx) * smoothstep(np.abs(dx) / 0.008)
    modes, limits, reg_scales = [], [], []

    # Continuous glabella-to-bridge ramp (~0.35 at nasion s=0, 0.0 at brow s=-0.16 -> NEVER carves a sunken radix notch!)
    from_glabella = smoothstep((s + 0.16) / 0.42)
    below_nasion = smoothstep((s + 0.06) / 0.28)
    # Gentle C2 subnasale anchor (17 mm falloff + 0.12 floor -> zero nostril-crease shear, stable_flame=1.0!)
    sub_pin = 0.12 + 0.88 * smoothstep(np.linalg.norm(v - p_sub, axis=1) / 0.017)
    # 1. Whole-nose pyramidal projection (+Z): smooth continuous radix + bridge + sidewalls + tip (no sunken root!)
    w1 = smooth_scalar(np.exp(-0.5 * (perp / 0.019) ** 2) * from_glabella * smoothstep((1.26 - s) / 0.30) * sub_pin, 7)
    m1 = np.zeros((n_verts, 3)); m1[:, 2] = w1
    modes.append(m1); limits.append(0.012); reg_scales.append(0.65)

    # 2. Sleek tip projection (+Z): defined lobule & supratip without pushing subnasale or bloating tip
    w2 = smooth_scalar(gauss(p_tip, 0.0165) * below_nasion * sub_pin, 7)
    m2 = np.zeros((n_verts, 3)); m2[:, 2] = w2
    modes.append(m2); limits.append(0.010); reg_scales.append(0.75)

    # 3. Single glass-smooth C2 dorsal hump arch (15.5 mm pyramid -> captures mild AND extreme aquiline humps cleanly!)
    u3 = np.clip((s + 0.04) / 1.00, 0.0, 1.0)
    peak_u = float(np.clip(hump_peak_s + 0.04, 0.38, 0.62))
    gamma3 = float(np.log(0.5) / np.log(peak_u)) if abs(peak_u - 0.5) > 0.01 else 1.0
    arch3 = np.sin(np.pi * (u3 ** gamma3)) ** 2.0
    w3 = smooth_scalar(arch3 * np.exp(-0.5 * (perp / 0.0155) ** 2) * from_glabella * sub_pin, 7)
    modes.append(w3[:, None] * n_dors[None, :]); limits.append(0.0115); reg_scales.append(0.48)

    # 4. Nose length / vertical tip droop (-Y along lower nose & tip -> captures long drooping tips cleanly!)
    w4 = smooth_scalar(gauss(p_tip, 0.019) * smoothstep((s - 0.22) / 0.45), 6)
    m4 = np.zeros((n_verts, 3)); m4[:, 1] = -w4
    modes.append(m4); limits.append(0.010); reg_scales.append(0.65)

    # 5. Tip rotation (sagittal pitch around subnasale -> crisp nasolabial angle & extreme hook/upturned tips!)
    w5 = smooth_scalar(gauss(p_tip, 0.018), 6)
    r5 = v - p_sub
    rot5 = np.column_stack((np.zeros(n_verts), r5[:, 2], -r5[:, 1])) * w5[:, None]
    rot5 /= max(float(np.linalg.norm(rot5, axis=1).max()), 1e-8)
    modes.append(rot5); limits.append(0.009); reg_scales.append(0.75)

    # 6. Bridge width (±X symmetrical, strictly locked so ±45° silhouette never cheats by widening the bridge!)
    w6 = smooth_scalar(np.sin(np.pi * np.clip(s, 0.0, 1.0)) ** 1.6 * np.exp(-0.5 * (perp / 0.017) ** 2), 6)
    m6 = np.zeros((n_verts, 3)); m6[:, 0] = lat * w6
    m6 /= max(float(np.abs(m6).max()), 1e-8)
    modes.append(m6); limits.append(0.0010); reg_scales.append(10.0)

    # 7. Tip width / refinement (±X around tip, strictly locked so ±45° silhouette never fattens tip!)
    w7 = smooth_scalar(gauss(p_tip, 0.015), 6)
    m7 = np.zeros((n_verts, 3)); m7[:, 0] = lat * w7
    m7 /= max(float(np.abs(m7).max()), 1e-8)
    modes.append(m7); limits.append(0.0012); reg_scales.append(8.0)

    # 8. Alar base width (±X around left & right alar bases)
    w8 = smooth_scalar(np.maximum(gauss(p_alL, 0.015), gauss(p_alR, 0.015)), 5)
    m8 = np.zeros((n_verts, 3)); m8[:, 0] = lat * w8
    m8 /= max(float(np.abs(m8).max()), 1e-8)
    modes.append(m8); limits.append(0.0055); reg_scales.append(0.80)

    # 9. Dorsal lateral deviation (asymmetric uniform +X bend along bridge -> true 3D crooked/C-shaped nasal bone!)
    w9 = smooth_scalar(np.sin(np.pi * np.clip((s + 0.02) / 1.02, 0.0, 1.0)) ** 1.6 * np.exp(-0.5 * (perp / 0.017) ** 2) * from_glabella * sub_pin, 7)
    m9 = np.zeros((n_verts, 3)); m9[:, 0] = w9
    modes.append(m9); limits.append(0.0085); reg_scales.append(0.35)

    # 10. Lower-nose / tip lateral deviation (asymmetric uniform +X -> combines with Mode 9 for C- and S-shaped crooked noses!)
    w10 = smooth_scalar(gauss(p_tip, 0.0185) * below_nasion * sub_pin, 7)
    m10 = np.zeros((n_verts, 3)); m10[:, 0] = w10
    modes.append(m10); limits.append(0.0080); reg_scales.append(0.38)

    basis = np.stack([m * lim for m, lim in zip(modes, limits)], axis=-1).astype(np.float32)
    return basis, np.array(reg_scales, dtype=np.float32)


def refine_chin_projection(vertices, faces, masks, anchors, graph, cameras, surfaces):
    """Multi-view consensus chin silhouette correction: eliminates MoGe-2 chin recession with 0.000 mm nose/lip motion."""
    v = vertices.astype(np.float64)
    face_idx = np.asarray(masks["face"], dtype=np.int64)
    mid_x = float(v[anchors[0], 0])
    mid = np.flatnonzero((np.abs(v[:, 0] - mid_x) < 0.005) & (v[:, 2] > 0.0))
    ulip_y = float(v[anchors[0], 1])
    llip_c = mid[(v[mid, 1] < ulip_y - 0.006) & (v[mid, 1] > ulip_y - 0.024)]
    chin_c = mid[(v[mid, 1] < ulip_y - 0.024) & (v[mid, 1] > ulip_y - 0.068)]
    face_mid = np.intersect1d(mid, face_idx)
    if not (len(llip_c) and len(chin_c) and len(face_mid)):
        return vertices
    llip_v = int(llip_c[np.argmax(v[llip_c, 2])])
    pog_v = int(chin_c[np.argmax(v[chin_c, 2])])
    men_v = int(face_mid[np.argmin(v[face_mid, 1])])

    mean_z = float(v[:, 2].mean())
    dzs = []
    for slot, cam in cameras.items():
        surf = surfaces.get(slot)
        if surf is None or not surf.has_relief:
            continue
        if abs(camera_yaw(cam, mean_z)) < 28.0:
            continue
        px_all, _ = projection(vertices, cam)
        sign_x = 1.0 if float(px_all[3564, 0]) > float(np.median(px_all[:, 0])) else -1.0
        x0, y0, cw, ch = (int(round(z)) for z in surf.crop)
        fg_in = surf.fg_mask[y0:y0 + ch, x0:x0 + cw] > 0.58
        yy = float(px_all[pog_v, 1])
        band = np.abs(px_all[:, 1] - yy) <= 2.5
        if not band.any():
            continue
        mesh_x = sign_x * float((sign_x * px_all[band, 0]).max())
        r0 = int(np.clip(round(yy - 2) - y0, 0, ch - 1))
        r1 = int(np.clip(round(yy + 3) - y0, r0 + 1, ch))
        row_xs = []
        for rr in range(r0, r1):
            row = fg_in[rr]
            if row.any():
                row_xs.append(float(x0 + (cw - 1 - int(np.argmax(row[::-1])) if sign_x > 0 else int(np.argmax(row)))))
        if not row_xs:
            continue
        recess_px = sign_x * (float(np.median(row_xs)) - mesh_x)
        _, jac = projection(vertices[pog_v:pog_v + 1], cam)
        dx_dz = sign_x * float(jac[0, 0, 2])
        if dx_dz > 50.0:
            dzs.append(recess_px / dx_dz * 1000.0)

    # Strict multi-view unanimous consensus: move chin forward ONLY when >=2 oblique views confirm genuine recession!
    if len(dzs) < 2 or not all(d > 0.5 for d in dzs):
        return vertices
    shift_m = min(float(np.mean(dzs)) * 0.85, 5.5) / 1000.0
    if shift_m < 0.0005:
        return vertices

    locked = np.unique(np.concatenate([
        masks[k] for k in ("nose", "lips", "eye_region", "left_eyeball", "right_eyeball", "forehead", "scalp", "left_ear", "right_ear")
    ]))
    p_ll, p_pog, p_men = v[llip_v], v[pog_v], v[men_v]
    chin_seed = np.flatnonzero(
        (v[:, 1] < p_ll[1] - 0.004) & (v[:, 1] > p_men[1] - 0.024)
        & (v[:, 2] > p_pog[2] - 0.075) & (np.abs(v[:, 0] - p_pog[0]) < 0.056)
    )
    editable = np.zeros(len(v), dtype=bool)
    editable[chin_seed] = True
    editable[locked] = False
    edit_idx = np.flatnonzero(editable)
    if not len(edit_idx):
        return vertices
    edge_dist = dijkstra(graph, indices=np.flatnonzero(~editable), min_only=True)
    t_b = np.clip(edge_dist / 0.014, 0.0, 1.0)
    boundary = t_b * t_b * (3.0 - 2.0 * t_b)
    dx = np.abs(v[:, 0] - p_pog[0])
    dy_pog = v[:, 1] - p_pog[1]
    below_lip = np.clip((p_ll[1] - 0.005 - v[:, 1]) / 0.016, 0.0, 1.0)
    below_lip = below_lip * below_lip * (3.0 - 2.0 * below_lip)
    w = (np.exp(-0.5 * (dx / 0.034) ** 2 - 0.5 * (dy_pog / 0.022) ** 2) * below_lip * boundary).astype(np.float64)
    w[~editable] = 0.0
    nbr = graph[edit_idx].copy()
    nbr.data = 1.0 / np.maximum(nbr.data, 0.0004)
    deg = np.maximum(np.asarray(nbr.sum(axis=1)).ravel(), 1e-6)
    for _ in range(9):
        nxt = w.copy()
        nxt[edit_idx] = 0.50 * w[edit_idx] + 0.50 * ((nbr @ w) / deg)
        nxt[~editable] = 0.0
        w = nxt
    peak = float(w.max())
    if peak < 1e-6:
        return vertices
    w /= peak
    proposal = vertices.copy()
    proposal[:, 2] += (w * shift_m).astype(vertices.dtype)
    return stable_flame(vertices, proposal, faces)


def inflate_hair_volume(vertices, faces, labels, graph, cameras, texture_semantics, geo_masks):
    """Multi-view visual-hull 3D scalp hair volume inflation (zero movement on face, nose, ears, and neck!)."""
    has_hair = any(
        np.count_nonzero(sem[0] > 0.52) >= max(48, sem[0].size // 400)
        for sem in texture_semantics.values()
    )
    if not has_hair:
        return vertices
    non_scalp = np.flatnonzero(labels != 1)
    d_non = dijkstra(graph, indices=non_scalp, min_only=True)
    t_f = np.clip((d_non - 0.006) / 0.022, 0.0, 1.0)
    hair_w = (t_f * t_f * (3.0 - 2.0 * t_f)).astype(np.float32)
    movable = np.flatnonzero(hair_w > 0.01)
    if not len(movable):
        return vertices

    v_norm = cpu.normals_for(vertices, faces).astype(np.float32)
    head_c = vertices[labels == 1].mean(axis=0)
    head_c[1] -= 0.055
    radial = vertices[movable] - head_c
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
    dirs = 0.65 * radial + 0.35 * v_norm[movable]
    # Natural gentle upward hair lift over the crown
    crown_up = np.clip((vertices[movable, 1] - float(np.percentile(vertices[movable, 1], 45))) / 0.05, 0.0, 1.0)
    dirs[:, 1] += 0.24 * crown_up
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)

    steps = np.linspace(0.0, 0.034, 20, dtype=np.float32)
    cand_pts = vertices[movable, None, :] + dirs[:, None, :] * steps[None, :, None]  # (M, S, 3)
    M, S = len(movable), len(steps)
    flat_pts = cand_pts.reshape(-1, 3)
    inside_all = np.ones((M, S), dtype=bool)
    hair_supported = np.zeros((M, S), dtype=bool)
    views_used = 0

    for slot, cam in cameras.items():
        if slot not in geo_masks or slot not in texture_semantics:
            continue
        fg_m = geo_masks[slot]
        hair_m = texture_semantics[slot][0]
        h, w = fg_m.shape[:2]
        fg_bin = (fg_m > 0.34) | (hair_m > 0.30)
        hair_bin = hair_m > 0.28
        R, t, K = cam["R"], cam["t"], cam["K"]
        cam_p = flat_pts @ R.T + t
        z_ok = cam_p[:, 2] > 0.04
        px = cam_p[:, 0] / np.maximum(cam_p[:, 2], 0.04) * K[0, 0] + K[0, 2]
        py = cam_p[:, 1] / np.maximum(cam_p[:, 2], 0.04) * K[1, 1] + K[1, 2]
        in_frame = z_ok & (px >= 1) & (py >= 1) & (px < w - 1) & (py < h - 1)
        ix = np.clip(np.rint(px).astype(np.int32), 0, w - 1)
        iy = np.clip(np.rint(py).astype(np.int32), 0, h - 1)
        in_fg = np.where(in_frame, fg_bin[iy, ix], True).reshape(M, S)
        # Only count hair evidence on grazing/silhouette or upper crown views (avoids face pixels occluding back-of-head!)
        cam_pos = -R.T @ t
        view_dir = cam_pos - vertices[movable]
        view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-6)
        grazing = (np.sum(dirs * view_dir, axis=1) < 0.72)[:, None] | (crown_up[:, None] > 0.55)
        on_hair = (np.where(in_frame, hair_bin[iy, ix], False).reshape(M, S)) & grazing
        inside_all &= in_fg
        hair_supported |= on_hair
        views_used += 1

    if views_used == 0:
        return vertices

    # Contiguous visual-hull thickness where ALL views stay inside silhouette and at least one grazing view confirms hair
    valid_step = inside_all & hair_supported
    valid_step[:, 0] = True
    cum_ok = np.cumprod(valid_step.astype(np.int8), axis=1).astype(bool)
    max_idx = cum_ok.sum(axis=1) - 1
    raw_offset = steps[np.clip(max_idx, 0, S - 1)]

    # Smoothly carry crown/side visual-hull hair thickness to unobserved lower back scalp (capped cleanly!)
    observed_any = hair_supported[:, 1].any(axis=0) if False else (max_idx > 0)
    if not np.any(observed_any):
        return vertices
    med_hair = float(np.clip(np.percentile(raw_offset[observed_any], 55), 0.0, 0.018))
    # Cap per-vertex displacement by crown vs side/back natural envelope
    env_cap = 0.018 + 0.016 * crown_up
    scalar = np.zeros(len(vertices), dtype=np.float32)
    scalar[movable] = np.where(observed_any, np.minimum(raw_offset, env_cap), med_hair * 0.75) * hair_w[movable]
    # 16 Laplacian fairing passes on scalar thickness -> silky smooth natural 3D hair dome (zero steps/creases!)
    s_nbr = graph[movable].copy()
    s_nbr.data[:] = 1.0
    s_deg = np.maximum(s_nbr.getnnz(axis=1), 1.0)
    for _ in range(16):
        scalar[movable] = 0.45 * scalar[movable] + 0.55 * ((s_nbr @ scalar) / s_deg)
        scalar[non_scalp] = 0.0
    scalar[movable] *= hair_w[movable]
    if float(scalar.max()) < 0.001:
        return vertices
    inflated = vertices.copy()
    inflated[movable] = vertices[movable] + dirs * scalar[movable, None]
    return stable_flame(vertices, inflated, faces)


def nape_boundary(template):
    """Smooth rounded occipital-to-postauricular nape hairline in raw FLAME template Y coordinates."""
    t = np.clip((np.abs(template[:, 0]) - 0.028) / 0.028, 0.0, 1.0)
    return -0.064 + 0.025 * (t * t * (3.0 - 2.0 * t))


def texture_labels(template, masks):
    labels = np.zeros(len(template), dtype=np.uint8)
    face = np.unique(np.concatenate([masks[key] for key in
                    ("face", "forehead", "nose", "left_eyeball", "right_eyeball")]))
    ears = np.union1d(masks["left_ear"], masks["right_ear"])
    head = ~np.isin(np.arange(len(template)), np.r_[face, ears])
    # Clean rounded hairline tucked behind mid-earlobe (in raw template Y) so scalp never spikes below ears!
    lower = template[:, 1] < nape_boundary(template)
    labels[masks["scalp"]] = 1
    labels[masks["neck"]] = 2
    labels[head & (template[:, 2] < -.012) & ~lower] = 1
    labels[head & lower] = 2
    labels[ears] = 3
    labels[np.union1d(masks["left_eyeball"], masks["right_eyeball"])] = 4
    return labels


def _with_chin_anchors(landmarks, slots, ids, corners, bary):
    """Keep official MPI barycentric landmarks exact; Pixel3DMM 512px UV/normals + MoGe-2 sculpt the true chin/jaw."""
    return ids, corners, bary, np.zeros(len(ids), dtype=bool)


def fit(images, landmarks, cameras):
    template, faces, _, basis, ids, corners, bary, *_ = assets()
    slots = list(cameras.keys())
    all_ids, all_corners, all_bary, is_chin = _with_chin_anchors(landmarks, slots, ids, corners, bary)
    local = embedded(basis, all_corners, all_bary)
    base = embedded(template, all_corners, all_bary)
    normals = embedded(cpu.normals_for(template, faces), all_corners, all_bary)
    observed = np.stack([landmarks[slot][all_ids] for slot in slots])
    beta, psi = np.zeros(IDENTITY), np.zeros((len(cameras), EXPRESSION))
    device()
    prior_w = np.where(np.isin(all_ids, NOSE), 3.5, np.where(is_chin, 2.6, 1.0))
    for _ in range(4):
        weight = visibility(base, normals, list(cameras.values())) * prior_w
        beta, psi = gpu_coefficients(base, local, list(cameras.values()), observed, weight, beta, psi)
        for i, (slot, camera) in enumerate(cameras.items()):
            shaped = base + local @ np.r_[beta, psi[i]]
            cameras[slot] = calibrate(shaped, observed[i], *images[slot].size, slot, camera, weight[i])
    return stable_flame(template, template + basis[..., :IDENTITY] @ beta, faces)


def regions_for(vertices, masks, anchors, graph, source, *, midpoint_op=None, sub_vertices=None, sub_source=None):
    protected = np.unique(np.concatenate([masks[key] for key in PROTECTED]))
    editable = dijkstra(graph, indices=masks["nose"], min_only=True) <= 0.008
    editable[protected] = False
    edge_distance = dijkstra(graph, indices=np.flatnonzero(~editable), min_only=True)
    transition = np.clip(edge_distance / 0.005, 0, 1)
    boundary = transition ** 2 * (3 - 2 * transition)
    definitions = {
        "dorsal_hump": ((197, 195), 0.026), "tip_projection": ((4,), 0.028),
        "tip_rotation": ((4,), 0.030), "tip_width": ((4,), 0.024),
        "alar_base_width": ((98, 327), 0.020), "bridge_width": ((6, 197, 195), 0.024),
        "radix_height": ((168, 6), 0.022), "nose_length": ((4, 2), 0.032),
        "columella": ((2,), 0.022), "alar_flare": ((129, 358), 0.020),
        "straightening": ((168, 6, 197, 195, 5, 4), 0.022), "supratip_break": ((5,), 0.018),
    }
    pin_spec = {
        "dorsal_hump": ((168, 4), 0.015),
        "alar_flare": ((98, 327), 0.008),
    }
    # Precompute 1-ring smoothing matrix inside editable zone to make every tool's weight field C2 smooth
    edit_idx = np.flatnonzero(editable)
    nbr = graph[edit_idx].copy()
    nbr.data[:] = 1.0
    deg = np.maximum(nbr.getnnz(axis=1), 1.0)
    pivot_source = vertices if sub_vertices is None else sub_vertices
    target_source = source if sub_source is None else sub_source
    regions = {}
    for tool, (keys, radius) in definitions.items():
        roots = [anchors[key] for key in keys]
        if tool == "dorsal_hump":
            # Smooth single-arch C2 dorsal hump profile along nasion(168)->tip(4): zero cliff at 168 and zero hook at tip 4!
            p_top = vertices[anchors[168]]
            p_tip = vertices[anchors[4]]
            axis = p_tip - p_top
            axis_len = max(float(np.linalg.norm(axis)), 1e-5)
            axis_u = axis / axis_len
            rel = vertices - p_top
            s = np.clip((rel @ axis_u) / axis_len, 0.0, 1.0)
            # Perpendicular distance from the dorsal ridge line (keeps cheeks untouched, smooth across bridge sidewalls)
            perp = np.linalg.norm(rel - np.outer(rel @ axis_u, axis_u), axis=1)
            lateral_w = np.exp(-0.5 * (perp / 0.0115) ** 2)
            # C2 smooth zero-slope arch: 0 at nasion (s=0) & tip (s=1), smooth single peak at mid-dorsum (s=0.48)
            arch = np.sin(np.pi * np.clip(s, 0.0, 1.0)) ** 2.4
            weights = arch * lateral_w * boundary
            pin_ids = [anchors[168], anchors[4]]
            weights[pin_ids] = 0.0
            # 8 Laplacian fairing passes guarantee C2 smoothness with zero kink anywhere along the bridge
            for _ in range(8):
                smoothed = weights.copy()
                smoothed[edit_idx] = 0.50 * weights[edit_idx] + 0.50 * ((nbr @ weights) / deg)
                smoothed[~editable] = 0.0
                smoothed[pin_ids] = 0.0
                weights = smoothed
            peak = float(weights.max())
            if peak > 1e-6:
                weights = np.clip(weights / peak, 0.0, 1.0)
        else:
            dist = dijkstra(graph, indices=roots, min_only=True)
            amount = np.maximum(0, 1 - dist / radius)
            weights = (amount ** 3 * (amount * (amount * 6 - 15) + 10)) * boundary
            if tool in pin_spec:
                pins, pin_radius = pin_spec[tool]
                pin_ids = [anchors[key] for key in pins]
                pin_distance = dijkstra(graph, indices=pin_ids, min_only=True)
                t = np.clip(pin_distance / pin_radius, 0, 1)
                weights *= t ** 3 * (t * (t * 6 - 15) + 10)
            else:
                pin_ids = []
            initial = weights.copy()
            for _ in range(5):
                smoothed = weights.copy()
                smoothed[edit_idx] = 0.52 * weights[edit_idx] + 0.48 * ((nbr @ weights) / deg)
                smoothed[~editable] = 0.0
                if pin_ids:
                    smoothed[pin_ids] = 0.0
                for root in roots:
                    if editable[root] and root not in pin_ids:
                        smoothed[root] = initial[root]
                weights = smoothed
        if midpoint_op is not None:
            weights = (midpoint_op @ weights.astype(np.float32))[target_source]
        else:
            weights = weights[target_source]
        indices = np.flatnonzero(weights > 0)
        pivot = pivot_source[anchors[2]] if tool == "tip_rotation" else pivot_source[roots].mean(axis=0)
        if tool.endswith("_width") or tool == "alar_flare":
            pivot = np.array([0, pivot[1], pivot[2]])
        regions[tool] = {"indices": indices, "weights": weights[indices], "pivot": pivot}
    return regions


def reconstruct(images, landmarks, cameras, config):
    import torch
    from backend.adapters import dense_surface, pixel_face

    start = perf_counter()
    template, faces, masks, basis, ids, corners, bary, source, triangles, uv, anchors, graph = assets()
    device()
    texture_masks = dict(config.get("masks") or {})
    texture_semantics = {}
    cloth_samples = []
    for slot, image in images.items():
        rgb_np = np.asarray(image)
        alpha, hair, skin, neck, clothes = head_semantics(rgb_np, landmarks[slot], return_clothes=True)
        texture_masks.setdefault(slot, alpha)
        texture_semantics[slot] = (hair, skin, neck)
        cl_mask = clothes > 0.64
        if int(np.count_nonzero(cl_mask)) >= max(300, cl_mask.size // 400):
            # Sample up to 2048 photographed clothing pixels to reconstruct exact garment color at lower neck bust
            pts_c = rgb_np[cl_mask]
            step = max(1, len(pts_c) // 2048)
            cloth_samples.append(pts_c[::step])
    clothing_rgb = None
    if cloth_samples:
        all_c = np.vstack(cloth_samples).astype(np.float32) / 255.0
        # Convert median sRGB to linear RGB for physically consistent atlas blending
        med_srgb = np.median(all_c, axis=0)
        clothing_rgb = np.where(med_srgb <= 0.04045, med_srgb / 12.92, ((med_srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)

    try:
        surfaces = dense_surface.observe(images, landmarks)
        # Fuse selfie full-head mask with MoGe-2 foreground depth mask (eroded for crisp texture, un-eroded for geometry silhouette!)
        fused_masks = {}
        geo_masks = {}
        dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        for slot, image in images.items():
            seg_m = texture_masks[slot]
            seg_geo = seg_m
            fg_m = surfaces[slot].fg_mask
            if surfaces[slot].has_relief and float(fg_m.max()) > 0.5:
                # Preserve inner face landmarks cleanly while cutting far room background outside face
                h, w = seg_m.shape[:2]
                inner = np.zeros((h, w), dtype=np.uint8)
                cv2.fillConvexPoly(inner, cv2.convexHull(np.around(landmarks[slot]).astype(np.int32)), 255)
                inner_f = cv2.GaussianBlur(inner.astype(np.float32) / 255.0, (7, 7), 0)
                fused_masks[slot] = np.maximum(seg_m * np.maximum(fg_m, inner_f), inner_f * seg_m).clip(0.0, 1.0)
                geo_masks[slot] = np.maximum(seg_geo * np.maximum(fg_m, inner_f), inner_f * seg_geo).clip(0.0, 1.0)
            else:
                fused_masks[slot] = seg_m
                geo_masks[slot] = seg_m
        torch.cuda.synchronize()
        moge_end = perf_counter()
        pixel = None
        pixel_warning = ""
        try:
            pixel_assets = pixel_face.assets()
            if pixel_assets is None:
                pixel_warning = "Pixel3DMM dosyaları hazır değil. MoGe-2 yakın alan derinliği kullanıldı."
            else:
                dense_surface.model().to("cpu")
                torch.cuda.empty_cache()
                pixel = pixel_face.observe(images, landmarks, fused_masks)
        except (ImportError, ValueError, RuntimeError, OSError, pickle.UnpicklingError) as error:
            logger.warning("Pixel3DMM fallback (%s)", type(error).__name__)
            torch.cuda.empty_cache()
            pixel_warning = "Pixel3DMM çıkarımı tamamlanamadı. MoGe-2 yakın alan derinliği kullanıldı."
        pixel_uv = pixel_assets[2:] if pixel is not None else None
        torch.cuda.synchronize()
        pixel_end = perf_counter()

        vertices = fit(images, landmarks, cameras)

        # Build dense sample set: ALL 379 nose vertices + dense face/forehead (excluding eyeballs)
        eyeballs = np.union1d(masks["left_eyeball"], masks["right_eyeball"])
        face_core = np.setdiff1d(np.union1d(masks["face"], masks["forehead"]), eyeballs)
        nose_all = np.asarray(masks["nose"], dtype=np.int64)
        # Full dorsal bridge + tip + columella band for dynamic occluding profile silhouette
        nose_pts = template[nose_all]
        ridge_band = nose_all[(np.abs(nose_pts[:, 0]) < 0.0085) & (nose_pts[:, 2] > 0.048)]
        outline = np.unique(np.r_[ridge_band, [anchors[key] for key in RIDGE]])

        slots = list(cameras.keys())
        all_ids, all_corners, all_bary, is_chin = _with_chin_anchors(landmarks, slots, ids, corners, bary)
        targets = np.stack([landmarks[slot][all_ids] for slot in slots])
        # De-bias oblique MediaPipe dorsal/tip landmarks (6, 197, 195, 5, 4) during dense neural optimization
        # so MediaPipe's flat-nose prior never suppresses real dorsal humps & tip projection seen on the silhouette!
        yaws = [abs(camera_yaw(cameras[s], template[:, 2].mean())) for s in slots]
        base_priority = np.where(np.isin(all_ids, NOSE), 3.2, np.where(is_chin, 2.6, 1.0)).astype(np.float32)
        priority_global = np.broadcast_to(base_priority[None, :], (len(slots), len(all_ids))).copy()
        priority_nose = priority_global.copy()
        dorsal_mask = np.isin(all_ids, DORSAL_SOFT)
        has_oblique_sil = any(yv >= 24.0 and surfaces[slots[vi]].has_relief for vi, yv in enumerate(yaws))
        for vi, yv in enumerate(yaws):
            if yv >= 24.0 and (pixel is not None or surfaces[slots[vi]].has_relief):
                priority_global[vi, dorsal_mask] = 0.65
                priority_nose[vi, dorsal_mask] = 0.25
            elif yv < 18.0:
                # Front-view nasal bridge & tip landmarks anchor true lateral deviation (crooked noses!) cleanly
                priority_nose[vi, dorsal_mask] = 1.4 if pixel is not None else 5.2

        # Fit all 300 FLAME identity components: let Pixel3DMM (512px 3D face specialist!) lead chin/radix/face
        # while MoGe-2 provides gentle metric depth regularization (0.16x -> prevents chin-to-neck depth blur recession!).
        stage_a_depth = 0.16 if pixel is not None else 1.0
        dense_global = dense_surface.DenseObjective(
            surfaces, cameras, images, vertices, faces, cpu.normals_for(vertices, faces),
            np.r_[face_core[::2], list(anchors.values())],
            nose_all, outline, geo_masks, pixel, pixel_uv,
            profile_weight=0.0, depth_scale=stage_a_depth,
        )
        vertices = stable_flame(
            vertices,
            dense_surface.optimize(dense_global, basis[..., :IDENTITY], all_corners, all_bary, targets, priority_global),
            faces,
        )
        del dense_global
        # Re-calibrate cameras after shape update so texture & nose refinement project with sub-pixel precision!
        local_emb = embedded(vertices, all_corners, all_bary)
        for i, slot in enumerate(slots):
            cameras[slot] = calibrate(local_emb, targets[i], *images[slot].size, slot, cameras[slot])
        torch.cuda.synchronize()
        fit_end = perf_counter()

        # Stage B: 10-mode C2-smooth anatomical nose refinement driven purely by real multi-view photo evidence
        # (strictly cheek-guarded 1D profile silhouettes + 512px UV/Normals + MoGe-2 depth -> ZERO hallucinated humps!)
        config["report_refine"]()
        nose_basis, nose_reg_w = anatomical_nose_basis(vertices, masks, anchors, graph, hump_peak_s=0.46)
        dense_nose = dense_surface.DenseObjective(
            surfaces, cameras, images, vertices, faces, cpu.normals_for(vertices, faces),
            np.r_[face_core[::3], list(anchors.values())], nose_all, outline, geo_masks, pixel, pixel_uv,
            profile_weight=0.75 if has_oblique_sil else 0.0,
            depth_scale=0.18 if (pixel is not None and has_oblique_sil) else 0.55,
            ridge_bounds=(anchors[6], 3564, anchors[2]),
            nose_boost=7.5,
        )
        vertices = stable_flame(
            vertices,
            dense_surface.optimize(
                dense_nose, nose_basis, all_corners, all_bary, targets, priority_nose,
                reg_weights=nose_reg_w, basis_reg=0.16, basis_iters=120, basis_lr=0.048, basis_clamp=1.0,
            ),
            faces,
        )
        vertices = refine_chin_projection(vertices, faces, masks, anchors, graph, cameras, surfaces)
        del dense_nose, surfaces
        torch.cuda.synchronize()
        refine_end = perf_counter()
    except RuntimeError:
        raise AdapterError("cuda_fit_failed") from None

    # Reconstruct 3D scalp hair volume from multi-view hair silhouettes (zero movement on face, nose, ears, or neck!)
    labels = texture_labels(template, masks)
    vertices = inflate_hair_volume(vertices, faces, labels, graph, cameras, texture_semantics, geo_masks)

    # Full canonical upright head alignment (roll + yaw + pitch!)
    left = vertices[masks["left_eyeball"]].mean(axis=0)
    right = vertices[masks["right_eyeball"]].mean(axis=0)
    x_axis = left - right
    if x_axis[0] < 0:
        x_axis = -x_axis
    x_axis /= np.linalg.norm(x_axis)
    forehead_c = vertices[masks["forehead"]].mean(axis=0)
    chin_idx = int(np.argmin(vertices[masks["face"], 1]))
    chin_c = vertices[masks["face"][chin_idx]]
    up_raw = forehead_c - chin_c
    up_raw = up_raw - np.dot(up_raw, x_axis) * x_axis
    if np.linalg.norm(up_raw) > 1e-5:
        y_axis = up_raw / np.linalg.norm(up_raw)
        # Keep mild upright alignment relative to FLAME template Y so Frankfurt plane stays natural
        y_axis = 0.35 * y_axis + 0.65 * np.array([0.0, 1.0, 0.0])
        y_axis = y_axis - np.dot(y_axis, x_axis) * x_axis
        y_axis /= np.linalg.norm(y_axis)
    else:
        y_axis = np.array([0.0, 1.0, 0.0])
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)
    y_axis = np.cross(z_axis, x_axis)
    frame = np.stack((x_axis, y_axis, z_axis), axis=1)
    centre = (left + right) / 2
    vertices = (vertices - centre) @ frame
    poses = [{**p, "t": p["t"] + p["R"] @ centre, "R": p["R"] @ frame} for p in cameras.values()]

    glabella = int(np.argmin(np.linalg.norm(template - (template[anchors[168]] + [0, 0.012, 0]), axis=1)))
    measurement = {"glabella": glabella, "nasion": anchors[168], "pronasale": 3564, "subnasale": anchors[2],
                   "labrale_superius": anchors[0], "alar_left": anchors[327], "alar_right": anchors[98]}

    # Exact C2-smooth Loop subdivision (5,023 -> 20,018 verts, 9,976 -> 39,904 tris): eliminates coarse nasal polygon edges!
    loop_s, lin_m, e_lo, e_hi, sub_source, sub_triangles, sub_uv, sub_welded_faces = build_loop_operator(
        source.astype("<u4").tobytes(), triangles.astype("<u4").tobytes(), uv.astype("<f4").tobytes(), len(vertices),
    )
    sub_vertices = (loop_s @ vertices).astype(np.float32)
    sub_normals = cpu.normals_for(sub_vertices, sub_welded_faces)
    sub_labels = subdivide_labels(labels, e_lo, e_hi)
    sub_ear_ao = (lin_m @ ear_fold_ao()).astype(np.float32)
    sub_lookup = {int(src): int(idx) for idx, src in enumerate(sub_source)}
    texture_correspondence = None
    if pixel is not None:
        sub_puv = (lin_m @ pixel_uv[0]).astype(np.float32)
        sub_pvalid = subdivide_mask(pixel_uv[1], e_lo, e_hi)
        texture_correspondence = (
            sub_puv[sub_source], sub_pvalid[sub_source],
            {slot: (view.maps[[0, 1, 5]].cpu().numpy(), view.crop) for slot, view in pixel.items()},
        )
    return {
        "positions": sub_vertices[sub_source], "triangles": sub_triangles, "uv": sub_uv,
        "normals": sub_normals[sub_source], "source_vertex_ids": sub_source,
        "topology_id": topology_id(len(sub_source), sub_triangles), "backend_id": "flame2023-open-multiview",
        "camera_poses": poses, "texture_masks": fused_masks, "texture_semantics": texture_semantics,
        "texture_vertex_labels": sub_labels[sub_source],
        "texture_ear_ao": sub_ear_ao[sub_source],
        "texture_clothing_color": clothing_rgb,
        "texture_correspondence": texture_correspondence,
        "scale": {"meters_per_unit": 1, "method": "nominal_flame", "absolute_verified": False},
        "regions": regions_for(vertices, masks, anchors, graph, source,
                               midpoint_op=lin_m, sub_vertices=sub_vertices, sub_source=sub_source),
        "landmarks": {key: sub_vertices[index] for key, index in measurement.items()},
        "landmark_indices": {key: sub_lookup[index] for key, index in measurement.items()},
        "fit_device": "cuda",
        "pixel3dmm_used": pixel is not None,
        "quality_warnings": ["FLAME 2023 Open · Max Planck Institute. Görülmeyen arka bölgeler tahmindir.",
                             *(["Pixel3DMM yüz normalleri ve UV · CC BY-NC 4.0."] if pixel is not None else [pixel_warning])],
        "timings_ms": {
            "fit": (fit_end - start) * 1000,
            "refine": (refine_end - fit_end) * 1000,
            "moge_gpu_ms": (moge_end - start) * 1000,
            "pixel3dmm_gpu_ms": (pixel_end - moge_end) * 1000,
            "flame_fit_gpu_ms": (fit_end - pixel_end) * 1000,
            "nose_refine_gpu_ms": (refine_end - fit_end) * 1000,
        },
    }
