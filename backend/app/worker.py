import importlib
import json
import os
import pickle
import sys
from functools import lru_cache
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter

from .uploads import InputError, REAR_VIEWS, decode_photos


ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC = ROOT / "fixtures" / "synthetic"
ARTIFACT_TYPES = {
    "original.glb": "model/gltf-binary",
    "manifest.json": "application/json",
    "regions.json": "application/json",
}
FLAME_ATLAS_SIZE = 2048
ERRORS = {
    "adapter_unavailable": ("Rekonstrüksiyon adaptörü yapılandırılmadı.", 503),
    "adapter_invalid": ("Rekonstrüksiyon adaptörü yüklenemedi.", 503),
    "missing_weights": ("Adaptörün yerel model dosyaları eksik.", 503),
    "invalid_weights": ("Yerel model dosyasının sağlama toplamı eşleşmedi.", 503),
    "cuda_unavailable": ("FLAME ve MoGe-2 için RTX CUDA ortamı hazır değil.", 503),
    "cuda_fit_failed": ("CUDA üzerinde derin geometri işlemi tamamlanamadı.", 500),
    "dense_surface_unavailable": ("En az bir görüntüde kullanılabilir yoğun yüzey bulunamadı.", 422),
    "worker_busy": ("Bir işlem çalışıyor. Tamamlanınca tekrar deneyin.", 409),
    "invalid_pose": ("Üç fotoğraf farklı açılardan çekilmiş olmalı (ön, sağ 45°, sol 45°).", 422),
    "face_not_found": ("En az bir fotoğrafta yüz algılanamadı.", 422),
    "multiple_faces": ("Her fotoğrafta yalnızca bir yüz bulunmalı.", 422),
    "poor_image_quality": ("En az bir fotoğraf yeterince net veya aydınlık değil.", 422),
    "invalid_mesh": ("Adaptörün mesh, kamera veya UV verisi doku üretimine uygun değil.", 500),
    "synthetic_output": ("Gerçek mod sentetik adaptör çıktısını reddetti.", 500),
    "timeout": ("İşlem süre sınırını aştı.", 504),
    "cancelled": ("İşlem iptal edildi.", 409),
    "worker_crashed": ("Yerel işlem beklenmedik biçimde sonlandı.", 500),
    "reconstruction_failed": ("Yerel rekonstrüksiyon tamamlanamadı.", 500),
}
class AdapterError(Exception):
    """An adapter can report a known, anonymous user-facing error code."""


def failure(code):
    message, status = ERRORS[code]
    return {"code": code, "message": message}, status


@lru_cache(maxsize=1)
def load_adapter(module_name):
    if not module_name:
        raise AdapterError("adapter_unavailable")
    try:
        adapter = importlib.import_module(module_name)
    except ImportError:
        raise AdapterError("adapter_invalid") from None
    if not all(callable(getattr(adapter, name, None)) for name in ("check_ready", "validate", "reconstruct")):
        raise AdapterError("adapter_invalid")
    try:
        device = adapter.check_ready()
    except FileNotFoundError:
        raise AdapterError("missing_weights") from None
    if device not in ("cpu", "cuda"):
        raise AdapterError("adapter_invalid")
    return adapter, device


def fixture_artifacts(job_id):
    from backend.pipeline.export import artifact_url, json_bytes

    manifest = json.loads((SYNTHETIC / "manifest.json").read_bytes())
    manifest.update(
        job_id=job_id, model_url=artifact_url(job_id, "original.glb"),
        regions_url=artifact_url(job_id, "regions.json"),
    )
    return manifest["quality_warnings"], {
        "original.glb": (SYNTHETIC / "synthetic.glb").read_bytes(),
        "manifest.json": json_bytes(manifest),
        "regions.json": (SYNTHETIC / "regions.json").read_bytes(),
    }


def run_reconstruction(adapter, images, validation, job_id, progress, started, video=None, originals=None, rear=None):
    from jsonschema import Draft202012Validator, ValidationError

    from backend.pipeline.export import artifact_url, json_bytes, textured_glb
    from backend.pipeline.meshqa import export_regions, validate_mesh
    from backend.pipeline.texture import bake_texture, upscale_projection

    def refine():
        progress("refine")

    fusion = {"used": False, "candidate_frames": 0, "frames_used": 0,
              "selected_yaws_deg": [], "contribution": []}
    if video:
        if adapter.__name__ == "backend.adapters.flame_multiview":
            from backend.pipeline.video import fuse
            try:
                fusion = fuse(images, validation, video)
            except (OSError, ValueError):
                validation["warnings"].append("Video açılamadı. Üç fotoğraf kullanıldı.")
        else:
            validation.setdefault("warnings", []).append("Yedek adaptörde yalnızca fotoğraflar kullanıldı.")
    progress("fit")
    bundle = adapter.reconstruct(images, validation["landmarks"], validation["cameras"], {
        "report_refine": refine,
        "masks": validation.get("masks"),
    })
    if not isinstance(bundle, Mapping):
        bundle = vars(bundle)
    if bundle.get("synthetic") or bundle.get("backend_id") == "synthetic-only":
        raise AdapterError("synthetic_output")
    try:
        mesh = validate_mesh(bundle)
        positions = mesh[0]
        regions = export_regions(bundle, positions)
        progress("texture")
        texture_start = perf_counter()
        persistent = bundle["backend_id"] == "flame2023-open-multiview"
        photos = dict(images)
        masks = dict(bundle.get("texture_masks") or validation.get("masks") or {})
        semantics = dict(bundle.get("texture_semantics") or {})
        correspondence = bundle.get("texture_correspondence")
        learned_views = dict(correspondence[2]) if correspondence is not None else {}
        qualities = dict(validation.get("qualities") or {})
        poses = []
        for pose in bundle["camera_poses"]:
            slot = pose["slot"]
            full = (originals or {}).get(slot)
            if full is not None and full.size != images[slot].size:
                photos[slot] = full
                pose, mask, semantic, prediction = upscale_projection(
                    pose, images[slot].size, full.size, masks.get(slot), semantics.get(slot), learned_views.get(slot),
                )
                if mask is not None:
                    masks[slot] = mask
                if semantic is not None:
                    semantics[slot] = semantic
                if prediction is not None:
                    learned_views[slot] = prediction
            poses.append(pose)
        profile_fallback = validation.get("profile_fallback") or {}
        extra_rear = validation.get("extra_rear") or {}
        if persistent and (rear or profile_fallback or extra_rear):
            import numpy as np

            from backend.pipeline.rear import PROFILE_VIEWS, fit_best_rear, fit_camera

            focal_ratio = float(poses[0]["K"][0, 0]) / max(photos[poses[0]["slot"]].size)
            for slot, photo in profile_fallback.items():
                full_photo = (originals or {}).get(slot, photo)
                alpha, *semantic = adapter.head_semantics(np.asarray(full_photo), allow_face=True)
                pose = fit_camera(positions, alpha, slot, focal_ratio)
                if pose is None:
                    validation.setdefault("warnings", []).append(
                        f"{PROFILE_VIEWS[slot][1]} çekim kulak/profil silüetine hizalanamadı.")
                    continue
                photos[slot], masks[slot], semantics[slot] = full_photo, alpha, semantic
                qualities[slot] = 1.0
                poses.append(pose)
            for slot, photo in (rear or {}).items():
                alpha, *semantic = adapter.head_semantics(np.asarray(photo))
                pose = fit_camera(positions, alpha, slot, focal_ratio)
                if pose is None:
                    validation.setdefault("warnings", []).append(
                        f"{REAR_VIEWS[slot][1]} çekim dokuya hizalanamadı. Baş ve saç kadrajın içinde kalmalı.")
                    continue
                photos[slot], masks[slot], semantics[slot] = photo, alpha, semantic
                qualities[slot] = .9
                poses.append(pose)
            for slot, photo in extra_rear.items():
                full_photo = (originals or {}).get(slot, photo)
                alpha, *semantic = adapter.head_semantics(np.asarray(full_photo))
                pose = fit_best_rear(positions, alpha, slot, focal_ratio)
                if pose is None:
                    validation.setdefault("warnings", []).append(
                        "Ek arka çekim silüete hizalanamadı. Baş ve ense kadrajın içinde kalmalı.")
                    continue
                photos[slot], masks[slot], semantics[slot] = full_photo, alpha, semantic
                qualities[slot] = .9
                poses.append(pose)
        if correspondence is not None:
            correspondence = (*correspondence[:2], learned_views)
        atlas, coverage = bake_texture(mesh, photos, poses, masks=masks, qualities=qualities,
                                       size=FLAME_ATLAS_SIZE if persistent else 1024, persist=persistent,
                                       vertex_labels=bundle.get("texture_vertex_labels"),
                                       semantics=semantics, correspondence=correspondence,
                                       ear_ao=bundle.get("texture_ear_ao"),
                                       clothing_color=bundle.get("texture_clothing_color"))
        texture_end = perf_counter()
        progress("export")
        glb = textured_glb(*mesh, atlas, neck_source=bundle.get("source_vertex_ids") if persistent else None)
        warnings = list(dict.fromkeys([*validation.get("warnings", []), *bundle.get("quality_warnings", [])]))
        for slot in (rear or {}).keys() & coverage["view_texels"].keys():
            if not coverage["view_texels"][slot]:
                warnings.append(f"{REAR_VIEWS[slot][1]} çekimde kullanılabilir doku bulunamadı.")
        scale = bundle["scale"]
        if not scale["absolute_verified"]:
            warnings.append("Mutlak fiziksel ölçek doğrulanmadı.")
        if coverage["unobserved_texels"]:
            warnings.append("Fotoğraflarda görünmeyen yüzeyler gözlenen renklerden dolduruldu.")
        low, high = positions.min(axis=0), positions.max(axis=0)
        manifest = {
            "schema_version": "1.0", "job_id": job_id, "backend_id": bundle["backend_id"],
            "model_url": artifact_url(job_id, "original.glb"),
            "topology_id": bundle["topology_id"], "coordinate_system": "Y_UP_Z_FORWARD_METERS",
            "scale": scale, "regions_url": artifact_url(job_id, "regions.json"),
            "quality_warnings": warnings, "synthetic": False, "mesh_node": 0, "mesh_primitive": 0,
            "coverage": coverage,
            "framing": {"target": ((low + high) / 2).tolist(), "distance_m": float(max(high - low) * 2.5)},
            "timings_ms": {
                **validation.get("timings_ms", {}),
                **bundle.get("timings_ms", {}),
                "texture": (texture_end - texture_start) * 1000,
                "export": (perf_counter() - texture_end) * 1000,
                "worker": (perf_counter() - started) * 1000,
            },
        }
        if "landmarks" in bundle:
            manifest["landmarks"] = {
                key: [float(coordinate) for coordinate in point] for key, point in bundle["landmarks"].items()
            }
        if "landmark_indices" in bundle:
            manifest["landmark_indices"] = bundle["landmark_indices"]
        if "fit_device" in bundle:
            manifest["fit_device"] = bundle["fit_device"]
        if "pixel3dmm_used" in bundle:
            manifest["pixel3dmm_used"] = bundle["pixel3dmm_used"]
        if fusion["used"] and any(value for key, value in coverage["view_texels"].items() if key.startswith("video_")):
            fusion["contribution"].append("texture")
        manifest["video_fusion"] = fusion
        for name, document in (("manifest", manifest), ("regions", regions)):
            schema = json.loads((ROOT / "shared" / f"{name}.schema.json").read_bytes())
            Draft202012Validator(schema).validate(document)
        return warnings, {"original.glb": glb, "manifest.json": json_bytes(manifest),
                          "regions.json": json_bytes(regions)}
    except (KeyError, ValueError, TypeError, ValidationError):
        raise AdapterError("invalid_mesh") from None


def work(send, operation, config, uploads, job_id):
    try:
        result = dispatch(operation, config, uploads, job_id, lambda stage: send(("stage", stage)))
    except InputError as exc:
        send(("error", ({"code": exc.code, "message": str(exc)}, exc.status)))
    except AdapterError as exc:
        code = str(exc)
        send(("error", failure(code if code in ERRORS else "reconstruction_failed")))
    except Exception:
        send(("error", failure("reconstruction_failed")))
    else:
        send(("result", result))


def main():
    # Keep process messages on a private pipe and silence adapter stdout.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as output, open(os.devnull, "wb") as quiet:
        os.dup2(quiet.fileno(), sys.stdout.fileno())

        def send(message):
            pickle.dump(message, output)
            output.flush()

        while True:
            try:
                request = pickle.load(sys.stdin.buffer)
            except EOFError:
                break
            work(send, *request)
            del request
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.empty_cache()


def dispatch(operation, config, uploads, job_id, progress):
    started = perf_counter()
    if operation != "probe":
        images = decode_photos(uploads)
    decoded = perf_counter()
    if config.synthetic:
        if operation == "probe":
            return "cpu"
        if operation == "validate":
            return ["SENTETİK TEST"]
        progress("export")
        return fixture_artifacts(job_id)
    adapter, device = load_adapter(config.adapter)
    if operation == "probe":
        return device
    progress("landmarks")
    rear = {slot: images.pop(slot) for slot in REAR_VIEWS if slot in images}
    originals = None
    if operation == "job" and config.adapter == "backend.adapters.flame_multiview":
        originals = {slot: image.copy() for slot, image in images.items() if max(image.size) > 1280}
    validation = adapter.validate(images)
    if rear and config.adapter != "backend.adapters.flame_multiview":
        validation.setdefault("warnings", []).append("Arka açı dokusu RTX CUDA adaptörüyle kullanılabilir.")
    if operation == "validate":
        return validation.get("warnings", [])
    validation["timings_ms"] = {"validate": (decoded - started) * 1000,
                                "landmarks": (perf_counter() - decoded) * 1000}
    return run_reconstruction(adapter, images, validation, job_id, progress, started,
                              uploads.get("video"), originals, rear)
