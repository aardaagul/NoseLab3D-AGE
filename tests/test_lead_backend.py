import json
import os
import socket
import struct
import subprocess
import sys
import time
import unittest
from io import BytesIO
from pathlib import Path
from uuid import UUID

import httpx2
import numpy as np
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from PIL import Image

from backend.app.jobs import Settings
from backend.app.main import create_app
from backend.pipeline.meshqa import export_regions, validate_mesh
from backend.pipeline.texture import (LINEAR, bake_texture, camera_transform, correspondence_weight, fill_gutter,
                                      masked_color, prefer_front_photo, project, sample_photo, surface_tap_weight,
                                      upscale_projection)
from tests.lead_adapter_fixture import camera, plane, reconstruct, validate


ROOT = Path(__file__).resolve().parents[1]
ADAPTER = "tests.lead_adapter_fixture"
LOCAL = "http://127.0.0.1"
SLOTS = ("front", "right45", "left45")


def png(color, mode=0):
    image = Image.new("RGB", (128, 128), color)
    image.putpixel((0, 0), (mode, 0, 0))
    data = BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def uploads(mode=0):
    colors = [(210, 110, 60), (60, 210, 110), (110, 60, 210)]
    return {slot: ("example.png", png(color, mode), "image/png")
            for slot, color in zip(SLOTS, colors, strict=True)}


def schema(name):
    return json.loads((ROOT / "shared" / f"{name}.schema.json").read_bytes())


def glb_texture(glb):
    magic, version, length, size, chunk = struct.unpack_from("<4sIII4s", glb)
    assert (magic, version, length, chunk) == (b"glTF", 2, len(glb), b"JSON")
    document = json.loads(glb[20:20 + size])
    length, magic = struct.unpack_from("<I4s", glb, 20 + size)
    assert magic == b"BIN\0" and len(glb) == 28 + size + length
    view = document["bufferViews"][document["images"][0]["bufferView"]]
    offset = 28 + size + view["byteOffset"]
    texture = Image.open(BytesIO(glb[offset:offset + view["byteLength"]]))
    texture.load()
    return document, texture


class BackendTests(unittest.TestCase):
    def start_job(self, client, mode=0):
        response = client.post("/api/jobs", files=uploads(mode))
        self.assertEqual(response.status_code, 202, response.text)
        job = response.json()
        self.assertEqual(str(UUID(job["job_id"])), job["job_id"])
        Draft202012Validator(schema("job")).validate(job)
        return f'/api/jobs/{job["job_id"]}'

    def await_job(self, client, url):
        until = time.monotonic() + 20
        while time.monotonic() < until:
            job = client.get(url).json()
            Draft202012Validator(schema("job")).validate(job)
            if job["status"] not in ("queued", "running"):
                return job
            time.sleep(0.04)
        self.fail("Worker never reached a terminal status.")

    def test_shared_contract_and_explicit_synthetic_roundtrip(self):
        fixtures = ROOT / "fixtures" / "synthetic"
        for name in ("manifest", "regions", "changes", "job"):
            Draft202012Validator.check_schema(schema(name))
            if name != "job":
                Draft202012Validator(schema(name)).validate(json.loads((fixtures / f"{name}.json").read_bytes()))
        with TestClient(create_app(Settings(synthetic=True)), base_url=LOCAL) as client:
            self.assertTrue(client.get("/api/health").json()["synthetic"])
            result = client.post("/api/validate", files={**uploads(), "right135": ("rear.png", png((92, 56, 31)), "image/png"),
                                                        "back": ("back.png", png((108, 62, 36)), "image/png")})
            self.assertEqual(result.json(), {"valid": True, "warnings": ["SENTETİK TEST"]})
            url = self.start_job(client)
            job = self.await_job(client, url)
            self.assertEqual(job["status"], "done", job)
            manifest = client.get(job["manifest_url"]).json()
            Draft202012Validator(schema("manifest")).validate(manifest)
            self.assertTrue(manifest["synthetic"])
            glb = client.get(manifest["model_url"])
            self.assertEqual(glb.content, (fixtures / "synthetic.glb").read_bytes())
            self.assertEqual(glb.headers["cache-control"], "no-store")
            self.assertEqual(client.get(f"{url}/artifacts/unknown.glb").status_code, 404)
            self.assertEqual(client.get(f"{url}/artifacts/%2e%2e%2fruntime%2fphotos").status_code, 404)
            self.assertEqual(client.delete(url).status_code, 204)
            self.assertEqual(client.get(manifest["model_url"]).status_code, 404)
            keep = self.start_job(client)
            self.await_job(client, keep)
        with TestClient(create_app(Settings(synthetic=True)), base_url=LOCAL) as client:
            self.assertEqual(client.get(keep).status_code, 404)

    def test_uvicorn_local_http_roundtrip(self):
        with socket.socket() as candidate:
            candidate.bind(("127.0.0.1", 0))
            port = candidate.getsockname()[1]
        command = [
            sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1",
            "--port", str(port), "--workers", "1", "--no-access-log", "--no-proxy-headers",
        ]
        with subprocess.Popen(
            command, cwd=ROOT, env={**os.environ, "DEV_SYNTHETIC": "1"},
            stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        ) as server:
            try:
                with httpx2.Client(base_url=f"{LOCAL}:{port}", timeout=3, trust_env=False) as client:
                    deadline = time.monotonic() + 8
                    while time.monotonic() < deadline:
                        try:
                            self.assertTrue(client.get("/api/health").json()["synthetic"])
                            break
                        except httpx2.ConnectError:
                            time.sleep(0.1)
                    else:
                        self.fail("Local HTTP server did not start.")
                    url = self.start_job(client)
                    job = self.await_job(client, url)
                    self.assertEqual(job["status"], "done", job)
                    manifest = client.get(job["manifest_url"]).json()
                    self.assertTrue(client.get(manifest["model_url"]).content.startswith(b"glTF"))
                    self.assertEqual(client.get(manifest["regions_url"]).status_code, 200)
                    self.assertEqual(client.delete(url).status_code, 204)
                    self.assertEqual(client.get(manifest["model_url"]).status_code, 404)
            finally:
                server.terminate()
                server.wait(timeout=5)

    def test_upload_errors_size_and_local_boundary(self):
        with TestClient(create_app(Settings(synthetic=True)), base_url=LOCAL) as client:
            self.assertEqual(client.get("/api/health", headers={"Host": "outside.test"}).status_code, 403)
            external = {"Origin": "https://outside.test"}
            self.assertEqual(client.post("/api/jobs", headers=external, files=uploads()).status_code, 403)
            self.assertEqual(client.get("/docs").status_code, 404)
            files = uploads()
            files.pop("left45")
            self.assertEqual(client.post("/api/jobs", files=files).json()["error"]["code"], "missing_photos")
            repeated = [*uploads().items(), ("front", uploads()["front"])]
            self.assertEqual(client.post("/api/jobs", files=repeated).json()["error"]["code"], "duplicate_slot")
            result = client.post("/api/jobs", files=uploads(), data={"use_video": "true"})
            self.assertEqual(result.status_code, 202)
            self.await_job(client, f"/api/jobs/{result.json()['job_id']}")
            truncated = b"--test\r\nContent-Disposition: form-data; name=\"front\"; filename=\"x\"\r\n\r\na"
            result = client.post("/api/jobs", content=truncated, headers={"Content-Type": "multipart/form-data; boundary=test"})
            self.assertEqual(result.json()["error"]["code"], "invalid_multipart")
            files = uploads()
            files["front"] = ("invalid.png", b"broken", "image/png")
            self.assertEqual(client.post("/api/validate", files=files).json()["error"]["code"], "invalid_photo")
            files["front"] = ("large.png", bytes(25 * 1024 * 1024 + 1), "image/png")
            self.assertEqual(client.post("/api/jobs", files=files).status_code, 413)

    def test_no_adapter_and_missing_weights_have_explicit_errors(self):
        for module, code in (("", "adapter_unavailable"), ("tests.lead_missing_weights_fixture", "missing_weights")):
            with self.subTest(code=code), TestClient(create_app(Settings(adapter=module)), base_url=LOCAL) as client:
                health = client.get("/api/health").json()
                self.assertEqual((health["backend_ready"], health["error"]["code"]), (False, code))
                result = client.post("/api/validate", files=uploads())
                self.assertEqual((result.status_code, result.json()["error"]["code"]), (503, code))
                self.assertNotIn("private-path-marker", result.text)
                url = self.start_job(client)
                self.assertEqual(self.await_job(client, url)["error"]["code"], code)
                self.assertEqual(client.get(f"{url}/artifacts/original.glb").status_code, 404)

    def test_single_worker_timeout_cancel_and_crash_recovery(self):
        with TestClient(create_app(Settings(adapter=ADAPTER, timeout=4)), base_url=LOCAL) as client:
            self.assertTrue(client.get("/api/health").json()["backend_ready"])
            url = self.start_job(client, mode=3)
            self.assertEqual(client.post("/api/jobs", files=uploads()).status_code, 409)
            self.assertEqual(self.await_job(client, url)["error"]["code"], "timeout")
            url = self.start_job(client, mode=3)
            self.assertEqual(client.delete(url).status_code, 204)
            self.assertEqual(client.get(url).json()["status"], "cancelled")
            url = self.start_job(client, mode=4)
            self.assertEqual(self.await_job(client, url)["error"]["code"], "worker_crashed")
            url = self.start_job(client, mode=5)
            self.assertEqual(self.await_job(client, url)["error"]["code"], "synthetic_output")
            result = client.post("/api/validate", files=uploads(mode=2))
            self.assertEqual((result.status_code, result.json()["error"]["code"]), (422, "invalid_pose"))
            self.assertEqual(client.post("/api/validate", files=uploads()).status_code, 200)

    def test_adapter_geometry_fits_export_path_with_generated_images(self):
        with TestClient(create_app(Settings(adapter=ADAPTER, timeout=25)), base_url=LOCAL) as client:
            url = self.start_job(client)
            job = self.await_job(client, url)
            self.assertEqual(job["status"], "done", job)
            manifest = client.get(job["manifest_url"]).json()
            regions = client.get(manifest["regions_url"]).json()
            self.assertEqual(manifest["topology_id"], regions["topology_id"])
            coverage = manifest["coverage"]
            self.assertGreater(coverage["observed_fraction"], 0.95)
            self.assertTrue(all(coverage["view_texels"][slot] > 0 for slot in SLOTS))
            document, texture = glb_texture(client.get(manifest["model_url"]).content)
            self.assertEqual(texture.size, (1024, 1024))
            self.assertEqual(document["extensionsUsed"], ["KHR_materials_unlit"])
            self.assertEqual(document["materials"][0]["extensions"], {"KHR_materials_unlit": {}})
            self.assertEqual(document["images"][0]["mimeType"], "image/png")
            self.assertEqual(document["samplers"][0]["minFilter"], 9987)
            self.assertEqual(document["accessors"][0]["count"], regions["vertex_count"])
            self.assertIsNone(document["images"][0].get("uri"))
            self.assertGreater(manifest["timings_ms"]["texture"], 0)


class TextureTests(unittest.TestCase):
    def test_registered_front_detail_wins_without_overwriting_rear_or_uncertain_texels(self):
        colors = np.full((4, 3), .3, dtype=np.float32)
        points = np.zeros((4, 3))
        normals = np.array([[0, 0, 1], [0, 0, -1], [0, 0, 1], [0, 0, 1]])
        labels = np.array([0, 1, 0, 0])
        front = np.array([[.6, .5, .4], [.2, .4, .6], [np.nan] * 3, [.6, .5, .4]])
        weights = np.array([.7, .7, 0, .25])
        prefer_front_photo(colors, points, normals, labels, front, weights)
        np.testing.assert_allclose(colors[0], front[0])
        np.testing.assert_allclose(colors[1:3], .3)
        self.assertTrue(np.all((colors[3] > .3) & (colors[3] < front[3])))

    def test_profile_rgb_taps_reject_both_mirrored_occlusion_boundaries(self):
        skin = [156, 102, 69]
        wrong = [244, 24, 25]
        rgb = np.array([[skin, wrong], [wrong, skin]], dtype=np.uint8)
        zbuffer = np.array([[.42, .404], [.404, .42]], dtype=np.float32)
        normal = np.tile([0., 0., 1.], (2, 1))

        def visibility(px, py, blend):
            blend *= surface_tap_weight(zbuffer, 1, np.eye(3), normal, np.full(2, .42), px, py)

        pixels = np.array([[.5, 0.], [.5, 1.]])
        mixed, _ = masked_color(rgb, pixels, None, None, None, None, None)
        color, weight = masked_color(rgb, pixels, None, None, None, None, None, tap_visibility=visibility)
        self.assertTrue(np.all(mixed[:, 0] > LINEAR[skin[0]]))
        np.testing.assert_allclose(color, np.tile(LINEAR[skin], (2, 1)), atol=1e-6)
        np.testing.assert_allclose(weight, [.5, .5], atol=1e-6)

    def test_mipmap_gutter_extends_color_without_changing_surface(self):
        texels = np.zeros((16, 16, 3), dtype=np.float32)
        coverage = np.zeros((16, 16), dtype=bool)
        coverage[3:8, 5:11] = True
        skin = np.array([.52, .28, .16], dtype=np.float32)
        texels[coverage] = skin
        fill_gutter(texels, coverage)
        mip = texels.reshape(4, 4, 4, 4, 3).mean(axis=(1, 3))
        np.testing.assert_allclose(mip, np.broadcast_to(skin, mip.shape), atol=1e-6)

    def test_sharp_photo_preserves_profile_projection_and_learned_uv(self):
        pose = camera("right45", -45)
        points = np.array([[0, 0, .03], [.015, -.022, .021]])
        source, _ = project(points, *camera_transform(pose))
        maps = np.repeat(np.linspace(.0, 1, 16, dtype=np.float32)[None], 16, axis=0)
        view = np.stack([maps, maps.T, np.ones_like(maps)]), (27., 20., 60., 60.)
        mask = np.ones((128, 128), np.float32)
        expanded, full_mask, full_semantic, full_view = upscale_projection(
            pose, (128, 128), (201, 203), mask, (mask, mask, mask), view,
        )
        target, _ = project(points, *camera_transform(expanded))
        np.testing.assert_allclose(target, (source + .5) * [201 / 128, 203 / 128] - .5, atol=1e-5)
        self.assertEqual(full_mask.shape, (203, 201))
        self.assertTrue(all(layer.shape == full_mask.shape for layer in full_semantic))
        expected = np.array([[.31, .71], [.65, .51]])
        np.testing.assert_allclose(correspondence_weight(source, expected, view),
                                   correspondence_weight(target, expected, full_view), atol=1e-5)

    def test_gltf_uv_top_left_and_photo_colors(self):
        rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        rgb[:64, :, 0] = 255
        rgb[64:, :, 2] = 255
        images = {slot: Image.fromarray(rgb) for slot in SLOTS}
        atlas, coverage = bake_texture(plane(), images, validate(images)["cameras"], size=64)
        self.assertGreater(atlas.getpixel((32, 8))[0], 240)
        self.assertGreater(atlas.getpixel((32, 56))[2], 240)
        self.assertGreater(coverage["observed_fraction"], 0.95)

    def test_depth_buffer_prevents_occluded_and_back_facing_samples(self):
        vertices, faces, _, _ = plane()
        image = Image.new("RGB", (128, 128), (210, 110, 60))
        indices, _, _ = sample_photo(image, camera("front"), vertices, faces,
                                     np.array([[0, 0, 0], [0, 0, -0.025], [0.01, 0, 0]]),
                                     np.array([[0, 0, 1], [0, 0, 1], [0, 0, -1]]), None, 1)
        self.assertEqual(indices.tolist(), [0])

    def test_nose_depth_fades_and_ear_requires_facing_and_skin(self):
        vertices, faces, _, _ = plane()
        image = Image.new("RGB", (128, 128), (210, 110, 60))
        z = [0, -.00325, -.005, 0, 0, 0, 0]
        points = np.column_stack((np.zeros((len(z), 2)), z))
        facing = np.array([1, 1, 1, .13, .25, .15, .40])
        normals = np.column_stack((np.sqrt(1 - facing ** 2), np.zeros(len(z)), facing))
        labels = np.array([0, 0, 0, 0, 0, 3, 3])
        skin = np.full((128, 128), .75, dtype=np.float32)
        args = image, camera("front"), vertices, faces, points, normals, None, 1
        indices, weights, _ = sample_photo(*args, labels=labels, skin_alpha=skin)
        np.testing.assert_array_equal(indices, [0, 1, 4, 6])
        self.assertAlmostEqual(weights[1] / weights[0], .5, places=4)
        self.assertGreater(weights[2], 0)
        self.assertLess(weights[2], weights[0] * .25 ** 3)
        indices_wall, _, _ = sample_photo(*args, labels=labels, skin_alpha=np.full_like(skin, .25))
        np.testing.assert_array_equal(indices_wall, [0, 1, 4])
        indices_ear, w_ear, _ = sample_photo(*args, labels=labels, skin_alpha=np.full_like(skin, .38))
        np.testing.assert_array_equal(indices_ear, [0, 1, 4, 6])
        self.assertLess(w_ear[-1], weights[-1])

    def test_subpixel_projection_excludes_ear_hair_and_neck_clothing_taps(self):
        photo = np.tile(np.array([[[130, 90, 65], [255, 0, 0]]], dtype=np.uint8), (8, 4, 1))
        skin = np.tile(np.array([[1, 0]], dtype=np.float32), (8, 4))
        pixels = np.tile([.75, .5], (3, 1))
        colors, support = masked_color(photo, pixels, None, np.array([3, 2, 1]), skin, 1 - skin, skin)
        np.testing.assert_allclose(colors[:2], np.tile(LINEAR[photo[0, 0]], (2, 1)), atol=1e-6)
        np.testing.assert_allclose(colors[2], LINEAR[photo[0, 1]], atol=1e-6)
        np.testing.assert_allclose(support, [.25, .25, .75], atol=1e-6)

    def test_hairline_allows_visible_skin_without_allowing_it_on_posterior_scalp(self):
        photo = np.full((4, 4, 3), [172, 117, 81], np.uint8)
        skin = np.full((4, 4), .85, np.float32)
        hair = np.full_like(skin, .06)
        colors, mass = masked_color(photo, np.tile([1.25, 1.5], (2, 1)), None, np.ones(2, int),
                                    skin, hair, None, hairline=np.array([True, False]))
        np.testing.assert_allclose(colors[0], LINEAR[photo[0, 0]], atol=1e-6)
        self.assertGreater(mass[0], .9)
        self.assertEqual(mass[1], 0)

    def test_complete_bake_preserves_a_photographed_hairline_inside_template_scalp(self):
        vertices, faces, uv, normals = plane()
        vertices[:, 0] *= .5
        vertices[:, 1] = vertices[:, 1] * .28 + .068
        vertices[:, 2] = .025
        hair_tone, skin_tone = [58, 38, 23], [189, 132, 89]
        rgb = np.full((128, 128, 3), skin_tone, dtype=np.uint8)
        rgb[:37] = hair_tone
        matte = np.zeros((128, 128), dtype=np.float32)
        matte[:37] = 1
        images = {slot: Image.fromarray(rgb) for slot in SLOTS}
        semantics = {slot: (matte, 1 - matte) for slot in SLOTS}
        atlas, coverage = bake_texture((vertices, faces, uv, normals), images, [camera(slot) for slot in SLOTS],
                                       size=256, vertex_labels=np.ones(4, int), semantics=semantics)
        np.testing.assert_allclose(atlas.getpixel((128, 25)), hair_tone, atol=2)
        np.testing.assert_allclose(atlas.getpixel((128, 220)), skin_tone, atol=2)
        self.assertGreater(coverage["observed_fraction"], .98)

    def test_pixel3dmm_agreement_downweights_wrong_uv_without_rejecting_unknown(self):
        maps = np.broadcast_to(np.array([.3, .6, 1], dtype=np.float32)[:, None, None], (3, 8, 8)).copy()
        pixels = np.array([[3., 3.], [3., 3.], [20., 20.]])
        expected = np.array([[.3, .6], [.8, .15], [.8, .15]])
        weights = correspondence_weight(pixels, expected, (maps, (0, 0, 8, 8)))
        np.testing.assert_allclose(weights, [1, .12, 1], atol=1e-6)

    def test_mesh_and_seam_qa_reject_inconsistent_arrays(self):
        bundle = reconstruct({}, {"mode": 0}, [], {"report_refine": lambda: None})
        mesh = validate_mesh(bundle)
        export_regions(bundle, mesh[0])
        bundle["source_vertex_ids"] = [0, 0, 2, 3]
        with self.assertRaisesRegex(ValueError, "source position"):
            export_regions(bundle, mesh[0])
        bundle["topology_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Topology identifier"):
            validate_mesh(bundle)
