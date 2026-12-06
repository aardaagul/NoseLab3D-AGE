import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from PIL import Image

from backend.adapters import cpu_multiview as cpu
from backend.adapters import dense_surface
from backend.adapters import flame_multiview as flame
from backend.adapters import pixel_face
from backend.app.worker import run_reconstruction
from backend.pipeline.export import neck_base
from backend.pipeline.meshqa import export_regions, validate_mesh
from backend.pipeline.texture import (atlas_surface, front_hairline, hair_exemplar, observed_hairline,
                                      semantic_fill, triangle_pixels)
from tests.synthetic_views import render_views


def render_flame_views(vertices, faces, cameras, *, albedo=None):
    normals = cpu.normals_for(vertices, faces)
    light = np.clip(normals @ np.array([-0.25, 0.35, 0.90]), 0.0, 1.0)
    colors = (0.55 + 0.45 * light[:, None]) * (np.array([218.0, 162.0, 134.0]) if albedo is None else albedo)
    images = {}
    size = 480
    for slot, cam in cameras.items():
        mapped = vertices @ cam["R"].T + cam["t"]
        projected = mapped @ cam["K"].T
        xy = projected[:, :2] / mapped[:, 2:3]
        zbuffer = np.full((size, size), np.inf, dtype=np.float32)
        canvas = np.full((size, size, 3), [35.0, 48.0, 62.0], dtype=np.float32)
        for tri in faces:
            if np.any(mapped[tri, 2] <= 0.05):
                continue
            patch = triangle_pixels(xy[tri], size, size)
            if patch is None:
                continue
            y, x, bary = patch
            depth = 1.0 / (bary @ (1.0 / mapped[tri, 2]))
            keep = depth < zbuffer[y, x]
            y, x, bary, depth = y[keep], x[keep], bary[keep], depth[keep]
            zbuffer[y, x] = depth
            canvas[y, x] = bary @ colors[tri]
        images[slot] = Image.fromarray(canvas.clip(0, 255).astype(np.uint8))
    return images


class FlameTests(unittest.TestCase):
    def test_cuda_and_assets_ready(self):
        self.assertEqual(flame.check_ready(), "cuda")

    def test_neck_base_closes_only_the_lower_flame_boundary(self):
        vertices, _, _, _, _, _, _, source, triangles, uv, *_ = flame.assets()
        atlas = Image.new("RGB", (64, 64), (160, 110, 90))
        original = vertices[source].copy()
        points, faces, color = neck_base(original, triangles, uv, atlas, source)
        self.assertEqual((points.shape, faces.shape), ((31, 3), (30, 3)))
        np.testing.assert_array_equal(original, vertices[source])
        self.assertLess(points[:, 1].max(), original[:, 1].min() + .25 * np.ptp(original[:, 1]))
        fan = points[faces]
        self.assertTrue(np.all(np.cross(fan[:, 1] - fan[:, 0], fan[:, 2] - fan[:, 0])[:, 1] < 0))
        self.assertTrue(np.all(np.asarray(color) > 0))

    def test_editor_masks_preserve_control_points_and_protected_features(self):
        vertices, _, masks, _, _, _, _, source, _, _, anchors, graph = flame.assets()
        regions = flame.regions_for(vertices, masks, anchors, graph, source)
        protected = np.unique(np.concatenate([masks[key] for key in flame.PROTECTED]))
        for tool, region in regions.items():
            self.assertFalse(np.isin(source[region["indices"]], protected).any(), tool)
        for tool, anchor in (("tip_projection", 4), ("tip_rotation", 4), ("columella", 2)):
            region = regions[tool]
            at_control = region["weights"][source[region["indices"]] == anchors[anchor]]
            self.assertGreater(at_control.size, 0, tool)
            np.testing.assert_array_equal(at_control, 1.0)
        dorsal = regions["dorsal_hump"]
        self.assertFalse(np.isin(source[dorsal["indices"]], [anchors[168], anchors[4]]).any())
        alar = regions["alar_flare"]
        self.assertFalse(np.isin(source[alar["indices"]], [anchors[98], anchors[327]]).any())

    def test_taubin_damps_local_displacement_and_pins_profile(self):
        before = np.column_stack((np.arange(7) * .001, np.zeros((7, 2))))
        refined = before.copy()
        refined[1:6, 2] = [.001, .001, .002, .001, .001]
        graph = flame.csr_matrix(np.eye(7, k=1) + np.eye(7, k=-1))
        nose = np.arange(1, 6)
        result = flame.smooth_nose_delta(before, refined, graph, nose, [1, 5])
        np.testing.assert_array_equal(result[[0, 1, 5, 6]], refined[[0, 1, 5, 6]])
        self.assertLess(result[3, 2], refined[3, 2])
        self.assertLessEqual(np.linalg.norm((result - refined), axis=1).max(), .00025 + 1e-12)
        self.assertLess(np.ptp(np.diff(result[nose, 2])), np.ptp(np.diff(refined[nose, 2])))

    def test_posterior_labels_follow_flame_regions_and_neck_line(self):
        template, _, masks, *_ = flame.assets()
        labels = flame.texture_labels(template, masks)
        ears = np.r_[masks["left_ear"], masks["right_ear"]]
        excluded = np.r_[ears, masks["face"], masks["forehead"], masks["nose"],
                         masks["left_eyeball"], masks["right_eyeball"]]
        outside = ~np.isin(np.arange(len(template)), excluded)
        nape = flame.nape_boundary(template)
        scalp = outside & (template[:, 2] < -.012) & (template[:, 1] >= nape)
        neck = outside & (template[:, 1] < nape)
        self.assertTrue(scalp.any() and neck.any())
        self.assertTrue(np.all(labels[scalp] == 1) and np.all(labels[neck] == 2))
        self.assertTrue(np.all(labels[ears] == 3))

    def test_atlas_reserves_face_and_side_bands(self):
        _, faces, masks, basis, _, _, _, source, triangles, uv, _, _ = flame.assets()
        self.assertEqual(basis.shape[-1], 300 + flame.EXPRESSION)
        self.assertEqual(len(masks["nose"]), 379)
        self.assertEqual(len(faces), len(triangles))
        np.testing.assert_array_equal(np.unique(source), np.arange(basis.shape[0]))
        u = uv[triangles, 0]
        face = (u >= .025 - 1e-6) & (u <= .60 + 1e-6)
        side = (u >= .62 - 1e-6) & (u <= .97 + 1e-6)
        repair = u >= .978 - 1e-6
        self.assertTrue(np.all(face.all(1) | side.all(1) | repair.all(1)))
        self.assertGreater(np.ptp(u[side.all(1)]), .34)

    def test_unobserved_texture_uses_only_its_semantic_donors(self):
        texels = np.zeros((32, 32, 3), np.float32)
        covered = np.zeros((32, 32), bool)
        y, x = np.array([[1, 1], [1, 22], [7, 10], [7, 26], [15, 1], [15, 25], [22, 18]]).T
        covered[y, x] = True
        seen = np.array([True, False, True, False, True, False, False])
        points = np.array([[.03, .08, -.05], [-.03, .08, -.03], [-.07, 0, -.05],
                           [.07, 0, -.05], [0, -.06, .02], [0, -.07, .02], [.07, -.01, -.10]])
        labels = np.array([1, 1, 3, 3, 2, 2, 3])
        hair = np.zeros((7, 3))
        skin = np.zeros_like(hair)
        hair[0] = [.20, .06, .02]
        skin[2], skin[4] = [.72, .34, .21], [.56, .26, .14]
        hair_w = np.array([1, 0, 0, 0, 0, 0, 0])
        skin_w = np.array([0, 0, 1, 0, 1, 0, 0])
        texels[y, x] = hair + skin
        evidence = semantic_fill(texels, covered, seen, points, labels, (hair, hair_w), (skin, skin_w))
        self.assertEqual(evidence["mirrored_lateral_texels"], 1)
        self.assertEqual(evidence["observed_hair_texels"], 1)
        np.testing.assert_allclose(texels[y[1], x[1]], hair[0], atol=1e-6)
        np.testing.assert_allclose(texels[y[3], x[3]], skin[2], atol=1e-6)
        # Neck uses observed neck skin[4]; unobserved back-of-ear uses observed ear skin[2] (no beard/neck dark bleed)
        np.testing.assert_allclose(texels[y[5], x[5]], skin[4], atol=1e-6)
        np.testing.assert_allclose(texels[y[6], x[6]], skin[2], atol=1e-6)

    def test_mirrored_ear_color_is_continuous_across_separate_uv_charts(self):
        atlas = np.zeros((24, 24, 3), np.float32)
        covered = np.zeros((24, 24), bool)
        pixels = ([2, 10, 10, 23], [2, 10, 13, 23])
        covered[pixels] = True
        points = np.array([[-.07, 0, -.05], [.07, 0, -.05],
                           [.07, .001, -.05], [.07, .001, -.05]])
        skin_colors = np.array([[.72, .34, .21], [.45, .2, .11], [0, 0, 0], [0, 0, 0]])
        atlas[pixels] = skin_colors
        colors = (skin_colors, np.array([1, 1, 0, 0]))
        semantic_fill(atlas, covered, np.array([True, True, False, False]), points, np.full(4, 3),
                      (np.zeros_like(skin_colors), np.zeros(4)), colors)
        np.testing.assert_allclose(atlas[10, 13], atlas[23, 23], atol=1e-6)
        self.assertTrue(np.all(atlas[10, 13] > skin_colors[1]) and np.all(atlas[10, 13] < skin_colors[0]))

    def test_neck_prior_removes_isolated_shadow_and_respects_semantic_boundary(self):
        atlas = np.zeros((16, 16, 3), np.float32)
        covered = np.zeros((16, 16), bool)
        covered[0, :5] = True
        points = np.array([[0, -.1, 0], [0, -.105, 0], [0, -.11, 0], [0, -.115, 0], [0, -.116, 0]])
        neck_color = [.50, .27, .16]
        hair_color = [.10, .06, .04]
        skin = np.array([neck_color, neck_color, [.01, .01, .01], [0, 0, 0], [0, 0, 0]])
        hair = np.zeros_like(skin)
        hair[4] = hair_color
        atlas[covered] = skin + hair
        membership = np.eye(4, dtype=np.float32)[[2, 2, 2, 2, 1]]
        membership[3] = [0, .5, .5, 0]
        semantic_fill(atlas, covered, np.array([True, True, True, False, True]), points, np.array([2, 2, 2, 2, 1]),
                      (hair, np.array([0, 0, 0, 0, 1])), (skin, np.array([1, 1, 1, 0, 0])),
                      memberships=membership)
        np.testing.assert_allclose(atlas[0, 2], neck_color, atol=1e-6)
        np.testing.assert_allclose(atlas[0, 3], (np.array(neck_color) + hair_color) / 2, atol=1e-6)

    def test_photo_evidence_overrides_template_hairline_only_on_anterior_head(self):
        points = np.array([[0, .067, .02], [.021, .073, .012], [0, .060, -.15]])
        labels = np.array([1, 0, 1])
        template = np.eye(5, dtype=np.float32)[labels]
        zone = front_hairline(points, labels)
        result = observed_hairline(points, template, zone, np.array([0., .40, 0.]), np.array([.40, 0., .40]))
        np.testing.assert_allclose(result, np.eye(5)[[0, 1, 1]], atol=1e-6)

    def test_posterior_hair_retains_observed_exemplar_detail_across_uv_islands(self):
        patch = np.full((96, 96, 3), 80, np.uint8)
        patch[:, 1::4] = 105
        alpha = np.zeros((96, 96), np.float32)
        alpha[12:84, 12:84] = 1
        exemplar = hair_exemplar(Image.fromarray(patch), alpha)
        self.assertIsNotNone(exemplar)
        self.assertGreater(exemplar.std(), .02)
        atlas = np.zeros((24, 24, 3), np.float32)
        covered = np.zeros((24, 24), bool)
        texels = ([1, 8, 10, 23], [1, 8, 10, 23])
        covered[texels] = True
        points = np.array([[.05, .05, -.04], [0, .05, -.15], [.002, .05, -.15], [0, .05, -.15]])
        seen = np.array([True, False, False, False])
        crop_colors = np.array([[.20, .075, .025], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
        atlas[covered] = crop_colors
        semantic_fill(atlas, covered, seen, points, np.ones(4, int), (crop_colors, seen.astype(float)),
                      (np.zeros_like(crop_colors), np.zeros(4)), exemplar=exemplar)
        np.testing.assert_allclose(atlas[1, 1], crop_colors[0], atol=1e-6)
        np.testing.assert_allclose(atlas[8, 8], atlas[23, 23], atol=1e-6)
        self.assertGreater(np.linalg.norm(atlas[8, 8] - atlas[10, 10]), .001)

    def test_pixel_uv_and_normals_provide_cuda_gradients_without_moge_relief(self):
        size = dense_surface.MAP_SIZE
        fg = np.ones((size, size), np.float32)
        crop = (0, 0, size, size)
        moge = dense_surface.Surface(dense_surface.tensor(np.zeros((9, size, size))), fg, crop,
                                     dense_surface.tensor(np.eye(3)), False)
        positions = np.array([[-.04, -.04, 0], [.04, -.04, 0], [0, .05, 0]])
        faces = np.array([[0, 1, 2]])
        cameras = {"front": {"R": np.diag([1, -1, -1]), "t": np.array([0, 0, .5]),
                             "K": flame.intrinsics(size, size, 600)}}
        y, x = torch.meshgrid(torch.linspace(0, 1, size, device="cuda"),
                              torch.linspace(0, 1, size, device="cuda"), indexing="ij")
        zero = torch.zeros_like(x)
        maps = torch.stack((x, y, zero, zero, torch.ones_like(x), torch.ones_like(x)))
        vertex_uv = np.column_stack(((positions[:, 0] * 1200 + size / 2) / size,
                                     (-positions[:, 1] * 1200 + size / 2) / size))
        indices = np.arange(3)
        objective = dense_surface.DenseObjective(
            {"front": moge}, cameras, {}, positions, faces, cpu.normals_for(positions, faces),
            indices, indices, indices, {"front": fg}, {"front": pixel_face.PixelView(maps, crop)},
            (vertex_uv, np.ones(3, bool)),
        )
        start = dense_surface.tensor(positions).requires_grad_(True)
        shift = dense_surface.tensor([.012, 0, 0])
        self.assertGreater(objective.loss(start + shift).item(), objective.loss(start).item() + .01)
        lifted = start + dense_surface.tensor([[0, 0, 0], [0, 0, 0], [0, 0, .012]])
        loss = objective.loss(lifted)
        self.assertGreater(loss.item(), objective.loss(start).item() + .005)
        loss.backward()
        self.assertTrue(start.grad.is_cuda and torch.isfinite(start.grad).all().item())
        self.assertGreater(start.grad.abs().max().item(), .001)

    def test_real_video_frames_contribute_and_corrupt_clip_falls_back(self):
        frames = render_views({"a": -58, "b": -19, "c": 19, "d": 58})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (480, 480))
            self.assertTrue(writer.isOpened())
            try:
                for image in frames.values():
                    for _ in range(15):
                        writer.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
            video = path.read_bytes()
        images = render_views()
        invalid = flame.validate(images)
        from backend.pipeline.video import fuse
        self.assertFalse(fuse(images, invalid, b"unreadable synthetic clip")["used"])
        _, files = run_reconstruction(flame, images, flame.validate(images), "video-test",
                                      lambda _: None, __import__("time").perf_counter(), video)
        manifest = json.loads(files["manifest.json"])
        self.assertEqual(manifest["fit_device"], "cuda")
        self.assertEqual(manifest["pixel3dmm_used"], pixel_face.assets() is not None)
        if manifest["pixel3dmm_used"]:
            self.assertGreater(manifest["timings_ms"]["pixel3dmm_gpu_ms"], 0)
        self.assertGreater(manifest["timings_ms"]["moge_gpu_ms"], 0)
        fusion = manifest["video_fusion"]
        self.assertTrue(fusion["used"])
        self.assertGreaterEqual(fusion["frames_used"], 2)
        self.assertEqual(fusion["contribution"], ["geometry", "nose_profile", "texture"])
        print(f"Video QA: {fusion['frames_used']}/{fusion['candidate_frames']} frames, yaw={fusion['selected_yaws_deg']}")

    def test_neutral_flame_has_seamless_uv_exact_measurement_indices_and_recovers_dorsal_hump(self):
        template, faces, masks, _, ids, corners, bary, source, _, _, anchors, _ = flame.assets()
        outputs = []
        profile_errors = []
        for sign in (-1, 1):
            target = template.copy()
            # Strong dorsal hump (+7.5mm) vs scooped bridge (-7.5mm) & alar width delta
            for index in (anchors[195], anchors[197]):
                distance = np.linalg.norm(template - template[index], axis=1)
                target[:, 2] += sign * 0.0075 * np.exp(-(distance / 0.015) ** 2)
            for index in (anchors[98], anchors[327]):
                distance = np.linalg.norm(template - template[index], axis=1)
                target[:, 0] += sign * np.sign(template[index, 0]) * 0.0045 * np.exp(-(distance / 0.012) ** 2)
            synthetic = flame.stable_flame(template, target, faces)
            landmarks, cameras = {}, {}
            for slot, degrees in (("front", 0), ("right45", -42), ("left45", 42)):
                s, c = np.sin(np.deg2rad(degrees)), np.cos(np.deg2rad(degrees))
                cam = {"R": np.array([[c, 0, -s], [0, -1, 0], [-s, 0, -c]]),
                       "t": np.array([0.0, 0.0, 0.48]), "K": flame.intrinsics(480, 480, 610),
                       "slot": slot, "convention": "opencv_world_to_camera"}
                uv, _ = flame.projection(flame.embedded(synthetic, corners, bary), cam)
                points = np.tile(np.mean(uv, axis=0), (468, 1))
                points[ids] = uv
                landmarks[slot], cameras[slot] = points, cam
            images = render_flame_views(synthetic, faces, cameras)
            bundle = flame.reconstruct(images, landmarks, cameras, {"report_refine": lambda: None})
            self.assertEqual(bundle["fit_device"], "cuda")
            self.assertEqual(bundle["pixel3dmm_used"], pixel_face.assets() is not None)
            self.assertGreater(bundle["timings_ms"]["moge_gpu_ms"], 0)
            mesh = validate_mesh(bundle)
            export_regions(bundle, mesh[0])
            # Verify exported GLB landmark_indices point to EXACT matching 3D landmark positions!
            for key, glb_idx in bundle["landmark_indices"].items():
                self.assertTrue(np.allclose(mesh[0][glb_idx], bundle["landmarks"][key], atol=1e-5),
                                f"Measurement index mismatch for {key}")
            atlas_surface(*mesh, 256)
            outputs.append(bundle)
            # The GLB is re-centered and made upright. Align using only eye and forehead points.
            bundle_source = bundle["source_vertex_ids"]
            external = np.isin(bundle_source, np.union1d(masks["eye_region"], masks["forehead"]))
            positions = mesh[0]
            reference = synthetic[bundle_source[external]]
            from_center = positions[external].mean(axis=0)
            to_center = reference.mean(axis=0)
            u, _, v = np.linalg.svd((positions[external] - from_center).T @ (reference - to_center))
            rotation = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
            aligned = (positions - from_center) @ rotation + to_center
            for yaw in (-np.pi / 2, np.pi / 2):
                s, c = np.sin(yaw), np.cos(yaw)
                profile = {"R": np.array([[c, 0, -s], [0, -1, 0], [-s, 0, -c]]),
                           "t": np.array([0.0, 0.0, 0.48]), "K": flame.intrinsics(480, 480, 610)}
                cutoff, _ = flame.projection(synthetic[[anchors[168], anchors[2]]], profile)
                rows = np.arange(int(np.ceil(cutoff[0, 1])), int(np.floor(cutoff[1, 1])) + 1)
                silhouettes = []
                for points, triangles in ((synthetic, faces), (aligned, bundle["triangles"]),
                                          (template, faces)):
                    shot = np.asarray(render_flame_views(points, triangles, {"held_out": profile})["held_out"])
                    mask = np.any(shot[rows] != [35, 48, 62], axis=-1)
                    self.assertTrue(mask.any(axis=1).all())
                    silhouettes.append(mask.argmax(axis=1) if yaw > 0 else mask[:, ::-1].argmax(axis=1))
                target, fitted, neutral = silhouettes
                profile_errors.append((np.abs(target - fitted).mean(), np.abs(target - neutral).mean()))
        self.assertEqual(outputs[0]["topology_id"], outputs[1]["topology_id"])
        results = [item["landmarks"] for item in outputs]
        # Measure dorsal bridge protrusion relative to nasion and alar width difference
        d = [row["pronasale"][2] - row["nasion"][2] for row in results]
        w = [abs(row["alar_left"][0] - row["alar_right"][0]) for row in results]
        prior = "Pixel3DMM+MoGe-2" if outputs[0]["pixel3dmm_used"] else "MoGe-2"
        print(f"FLAME+{prior} GPU A/B: bridge/tip delta={abs(d[1]-d[0])*1000:.2f} mm; alar delta={abs(w[1]-w[0])*1000:.2f} mm")
        self.assertGreater(abs(d[1] - d[0]), 0.001)
        self.assertGreater(abs(w[1] - w[0]), 0.0005)
        fitted, neutral = np.mean(profile_errors, axis=0)
        print(f"Held-out synthetic ±90° nose silhouette: fitted={fitted:.2f} px neutral={neutral:.2f} px at 480px")
        self.assertLess(fitted, min(5.5, neutral))
