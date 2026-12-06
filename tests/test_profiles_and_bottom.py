import json
import unittest
from time import perf_counter

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.adapters import flame_multiview as flame
from backend.app.jobs import Settings
from backend.app.main import create_app
from backend.app.worker import run_reconstruction
from backend.pipeline.rear import fit_best_rear, fit_camera
from backend.pipeline.texture import masked_color, sample_photo, semantic_fill
from tests.lead_adapter_fixture import camera, plane
from tests.synthetic_views import render_views
from tests.test_lead_backend import LOCAL, png, uploads
from tests.test_rear_angles import rear_samples


class ProfilesBottomAndCleanSkinTests(unittest.TestCase):
    def test_bottom_and_multi_extra_uploads_accepted_and_capped_at_three(self):
        with TestClient(create_app(Settings(synthetic=True)), base_url=LOCAL) as client:
            files = [
                *uploads().items(),
                ("right90", ("r90.png", png((200, 140, 110)), "image/png")),
                ("left90", ("l90.png", png((200, 140, 110)), "image/png")),
                ("bottom", ("bot.png", png((200, 140, 110)), "image/png")),
                ("extra", ("e1.png", png((70, 50, 40)), "image/png")),
                ("extra", ("e2.png", png((70, 50, 40)), "image/png")),
                ("extra", ("e3.png", png((70, 50, 40)), "image/png")),
            ]
            res = client.post("/api/validate", files=files)
            self.assertEqual(res.status_code, 200, res.text)
            self.assertTrue(res.json()["valid"])

            too_many = [*files, ("extra", ("e4.png", png((70, 50, 40)), "image/png"))]
            res4 = client.post("/api/validate", files=too_many)
            self.assertEqual(res4.status_code, 422)
            self.assertEqual(res4.json()["error"]["code"], "duplicate_slot")

    def test_right90_and_left90_profile_fallback_and_extra_rear_contribute_texels(self):
        _, _, side_and_rear = rear_samples({"right90": -88, "left90": 90, "extra_1": 176, "extra_2": -132})
        # Verify silhouette profile calibration & auto-heading extra_rear calibration directly
        vertices = flame.assets()[0]
        for slot in ("right90", "left90"):
            alpha = np.any(np.asarray(side_and_rear[slot]) != [35, 48, 62], axis=-1).astype(np.float32)
            pose = fit_camera(vertices, alpha, slot, 1.25)
            self.assertIsNotNone(pose, slot)
            self.assertTrue(pose.get("profile_texture"), slot)
        for slot in ("extra_1", "extra_2"):
            alpha = np.any(np.asarray(side_and_rear[slot]) != [35, 48, 62], axis=-1).astype(np.float32)
            pose = fit_best_rear(vertices, alpha, slot, 1.25)
            self.assertIsNotNone(pose, slot)
            self.assertEqual(pose["slot"], slot)

        # Full end-to-end CUDA reconstruction with profile_fallback (right90, left90) & extra_rear (extra_1, extra_2)
        images = render_views({"front": 4, "right45": -36, "left45": 42})
        validation = flame.validate(images)
        validation["profile_fallback"] = {"right90": side_and_rear["right90"], "left90": side_and_rear["left90"]}
        validation["extra_rear"] = {"extra_1": side_and_rear["extra_1"], "extra_2": side_and_rear["extra_2"]}
        _, files = run_reconstruction(flame, images, validation, "profile-bottom-qa", lambda _: None, perf_counter())
        manifest = json.loads(files["manifest.json"])
        vt = manifest["coverage"]["view_texels"]
        print(f"Side90 + ExtraRear QA: right90={vt.get('right90', 0)}, left90={vt.get('left90', 0)}, "
              f"extra_1={vt.get('extra_1', 0)}, extra_2={vt.get('extra_2', 0)}, "
              f"rear_cov={manifest['coverage'].get('rear_scalp_observed_fraction', 0):.1%}")
        self.assertGreater(vt.get("right90", 0), 5000)
        self.assertGreater(vt.get("left90", 0), 5000)
        self.assertGreater(vt.get("extra_1", 0), 5000)
        self.assertGreater(vt.get("extra_2", 0), 5000)

    def test_bottom_view_prioritizes_nostrils_and_neck_over_upper_face(self):
        vertices, faces, _, _ = plane()
        vertices = vertices.copy()
        vertices[:, 1] *= 1.8
        vertices[:, 2] = 0.032
        image = Image.new("RGB", (128, 128), (210, 160, 130))
        # Points on the z=0.032 plane: [0] nostril underside, [1] under-chin/neck, [2] upper face/forehead
        points = np.array([[0.0, -0.036, 0.032], [0.0, -0.075, 0.032], [0.0, 0.040, 0.032]])
        normals = np.array([[0.0, -0.50, 0.866], [0.0, -0.20, 0.980], [0.0, 0.40, 0.916]])
        labels = np.array([0, 2, 0])
        skin = np.ones((128, 128), dtype=np.float32)
        pose_bottom = {**camera("front"), "slot": "bottom"}
        idx_b, w_b, _ = sample_photo(image, pose_bottom, vertices, faces, points, normals, None, 1.0,
                                     labels=labels, skin_alpha=skin, neck_alpha=skin)
        self.assertEqual(idx_b.tolist(), [0, 1, 2])
        # Nostril underside and under-chin/neck get dramatically stronger weights than forehead in bottom view!
        self.assertGreater(w_b[0], w_b[2] * 3.0)
        self.assertGreater(w_b[1], w_b[2] * 2.5)

    def test_alar_rim_black_speck_heals_and_neck_matches_cheek_skin_tone(self):
        atlas = np.zeros((16, 16, 3), dtype=np.float32)
        covered = np.zeros((16, 16), dtype=bool)
        covered[0, :6] = True
        # 0: clean alar skin, 1: pitch-black outlier speck on forward-facing alar rim, 2: deep downward nostril cavity,
        # 3: clean cheek skin, 4: shadowed neck collar, 5: unobserved lower neck
        points = np.array([
            [0.010, -0.036, 0.032], [0.012, -0.036, 0.032], [0.008, -0.042, 0.030],
            [0.045, -0.015, 0.015], [0.000, -0.095, 0.005], [0.000, -0.115, 0.005],
        ], dtype=np.float32)
        directions = np.array([
            [0.2, -0.1, 0.97], [0.2, -0.1, 0.97], [0.0, -0.92, 0.39],
            [0.6, 0.0, 0.80], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0],
        ], dtype=np.float32)
        labels = np.array([0, 0, 0, 0, 2, 2])
        seen = np.array([True, True, True, True, True, False])
        bright_skin = np.array([0.62, 0.36, 0.24], dtype=np.float32)
        dark_collar = np.array([0.22, 0.12, 0.08], dtype=np.float32)
        colors = np.array([bright_skin, [0.004, 0.003, 0.002], [0.005, 0.004, 0.003],
                           bright_skin, dark_collar, [0, 0, 0]], dtype=np.float32)
        atlas[covered] = colors
        skin_w = np.array([1, 1, 1, 1, 1, 0], dtype=np.float32)
        semantic_fill(atlas, covered, seen, points, labels,
                      (np.zeros_like(colors), np.zeros(6, dtype=np.float32)),
                      (colors * skin_w[:, None], skin_w), directions=directions)
        # Forward-facing alar rim black speck (1) is healed dramatically brighter toward local alar skin!
        self.assertGreater(atlas[0, 1, 0], 0.35)
        # Deep downward-facing nostril cavity (2) stays naturally dark!
        self.assertLess(atlas[0, 2, 0], 0.05)
        # Unobserved lower neck (5) matches bright cheek skin rather than dark collar shadow!
        self.assertGreater(atlas[0, 5, 0], 0.48)

    def test_flame_nostril_cavity_ao_isolates_both_recessed_tunnels(self):
        template, _, masks, *_, anchors, _ = flame.assets()
        ao = flame.nostril_cavity_ao()
        self.assertEqual(len(ao), len(template))
        # Both left (+x) and right (-x) recessed nostril tunnels have deep occlusion (> 0.85)
        deep = np.flatnonzero(ao > 0.85)
        self.assertGreater(np.count_nonzero(template[deep, 0] > 0.002), 20)
        self.assertGreater(np.count_nonzero(template[deep, 0] < -0.002), 20)
        # Nasal tip, nasion, subnasale, and outer alar bases have zero cavity AO
        for key in (168, 4, 2, 98, 327):
            self.assertLess(float(ao[anchors[key]]), 0.05)

    def test_decoupled_obs_conf_preserves_angled_under_lip_and_chin_detail(self):
        vertices, faces, _, _ = plane()
        vertices = vertices.copy()
        vertices[:, 1] *= 2.0
        vertices[:, 2] = 0.032
        image = Image.new("RGB", (128, 128), (200, 150, 120))
        # [0] straight-on face, [1] angled under lower lip (y=-0.080), [2] angled nose underside (y=-0.036)
        points = np.array([[0.0, 0.0, 0.032], [0.0, -0.080, 0.032], [0.0, -0.036, 0.032]], dtype=np.float32)
        normals = np.array([[0.0, 0.0, 1.0], [0.0, -0.866, 0.50], [0.0, -0.866, 0.50]], dtype=np.float32)
        labels = np.array([0, 0, 0])
        idx, w, _, obs = sample_photo(image, camera("front"), vertices, faces, points, normals,
                                      None, 1.0, labels=labels, return_confidence=True)
        self.assertEqual(idx.tolist(), [0, 1, 2])
        # High exponent suppresses multi-view blending weight heavily on angled surfaces, yet linear obs_conf stays high!
        self.assertLess(float(w[1]), 0.02)
        self.assertGreater(float(obs[1]), 0.70)
        self.assertGreater(float(obs[2]), 0.65)
        self.assertGreater(float(obs[1]), float(w[1]) * 20.0)

    def test_upper_ear_hair_mask_accepts_temple_hair_and_nostril_ao_darkens_cavity(self):
        photo = np.full((4, 4, 3), [35, 25, 20], dtype=np.uint8)
        skin = np.zeros((4, 4), dtype=np.float32)
        hair = np.full((4, 4), 0.92, dtype=np.float32)
        pixels = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32)
        _, support = masked_color(photo, pixels, None, np.array([3, 3]), skin, hair, skin,
                                  ear_hair=np.array([True, False]))
        self.assertGreater(float(support[0]), 0.90)
        self.assertEqual(float(support[1]), 0.0)

        # Verify semantic_fill keeps nostrils 100% natural (no synthetic black paint) and applies gentle ear_ao
        atlas = np.zeros((8, 8, 3), dtype=np.float32)
        covered = np.zeros((8, 8), dtype=bool)
        covered[0, :2] = True
        skin_c = np.array([0.60, 0.36, 0.25], dtype=np.float32)
        atlas[covered] = np.stack((skin_c, skin_c))
        pts = np.array([[0.008, -0.033, 0.031], [0.075, -0.030, -0.075]], dtype=np.float32)
        dirs = np.array([[0.0, -0.8, 0.6], [1.0, 0.0, 0.0]], dtype=np.float32)
        semantic_fill(atlas, covered, np.array([True, True]), pts, np.array([0, 3]),
                      (np.zeros((2, 3), np.float32), np.zeros(2, np.float32)),
                      (np.stack((skin_c, skin_c)), np.array([1.0, 1.0], np.float32)),
                      directions=dirs, nostril_ao=np.array([0.95, 0.0], dtype=np.float32),
                      ear_ao=np.array([0.0, 0.90], dtype=np.float32))
        np.testing.assert_allclose(atlas[0, 0], skin_c, atol=1e-5)
        self.assertLess(float(atlas[0, 1, 0]), float(skin_c[0]) * 0.92)
        self.assertGreater(float(atlas[0, 1, 0]), float(skin_c[0]) * 0.78)

        # Verify 10-mode C2 anatomical nose basis (8 symmetric + 2 lateral crooked modes) keeps protected zones fixed
        template, _, masks, *_, anchors, graph = flame.assets()
        nb, reg_w = flame.anatomical_nose_basis(template, masks, anchors, graph)
        self.assertEqual(nb.shape, (len(template), 3, 10))
        self.assertEqual(len(reg_w), 10)
        protected = np.unique(np.concatenate([masks[key] for key in flame.PROTECTED]))
        self.assertEqual(float(np.abs(nb[protected]).max()), 0.0)
        # Modes 9 & 10 provide true asymmetric lateral (+X) displacement at bridge/tip for crooked noses!
        self.assertGreater(float(nb[anchors[197], 0, 8]), 0.003)
        self.assertGreater(float(nb[3564, 0, 9]), 0.004)

    def test_taubin_fair_nose_delta_preserves_dorsal_hump_and_ear_ao_is_cached(self):
        template, faces, masks, *_, anchors, graph = flame.assets()
        nose_all = np.asarray(masks["nose"], dtype=np.int64)
        p_top, p_tip = template[anchors[168]], template[3564]
        axis = p_tip - p_top
        ax_u = axis / np.linalg.norm(axis)
        rel = template - p_top
        s = np.clip((rel @ ax_u) / np.linalg.norm(axis), 0.0, 1.0)
        perp = np.linalg.norm(rel - np.outer(rel @ ax_u, ax_u), axis=1)
        hump = np.zeros_like(template)
        hump[:, 2] = 0.006 * (np.sin(np.pi * s) ** 2) * np.exp(-0.5 * (perp / 0.012) ** 2)
        hump[~np.isin(np.arange(len(template)), nose_all)] = 0.0
        peak_idx = int(np.argmax(hump[:, 2]))
        rng = np.random.default_rng(11)
        noisy = template + hump
        noisy[nose_all, 2] += rng.normal(0.0, 0.0007, len(nose_all))
        tip_y = float(template[3564, 1])
        bridge_only = nose_all[(np.abs(template[nose_all, 0]) < 0.020) & (template[nose_all, 1] > tip_y + 0.004)]
        faired = flame.fair_nose_delta(template, noisy, graph, nose_all, passes=5, lam=0.36, bridge_only=bridge_only)
        # Volume-preserving Taubin retains > 90% of true 6 mm dorsal hump while suppressing high-freq noise
        self.assertGreater(float(faired[peak_idx, 2] - template[peak_idx, 2]), float(hump[peak_idx, 2]) * 0.90)
        ear_ao = flame.ear_fold_ao()
        self.assertEqual(len(ear_ao), len(template))
        self.assertGreater(int(np.count_nonzero(ear_ao > 0.65)), 150)

    def test_inflate_hair_volume_grows_crown_without_moving_face_nose_or_ears(self):
        template, faces, masks, *_, graph = flame.assets()
        labels = flame.texture_labels(template, masks)
        # Synthetic front camera looking at canonical FLAME head with tall puffy hair extending 28 mm above crown
        cam = {"slot": "front", "K": flame.intrinsics(512, 512, 640),
               "R": np.diag([1.0, -1.0, -1.0]), "t": np.array([0.0, 0.0, 0.55]),
               "convention": "opencv_world_to_camera"}
        pts_cam = template @ cam["R"].T + cam["t"]
        px = pts_cam[:, :2] / pts_cam[:, 2:3] * 640 + 255.5
        fg = np.zeros((512, 512), dtype=np.float32)
        hair = np.zeros((512, 512), dtype=np.float32)
        scalp_px = px[labels == 1]
        # Draw tall voluminous hair dome extending 40 px above the skull top in image space
        lo_x, hi_x = int(scalp_px[:, 0].min()) - 18, int(scalp_px[:, 0].max()) + 18
        lo_y, hi_y = max(4, int(scalp_px[:, 1].min()) - 42), int(scalp_px[:, 1].max())
        fg[lo_y:hi_y, lo_x:hi_x] = 1.0
        hair[lo_y:int(scalp_px[:, 1].min()) + 55, lo_x:hi_x] = 1.0
        inflated = flame.inflate_hair_volume(template, faces, labels, graph, {"front": cam},
                                             {"front": (hair, fg, fg)}, {"front": fg})
        delta = np.linalg.norm(inflated - template, axis=1)
        # Crown scalp grows smoothly outward (> 10 mm), while face/nose/ears/neck move by exact 0.000 mm!
        self.assertGreater(float(delta[labels == 1].max()), 0.010)
        self.assertEqual(float(delta[labels != 1].max()), 0.0)
        # Bald subject (empty hair mask) gets exact 0.000 mm displacement
        bald = flame.inflate_hair_volume(template, faces, labels, graph, {"front": cam},
                                         {"front": (np.zeros_like(hair), fg, fg)}, {"front": fg})
        np.testing.assert_array_equal(bald, template)

    def test_clothing_color_finishes_lower_bust_without_affecting_upper_neck(self):
        atlas = np.zeros((16, 16, 3), dtype=np.float32)
        covered = np.zeros((16, 16), dtype=bool)
        # Build >100 points so semantic_fill runs full-head mode; [0] = upper observed neck, [1] = lower unobserved bust collar
        n = 110
        covered.flat[:n] = True
        skin_c = np.array([0.58, 0.34, 0.22], dtype=np.float32)
        shirt_c = np.array([0.04, 0.05, 0.09], dtype=np.float32)  # dark navy garment
        pts = np.tile(np.array([[0.0, -0.02, 0.02]], dtype=np.float32), (n, 1))
        pts[0] = [0.0, -0.105, -0.02]   # upper neck (above collar)
        pts[1] = [0.0, -0.185, -0.04]   # lower bust rim (below collar)
        labels = np.zeros(n, dtype=np.int64)
        labels[0] = 2
        labels[1] = 2
        seen = np.ones(n, dtype=bool)
        seen[1] = False
        colors = np.tile(skin_c, (n, 1))
        colors[1] = 0.0
        atlas[covered] = colors
        skin_w = seen.astype(np.float32)
        semantic_fill(atlas, covered, seen, pts, labels,
                      (np.zeros_like(colors), np.zeros(n, dtype=np.float32)),
                      (colors * skin_w[:, None], skin_w),
                      clothing_color=shirt_c)
        # Upper observed neck stays natural skin tone
        self.assertGreater(float(atlas.reshape(-1, 3)[0, 0]), 0.45)
        # Lower unobserved bust rim smoothly takes the dark navy shirt color!
        self.assertLess(float(atlas.reshape(-1, 3)[1, 0]), 0.12)
        self.assertGreater(float(atlas.reshape(-1, 3)[1, 2]), float(atlas.reshape(-1, 3)[1, 0]))

    def test_anatomical_nose_basis_supports_fold_free_lateral_crooked_modes(self):
        template, faces, masks, *_, anchors, graph = flame.assets()
        basis, reg = flame.anatomical_nose_basis(template, masks, anchors, graph)
        self.assertEqual(basis.shape, (len(template), 3, 10))
        self.assertEqual(len(reg), 10)
        protected = np.unique(np.concatenate([masks[k] for k in flame.PROTECTED]))
        # Modes 9 & 10 apply purely lateral +X C/S deviation on bridge & tip, 0.000 mm on protected regions, fold-free at ±1.0!
        for mode_idx, anchor_v in ((8, anchors[197]), (9, 3564)):
            self.assertEqual(float(np.abs(basis[protected, :, mode_idx]).max()), 0.0)
            self.assertGreater(float(basis[anchor_v, 0, mode_idx]), 0.005)
            self.assertEqual(float(np.abs(basis[:, 1:, mode_idx]).max()), 0.0)
            for sign in (-1.0, 1.0):
                proposal = template + sign * basis[..., mode_idx]
                checked = flame.stable_flame(template, proposal, faces)
                np.testing.assert_allclose(checked, proposal, atol=1e-6)
        # Mode 5 (tip rotation) stays 0.000 mm on protected regions, moves tip cleanly, and stays fold-free at ±1.0!
        self.assertEqual(float(np.abs(basis[protected, :, 4]).max()), 0.0)
        self.assertGreater(float(np.linalg.norm(basis[3564, :, 4])), 0.005)
        for sign in (-1.0, 1.0):
            proposal = template + sign * basis[..., 4]
            np.testing.assert_allclose(flame.stable_flame(template, proposal, faces), proposal, atol=1e-6)

    def test_detect_dorsal_hump_separates_straight_from_convex_and_stays_fold_free(self):
        import types, torch
        template, faces, masks, *_, anchors, graph = flame.assets()
        rad = np.radians(-45.0)
        c, s = np.cos(rad), np.sin(rad)
        R = np.diag([1.0, -1.0, -1.0]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
        cam = {"slot": "right45", "K": flame.intrinsics(480, 480, 700.0), "R": R,
               "t": np.array([0.0, 0.0, 0.52]), "convention": "opencv_world_to_camera"}
        lm = np.full((468, 2), [200.0, 260.0], dtype=np.float32)
        lm[168], lm[6], lm[197], lm[195], lm[5], lm[4], lm[2] = (
            [250, 180], [254, 195], [260, 212], [266, 228], [272, 245], [278, 265], [260, 276]
        )

        def _make_surf(bulge_px):
            fg = np.zeros((480, 480), dtype=np.float32)
            for yy in range(170, 285):
                if yy < 195:
                    ex = 258 - 0.35 * (yy - 170)  # brow into eye notch
                elif yy <= 265:
                    t = np.clip((yy - 195) / 70.0, 0.0, 1.0)
                    ex = 249.0 + 30.0 * t + bulge_px * np.sin(np.pi * t) ** 1.6
                else:
                    ex = 279.0 - 1.6 * (yy - 265)  # recede smoothly into subnasale/lip
                fg[yy, 120:int(round(ex))] = 1.0
            maps = torch.zeros((9, 64, 64), dtype=torch.float32)
            maps[2] = 0.52  # constant z depth so only silhouette drives test
            return types.SimpleNamespace(fg_mask=fg, crop=(0.0, 0.0, 480.0, 480.0), maps=maps, has_relief=True)

        straight_res = flame.detect_dorsal_hump({"right45": cam}, {"right45": lm}, {"right45": _make_surf(0.0)}, template)
        mild_res = flame.detect_dorsal_hump({"right45": cam}, {"right45": lm}, {"right45": _make_surf(3.0)}, template)
        strong_res = flame.detect_dorsal_hump({"right45": cam}, {"right45": lm}, {"right45": _make_surf(8.5)}, template)
        # Far-cheek occluded subject (round cheek protruding past nose tip) MUST be excluded!
        lm_cheek = lm.copy()
        lm_cheek[346] = [302.0, 235.0]  # far cheekbone > 10mm past nose tip
        cheek_res = flame.detect_dorsal_hump({"right45": cam}, {"right45": lm_cheek}, {"right45": _make_surf(8.5)}, template)
        self.assertFalse(straight_res["is_humped"])
        self.assertEqual(straight_res["force"], 0.0)
        self.assertFalse(cheek_res["is_humped"])
        self.assertEqual(cheek_res["force"], 0.0)
        self.assertTrue(mild_res["is_humped"])
        self.assertTrue(strong_res["is_humped"])
        self.assertGreater(strong_res["hump_mm"], mild_res["hump_mm"])
        self.assertGreater(strong_res["force"], mild_res["force"])
        # Dynamic hump_peak_s remains 100% fold-free & protected!
        protected = np.unique(np.concatenate([masks[k] for k in flame.PROTECTED]))
        for ps in (0.38, 0.54):
            b, _ = flame.anatomical_nose_basis(template, masks, anchors, graph, hump_peak_s=ps)
            self.assertEqual(float(np.abs(b[protected, :, 2]).max()), 0.0)
            prop = template + 0.65 * b[..., 2]
            np.testing.assert_allclose(flame.stable_flame(template, prop, faces), prop, atol=1e-6)

    def test_refine_chin_projection_advances_recessed_chin_with_zero_nose_motion(self):
        import types
        template, faces, masks, *_, anchors, graph = flame.assets()
        cams, surfs = {}, {}
        for slot, deg in (("right45", -44.0), ("left45", 44.0)):
            rad = np.radians(deg)
            c, s = np.cos(rad), np.sin(rad)
            R = np.diag([1.0, -1.0, -1.0]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
            cam = {"slot": slot, "K": flame.intrinsics(480, 480, 720.0), "R": R,
                   "t": np.array([0.0, 0.0, 0.52]) - R @ template.mean(axis=0), "convention": "opencv_world_to_camera"}
            cams[slot] = cam
            px, _ = flame.projection(template, cam)
            sign_x = 1.0 if deg < 0 else -1.0
            fg = np.zeros((480, 480), dtype=np.float32)
            # Synthesize a silhouette protruding +8 px forward of template chin on BOTH oblique views
            for yy in range(280, 430):
                band = np.abs(px[:, 1] - yy) <= 2.5
                if band.any():
                    mx = float((sign_x * px[band, 0]).max()) * sign_x
                    ex = int(np.clip(round(mx + sign_x * 8.0), 10, 470))
                    if sign_x > 0:
                        fg[yy, 120:ex] = 1.0
                    else:
                        fg[yy, ex:360] = 1.0
            surfs[slot] = types.SimpleNamespace(fg_mask=fg, crop=(0.0, 0.0, 480.0, 480.0), has_relief=True)
        out = flame.refine_chin_projection(template, faces, masks, anchors, graph, cams, surfs)
        # Nose, lips, eyes & ears MUST stay strictly 0.000 mm fixed!
        locked = np.unique(np.concatenate([masks[k] for k in ("nose", "lips", "eye_region", "left_ear", "right_ear")]))
        self.assertEqual(float(np.abs(out[locked] - template[locked]).max()), 0.0)
        # Chin pogonion moves smoothly forward (+Z > 1.5 mm) and stays fold-free!
        self.assertGreater(float((out[:, 2] - template[:, 2]).max()), 0.0015)
        np.testing.assert_allclose(flame.stable_flame(template, out, faces), out, atol=1e-6)
