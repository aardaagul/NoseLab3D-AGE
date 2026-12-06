import unittest

import numpy as np
from PIL import Image

from backend.adapters import cpu_multiview as cpu
from backend.app.worker import AdapterError
from backend.pipeline.meshqa import export_regions, validate_mesh
from backend.pipeline.texture import bake_texture
from tests.synthetic_views import render_views


class CpuAdapterTests(unittest.TestCase):
    def test_official_weights_and_blank_face_rejection(self):
        self.assertEqual(cpu.check_ready(), "cpu")
        with self.assertRaisesRegex(AdapterError, "face_not_found"):
            cpu.validate({"front": Image.new("RGB", (192, 192), (180, 180, 180))})

    def test_detector_fits_and_textures_rendered_synthetic_portraits(self):
        images = render_views()
        detected = cpu.validate(images)
        self.assertEqual(set(detected["cameras"]), set(images))
        bundle = cpu.reconstruct(images, detected["landmarks"], detected["cameras"], {"report_refine": lambda: None})
        mesh = validate_mesh(bundle)
        _, coverage = bake_texture(mesh, images, bundle["camera_poses"], masks=detected["masks"], size=128)
        self.assertTrue(all(value > 0 for value in coverage["view_texels"].values()))
        swapped = {**images, "right45": images["left45"], "left45": images["right45"]}
        self.assertTrue(any("ters" in warning for warning in cpu.validate(swapped)["warnings"]))

    def test_three_calibrated_views_personalize_geometry_and_bake_texture(self):
        template, _, _, _ = cpu.canonical_mesh()
        target = template.copy()
        distance = np.linalg.norm(template - template[1], axis=1)
        target[:, 2] += 0.008 * np.exp(-(distance / 0.016) ** 2)
        k = np.array([[450, 0, 255.5], [0, 450, 255.5], [0, 0, 1]])
        observations, cameras, images = {}, {}, {}
        for slot, degrees, color in (("front", 0, (204, 150, 105)), ("left45", 45, (200, 145, 106)),
                                      ("right45", -45, (195, 150, 112))):
            angle = np.deg2rad(degrees)
            s, c = np.sin(angle), np.cos(angle)
            r = np.array([[c, 0, -s], [0, -1, 0], [-s, 0, -c]])
            projected = (target @ r.T + [0, 0, 0.36]) @ k.T
            pixels = projected[:, :2] / projected[:, 2:3]
            observations[slot] = pixels
            cameras[slot] = cpu.fit_camera(template, pixels, k, slot)
            images[slot] = Image.new("RGB", (512, 512), color)
        stages = []
        bundle = cpu.reconstruct(images, observations, cameras, {"report_refine": lambda: stages.append("refine")})
        mesh = validate_mesh(bundle)
        regions = export_regions(bundle, mesh[0])
        nose = bundle["landmarks"]["nose_tip"]
        self.assertGreater(nose[2] - template[1, 2], 0.002)
        self.assertLess(abs(nose[2] - target[1, 2]), abs(template[1, 2] - target[1, 2]))
        self.assertEqual(stages, ["refine"])
        self.assertEqual(len(regions["regions"]), 6)
        atlas, coverage = bake_texture(mesh, images, bundle["camera_poses"], size=128)
        self.assertEqual(atlas.size, (128, 128))
        self.assertTrue(all(value > 0 for value in coverage["view_texels"].values()))
