import json
import unittest
from time import perf_counter

import numpy as np
from PIL import Image

from backend.adapters import cpu_multiview as cpu
from backend.adapters import flame_multiview as flame
from backend.app.worker import run_reconstruction
from backend.pipeline.rear import fit_camera
from backend.pipeline.texture import LINEAR, atlas_surface, bake_texture, project, raster_map, sample_photo
from tests.synthetic_views import render_views
from tests.test_gpu_or_highres import render_flame_views


def rear_samples(angles, variant=0):
    vertices, faces, masks, *_ = flame.assets()
    vertices = vertices.copy()
    vertices[:, 0] *= (1, .95, 1.06)[variant]
    vertices[:, 2] *= (1, 1.07, .96)[variant]
    x, y, z = vertices.T
    scalp = flame.texture_labels(vertices, masks) == 1
    hair_region = scalp & (y > -.049 + .008 * np.sin(32 * x + variant))
    albedo = np.broadcast_to([218., 162., 134.], vertices.shape).copy()
    streak = 11 * np.sin(x * 115 + z * 77 + y * 29 + variant) + 12 * np.sin(y * 54 + x * 16)
    albedo[hair_region] = np.array([[76, 46, 25], [40, 32, 27], [125, 76, 42]])[variant] + streak[hair_region, None]
    cameras = {}
    for slot, yaw in angles.items():
        degrees = np.deg2rad(yaw)
        s, c = np.sin(degrees), np.cos(degrees)
        roll = np.deg2rad((-3, 2, 5)[variant])
        sr, cr = np.sin(roll), np.cos(roll)
        r = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array([[c, 0, -s], [0, -1, 0], [-s, 0, -c]])
        cameras[slot] = {"R": r, "t": np.array([-.014 + .01 * variant, .024, .49 + .03 * variant]),
                         "K": flame.intrinsics(480, 480, 600)}
    return vertices, cameras, render_flame_views(vertices, faces, cameras, albedo=albedo)


class RearAngleTests(unittest.TestCase):
    def test_rear_calibration_accepts_off_nominal_angles_and_rejects_empty_masks(self):
        errors = []
        for variant, angles in enumerate(({"right135": -119, "left135": 148, "back": 169},
                                          {"right135": -145, "left135": 124, "back": 188},
                                          {"right135": -129, "left135": 140, "back": 177})):
            vertices, cameras, images = rear_samples(angles, variant)
            for slot, image in images.items():
                silhouette = np.any(np.asarray(image) != [35, 48, 62], axis=-1).astype(np.float32)
                fitted = fit_camera(vertices, silhouette, slot, 1.25)
                self.assertIsNotNone(fitted, (variant, slot))
                truth = cameras[slot]
                region = vertices[:, 1] > .02
                expected, _ = project(vertices[region], truth["K"], truth["R"], truth["t"])
                actual, _ = project(vertices[region], fitted["K"], fitted["R"], fitted["t"])
                errors.append(float(np.median(np.linalg.norm(expected - actual, axis=1))))
        self.assertIsNone(fit_camera(vertices, np.zeros((480, 480), dtype=np.float32), "back", 1.25))
        print(f"Rear synthetic camera registration: median {np.median(errors):.2f} px, max {max(errors):.2f} px (9 photos)")
        self.assertLess(max(errors), 18)

    def test_rear_photos_bake_observed_scalp_without_changing_the_nose_fit(self):
        _, _, rear = rear_samples({"right135": -125, "left135": 145, "back": 175})
        manifests = []
        for i, views in enumerate((None, rear)):
            images = render_views({"front": 7, "right45": -35, "left45": 49})
            _, files = run_reconstruction(flame, images, flame.validate(images), f"rear-qa-{i}",
                                          lambda _: None, perf_counter(), rear=views)
            manifests.append(json.loads(files["manifest.json"]))
        before, after = manifests
        base = before["coverage"]["rear_scalp_observed_fraction"]
        updated = after["coverage"]["rear_scalp_observed_fraction"]
        print(f"Observed rear scalp: {base:.1%} to {updated:.1%}; "
              f"rear texels: {[(slot, after['coverage']['view_texels'].get(slot)) for slot in rear]}")
        self.assertTrue(all(after["coverage"]["view_texels"].get(slot, 0) > 0 for slot in rear), after["quality_warnings"])
        self.assertGreater(updated, base + .25)
        self.assertEqual(after["fit_device"], "cuda")
        np.testing.assert_allclose(after["landmarks"]["pronasale"], before["landmarks"]["pronasale"], atol=.0002)

    def test_blank_rear_image_has_no_foreground(self):
        image = Image.new("RGB", (480, 480), (35, 48, 62))
        alpha, *_ = flame.head_semantics(np.asarray(image))
        self.assertFalse(alpha.any())

    def test_observed_hair_is_closer_to_an_unseen_rear_view(self):
        angles = {"front": 7, "right45": -36, "left45": 51, "right135": -129, "back": 178, "held_out": -157}
        vertices, cameras, images = rear_samples(angles, variant=2)
        _, faces, masks, _, _, _, _, source, triangles, uv, *_ = flame.assets()
        vertex_labels = flame.texture_labels(vertices, masks)[source]
        mesh = vertices[source], triangles, uv, cpu.normals_for(vertices, faces)[source]
        alphas, semantics, poses = {}, {}, {}
        for slot, image in images.items():
            rgb = np.asarray(image)
            foreground = np.any(rgb != [35, 48, 62], axis=-1).astype(np.float32)
            hair = foreground * (rgb[..., 0] < 113)
            skin = foreground - hair
            alphas[slot], semantics[slot] = foreground, (hair, skin, skin)
            poses[slot] = {**cameras[slot], "slot": slot, "convention": "opencv_world_to_camera"}
        size = 256
        covered, points, normals = atlas_surface(*mesh, size)
        _, corners, bary = raster_map(triangles.astype("<u4").tobytes(), uv.astype("<f4").tobytes(), size, False)
        labels = vertex_labels[corners[np.arange(len(bary)), bary.argmax(axis=1)]]
        reference, weight, rgb = sample_photo(images["held_out"], poses["held_out"], *mesh[:2], points, normals,
                                              alphas["held_out"], 1, labels=labels, scalp_alpha=semantics["held_out"][0])
        measured = (labels[reference] == 1) & (normals[reference, 2] < -.35) & (weight > .08)
        self.assertGreater(measured.sum(), 200)
        errors = []
        for slot in ("right135", "back"):
            pose = fit_camera(mesh[0], alphas[slot], slot, 1.25)
            self.assertIsNotNone(pose, slot)
            poses[slot] = pose
        for included in (("front", "right45", "left45"), ("front", "right45", "left45", "right135", "back")):
            views = [poses[slot] for slot in included]
            atlas, _ = bake_texture(mesh, {slot: images[slot] for slot in included}, views, masks=alphas,
                                    size=size, vertex_labels=vertex_labels,
                                    semantics={slot: semantics[slot] for slot in included})
            painted = LINEAR[np.asarray(atlas)[covered]][reference[measured]]
            errors.append(float(np.abs(painted - rgb[measured]).mean()))
        print(f"Held-out -157° rear hair linear RGB MAE: {errors[0]:.4f} to {errors[1]:.4f}")
        self.assertLess(errors[1], .80 * errors[0])
