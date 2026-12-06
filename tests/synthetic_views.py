"""Render invented test portraits from the public template, with no photo inputs."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from backend.adapters import cpu_multiview as cpu
from backend.pipeline.texture import triangle_pixels


VIEWS = {"front": 0, "right45": -39, "left45": 39}
EYES = ([33, 160, 159, 158, 133, 153, 145, 144], [362, 385, 386, 387, 263, 373, 374, 380])
BROWS = ([70, 63, 105, 66, 107], [336, 296, 334, 293, 300])
LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
LIP_LINE = [61, 78, 95, 88, 178, 14, 402, 318, 324, 308, 291]


def render_views(views_to_render=None):
    points, source, faces, uv = cpu.canonical_mesh()
    boundary = cpu.boundary_order(source[faces])
    source, faces, _ = cpu.head_shell(points, source, faces, uv, boundary)
    points = cpu.head_vertices(points, boundary)
    faces = source[faces]
    normals = cpu.normals_for(points, faces)
    size = 480
    k = np.array([[600, 0, 239.5], [0, 600, 239.5], [0, 0, 1.]])
    light = np.clip(normals @ np.array([-0.28, 0.38, 0.89]), 0, 1)
    colors = (0.71 + 0.37 * light[:, None]) * [219, 159, 127]
    views = {}
    for slot, degrees in (views_to_render or VIEWS).items():
        s, c = np.sin(np.deg2rad(degrees)), np.cos(np.deg2rad(degrees))
        r = np.array([[c, 0, -s], [0, -1, 0], [-s, 0, -c]])
        t = np.array([0, 0.008, 0.43])
        mapped = points @ r.T + t
        projected = mapped @ k.T
        xy = projected[:, :2] / mapped[:, 2:3]
        zbuffer = np.full((size, size), np.inf)
        image = np.empty((size, size, 3), dtype=np.float64)
        image[:] = [128, 148, 161]
        for indices in faces:
            patch = triangle_pixels(xy[indices], size, size)
            if patch is None:
                continue
            y, x, bary = patch
            depth = 1 / (bary @ (1 / mapped[indices, 2]))
            keep = depth < zbuffer[y, x]
            y, x, bary, depth = y[keep], x[keep], bary[keep], depth[keep]
            zbuffer[y, x] = depth
            image[y, x] = bary @ colors[indices]
        portrait = Image.fromarray(image.clip(0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(portrait)
        facing = (normals * (-r.T @ t - points)).sum(1)
        for eye, brow in zip(EYES, BROWS):
            if np.mean(facing[eye]) < 0.01:
                continue
            draw.polygon([tuple(point) for point in xy[eye]], fill=(232, 222, 214), outline=(68, 42, 39), width=2)
            ix, iy = xy[eye].mean(0)
            draw.ellipse([ix - 7, iy - 7, ix + 7, iy + 7], fill=(73, 86, 76), outline=(35, 24, 24), width=2)
            draw.ellipse([ix - 3, iy - 3, ix + 3, iy + 3], fill=(25, 22, 20))
            draw.line([tuple(point) for point in xy[brow]], fill=(77, 49, 42), width=7, joint="curve")
        draw.polygon([tuple(point) for point in xy[LIPS]], fill=(158, 80, 77))
        draw.line([tuple(point) for point in xy[LIP_LINE]], fill=(82, 36, 38), width=2)
        views[slot] = portrait
    return views


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / ".venv"
    folder.mkdir(exist_ok=True)
    for slot, image in render_views().items():
        image.save(folder / f"qa-render-{slot}.png")
