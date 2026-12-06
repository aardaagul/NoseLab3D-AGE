"""Generated geometry used only by integration tests that inject this adapter."""
import math
import os
import time

import numpy as np

from backend.app.worker import AdapterError
from backend.pipeline.meshqa import TOOLS, topology_id


def camera(slot, angle=0):
    angle = math.radians(angle)
    s, c = math.sin(angle), math.cos(angle)
    return {
        "slot": slot, "K": [[144, 0, 63.5], [0, 144, 63.5], [0, 0, 1]],
        "R": [[c, 0, -s], [0, -1, 0], [-s, 0, -c]], "t": [0, 0, 0.4],
        "convention": "opencv_world_to_camera",
    }


def check_ready():
    return "cpu"


def missing_weights():
    raise FileNotFoundError("private-path-marker")


def validate(images):
    mode = images["front"].getpixel((0, 0))[0]
    if mode == 2:
        raise AdapterError("invalid_pose")
    return {
        "landmarks": {"mode": mode},
        "cameras": [camera("front"), camera("right45", -45), camera("left45", 45)],
        "warnings": [],
    }


def plane():
    positions = np.array([[-0.07, -0.07, 0], [0.07, -0.07, 0], [0.07, 0.07, 0], [-0.07, 0.07, 0]])
    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]])
    normals = np.tile([0, 0, 1], (4, 1))
    return positions, triangles, uv, normals


def reconstruct(images, landmarks, cameras, config):
    mode = landmarks["mode"]
    if mode == 3:
        time.sleep(120)
    if mode == 4:
        os._exit(23)
    config["report_refine"]()
    positions, triangles, uv, normals = plane()
    return {
        "positions": positions, "triangles": triangles, "uv": uv, "normals": normals,
        "topology_id": topology_id(len(positions), triangles),
        "regions": {tool: {"indices": [0, 1], "weights": [0.5, 1], "pivot": [0, 0, 0]} for tool in TOOLS},
        "camera_poses": cameras, "backend_id": "integration_fixture",
        "scale": {"meters_per_unit": 1, "method": "integration_fixture", "absolute_verified": False},
        "synthetic": mode == 5,
    }
