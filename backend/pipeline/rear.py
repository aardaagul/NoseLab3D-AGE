"""Register rear photo silhouettes without facial landmarks."""

import cv2
import numpy as np
from scipy.optimize import least_squares

from backend.app.uploads import REAR_VIEWS


PROFILE_VIEWS = {"right90": (-90, "Sağ 90°"), "left90": (90, "Sol 90°")}


def _fit_camera_with_residual(vertices, alpha, slot, focal_ratio, *, heading_override=None):
    """Use the upper silhouette and the capture slot's approximate heading."""
    height, width = alpha.shape
    scale = min(1., 256 / max(width, height))
    mask = cv2.resize(alpha, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA) > .36
    ys, xs = np.nonzero(mask)
    if xs.size < 96:
        return None
    top, bottom = ys.min(), ys.max()
    if top < 2 or bottom - top < .25 * mask.shape[0]:
        return None
    rows = np.unique(np.rint(top + (bottom - top) * np.linspace(.12, .57, 24)).astype(int))
    spans = [np.flatnonzero(mask[row]) for row in rows]
    if any(len(span) < 8 for span in spans):
        return None
    target = np.array([[span[0], span[-1]] for span in spans], dtype=float)
    head_width = (target[:, 1] - target[:, 0]).max()
    if head_width < .22 * mask.shape[1] or target.min() < 2 or target.max() >= mask.shape[1] - 2:
        return None

    # FLAME's lower collar is open and laptop photos may omit it. Fit the head above it.
    head = vertices[vertices[:, 1] >= np.quantile(vertices[:, 1], .14)]
    if len(head) > 6500:
        head = head[::3]
    centre = (np.asarray(mask.shape[::-1]) - 1) / 2
    focal = max(mask.shape) * np.clip(focal_ratio, .8, 2.2)
    is_profile = slot in PROFILE_VIEWS
    heading = heading_override if heading_override is not None else (
        PROFILE_VIEWS[slot][0] if is_profile else REAR_VIEWS[slot][0]
    )

    def rotation(yaw, roll):
        s, c = np.sin(np.deg2rad(heading + yaw)), np.cos(np.deg2rad(heading + yaw))
        roll = np.deg2rad(roll)
        sr, cr = np.sin(roll), np.cos(roll)
        return np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array([[c, 0, -s], [0, -1, 0], [-s, 0, -c]])

    def errors(args):
        xyz = head @ rotation(*args[:2]).T + args[2:]
        xy = focal * xyz[:, :2] / xyz[:, 2:3].clip(.03) + centre
        hull = cv2.convexHull(xy.astype(np.float32)).reshape(-1, 2).astype(float)
        start, end = hull, np.roll(hull, -1, axis=0)
        lowest = xy[:, 1].min()
        clipped = rows.clip(lowest + .01, xy[:, 1].max() - .01)
        crosses = ((start[:, 1] <= clipped[:, None]) != (end[:, 1] <= clipped[:, None]))
        dy = end[:, 1] - start[:, 1]
        t = (clipped[:, None] - start[:, 1]) / np.where(dy != 0, dy, 1)
        edge = start[:, 0] + t * (end[:, 0] - start[:, 0])
        bounds = np.column_stack((np.where(crosses, edge, np.inf).min(axis=1),
                                  np.where(crosses, edge, -np.inf).max(axis=1)))
        return np.r_[((bounds - target) / head_width).ravel(), (lowest - top) / head_width,
                     (clipped - rows) / head_width]

    rotated = head @ rotation(0, 0).T
    depth = np.clip(focal * np.ptp(rotated[:, 0]) / head_width, .15, 2.4)
    x = (np.median(target.mean(axis=1)) - centre[0]) * depth / focal - np.median(rotated[:, 0])
    y = (top - centre[1]) * depth / focal - rotated[:, 1].min()

    def loss(args):
        return np.r_[errors(args), args[0] / 125, args[1] / 100]

    def jacobian(args):
        steps = np.diag([.08, .08, .0002, .0002, .0003])
        return np.column_stack([(loss(args + step) - loss(args - step)) / (2 * step[i])
                                for i, step in enumerate(steps)])

    yaw_lim = 26 if is_profile else 20
    try:
        fitted = least_squares(loss, [0, 0, np.clip(x, -.95, .95), np.clip(y, -.95, .95), depth],
                               bounds=([-yaw_lim, -16, -1, -1, .14], [yaw_lim, 16, 1, 1, 2.6]),
                               jac=jacobian, x_scale=[16, 10, .12, .12, .45],
                               loss="soft_l1", f_scale=.04, max_nfev=55).x
    except ValueError:
        return None
    residual = float(np.abs(errors(fitted)[:2 * len(rows)]).mean())
    if residual > (.105 if is_profile else .085):
        return None
    f = focal / scale
    k = np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]])
    pose = {"slot": slot, "K": k, "R": rotation(*fitted[:2]), "t": fitted[2:],
            "convention": "opencv_world_to_camera", "texture_only": True}
    if is_profile:
        pose["profile_texture"] = True
    return pose, residual


def fit_camera(vertices, alpha, slot, focal_ratio):
    """Use the upper silhouette and the capture slot's approximate heading."""
    fitted = _fit_camera_with_residual(vertices, alpha, slot, focal_ratio)
    return None if fitted is None else fitted[0]


def fit_best_rear(vertices, alpha, slot, focal_ratio):
    """Auto-register an unlabeled rear/extra photo against back (180°) and ±135° headings."""
    best_pose = None
    best_residual = float("inf")
    for candidate, (heading, _) in REAR_VIEWS.items():
        fitted = _fit_camera_with_residual(vertices, alpha, candidate, focal_ratio, heading_override=heading)
        if fitted is not None and fitted[1] < best_residual:
            best_pose, best_residual = fitted
    if best_pose is None:
        return None
    best_pose["slot"] = slot
    return best_pose
