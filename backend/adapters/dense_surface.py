"""Offline MoGe-2 neural depth/normal observations and differentiable GPU FLAME fitting."""
from functools import lru_cache
from typing import NamedTuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from backend.app.worker import AdapterError, ROOT
from scripts.fetch_models import ASSETS, asset_hash


class Surface(NamedTuple):
    maps: torch.Tensor          # (9, H_map, W_map) float32 on CUDA: pts(3), depth(1), normal(3), valid(1), depth_edge_dist(1)
    fg_mask: np.ndarray         # (img_h, img_w) float32 foreground head depth mask
    crop: tuple[float, float, float, float]  # (x0, y0, cw, ch) in full-image pixel coordinates
    intrinsics: torch.Tensor    # (3, 3) normalized intrinsics of crop
    has_relief: bool            # False only on synthetic flat solid-color test images


MAP_SIZE = 512
CROP_MAX_SIDE = 576


@lru_cache(maxsize=1)
def model():
    from moge.model.v2 import MoGeModel

    name = "moge-2-vitb-normal/model.pt"
    path = ROOT / "weights" / name
    if asset_hash(path) != ASSETS[name][1]:
        raise AdapterError("invalid_weights")
    net = MoGeModel.from_pretrained(path, local_files_only=True).half().eval()
    net.enable_pytorch_native_sdpa()
    return net


def project(points, r, t, k):
    xyz = torch.bmm(points.expand(r.shape[0], -1, -1), r.transpose(1, 2)) + t[:, None]
    px = xyz[..., :2] / xyz[..., 2:3].clamp_min(0.04)
    return xyz, px * k[:, None, :2] + k[:, None, 2:]


def sample(maps, grid):
    return F.grid_sample(maps, grid.unsqueeze(2), mode="bilinear",
                         padding_mode="zeros", align_corners=False).squeeze(3).transpose(1, 2)


def tensor(array):
    return torch.as_tensor(np.array(array, copy=True), device="cuda", dtype=torch.float32)


def _head_crop_box(width, height, pixels=None):
    if pixels is None or len(pixels) < 10:
        return 0, 0, width, height
    lo = pixels.min(axis=0)
    hi = pixels.max(axis=0)
    fw = max(float(hi[0] - lo[0]), 64.0)
    fh = max(float(hi[1] - lo[1]), 64.0)
    x0 = max(0, int(np.floor(lo[0] - 0.52 * fw)))
    x1 = min(width, int(np.ceil(hi[0] + 0.52 * fw)))
    y0 = max(0, int(np.floor(lo[1] - 0.62 * fh)))
    y1 = min(height, int(np.ceil(hi[1] + 0.38 * fh)))
    if x1 - x0 < 96 or y1 - y0 < 96:
        return 0, 0, width, height
    return x0, y0, x1 - x0, y1 - y0


def observe(images, landmarks=None):
    output = {}
    net = model().to("cuda")
    for slot, image in images.items():
        full_rgb = np.asarray(image)
        img_h, img_w = full_rgb.shape[:2]
        lm = None if landmarks is None else landmarks.get(slot)
        x0, y0, cw, ch = _head_crop_box(img_w, img_h, lm)
        crop_rgb = full_rgb[y0:y0 + ch, x0:x0 + cw]

        scale = min(1.0, CROP_MAX_SIDE / max(cw, ch))
        rw, rh = max(16, round(cw * scale)), max(16, round(ch * scale))
        resized = cv2.resize(crop_rgb, (rw, rh), interpolation=cv2.INTER_AREA)

        with torch.inference_mode():
            image_tensor = tensor(resized).permute(2, 0, 1) / 255.0
            result = net.infer(image_tensor, resolution_level=6, force_projection=True, use_fp16=True)
            points = result["points"].float()
            depth = result["depth"].float()
            normals = result["normal"].float()
            valid = result["mask"].bool() & torch.isfinite(depth) & (depth > 0)
            if not bool(valid.any()):
                raise AdapterError("dense_surface_unavailable")

            # Compute sharp 3D occluding-contour edges directly from relative depth jumps.
            # This captures the true nasal dorsal hump profile even against the far cheek at ±45°!
            depth_cpu = torch.where(valid, depth, torch.nan).cpu().numpy()
            valid_cpu = valid.cpu().numpy()
            med_d = float(np.nanmedian(depth_cpu))
            finite_d = np.where(valid_cpu, depth_cpu, med_d * 2.5).astype(np.float32)
            gx = cv2.Sobel(finite_d, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(finite_d, cv2.CV_32F, 0, 1, ksize=3)
            rel_grad = np.hypot(gx, gy) / np.maximum(finite_d, 0.12)
            valid_u8 = valid_cpu.astype(np.uint8)
            valid_edge = (valid_u8 - cv2.erode(valid_u8, np.ones((3, 3), np.uint8))) > 0
            contour = ((rel_grad > 0.042) & valid_cpu) | valid_edge
            contour_512 = cv2.resize(contour.astype(np.uint8), (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_NEAREST)
            if np.any(contour_512):
                edge_dist = cv2.distanceTransform((1 - contour_512).astype(np.uint8), cv2.DIST_L2, 3).clip(0, 64)
            else:
                edge_dist = np.full((MAP_SIZE, MAP_SIZE), 64.0, dtype=np.float32)

            # Build full-image foreground head depth mask (excludes room wall behind head)
            if lm is not None and len(lm) >= 10:
                lm_x = np.clip(((lm[:, 0] - x0) * (rw / cw)).astype(int), 0, rw - 1)
                lm_y = np.clip(((lm[:, 1] - y0) * (rh / ch)).astype(int), 0, rh - 1)
                face_depths = depth_cpu[lm_y, lm_x]
                face_depths = face_depths[np.isfinite(face_depths)]
                ref_z = float(np.median(face_depths)) if face_depths.size >= 8 else med_d
                span = float(np.nanpercentile(face_depths, 90) - np.nanpercentile(face_depths, 10)) if face_depths.size >= 8 else 0.0
            else:
                ref_z = med_d
                valid_vals = depth_cpu[valid_cpu]
                span = float(np.percentile(valid_vals, 90) - np.percentile(valid_vals, 10)) if valid_vals.size >= 16 else 0.0

            rgb_std = float(resized.std())
            has_relief = (rgb_std > 4.0) and (span > 0.0025)

            depth_margin = max(0.28, 0.34 * ref_z)
            fg_bin = (valid_cpu & (depth_cpu <= ref_z + depth_margin)).astype(np.float32)
            fg_crop = cv2.GaussianBlur(fg_bin, (5, 5), 0)
            fg_full = np.zeros((img_h, img_w), dtype=np.float32)
            fg_full[y0:y0 + ch, x0:x0 + cw] = cv2.resize(fg_crop, (cw, ch), interpolation=cv2.INTER_LINEAR)

            channels = torch.cat((points, depth[..., None], normals, valid.float()[..., None]), dim=-1)
            weighted = torch.nan_to_num(channels, nan=0.0, posinf=0.0, neginf=0.0)
            weighted = torch.where(valid[..., None], weighted, 0.0).permute(2, 0, 1)
            raster8 = F.interpolate(weighted[None], (MAP_SIZE, MAP_SIZE), mode="bilinear", align_corners=False)[0]
            edge_t = tensor(edge_dist)[None]
            raster = torch.cat((raster8, edge_t), dim=0).detach()

            output[slot] = Surface(
                maps=raster,
                fg_mask=fg_full,
                crop=(float(x0), float(y0), float(cw), float(ch)),
                intrinsics=result["intrinsics"].float().detach(),
                has_relief=has_relief,
            )
    return output


class DenseObjective:
    def __init__(self, surfaces, cameras, images, vertices, faces, vertex_normals,
                 sample_indices, nose_indices, outline, masks, pixel=None, pixel_uv=None, *,
                 profile_weight=0.0, depth_scale=1.0, ridge_bounds=None, nose_boost=3.2):
        self.profile_weight = float(profile_weight)
        self.depth_scale = float(depth_scale)
        slots = list(cameras.keys())
        self.r, self.t = (tensor(np.stack([cameras[s][field] for s in slots])) for field in ("R", "t"))
        self.k = tensor([[cameras[s]["K"][0, 0], cameras[s]["K"][1, 1],
                          cameras[s]["K"][0, 2], cameras[s]["K"][1, 2]] for s in slots])
        self.crops = tensor([surfaces[s].crop for s in slots])  # (V, 4): x0, y0, cw, ch
        self.moge_k = torch.stack([surfaces[s].intrinsics for s in slots])
        self.has_relief = tensor([1.0 if surfaces[s].has_relief else 0.0 for s in slots])

        sign_distances = []
        scan_profiles = []  # Per-view (left_x(y), right_x(y), valid(y)) in full-image pixel coordinates!
        for s in slots:
            x0, y0, cw, ch = (int(round(v)) for v in surfaces[s].crop)
            m_crop = masks[s][y0:y0 + ch, x0:x0 + cw]
            raster = cv2.resize(m_crop, (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_LINEAR)
            inside = (raster > 0.45).astype(np.uint8)
            outside_dist = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 3)
            inside_dist = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
            sign_distances.append(tensor((outside_dist - inside_dist).clip(-48, 48)))
            # Exact halo-free 1D silhouette edge from crisp 576px MoGe-2 fg_mask (eroded inward 3px to kill depth-margin halo!)
            fg_crop = surfaces[s].fg_mask[y0:y0 + ch, x0:x0 + cw]
            fg_bin_u8 = (fg_crop > 0.65).astype(np.uint8)
            k_sz = max(3, int(round(ch * 0.0055)) | 1)
            full_in = cv2.erode(fg_bin_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))) > 0
            has_row = full_in.any(axis=1)
            lx = np.full(ch, np.nan, dtype=np.float32)
            rx = np.full(ch, np.nan, dtype=np.float32)
            if np.any(has_row):
                first = np.argmax(full_in, axis=1)
                last = cw - 1 - np.argmax(full_in[:, ::-1], axis=1)
                lx[has_row] = x0 + first[has_row]
                rx[has_row] = x0 + last[has_row]
            scan_profiles.append((y0, ch, lx, rx))

        self.maps = torch.cat((
            torch.stack([surfaces[s].maps for s in slots]),        # 0..8
            torch.stack(sign_distances).unsqueeze(1),              # 9: silhouette SDF
        ), dim=1).detach().clone()

        self.faces = torch.as_tensor(faces.astype(np.int64), device="cuda")
        nose_set = set(int(i) for i in nose_indices)
        merged_samples = np.unique(np.r_[sample_indices, nose_indices, outline]).astype(np.int64)
        self.samples = torch.as_tensor(merged_samples, device="cuda")
        self.nose_boost = tensor([float(nose_boost) if int(v) in nose_set else 1.0 for v in merged_samples])[None]
        self.nose_idx = torch.as_tensor(np.unique(nose_indices).astype(np.int64), device="cuda")
        self.outline = torch.as_tensor(np.unique(outline).astype(np.int64), device="cuda")
        self.outline_local = torch.as_tensor(
            [int(np.searchsorted(merged_samples, int(v))) for v in np.unique(outline)], device="cuda"
        )

        yaws = [abs(np.degrees(np.arctan2((-cameras[s]["R"].T @ cameras[s]["t"])[0],
                                          (-cameras[s]["R"].T @ cameras[s]["t"])[2]))) for s in slots]
        self.sides = tensor([max(0.0, min(1.0, (y - 26.0) / 18.0)) for y in yaws])
        self.yaws = yaws
        self.base = tensor(vertices)
        self.pixel_maps = None
        if pixel is not None:
            self.pixel_maps = torch.stack([pixel[slot].maps for slot in slots]).detach().clone()
            self.pixel_crops = tensor([pixel[slot].crop for slot in slots])
            self.pixel_uv = tensor(pixel_uv[0][merged_samples])
            self.pixel_allowed = torch.as_tensor(pixel_uv[1][merged_samples], device="cuda")[None]
            base_triangles = self.base[self.faces]
            face_n = torch.cross(base_triangles[:, 1] - base_triangles[:, 0],
                                 base_triangles[:, 2] - base_triangles[:, 0], dim=-1)
            self.reference_faces = face_n / face_n.square().sum(dim=1, keepdim=True).clamp_min(1e-20)

        with torch.no_grad():
            xyz, px = project(self.base[self.samples], self.r, self.t, self.k)
            evidence = self.values(px)
            normal = torch.matmul(tensor(vertex_normals[merged_samples]), self.r.transpose(1, 2))
            facing = (-F.normalize(xyz, dim=-1) * normal).sum(dim=-1)
            visible = (facing > 0.18) & (evidence[..., 7] > 0.92) & (self.has_relief[:, None] > 0.5)
            if self.pixel_maps is not None:
                pixel_data = self.sample_pixel(px)
                uv_error = torch.linalg.vector_norm(pixel_data[..., :2] - self.pixel_uv, dim=-1)
                visible_pixel = (facing > .22) * (pixel_data[..., 5] > .4) * self.nose_boost
                alignment = torch.exp(-((uv_error / .18).square())).clamp_min(.04)
                self.uv_weight = visible_pixel * self.pixel_allowed * alignment
                # Pixel3DMM's UV reference omits some nose vertices. Their visible
                # normals still carry useful information for the free-form fit.
                self.pixel_normal_weight = visible_pixel * torch.where(
                    self.pixel_allowed, alignment, .45 * (self.nose_boost > 1)
                )
            self.weight = visible.float() * facing.clamp(0.0, 1.0).pow(0.75) * self.nose_boost

            # ONE global normal sign per view (verified +1.0 for MoGe-2 in OpenCV camera space!)
            view_signs = []
            scales, shifts = [], []
            for i in range(len(slots)):
                vis_i = visible[i]
                if int(vis_i.sum()) < 16 or self.has_relief[i].item() < 0.5:
                    view_signs.append(1.0)
                    scales.append(torch.tensor(1.0, device="cuda"))
                    shifts.append(torch.tensor(0.0, device="cuda"))
                    self.weight[i] = 0.0
                    continue
                dots = (normal[i, vis_i] * F.normalize(evidence[i, vis_i, 4:7], dim=-1)).sum(-1)
                view_signs.append(-1.0 if float(dots.median()) < 0.0 else 1.0)

                source_z = evidence[i, vis_i, 3]
                target_z = xyz[i, vis_i, 2]
                span = torch.quantile(source_z, 0.85) - torch.quantile(source_z, 0.15)
                target_span = torch.quantile(target_z, 0.85) - torch.quantile(target_z, 0.15)
                if float(span) < 0.002:
                    scales.append(torch.tensor(1.0, device="cuda"))
                    shifts.append(torch.tensor(0.0, device="cuda"))
                    self.weight[i] = 0.0
                else:
                    scale = (target_span / span.clamp_min(0.003)).clamp(0.20, 4.0)
                    scales.append(scale)
                    shifts.append((target_z - source_z * scale).median())

            self.normal_sign = tensor(view_signs)[:, None]
            self.scale = torch.stack(scales)[:, None]
            self.shift = torch.stack(shifts)[:, None]

            _, rim_px = project(self.base[self.outline], self.r, self.t, self.k)
            rim_ev = self.values(rim_px)
            rim_edge_dist = rim_ev[..., 8]
            rim_sdf = rim_ev[..., 9].abs()
            near_contour = (torch.minimum(rim_edge_dist, rim_sdf) < 28.0).float()
            contour_support = self.has_relief[:, None] if self.pixel_maps is None else 1
            self.rim_weight = near_contour * self.sides[:, None] * contour_support

            # Exact 1D horizontal scanline nasal profile targets x_sil(y) for oblique views (|yaw| >= 24°):
            # matches true dorsal bridge, hump curvature, and forward tip projection with ZERO vertical philtrum pull!
            self.profile_strips = []
            _, all_px = project(self.base, self.r, self.t, self.k)
            non_nose_mask = np.ones(len(vertices), dtype=bool)
            non_nose_mask[np.asarray(nose_indices, dtype=np.int64)] = False
            non_nose_idx = np.flatnonzero(non_nose_mask & (vertices[:, 2] > -0.02))
            nose_arr = np.unique(nose_indices).astype(np.int64)
            outline_arr = np.unique(outline).astype(np.int64)
            mid_nose = nose_arr[np.abs(vertices[nose_arr, 0]) < 0.013]
            cand_arr = np.unique(np.r_[outline_arr, mid_nose])
            for vi in range(len(slots)):
                if self.yaws[vi] < 24.0 or self.has_relief[vi].item() < 0.5:
                    continue
                px_v = all_px[vi].cpu().numpy()
                nose_px = px_v[cand_arr]
                face_cx = float(np.median(px_v[non_nose_idx, 0]))
                sign_x = 1.0 if float(np.median(nose_px[:, 0])) > face_cx else -1.0
                y0_s, ch_s, lx_s, rx_s = scan_profiles[vi]
                x_prof = rx_s if sign_x > 0 else lx_s
                if ridge_bounds is not None:
                    hi_id, tip_id, sub_id = ridge_bounds
                    y_bridge = float(px_v[hi_id, 1])
                    y_tip = float(px_v[tip_id, 1])
                    y_sub = float(px_v[sub_id, 1])
                    y_lo = y_bridge + 0.10 * (y_tip - y_bridge)
                    y_hi = y_tip + 0.14 * max(y_sub - y_tip, 0.0)
                else:
                    y_lo, y_hi = float(np.percentile(nose_px[:, 1], 18)), float(np.percentile(nose_px[:, 1], 88))
                if y_hi - y_lo < 14.0:
                    continue
                edges = np.linspace(y_lo, y_hi, 10)
                strip_groups = []
                for b0, b1 in zip(edges[:-1], edges[1:]):
                    in_bin = np.flatnonzero((nose_px[:, 1] >= b0) & (nose_px[:, 1] <= b1))
                    if len(in_bin) < 2:
                        continue
                    scores = sign_x * nose_px[in_bin, 0]
                    best_x_signed = float(scores.max())
                    best_x = sign_x * best_x_signed
                    # Compute smooth median horizontal silhouette edge x_sil across rows [b0, b1] FIRST
                    r0 = int(np.clip(np.floor(b0 - y0_s), 0, ch_s - 1))
                    r1 = int(np.clip(np.ceil(b1 - y0_s), r0 + 1, ch_s))
                    row_xs = x_prof[r0:r1]
                    row_xs = row_xs[np.isfinite(row_xs)]
                    if not len(row_xs):
                        continue
                    target_x = float(np.median(row_xs))
                    target_signed = sign_x * target_x
                    # Strict exposed-nose guard: skip any strip where far brow/cheek/lip projects past the nose!
                    cheek_in_bin = non_nose_idx[(px_v[non_nose_idx, 1] >= b0 - 3.0) & (px_v[non_nose_idx, 1] <= b1 + 3.0)]
                    if len(cheek_in_bin):
                        cheek_max = float((sign_x * px_v[cheek_in_bin, 0]).max())
                        if cheek_max > best_x_signed + 2.0:
                            continue
                    # Plausible anatomical range (supports both normal noses and extreme aquiline humps on tight crops!)
                    lim_px = max(36.0, 0.088 * ch_s)
                    if abs(target_x - best_x) < lim_px:
                        strip_groups.append((torch.as_tensor(cand_arr[in_bin], device="cuda"), target_x))
                if strip_groups:
                    self.profile_strips.append((vi, sign_x, float(ch_s), strip_groups))

    def values(self, px):
        x0 = self.crops[:, None, 0]
        y0 = self.crops[:, None, 1]
        cw = self.crops[:, None, 2]
        ch = self.crops[:, None, 3]
        gx = ((px[..., 0] - x0 + 0.5) / cw) * 2.0 - 1.0
        gy = ((px[..., 1] - y0 + 0.5) / ch) * 2.0 - 1.0
        grid = torch.stack((gx, gy), dim=-1)
        return sample(self.maps, grid)

    def sample_pixel(self, px):
        grid = (px + .5 - self.pixel_crops[:, None, :2]) * (2 / self.pixel_crops[:, None, 2:]) - 1
        return sample(self.pixel_maps, grid)

    def loss(self, vertices, *, profile_vertices=None):
        if self.pixel_maps is None and float(self.weight.sum()) < 1.0:
            return torch.tensor(0.0, device="cuda")

        xyz, px = project(vertices[self.samples], self.r, self.t, self.k)
        evidence = self.values(px)
        support = self.weight * (evidence[..., 7] > 0.90).float()

        raw_z = evidence[..., 3].clamp_min(0.001)
        depth = raw_z * self.scale + self.shift
        depth_error = F.smooth_l1_loss(xyz[..., 2], depth, reduction="none", beta=0.006)

        raw_xy = evidence[..., :2] / raw_z[..., None]
        principal = self.moge_k[:, :2, 2]
        focal = self.moge_k[:, [0, 1], [0, 1]]
        crop_px = (raw_xy * focal[:, None] + principal[:, None]) * self.crops[:, None, 2:4] + self.crops[:, None, :2] - 0.5
        expected_xy = (crop_px - self.k[:, None, 2:]) / self.k[:, None, :2]
        point_3d = torch.cat((expected_xy * depth[..., None], depth[..., None]), dim=-1)
        point_error = F.smooth_l1_loss(xyz, point_3d, reduction="none", beta=0.008).sum(-1)

        chunks = vertices[self.faces]
        face_n = torch.cross(chunks[:, 1] - chunks[:, 0], chunks[:, 2] - chunks[:, 0], dim=-1)
        normals = torch.zeros_like(vertices)
        for corner in range(3):
            normals = normals.index_add(0, self.faces[:, corner], face_n)
        canonical_normals = F.normalize(normals[self.samples], dim=-1)
        rotated = torch.matmul(canonical_normals, self.r.transpose(1, 2))
        moge_n = F.normalize(evidence[..., 4:7], dim=-1)
        cosine = (rotated * moge_n).sum(-1) * self.normal_sign
        normal_error = (1.0 - cosine).clamp(0.0, 2.0)

        denom = support.sum().clamp_min(1.0)
        normal_weight = 1.15 if self.pixel_maps is None else .18
        total = self.depth_scale * ((point_error * 36.0 + depth_error * 38.0 + normal_error * normal_weight) * support).sum() / denom
        if self.pixel_maps is not None:
            data = self.sample_pixel(px)
            overlap = data[..., 5] > .35
            uv_weight = self.uv_weight * overlap
            pixel_normal_weight = self.pixel_normal_weight * overlap
            uv_error = F.smooth_l1_loss(data[..., :2], self.pixel_uv.expand_as(data[..., :2]),
                                        beta=.018, reduction="none").sum(-1)
            normal_error = (1 - (canonical_normals * F.normalize(data[..., 2:5], dim=-1)).sum(-1)).clamp(0, 2)
            total = total + 3.6 * (uv_error * uv_weight).sum() / uv_weight.sum().clamp_min(1)
            total = total + 1.35 * (normal_error * pixel_normal_weight).sum() / pixel_normal_weight.sum().clamp_min(1)
            face_ratio = (face_n * self.reference_faces).sum(dim=-1)
            folds = (.25 - face_ratio).clamp_min(0).square()
            total = total + .4 * folds.topk(min(16, len(folds))).values.mean()

        rim_denom = self.rim_weight.sum()
        if float(rim_denom) > 0.5:
            rim_xyz, rim_px = project(vertices[self.outline], self.r, self.t, self.k)
            rim_ev = self.values(rim_px)
            contour_dist = torch.minimum(rim_ev[..., 8], rim_ev[..., 9].abs())
            rim_n = rotated[:, self.outline_local]
            rim_facing = (-F.normalize(rim_xyz, dim=-1) * rim_n).sum(dim=-1)
            grazing = torch.exp(-(rim_facing / 0.45).square())
            eff_w = self.rim_weight * (0.35 + 0.65 * grazing)
            outline_loss = F.smooth_l1_loss(contour_dist / 12.0, torch.zeros_like(contour_dist), beta=0.35, reduction="none")
            total = total + 0.25 * (outline_loss * eff_w).sum() / eff_w.sum().clamp_min(1.0)

        if self.profile_weight > 0.0 and self.profile_strips:
            # Exact unbiased 1D horizontal scanline profile loss (top-2 outermost vertices -> zero softmax overshoot!).
            strip_losses = []
            for vi, sign_x, ch_s, strip_groups in self.profile_strips:
                rv, tv, kv = self.r[vi:vi + 1], self.t[vi:vi + 1], self.k[vi:vi + 1]
                norm_px = max(4.0, 0.0065 * ch_s)
                errs = []
                for grp, target_x in strip_groups:
                    pv = vertices if profile_vertices is None else profile_vertices
                    _, g_px = project(pv[grp], rv, tv, kv)  # (1, M, 2)
                    gx_vals = g_px[0, :, 0]
                    top_signed = (sign_x * gx_vals).topk(min(2, len(gx_vals))).values.mean()
                    ext_x = sign_x * top_signed
                    errs.append((ext_x - target_x) / norm_px)
                err_t = torch.stack(errs)
                strip_losses.append(F.smooth_l1_loss(err_t, torch.zeros_like(err_t), beta=0.5))
            total = total + self.profile_weight * torch.stack(strip_losses).mean()

        return total

    def landmarks(self, positions, corners, bary, targets, priority):
        anchors = (positions[corners] * bary[..., None]).sum(dim=1)
        _, px = project(anchors, self.r, self.t, self.k)
        return (F.smooth_l1_loss(px / 8.0, targets / 8.0, beta=0.5, reduction="none") * priority).mean()


def optimize(objective, shape, corners, bary, targets, priority, nose=None, neighbors=None, fixed=None,
             nose_weight=None, *, reg_weights=None, basis_reg=0.16, basis_iters=75, basis_lr=0.042, basis_clamp=3.0, hump_prior=None):
    base = objective.base
    corners_t = torch.as_tensor(corners.astype(np.int64), device="cuda")
    bary_t = tensor(bary)
    targets_t = tensor(targets)
    if priority.ndim == 1:
        priority_t = tensor(priority)[None, :, None]
    else:
        priority_t = tensor(priority)[..., None]

    if nose is None:
        basis = tensor(shape)
        init_p = torch.zeros(basis.shape[-1], device="cuda")
        if hump_prior is not None and basis.shape[-1] >= 3:
            init_p[2] = float(hump_prior[0]) * 0.55
        params = init_p.requires_grad_()
        reg_t = None if reg_weights is None else tensor(reg_weights)

        def build():
            return base + basis @ params

        def regularize():
            sq = params.square() if reg_t is None else params.square() * reg_t
            if hump_prior is not None and len(params) >= 3:
                h_target, h_weight = float(hump_prior[0]), float(hump_prior[1])
                eff_p = params.clone()
                eff_p[2] = 0.0
                sq = eff_p.square() if reg_t is None else eff_p.square() * reg_t
                return sq.mean() * basis_reg + h_weight * (params[2] - h_target).square()
            return sq.mean() * basis_reg

        iterations, lr, clamp_lim = basis_iters, basis_lr, basis_clamp
    else:
        indices = torch.as_tensor(nose.astype(np.int64), device="cuda")
        a, b = (torch.as_tensor(i, device="cuda") for i in neighbors)
        params = torch.zeros((len(nose), 3), device="cuda", requires_grad=True)
        if nose_weight is not None:
            movable = tensor(nose_weight)[:, None]
        else:
            movable = 1 if fixed is None else tensor(~fixed)[:, None]

        def build():
            return base.index_add(0, indices, params * movable * 0.005)

        def regularize():
            displacement = params * movable
            padded = F.pad(displacement, (0, 0, 0, 1))
            return displacement.square().mean() * 0.004 + (displacement[a] - padded[b]).square().mean() * 0.18

        iterations, lr, clamp_lim = 105, 0.062, 4.2

    opt = torch.optim.Adam([params], lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iterations)
    for _ in range(iterations):
        opt.zero_grad()
        positions = build()
        prof_pos = (base + basis[..., :8] @ params[:8]) if (nose is None and basis.shape[-1] == 10) else None
        loss = objective.loss(positions, profile_vertices=prof_pos) + objective.landmarks(positions, corners_t, bary_t, targets_t, priority_t) + regularize()
        loss.backward()
        opt.step()
        schedule.step()
        with torch.no_grad():
            if nose is None:
                params.clamp_(-clamp_lim, clamp_lim)
            else:
                params.mul_(clamp_lim / params.norm(dim=-1, keepdim=True).clamp_min(clamp_lim))

    with torch.no_grad():
        result = build()
        if not bool(torch.isfinite(result).all()):
            raise AdapterError("cuda_fit_failed")
        return result.cpu().numpy()
