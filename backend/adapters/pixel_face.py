"""Offline Pixel3DMM priors. Licensed checkpoints are verified before loading."""
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from scripts.fetch_models import PIXEL_FILES, ROOT, asset_hash


class PixelView(NamedTuple):
    maps: torch.Tensor
    crop: tuple


def assets():
    files = tuple(ROOT / "weights" / name for name in PIXEL_FILES)
    if any(not path.is_file() for path in files):
        return None
    return verified_assets(files)


@lru_cache(maxsize=1)
def verified_assets(files):
    for path, digest in zip(files, (value[1] for value in PIXEL_FILES.values())):
        if asset_hash(path) != digest:
            raise ValueError("Pixel3DMM asset checksum mismatch.")
    uv = 1 - np.load(files[2], allow_pickle=False)
    valid = np.zeros(len(uv), dtype=bool)
    valid[np.load(files[3], allow_pickle=False)] = True
    return files[0], files[1], uv.astype(np.float32), valid


def offline_backbone(name):
    import timm
    from torchvision.transforms import Normalize

    backbone = timm.create_model(name, pretrained=False, dynamic_img_size=True)
    config = timm.data.resolve_model_data_config(backbone)
    return backbone, Normalize(mean=config["mean"], std=config["std"])


@lru_cache(maxsize=2)
def network(path: Path):
    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode
    from pixel3dmm.lightning import p3dmm_network as upstream
    from collections import defaultdict
    from typing import Any

    # The registered classes are configuration containers from the verified
    # upstream checkpoint. No Lightning trainer or render pipeline is loaded.
    known = [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, defaultdict, Any,
             dict, list, int, (int, "__builtin__.long"), (dict, "__builtin__.dict"),
             (list, "__builtin__.list")]
    with torch.serialization.safe_globals(known):
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    config = payload["hyper_parameters"]["cfg"]
    if config.model.feature_map_type != "DINO":
        raise ValueError("Checkpoint requires a different image encoder.")
    original_builder = upstream.DinoWrapper._build_dino
    upstream.DinoWrapper._build_dino = staticmethod(offline_backbone)
    try:
        with torch.device("meta"):
            net = upstream.Network(config).eval()
    finally:
        upstream.DinoWrapper._build_dino = staticmethod(original_builder)
    state = {name[4:]: value for name, value in payload["state_dict"].items() if name.startswith("net.")}
    if not config.model.use_uv_enc:
        # Upstream builds these inactive layers, but the released heads omit them.
        for name in ("dir_norm_uv", "uv_enc_mlp"):
            if not any(key.startswith(name + ".") for key in state):
                delattr(net, name)
    net.load_state_dict(state, strict=True, assign=True)
    return net.half()


def square_crop(pixels):
    lo, hi = pixels.min(axis=0), pixels.max(axis=0)
    length = float(max(hi - lo) * 1.48)
    x, y = (lo + hi) / 2 - length / 2
    return float(x), float(y), length, length


def crop_input(rgb, mask, box):
    x, y, width, height = box
    transform = np.array([[512 / width, 0, -x * 512 / width],
                          [0, 512 / height, -y * 512 / height]])
    rgb = cv2.warpAffine(rgb, transform, (512, 512), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(mask, transform, (512, 512), flags=cv2.INTER_LINEAR).clip(0, 1)
    return (torch.as_tensor(rgb, device="cuda", dtype=torch.float16)[None, None] / 255,
            torch.as_tensor(mask, device="cuda", dtype=torch.float32))


@torch.inference_mode()
def observe(images, pixels, masks):
    available = assets()
    if available is None:
        return None
    crops = {slot: square_crop(pixels[slot]) for slot in images}
    results = {slot: [] for slot in images}
    for index, key in enumerate(("uv_map", "normals")):
        net = network(available[1 - index]).to("cuda")
        try:
            for slot, image in images.items():
                rgb, weight = crop_input(np.asarray(image), masks[slot], crops[slot])
                batch = {"tar_rgb": rgb, "tar_msk": (weight > .4)[None, None]}
                prediction = net(batch)[0][key][0, 0].float()
                if not bool(torch.isfinite(prediction).all()):
                    raise ValueError("Pixel3DMM produced non-finite predictions.")
                if index == 0:
                    results[slot].append(((prediction + 1) / 2).clamp(0, 1))
                else:
                    normals = F.normalize(torch.stack((prediction[0], -prediction[2], -prediction[1])), dim=0)
                    results[slot].extend((normals, weight[None]))
        finally:
            net.to("cpu")
            torch.cuda.empty_cache()
    return {slot: PixelView(torch.cat(parts).clone(), crops[slot]) for slot, parts in results.items()}
