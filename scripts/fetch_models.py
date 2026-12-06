"""Provision the public, pinned assets. Inference never downloads weights."""
from hashlib import file_digest, sha256
from argparse import ArgumentParser
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
PIXEL_REPO = "alexnasa/pixel3dmm"
PIXEL_REVISION = "bf7576911370a4dd009be790ab9e4aab3ce1ee1c"
PIXEL_URL = f"https://huggingface.co/{PIXEL_REPO}/resolve/{PIXEL_REVISION}"
ASSETS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    "canonical_face_model.obj": (
        "https://raw.githubusercontent.com/google-ai-edge/mediapipe/v0.10.32/mediapipe/modules/face_geometry/data/canonical_face_model.obj",
        "8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618",
    ),
    "moge-2-vitb-normal/model.pt": (
        "https://huggingface.co/Ruicheng/moge-2-vitb-normal/resolve/ca5f0e07ff01d3e5a364c1d954ed12ee1814b368/model.pt",
        "16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6",
    ),
    "selfie_multiclass_256x256.tflite": (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite",
        "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
    ),
}
PIXEL_FILES = {
    "pixel3dmm/normals.ckpt": (
        f"{PIXEL_URL}/normals.ckpt",
        "e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da",
    ),
    "pixel3dmm/uv.ckpt": (
        f"{PIXEL_URL}/uv.ckpt",
        "dff9d73feec47914b704759f57ebffb8c58d2aef550b426013fe31eae21707b8",
    ),
    "pixel3dmm/flame_uv_coords.npy": (
        "https://raw.githubusercontent.com/SimonGiebenhain/Pixel3DMM/fcd1fa973c7715b02a8948dfc679dff53cf85924/assets/flame_uv_coords.npy",
        "194adb9a1c1bc76a85c4e8c446d5dfaca93f0f42f157eb82659457c057c71527",
    ),
    "pixel3dmm/uv_valid_verty_noEyes_noEyeRegion_debug_wEars.npy": (
        "https://raw.githubusercontent.com/SimonGiebenhain/Pixel3DMM/fcd1fa973c7715b02a8948dfc679dff53cf85924/assets/uv_valid_verty_noEyes_noEyeRegion_debug_wEars.npy",
        "379a44c27fcc3e05818588f88073d6dd53a48c3ef11bb56afe7d03657f256fb6",
    ),
}

def asset_hash(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def fetch_pixel_checkpoint(path, expected):
    from huggingface_hub import hf_hub_download

    source = Path(hf_hub_download(PIXEL_REPO, path.name, revision=PIXEL_REVISION,
                                  local_dir=path.parent / ".download"))
    if asset_hash(source) != expected:
        source.unlink()
        raise SystemExit(f"SHA-256 mismatch: {path.name}")
    source.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pixel3dmm", action="store_true", help="Provision the CC BY-NC 4.0 face predictors.")
    options = parser.parse_args()
    destination = ROOT / "weights"
    destination.mkdir(exist_ok=True)
    assets = {**ASSETS, **PIXEL_FILES} if options.pixel3dmm else ASSETS
    for name, (url, expected) in assets.items():
        path = destination / name
        if path.exists() and asset_hash(path) == expected:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if name in PIXEL_FILES and path.suffix == ".ckpt":
            fetch_pixel_checkpoint(path, expected)
            print(f"{name}: SHA-256 OK")
            continue
        pending = path.with_suffix(".part")
        digest = sha256()
        try:
            with urlopen(url, timeout=60) as response, pending.open("wb") as target:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    digest.update(block)
                    target.write(block)
            if digest.hexdigest() != expected:
                raise SystemExit(f"SHA-256 mismatch: {name}")
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
        print(f"{name}: SHA-256 OK")


if __name__ == "__main__":
    main()
