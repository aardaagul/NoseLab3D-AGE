"""Bounded, local frame selection. No candidate images are retained on disk."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from backend.app.worker import AdapterError


def choose_frames(candidates, existing_yaws, max_frames=5):
    remaining = list(candidates)
    angles = list(existing_yaws)
    selected = []
    while remaining and len(selected) < max_frames:
        sharpest = max(1, max(frame[1] for frame in remaining))
        best = max(range(len(remaining)), key=lambda i:
                   min(abs(remaining[i][0] - angle) for angle in angles) *
                   (0.65 + 0.35 * min(1, remaining[i][1] / sharpest)))
        candidate = remaining.pop(best)
        if min(abs(candidate[0] - angle) for angle in angles) < 7:
            break
        angles.append(candidate[0])
        selected.append(candidate)
    return selected


def extract_video_views(video_bytes, existing_yaws, max_frames=5):
    from backend.adapters.flame_multiview import assets, camera_yaw, observe

    if len(video_bytes) < 12:
        return [], 0
    if video_bytes[:4] == b"\x1a\x45\xdf\xa3":
        name = "clip.webm"
    elif video_bytes[4:8] in (b"ftyp", b"moov", b"wide", b"mdat"):
        name = "clip.mp4"
    elif video_bytes[:4] == b"RIFF" and video_bytes[8:12] == b"AVI ":
        name = "clip.avi"
    else:
        return [], 0
    candidates = []
    scanned = 0
    old = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;file,pipe"
    try:
        with TemporaryDirectory(prefix="clip-", dir=os.getenv("NOSELAB_VIDEO_TEMP")) as folder:
            path = Path(folder) / name
            path.write_bytes(video_bytes)
            source = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
            try:
                fps = source.get(cv2.CAP_PROP_FPS)
                count = source.get(cv2.CAP_PROP_FRAME_COUNT)
                if not np.isfinite(fps) or not 1 <= fps <= 240 or not np.isfinite(count) or count <= 0:
                    return [], 0
                for position in np.arange(0, min(count / fps, 11.5), 1 / 3.5)[:40]:
                    source.set(cv2.CAP_PROP_POS_MSEC, float(position) * 1000)
                    ok, bgr = source.read()
                    if not ok:
                        continue
                    scanned += 1
                    scale = min(1, 760 / max(bgr.shape[:2]))
                    if scale < 1:
                        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    try:
                        pixels, pose, mask, quality, sharpness = observe(image, "video", [])
                    except (AdapterError, cv2.error):
                        continue
                    yaw = camera_yaw(pose, assets()[0][:, 2].mean())
                    if abs(yaw) <= 95 and sharpness >= 12:
                        candidates.append((yaw, sharpness, image, pixels, pose, mask, quality))
            finally:
                source.release()
    finally:
        if old is None:
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
        else:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = old
    return choose_frames(candidates, existing_yaws, max_frames), scanned


def fuse(images, validation, video):
    selected, scanned = extract_video_views(video, validation["yaws"].values())
    for i, (_, _, image, pixels, pose, mask, quality) in enumerate(selected):
        slot = f"video_{i}"
        images[slot], validation["landmarks"][slot], validation["cameras"][slot] = image, pixels, {**pose, "slot": slot}
        validation["masks"][slot], validation["qualities"][slot] = mask, quality
    if not selected:
        validation["warnings"].append("Videoda uygun ek görüş bulunamadı. Üç fotoğraf kullanıldı.")
    return {"used": bool(selected), "candidate_frames": scanned, "frames_used": len(selected),
            "selected_yaws_deg": [round(frame[0], 1) for frame in selected],
            "contribution": ["geometry", "nose_profile"] if selected else []}
