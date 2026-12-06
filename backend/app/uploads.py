from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING

from PIL import Image, ImageOps
from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header

if TYPE_CHECKING:
    from fastapi import Request


REQUIRED = ("front", "right45", "left45")
REAR_VIEWS = {"right135": (-135, "Sağ arka"), "left135": (135, "Sol arka"), "back": (180, "Tam arka")}
EXTRA_SLOTS = ("extra_1", "extra_2", "extra_3")
PHOTOS = (*REQUIRED, "right90", "left90", "bottom", *REAR_VIEWS, *EXTRA_SLOTS)
PHOTO_LIMIT = 25 * 1024 * 1024
VIDEO_LIMIT = 120 * 1024 * 1024
BODY_LIMIT = len(PHOTOS) * PHOTO_LIMIT + VIDEO_LIMIT + 128 * 1024
Image.MAX_IMAGE_PIXELS = 80_000_000


class InputError(Exception):
    def __init__(self, code, message, status=422):
        super().__init__(message)
        self.code = code
        self.status = status


class PhotoForm:
    def __init__(self):
        self.fields = {}
        self.extra_count = 0
        self.complete = False

    def begin_part(self):
        self.headers = {}
        self.header_bytes = 0
        self.data = bytearray()

    def begin_header(self):
        self.header_field = bytearray()
        self.header_value = bytearray()

    def header(self, target, data, start, end):
        self.header_bytes += end - start
        if self.header_bytes > 4096:
            raise InputError("invalid_multipart", "Dosya başlıkları çok büyük.")
        target.extend(data[start:end])

    def finish_header(self):
        self.headers[bytes(self.header_field).lower()] = bytes(self.header_value)

    def finish_headers(self):
        kind, params = parse_options_header(self.headers.get(b"content-disposition", b""))
        self.name = params.get(b"name", b"").decode("ascii", errors="replace")
        if kind != b"form-data" or self.name not in (*PHOTOS, "extra", "use_video", "video"):
            raise InputError("invalid_slot", "Bilinmeyen ya da geçersiz yükleme alanı.")
        if self.name == "extra":
            if b"filename" not in params:
                raise InputError("invalid_slot", "extra alanına dosya yükleyin.")
            self.extra_count += 1
            if self.extra_count > len(EXTRA_SLOTS):
                raise InputError("duplicate_slot", f"Ek fotoğraf alanına en fazla {len(EXTRA_SLOTS)} dosya yüklenebilir.")
            self.name = EXTRA_SLOTS[self.extra_count - 1]
            return
        if self.name in self.fields:
            raise InputError("duplicate_slot", f"{self.name} alanı bir kez gönderilmeli.")
        if self.name != "use_video" and b"filename" not in params:
            raise InputError("invalid_slot", f"{self.name} alanına dosya yükleyin.")

    def add_data(self, data, start, end):
        limit = {"use_video": 16, "video": VIDEO_LIMIT}.get(self.name, PHOTO_LIMIT)
        if len(self.data) + end - start > limit:
            raise InputError("upload_too_large", f"{self.name} boyut sınırını aşıyor.", 413)
        self.data.extend(data[start:end])

    def finish_part(self):
        self.fields[self.name] = self.data

    def finish_form(self):
        self.complete = True

    def parser(self, boundary):
        return MultipartParser(boundary, {
            "on_part_begin": self.begin_part,
            "on_header_begin": self.begin_header,
            "on_header_field": lambda *args: self.header(self.header_field, *args),
            "on_header_value": lambda *args: self.header(self.header_value, *args),
            "on_header_end": self.finish_header,
            "on_headers_finished": self.finish_headers,
            "on_part_data": self.add_data,
            "on_part_end": self.finish_part,
            "on_end": self.finish_form,
        })


async def read_upload(request: Request):
    kind, params = parse_options_header(request.headers.get("content-type"))
    boundary = params.get(b"boundary", b"")
    if kind != b"multipart/form-data" or not 1 <= len(boundary) <= 70:
        raise InputError("invalid_multipart", "Fotoğrafları multipart/form-data olarak yükleyin.", 415)
    form = PhotoForm()
    parser = form.parser(boundary)
    size = 0
    try:
        async for chunk in request.stream():
            size += len(chunk)
            if size > BODY_LIMIT:
                raise InputError("upload_too_large", "Toplam yükleme boyut sınırını aşıyor.", 413)
            if not form.complete:
                parser.write(chunk)
        parser.finalize()
    except MultipartParseError:
        raise InputError("invalid_multipart", "Yükleme isteği okunamadı.") from None
    if not form.complete:
        raise InputError("invalid_multipart", "Yükleme tamamlanmadı.")
    use_video = form.fields.pop("use_video", b"false").lower()
    if use_video not in (b"false", b"0", b"true", b"1"):
        raise InputError("invalid_video_option", "use_video alanı true veya false olmalı.")
    missing = [slot for slot in REQUIRED if not form.fields.get(slot)]
    if missing:
        raise InputError("missing_photos", f"Eksik fotoğraf: {', '.join(missing)}.")
    uploads = {slot: bytes(form.fields[slot]) for slot in PHOTOS if form.fields.get(slot)}
    if use_video in (b"true", b"1") and form.fields.get("video"):
        uploads.update(use_video=True, video=bytes(form.fields["video"]))
    return uploads


def decode_photos(uploads):
    images = {}
    for slot, data in uploads.items():
        if slot not in PHOTOS:
            continue
        try:
            with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as source:
                if min(source.size) < 128 or source.width * source.height > Image.MAX_IMAGE_PIXELS:
                    raise InputError("photo_dimensions", f"{slot}: En az 128×128, en fazla 80 MP yükleyin.")
                if getattr(source, "is_animated", False):
                    raise InputError("invalid_photo", f"{slot}: Tek kareli bir fotoğraf yükleyin.")
                image = ImageOps.exif_transpose(source)
                image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
                images[slot] = image.convert("RGB")
                images[slot].info.clear()
        except (OSError, ValueError, Image.DecompressionBombError):
            raise InputError("invalid_photo", f"{slot}: Okunabilir JPEG, PNG veya WebP yükleyin.") from None
    return images
