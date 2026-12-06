import asyncio
import re
from contextlib import asynccontextmanager
from threading import Event

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.requests import ClientDisconnect

from .jobs import JobManager, Settings
from .uploads import InputError, PHOTOS, REQUIRED, read_upload
from .worker import ARTIFACT_TYPES, ROOT, SYNTHETIC, failure


VERSION = "0.1.0"
FRONTEND = ROOT / "frontend"
LOCAL_HOST = re.compile(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::\d{1,5})?", re.IGNORECASE)
LOCAL_ORIGINS = r"http://(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?"
MULTIPART_BODY = {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
    "type": "object",
    "required": list(REQUIRED),
    "properties": {
        **{slot: {"type": "string", "format": "binary"} for slot in (*PHOTOS, "video")},
        "use_video": {"type": "boolean", "default": False},
    },
}}}}}


def error_response(code, message, status):
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def worker_error(code):
    error, status = failure(code)
    return JSONResponse({"error": error}, status_code=status)


def create_app(settings=None):
    settings = settings or Settings.from_env()
    jobs = JobManager(settings)
    upload_gate = asyncio.Lock()
    readiness = "adapter_unavailable", None

    @asynccontextmanager
    async def lifespan(_app):
        nonlocal readiness
        if settings.synthetic or settings.adapter:
            kind, payload = await asyncio.to_thread(jobs.worker.execute, "probe", timeout=45)
            readiness = (None, payload) if kind == "result" else (payload[0]["code"], None)
        try:
            yield
        finally:
            await asyncio.to_thread(jobs.shutdown)

    api = FastAPI(title="NoseLab 3D Local API", version=VERSION, lifespan=lifespan,
                  docs_url=None, redoc_url=None)
    api.add_middleware(CORSMiddleware, allow_origin_regex=LOCAL_ORIGINS,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"])

    @api.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if not LOCAL_HOST.fullmatch(host) or (origin is not None and not re.fullmatch(LOCAL_ORIGINS, origin)):
            return error_response("local_only", "API yalnızca localhost üzerinden erişilebilir.", 403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cross-Origin-Resource-Policy"] = "same-site"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
            "connect-src 'self' blob:; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
        )
        return response

    @api.exception_handler(InputError)
    async def input_error(_request: Request, exc: InputError):
        return error_response(exc.code, str(exc), exc.status)

    @api.get("/api/health")
    def health():
        error, device = readiness
        return {
            "version": VERSION, "backend_ready": error is None, "device": device,
            "synthetic": settings.synthetic, "error": failure(error)[0] if error else None,
        }

    @api.get("/", include_in_schema=False)
    def editor():
        return FileResponse(FRONTEND / "index.html") if (FRONTEND / "dist" / "app.js").is_file() else (
            error_response("editor_not_built", "Editör derlenmedi. Windows başlatıcısını çalıştırın.", 503)
        )

    @api.get("/assets/{name}", include_in_schema=False)
    def frontend_asset(name: str):
        if name not in ("app.js", "app.css") or not (FRONTEND / "dist" / name).is_file():
            return error_response("asset_not_found", "Dosya bulunamadı.", 404)
        return FileResponse(FRONTEND / "dist" / name)

    @api.get("/api/demo/{name}")
    def demo(name: str):
        item = {"manifest.json": "application/json", "regions.json": "application/json",
                "synthetic.glb": "model/gltf-binary"}.get(name)
        if item is None:
            return error_response("artifact_not_found", "Örnek dosya bulunamadı.", 404)
        return FileResponse(SYNTHETIC / name, media_type=item)

    async def load_upload(request):
        try:
            return await asyncio.wait_for(read_upload(request), timeout=20)
        except TimeoutError:
            raise InputError("upload_timeout", "Fotoğraf yükleme süre sınırını aştı.", 408) from None
        except ClientDisconnect:
            raise InputError("upload_disconnected", "Fotoğraf yükleme bağlantısı kesildi.", 400) from None

    @api.post("/api/validate", openapi_extra=MULTIPART_BODY)
    async def validate(request: Request):
        if upload_gate.locked() or jobs.busy():
            return worker_error("worker_busy")
        async with upload_gate:
            uploads = await load_upload(request)
            stop = Event()
            worker = asyncio.create_task(asyncio.to_thread(
                jobs.worker.execute, "validate", uploads, stop=stop, timeout=min(30, settings.timeout),
            ))
            try:
                kind, payload = await asyncio.shield(worker)
            except asyncio.CancelledError:
                stop.set()
                await worker
                raise
        if kind == "error":
            error, status = payload
            return JSONResponse({"error": error}, status_code=status)
        return {"valid": True, "warnings": payload}

    @api.post("/api/jobs", status_code=202, openapi_extra=MULTIPART_BODY)
    async def create_job(request: Request):
        if upload_gate.locked() or jobs.busy():
            return worker_error("worker_busy")
        async with upload_gate:
            uploads = await load_upload(request)
            job = jobs.create(uploads)
        return job if job is not None else worker_error("worker_busy")

    @api.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            return error_response("job_not_found", "İş bulunamadı.", 404)
        return job

    @api.get("/api/jobs/{job_id}/artifacts/{name}")
    def artifact(job_id: str, name: str):
        if name not in ARTIFACT_TYPES:
            return error_response("artifact_not_found", "Çıktı bulunamadı.", 404)
        data = jobs.artifact(job_id, name)
        if data is None:
            return error_response("artifact_not_found", "Çıktı bulunamadı.", 404)
        return Response(data, media_type=ARTIFACT_TYPES[name], headers={
            "Content-Disposition": f'attachment; filename="{name}"',
        })

    @api.delete("/api/jobs/{job_id}", status_code=204)
    def delete(job_id: str):
        if not jobs.delete(job_id):
            return error_response("job_not_found", "İş bulunamadı.", 404)
        return Response(status_code=204)

    return api


app = create_app()
