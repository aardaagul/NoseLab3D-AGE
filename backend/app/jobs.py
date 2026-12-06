import os
import pickle
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

from .worker import ROOT, failure


@dataclass(frozen=True)
class Settings:
    adapter: str = ""
    synthetic: bool = False
    timeout: float = 540

    @classmethod
    def from_env(cls):
        adapter = os.getenv("NOSELAB_ADAPTER", "")
        timeout = float(os.getenv("NOSELAB_JOB_TIMEOUT", "540"))
        if adapter and not re.fullmatch(r"backend\.adapters(?:\.[A-Za-z_]\w*)+", adapter):
            raise ValueError("NOSELAB_ADAPTER must name a local backend.adapters module.")
        if not 0 < timeout <= 600:
            raise ValueError("NOSELAB_JOB_TIMEOUT must be between 0 and 600 seconds.")
        return cls(adapter=adapter, synthetic=os.getenv("DEV_SYNTHETIC") == "1", timeout=timeout)


class PersistentWorker:
    """One warm child; cancellation destroys the child, not merely its request."""

    def __init__(self, settings):
        self.settings = settings
        self.process = None
        self.lock = Lock()
        self.scratch = None

    @property
    def pid(self):
        process = self.process
        return process.pid if process is not None and process.poll() is None else None

    def _start(self):
        self.scratch = TemporaryDirectory(prefix="noselab-worker-")
        (Path(self.scratch.name) / ".noselab-owner").write_text(str(ROOT), encoding="utf-8")
        self.process = subprocess.Popen(
            [sys.executable, "-c", "from backend.app.worker import main; main()"],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            env={**os.environ, "NOSELAB_VIDEO_TEMP": self.scratch.name},
        )
        return self.process

    def _kill(self):
        process, self.process = self.process, None
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait()
        if self.scratch is not None:
            self.scratch.cleanup()
            self.scratch = None

    def close(self):
        with self.lock:
            process = self.process
            self._kill()
            if process is not None:
                process.stdin.close()
                process.stdout.close()

    def execute(self, operation, uploads=None, job_id=None, stop=None, progress=None, timeout=None):
        with self.lock:
            if stop is not None and stop.is_set():
                return "error", failure("cancelled")
            messages = Queue()
            deadline = monotonic() + (self.settings.timeout if timeout is None else timeout)
            try:
                if self.process is not None and self.process.poll() is not None:
                    self.process.stdin.close()
                    self.process.stdout.close()
                    self._kill()
                process = self.process or self._start()
            except OSError:
                self._kill()
                return "error", failure("worker_crashed")

            def exchange():
                try:
                    pickle.dump((operation, self.settings, uploads, job_id), process.stdin)
                    process.stdin.flush()
                    while True:
                        message = pickle.load(process.stdout)
                        messages.put(message)
                        if message[0] != "stage":
                            return
                except (EOFError, OSError, pickle.UnpicklingError):
                    messages.put(("crash", None))

            reader = Thread(target=exchange, daemon=True)
            reader.start()
            reusable = False
            try:
                while True:
                    if stop is not None and stop.is_set():
                        return "error", failure("cancelled")
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        return "error", failure("timeout")
                    try:
                        kind, payload = messages.get(timeout=min(remaining, 0.05))
                    except Empty:
                        continue
                    if kind == "crash":
                        return "error", failure("worker_crashed")
                    if kind != "stage":
                        reusable = True
                        return kind, payload
                    if progress is not None:
                        progress(payload)
            finally:
                if not reusable:
                    self._kill()
                reader.join()
                if not reusable:
                    process.stdin.close()
                    process.stdout.close()


@dataclass
class Job:
    id: str
    started: float
    status: str = "queued"
    stage: str = "validate"
    finished: float | None = None
    warnings: list = field(default_factory=list)
    artifacts: dict = field(default_factory=dict)
    error: dict | None = None
    stop: Event = field(default_factory=Event)

    def snapshot(self):
        payload = {
            "job_id": self.id, "status": self.status, "stage": self.stage,
            "elapsed_ms": round(((self.finished or monotonic()) - self.started) * 1000),
            "warnings": self.warnings, "error": self.error,
        }
        if self.status == "done":
            from backend.pipeline.export import artifact_url

            payload["manifest_url"] = artifact_url(self.id, "manifest.json")
        return payload


class JobManager:
    def __init__(self, settings):
        self.worker = PersistentWorker(settings)
        self.lock = Lock()
        self.records = {}
        self.active = None
        self.thread = None

    def busy(self):
        with self.lock:
            return self.active is not None

    def create(self, uploads):
        with self.lock:
            if self.active is not None:
                return None
            if len(self.records) >= 3:
                del self.records[next(iter(self.records))]
            job = Job(str(uuid4()), monotonic())
            self.records[job.id] = job
            self.active = job
            self.thread = Thread(target=self.run, args=(job, uploads), daemon=True)
            self.thread.start()
            return job.snapshot()

    def run(self, job, uploads):
        def progress(stage):
            with self.lock:
                job.stage = stage

        with self.lock:
            job.status = "running"
        kind, payload = self.worker.execute("job", uploads, job.id, job.stop, progress)
        with self.lock:
            if job.stop.is_set():
                job.status = "cancelled"
            elif kind == "result":
                job.status = "done"
                job.warnings, job.artifacts = payload
            else:
                job.status = "failed"
                job.error, _ = payload
            job.finished = monotonic()
            self.active = None

    def get(self, job_id):
        with self.lock:
            job = self.records.get(job_id)
            return job.snapshot() if job is not None else None

    def artifact(self, job_id, name):
        with self.lock:
            job = self.records.get(job_id)
            return job.artifacts.get(name) if job is not None else None

    def delete(self, job_id):
        with self.lock:
            job = self.records.get(job_id)
            if job is None:
                return False
            if job is not self.active:
                del self.records[job_id]
                return True
            job.stop.set()
            thread = self.thread
        thread.join()
        return True

    def shutdown(self):
        with self.lock:
            job = self.active
            thread = self.thread
            if job is not None:
                job.stop.set()
        if job is not None:
            thread.join()
        with self.lock:
            self.records.clear()
        self.worker.close()
