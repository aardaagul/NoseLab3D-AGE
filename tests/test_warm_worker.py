import io
import time
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.jobs import PersistentWorker, Settings
from backend.app.main import create_app
from tests.test_lead_backend import uploads


class WarmTests(unittest.TestCase):
    def test_phone_jpeg_and_video_payload_are_accepted(self):
        with TestClient(create_app(Settings(synthetic=True)), base_url="http://127.0.0.1") as client:
            files = uploads()
            data = io.BytesIO()
            Image.new("RGB", (4032, 3024), (151, 121, 101)).save(data, format="JPEG")
            files["front"] = ("synthetic-phone.jpg", data.getvalue(), "image/jpeg")
            files["video"] = ("synthetic.mp4", b"invalid test clip", "video/mp4")
            response = client.post("/api/jobs", files=files, data={"use_video": "true"})
            self.assertEqual(response.status_code, 202)
            url = f"/api/jobs/{response.json()['job_id']}"
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                job = client.get(url).json()
                if job["status"] == "done":
                    self.assertIn("frame-ancestors 'none'", client.get(url).headers["Content-Security-Policy"])
                    return
                self.assertNotEqual(job["status"], "failed", job)
                time.sleep(0.03)
            self.fail("Job did not finish.")

    def test_two_jobs_share_warm_pid(self):
        worker = PersistentWorker(Settings(synthetic=True))
        self.addCleanup(worker.close)
        payload = {slot: data[1] for slot, data in uploads().items()}
        started = time.perf_counter()
        self.assertEqual(worker.execute("job", payload, "cold")[0], "result")
        cold = time.perf_counter() - started
        pid = worker.pid
        started = time.perf_counter()
        self.assertEqual(worker.execute("job", payload, "warm")[0], "result")
        warm = time.perf_counter() - started
        self.assertIsNotNone(pid)
        self.assertEqual(worker.pid, pid)
        self.assertLess(warm, cold)
        print(f"Warm worker same PID: cold={cold*1000:.1f} ms, warm={warm*1000:.1f} ms")
