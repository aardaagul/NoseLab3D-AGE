"""Anonymous worker benchmark. Use only generated images in agent tests."""
import argparse
import csv
import json
import sys
from io import BytesIO
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.jobs import PersistentWorker, Settings

STAGES = ("validate", "landmarks", "fit", "refine", "texture", "export")


def samples(folder):
    if folder is not None:
        result = {}
        for slot in ("front", "right45", "left45"):
            source = next((folder / (slot + ext) for ext in (".jpg", ".png", ".webp")
                           if (folder / (slot + ext)).is_file()), None)
            if source is None:
                raise SystemExit(f"Missing photo slot: {slot}")
            result[slot] = source.read_bytes()
        return result
    from tests.synthetic_views import render_views
    result = {}
    for slot, image in render_views().items():
        raw = BytesIO()
        image.save(raw, format="PNG")
        result[slot] = raw.getvalue()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", action="store_true")
    group.add_argument("--folder", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--require-pixel3dmm", action="store_true")
    options = parser.parse_args()
    if not 2 <= options.runs <= 10:
        parser.error("Choose 2 to 10 runs.")
    data = samples(options.folder)
    worker = PersistentWorker(Settings(adapter="backend.adapters.flame_multiview"))
    rows = []
    try:
        for i in range(options.runs):
            identity = [i + 1, "cold" if i == 0 else "warm"]
            began = perf_counter()
            kind, result = worker.execute("job", data, "benchmark")
            total = round((perf_counter() - began) * 1000, 1)
            if kind != "result":
                rows.append([*identity, "failed", "unknown", *([""] * len(STAGES)), total, result[0]["code"]])
                continue
            manifest = json.loads(result[1]["manifest.json"])
            timing = manifest["timings_ms"]
            pixel = manifest.get("pixel3dmm_used", False)
            print(f"{identity[1]} Pixel3DMM={pixel} pixel3dmm_gpu_ms={timing.get('pixel3dmm_gpu_ms', 0):.1f}")
            error = "pixel3dmm_not_used" if options.require_pixel3dmm and not pixel else ""
            rows.append([*identity, "failed" if error else "ok", manifest["fit_device"],
                         *(round(timing[stage], 1) for stage in STAGES), total, error])
    finally:
        worker.close()
    output = ROOT / "docs" / "benchmark.csv"
    append = options.append and output.exists()
    with output.open("a" if append else "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if not append:
            writer.writerow(["run", "temperature", "status", "device", *(stage + "_ms" for stage in STAGES),
                             "total_worker_ms", "error_code"])
        writer.writerows(rows)
    for row in rows:
        print(row[1], row[2], row[3], row[-2], "ms")
    return int(any(row[2] != "ok" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
