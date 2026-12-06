"""Remove project-owned temporary data after the local server has stopped."""
import argparse
import shutil
from pathlib import Path
from tempfile import gettempdir
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]


def within(path, root):
    return path.exists() and not path.is_symlink() and not path.is_junction() and path.resolve().is_relative_to(root)


def targets():
    runtime = ROOT / "runtime"
    if within(runtime, ROOT):
        yield runtime
    venv = ROOT / ".venv"
    if within(venv, ROOT):
        for file in venv.glob("qa-render-*.png"):
            if within(file, venv):
                yield file
    temporary = Path(gettempdir()).resolve()
    for folder in temporary.glob("noselab-worker-*"):
        if within(folder, temporary):
            marker = folder / ".noselab-owner"
            if within(marker, folder) and marker.read_text(encoding="utf-8") == str(ROOT):
                yield folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    if not options.dry_run:
        opener = build_opener(ProxyHandler({}))
        try:
            with opener.open("http://127.0.0.1:8000/api/health", timeout=0.5):
                raise SystemExit("Stop the local server before purging temporary data.")
        except (URLError, TimeoutError):
            pass
    cleaned = 0
    for path in targets():
        cleaned += 1
        if not options.dry_run:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    print(f"{cleaned} temporary targets" + (" (dry run)" if options.dry_run else " removed"))


if __name__ == "__main__":
    main()
