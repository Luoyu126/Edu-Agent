"""One-command local dev launcher for backend + frontend."""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ChronosTutor backend and frontend together.")
    parser.add_argument("--backend-port", default="8000", help="Backend API port (default: 8000)")
    parser.add_argument("--frontend-port", default="5173", help="Frontend dev server port (default: 5173)")
    parser.add_argument(
        "--skip-frontend-install",
        action="store_true",
        help="Skip npm install check before launching frontend",
    )
    return parser.parse_args()


def _ensure_tools() -> None:
    if shutil.which("npm") is None:
        raise RuntimeError("npm is required but was not found in PATH.")


def _ensure_frontend_deps(skip_install: bool) -> None:
    if skip_install:
        return

    node_modules = WEB_DIR / "node_modules"
    if node_modules.exists():
        return

    print("[dev] Installing frontend dependencies (first run)...")
    result = subprocess.run(["npm", "install"], cwd=WEB_DIR, check=False)
    if result.returncode != 0:
        raise RuntimeError("npm install failed. Please fix npm errors and retry.")


def _stream_output(process: subprocess.Popen[str], prefix: str) -> threading.Thread:
    def _reader() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            print(f"[{prefix}] {line.rstrip()}")

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    return thread


def _terminate(process: subprocess.Popen[str] | None, name: str) -> None:
    if process is None or process.poll() is not None:
        return
    print(f"[dev] Stopping {name}...")
    process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=3)


def main() -> None:
    args = _parse_args()
    _ensure_tools()
    _ensure_frontend_deps(skip_install=args.skip_frontend_install)

    env = os.environ.copy()
    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "api.app:app",
        "--reload",
        "--host",
        "0.0.0.0",
        "--port",
        str(args.backend_port),
    ]
    frontend_cmd = [
        "npm",
        "run",
        "dev",
        "--",
        "--host",
        "0.0.0.0",
        "--port",
        str(args.frontend_port),
    ]

    backend: subprocess.Popen[str] | None = None
    frontend: subprocess.Popen[str] | None = None
    stop = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        if stop.is_set():
            return
        stop.set()
        print(f"\n[dev] Received signal {signum}, shutting down...")
        _terminate(frontend, "frontend")
        _terminate(backend, "backend")
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    print("[dev] Starting ChronosTutor services...")
    print(f"[dev] Backend:  http://127.0.0.1:{args.backend_port}")
    print(f"[dev] Frontend: http://127.0.0.1:{args.frontend_port}")

    try:
        backend = subprocess.Popen(
            backend_cmd,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        _stream_output(backend, "backend")

        frontend = subprocess.Popen(
            frontend_cmd,
            cwd=ROOT / "web",
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        _stream_output(frontend, "frontend")

        while True:
            if backend.poll() is not None:
                code = backend.returncode
                _terminate(frontend, "frontend")
                raise RuntimeError(f"Backend exited unexpectedly with code {code}.")

            if frontend.poll() is not None:
                code = frontend.returncode
                _terminate(backend, "backend")
                raise RuntimeError(f"Frontend exited unexpectedly with code {code}.")

            stop.wait(timeout=0.5)
    except Exception as exc:
        _terminate(frontend, "frontend")
        _terminate(backend, "backend")
        print(f"[dev] Error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
