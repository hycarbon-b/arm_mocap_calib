#!/usr/bin/env python3
"""Cross-platform launcher for ARM MoCap Auto-Calibration Console (Linux / ARM / macOS / Windows)."""

from __future__ import annotations
import argparse
import os
import sys
import threading
import time
import webbrowser


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="arm-mocap-calib",
        description="ARM Multi-Camera Optical MoCap Calibration Console",
    )
    p.add_argument("--host", default=os.environ.get("MOCAP_HOST", "0.0.0.0"), help="Bind host (default: 0.0.0.0)")
    p.add_argument("--port", type=int, default=int(os.environ.get("MOCAP_PORT", "8000")), help="HTTP port (default: 8000)")
    p.add_argument(
        "--mode",
        choices=["auto", "virtual", "hardware"],
        default=os.environ.get("MOCAP_MODE", "auto"),
        help="Camera provider mode: auto (default), virtual (6-cam 3D lab sim), or hardware (USB UVC)",
    )
    p.add_argument("--open", action="store_true", help="Automatically open Web UI in default browser")
    return p.parse_args()


def _open_browser_later(url: str, delay: float = 1.2) -> None:
    def _worker() -> None:
        time.sleep(delay)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


def main() -> None:
    args = parse_args()
    if args.mode == "virtual":
        os.environ["MOCAP_SIM"] = "1"
    elif args.mode == "hardware":
        os.environ["MOCAP_SIM"] = "0"
    elif "MOCAP_SIM" not in os.environ:
        os.environ["MOCAP_SIM"] = "auto"

    # Support PyInstaller frozen bundles as well as source checkouts
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundle_dir = sys._MEIPASS  # type: ignore[attr-defined]
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        web_dir = os.path.join(bundle_dir, "web")
        data_dir = os.path.join(exe_dir, "data", "calibrations")
    else:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        web_dir = os.path.join(base_dir, "web")
        data_dir = os.path.join(base_dir, "data", "calibrations")

    import uvicorn
    from mocap_calib.server import create_app

    app = create_app(data_dir=data_dir, web_dir=web_dir)

    browse_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{browse_host}:{args.port}"
    print(f"[arm-mocap-calib] Mode={os.environ['MOCAP_SIM']} | Listening on {url}")

    if args.open:
        _open_browser_later(url)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
