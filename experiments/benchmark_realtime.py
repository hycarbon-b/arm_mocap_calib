#!/usr/bin/env python3
"""Unified real-time multi-camera benchmark CLI (replaces overlapping benchmark scripts).

Usage:
  python3 experiments/benchmark_realtime.py --suite uvc      # UVC MJPEG before vs after (1x & 2x)
  python3 experiments/benchmark_realtime.py --suite gige     # Hikrobot MV-CA013-A0GM UDP & ZeroCopy
  python3 experiments/benchmark_realtime.py --suite sim      # SimulatedUVCProvider 3D renderer
  python3 experiments/benchmark_realtime.py --suite all      # Run all suites
"""

from __future__ import annotations
import argparse
import json
import os
import platform
import sys
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mocap_calib.parallel_pipeline import MultiprocessCameraPipeline, run_serial_baseline


def _print_row(name: str, r: dict) -> None:
    status = "PASS" if r["meets_realtime_target"] else "BOTTLENECK"
    print(
        f"{name:44s} | {r['achieved_fps_per_cam']:6.1f} / {r['target_fps_per_cam']:5.1f} fps/cam "
        f"(agg {r['achieved_agg_fps']:6.1f} fps) | grab={r['avg_grab_ms']:5.2f}ms "
        f"blob={r['avg_blob_ms']:5.2f}ms | {status}"
    )


def build_scenarios(suite: str, num_cams: int) -> list:
    uvc = [
        ("UVC 1x 1280x1080 BEFORE (BGR+cvt)", "uvc_mjpeg", {"num_cameras": num_cams, "width": 1280, "height": 1080, "downsample": 1.0, "target_fps": 120.0, "raw_mjpeg_passthrough": False, "loopback_mjpeg": True}),
        ("UVC 1x 1280x1080 AFTER  (GRAYSCALE)", "uvc_mjpeg", {"num_cameras": num_cams, "width": 1280, "height": 1080, "downsample": 1.0, "target_fps": 120.0, "raw_mjpeg_passthrough": True, "loopback_mjpeg": True}),
        ("UVC 2x 640x540   BEFORE (BGR+resize)", "uvc_mjpeg", {"num_cameras": num_cams, "width": 1280, "height": 1080, "downsample": 2.0, "target_fps": 120.0, "raw_mjpeg_passthrough": False, "loopback_mjpeg": True}),
        ("UVC 2x 640x540   AFTER  (DCT GRAY/2)", "uvc_mjpeg", {"num_cameras": num_cams, "width": 1280, "height": 1080, "downsample": 2.0, "target_fps": 120.0, "raw_mjpeg_passthrough": True, "loopback_mjpeg": True}),
    ]
    gige = [
        ("GigE(UDP 8KB) 1280x1024@92.8", "gige", {"num_cameras": num_cams, "width": 1280, "height": 1024, "downsample": 1.0, "target_fps": 92.8, "use_udp_loopback": True}),
        ("GigE(ZeroCopy) 1280x1024@92.8", "gige", {"num_cameras": num_cams, "width": 1280, "height": 1024, "downsample": 1.0, "target_fps": 92.8, "use_udp_loopback": False}),
    ]
    sim = [
        ("SimProvider 1280x1080@120", "sim", {"num_cameras": num_cams, "downsample": 1.0, "target_fps": 120.0}),
    ]
    if suite == "uvc":
        return uvc
    if suite == "gige":
        return gige
    if suite == "sim":
        return sim
    return uvc + gige + sim


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time multi-camera parallel benchmark")
    parser.add_argument("--suite", choices=["all", "uvc", "gige", "sim"], default="uvc")
    parser.add_argument("--cams", type=int, default=4)
    parser.add_argument("--duration", type=float, default=2.5)
    parser.add_argument("--save", default="", help="Optional JSON output path")
    args = parser.parse_args()

    host_info = {
        "cpu_count_logical": os.cpu_count(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
    }
    print(f"Host: {host_info} | suite={args.suite} | cams={args.cams} | duration={args.duration}s")
    print("-" * 116)

    records = []
    for label, ptype, cfg in build_scenarios(args.suite, args.cams):
        ser = run_serial_baseline(ptype, cfg, duration_s=args.duration)
        _print_row(f"{label} [Serial]", ser)
        par = MultiprocessCameraPipeline(ptype, cfg).run_benchmark(duration_s=args.duration)
        _print_row(f"{label} [MP-{args.cams}x]", par)
        speedup = par["achieved_agg_fps"] / max(1e-6, ser["achieved_agg_fps"])
        print(f"  -> Speedup: {speedup:.2f}x | Parallel RSS: {par['total_workers_rss_mb']:.1f} MB | Serial RSS: {ser['rss_mb']:.1f} MB\n")
        records.append({"label": label, "provider": ptype, "config": cfg, "serial": ser, "parallel": par, "speedup": round(speedup, 2)})

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump({"host": host_info, "records": records}, f, ensure_ascii=False, indent=2)
        print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
