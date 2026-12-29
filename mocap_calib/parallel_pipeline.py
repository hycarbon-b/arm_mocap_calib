"""4-worker multiprocessing parallel capture & IR blob extraction pipeline.

Each camera runs in its own OS process (bypassing Python's GIL), letting OpenCV
manage its own internal thread pool automatically. Only lightweight 2D blob centroids and timing
metrics are sent back to the main process (zero cross-process image copies).
"""

from __future__ import annotations
import multiprocessing as mp
import os
import resource
import time
from typing import Any, Dict, List
import numpy as np

from .ba_solver import detect_ir_blobs
from .camera_provider import SimulatedUVCProvider, UVCV4L2Provider
from .gige_provider import HikGigEProvider


def _make_provider(provider_type: str, cfg: Dict[str, Any]):
    if provider_type == "sim":
        prov = SimulatedUVCProvider(
            num_cameras=int(cfg.get("num_cameras", 4)),
            seed=int(cfg.get("seed", 2026)),
        )
        prov.set_camera_params(
            "ALL",
            {
                "downsample": float(cfg.get("downsample", 1.0)),
                "fps": int(cfg.get("target_fps", 120)),
                "ir_threshold": int(cfg.get("ir_threshold", 60)),
            },
        )
        prov.set_scene_mode("wand", wand_phase_idx=0, wand_step=3, scene_source="preset")
        return prov
    if provider_type == "gige":
        prov = HikGigEProvider(
            num_cameras=int(cfg.get("num_cameras", 4)),
            width=int(cfg.get("width", 1280)),
            height=int(cfg.get("height", 1024)),
            fps=float(cfg.get("target_fps", 92.8)),
            allow_loopback=True,
            use_udp_loopback=bool(cfg.get("use_udp_loopback", True)),
            seed=int(cfg.get("seed", 2026)),
        )
        prov.set_camera_params(
            "ALL",
            {
                "downsample": float(cfg.get("downsample", 1.0)),
                "fps": float(cfg.get("target_fps", 92.8)),
                "ir_threshold": int(cfg.get("ir_threshold", 60)),
            },
        )
        return prov
    if provider_type == "uvc_mjpeg":
        prov = UVCV4L2Provider(
            width=int(cfg.get("width", 1280)),
            height=int(cfg.get("height", 1080)),
            fps=int(cfg.get("target_fps", 120)),
            raw_mjpeg_passthrough=bool(cfg.get("raw_mjpeg_passthrough", True)),
            loopback_mjpeg=bool(cfg.get("loopback_mjpeg", True)),
            num_loopback_cameras=int(cfg.get("num_cameras", 4)),
            jpeg_quality=int(cfg.get("jpeg_quality", 82)),
            seed=int(cfg.get("seed", 2026)),
        )
        prov.set_camera_params(
            "ALL",
            {
                "downsample": float(cfg.get("downsample", 1.0)),
                "fps": int(cfg.get("target_fps", 120)),
                "ir_threshold": int(cfg.get("ir_threshold", 60)),
            },
        )
        return prov
    raise ValueError(f"Unsupported provider_type: {provider_type}")


def _camera_worker_main(
    cam_index: int,
    provider_type: str,
    cfg: Dict[str, Any],
    ready_evt: Any,
    start_evt: Any,
    stop_evt: Any,
    result_q: Any,
) -> None:
    """Dedicated OS process for a single camera: grab frame + unmodified detect_ir_blobs."""
    prov = _make_provider(provider_type, cfg)
    devs = prov.list_devices()
    dev_id = devs[cam_index]["device_id"]
    thresh = int(cfg.get("ir_threshold", 60))
    target_fps = float(cfg.get("target_fps", 120.0))
    paced = bool(cfg.get("paced", False))
    frame_period = 1.0 / target_fps if target_fps > 0 else 0.0

    # Warmup 5 frames before signaling ready
    for _ in range(5):
        fr = prov.get_frame_gray(dev_id)
        _ = detect_ir_blobs(fr, thresh=thresh, max_blobs=2)

    ready_evt.set()
    start_evt.wait()

    grab_ms_list: List[float] = []
    blob_ms_list: List[float] = []
    total_ms_list: List[float] = []
    deadline_misses = 0
    blob_ok = 0
    seq = 0
    t_run_start = time.perf_counter()
    next_deadline = t_run_start

    while not stop_evt.is_set():
        t0 = time.perf_counter()
        frame = prov.get_frame_gray(dev_id)
        t1 = time.perf_counter()
        blobs = detect_ir_blobs(frame, thresh=thresh, max_blobs=2)
        t2 = time.perf_counter()

        g_ms = (t1 - t0) * 1000.0
        b_ms = (t2 - t1) * 1000.0
        tot_ms = (t2 - t0) * 1000.0
        grab_ms_list.append(g_ms)
        blob_ms_list.append(b_ms)
        total_ms_list.append(tot_ms)
        if tot_ms > frame_period * 1000.0:
            deadline_misses += 1
        if len(blobs) >= 1:
            blob_ok += 1
        seq += 1

        if paced and frame_period > 0:
            next_deadline += frame_period
            rem = next_deadline - time.perf_counter()
            if rem > 0:
                time.sleep(rem)

    elapsed = time.perf_counter() - t_run_start
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    if hasattr(prov, "close"):
        prov.close()

    def _stats(arr: List[float]) -> Dict[str, float]:
        if not arr:
            return {"mean": 0.0, "p95": 0.0, "p99": 0.0}
        a = np.array(arr, dtype=np.float64)
        return {
            "mean": round(float(a.mean()), 3),
            "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3),
        }

    result_q.put({
        "cam_index": cam_index,
        "device_id": dev_id,
        "pid": os.getpid(),
        "frames": seq,
        "elapsed_s": round(elapsed, 4),
        "achieved_fps": round(seq / max(1e-6, elapsed), 2),
        "grab_ms": _stats(grab_ms_list),
        "blob_ms": _stats(blob_ms_list),
        "total_ms": _stats(total_ms_list),
        "deadline_misses": deadline_misses,
        "deadline_miss_pct": round(deadline_misses / max(1, seq) * 100.0, 2),
        "blob_ok_frames": blob_ok,
        "rss_mb": round(rss_mb, 1),
    })


class MultiprocessCameraPipeline:
    """Runs N camera workers (default 4) in separate processes to bypass GIL."""

    def __init__(self, provider_type: str, cfg: Dict[str, Any]):
        self.provider_type = provider_type
        self.cfg = dict(cfg)
        self.num_workers = int(cfg.get("num_cameras", 4))

    def run_benchmark(self, duration_s: float = 3.0) -> Dict[str, Any]:
        ctx = mp.get_context("spawn")
        ready_evts = [ctx.Event() for _ in range(self.num_workers)]
        start_evt = ctx.Event()
        stop_evt = ctx.Event()
        result_q = ctx.Queue()

        procs = []
        for idx in range(self.num_workers):
            p = ctx.Process(
                target=_camera_worker_main,
                args=(idx, self.provider_type, self.cfg, ready_evts[idx], start_evt, stop_evt, result_q),
                daemon=True,
            )
            p.start()
            procs.append(p)

        for ev in ready_evts:
            ev.wait(timeout=30.0)

        t0 = time.perf_counter()
        start_evt.set()
        time.sleep(duration_s)
        stop_evt.set()
        wall_s = time.perf_counter() - t0

        worker_results = [result_q.get(timeout=15.0) for _ in range(self.num_workers)]
        for p in procs:
            p.join(timeout=10.0)

        worker_results.sort(key=lambda r: r["cam_index"])
        agg_fps = sum(r["achieved_fps"] for r in worker_results)
        per_cam_fps = agg_fps / self.num_workers
        target_fps = float(self.cfg.get("target_fps", 120.0))
        total_rss_mb = sum(r["rss_mb"] for r in worker_results)

        return {
            "mode": "multiprocessing_4workers",
            "provider": self.provider_type,
            "num_cameras": self.num_workers,
            "target_fps_per_cam": target_fps,
            "target_agg_fps": round(target_fps * self.num_workers, 1),
            "wall_s": round(wall_s, 3),
            "achieved_fps_per_cam": round(per_cam_fps, 2),
            "achieved_agg_fps": round(agg_fps, 2),
            "meets_realtime_target": per_cam_fps >= target_fps * 0.95,
            "avg_grab_ms": round(float(np.mean([r["grab_ms"]["mean"] for r in worker_results])), 3),
            "avg_blob_ms": round(float(np.mean([r["blob_ms"]["mean"] for r in worker_results])), 3),
            "avg_total_ms": round(float(np.mean([r["total_ms"]["mean"] for r in worker_results])), 3),
            "p95_total_ms": round(float(np.mean([r["total_ms"]["p95"] for r in worker_results])), 3),
            "total_workers_rss_mb": round(total_rss_mb, 1),
            "workers": worker_results,
        }


def run_serial_baseline(provider_type: str, cfg: Dict[str, Any], duration_s: float = 3.0) -> Dict[str, Any]:
    """Serial baseline (1 process, for-loop over 4 cameras) for apples-to-apples comparison."""
    prov = _make_provider(provider_type, cfg)
    devs = prov.list_devices()[: int(cfg.get("num_cameras", 4))]
    dev_ids = [d["device_id"] for d in devs]
    thresh = int(cfg.get("ir_threshold", 60))
    target_fps = float(cfg.get("target_fps", 120.0))

    # Warmup
    for _ in range(3):
        for dev_id in dev_ids:
            _ = detect_ir_blobs(prov.get_frame_gray(dev_id), thresh=thresh, max_blobs=2)

    grab_ms_list: List[float] = []
    blob_ms_list: List[float] = []
    cycle_ms_list: List[float] = []
    cycles = 0
    t_start = time.perf_counter()
    while (time.perf_counter() - t_start) < duration_s:
        tc0 = time.perf_counter()
        for dev_id in dev_ids:
            t0 = time.perf_counter()
            frame = prov.get_frame_gray(dev_id)
            t1 = time.perf_counter()
            _ = detect_ir_blobs(frame, thresh=thresh, max_blobs=2)
            t2 = time.perf_counter()
            grab_ms_list.append((t1 - t0) * 1000.0)
            blob_ms_list.append((t2 - t1) * 1000.0)
        cycle_ms_list.append((time.perf_counter() - tc0) * 1000.0)
        cycles += 1
    elapsed = time.perf_counter() - t_start
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    if hasattr(prov, "close"):
        prov.close()

    per_cam_fps = cycles / max(1e-6, elapsed)
    agg_fps = per_cam_fps * len(dev_ids)
    return {
        "mode": "serial_1process",
        "provider": provider_type,
        "num_cameras": len(dev_ids),
        "target_fps_per_cam": target_fps,
        "target_agg_fps": round(target_fps * len(dev_ids), 1),
        "wall_s": round(elapsed, 3),
        "achieved_fps_per_cam": round(per_cam_fps, 2),
        "achieved_agg_fps": round(agg_fps, 2),
        "meets_realtime_target": per_cam_fps >= target_fps * 0.95,
        "avg_grab_ms": round(float(np.mean(grab_ms_list)), 3),
        "avg_blob_ms": round(float(np.mean(blob_ms_list)), 3),
        "avg_cycle_4cam_ms": round(float(np.mean(cycle_ms_list)), 3),
        "p95_cycle_4cam_ms": round(float(np.percentile(cycle_ms_list, 95)), 3),
        "rss_mb": round(rss_mb, 1),
    }
