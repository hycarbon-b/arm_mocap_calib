#!/usr/bin/env python3
"""Unit & integration tests for UVC MJPEG fast decoder, HikGigEProvider, and MultiprocessCameraPipeline."""

from __future__ import annotations
import os
import sys
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mocap_calib import (
    HikGigEProvider,
    MultiprocessCameraPipeline,
    UVCV4L2Provider,
    decode_mjpeg_fast,
    detect_ir_blobs,
)


def test_decode_mjpeg_fast_centroid_fidelity() -> None:
    uvc = UVCV4L2Provider(width=1280, height=1080, fps=120, raw_mjpeg_passthrough=True, loopback_mjpeg=True, num_loopback_cameras=1)
    dev = uvc.list_devices()[0]["device_id"]
    raw_buf, sw, sh = uvc._loopback_mjpeg_bufs[dev]

    # 1x grayscale vs BGR->GRAY must produce identical sub-pixel centroids
    fr_bgr = cv2.imdecode(raw_buf, cv2.IMREAD_COLOR)
    b_ref = detect_ir_blobs(fr_bgr, thresh=60, max_blobs=2)
    fr_gray = decode_mjpeg_fast(raw_buf, 1280, 1080, grayscale=True, source_w=sw, source_h=sh)
    assert fr_gray.ndim == 2 and fr_gray.shape == (1080, 1280)
    b_fast = detect_ir_blobs(fr_gray, thresh=60, max_blobs=2)
    assert len(b_ref) == 2 and len(b_fast) == 2
    for r, f in zip(b_ref, b_fast):
        assert abs(r["u"] - f["u"]) < 0.05 and abs(r["v"] - f["v"]) < 0.05

    # 2x DCT reduced grayscale decode
    fr_2x = decode_mjpeg_fast(raw_buf, 640, 540, grayscale=True, source_w=sw, source_h=sh)
    assert fr_2x.ndim == 2 and fr_2x.shape == (540, 640)
    b_2x = detect_ir_blobs(fr_2x, thresh=60, max_blobs=2)
    assert len(b_2x) == 2

    # 4x DCT reduced grayscale decode
    fr_4x = decode_mjpeg_fast(raw_buf, 320, 270, grayscale=True, source_w=sw, source_h=sh)
    assert fr_4x.ndim == 2 and fr_4x.shape == (270, 320)
    b_4x = detect_ir_blobs(fr_4x, thresh=60, max_blobs=2)
    assert len(b_4x) == 2
    uvc.close()
    print("[PASS] test_decode_mjpeg_fast_centroid_fidelity")


def test_gige_provider_udp_and_zerocopy() -> None:
    for use_udp in (False, True):
        prov = HikGigEProvider(num_cameras=2, width=1280, height=1024, fps=92.8, allow_loopback=True, use_udp_loopback=use_udp)
        devs = prov.list_devices()
        assert len(devs) == 2
        fr = prov.get_frame_gray(devs[0]["device_id"])
        assert fr.shape == (1024, 1280) and fr.dtype == np.uint8
        blobs = detect_ir_blobs(fr, thresh=60, max_blobs=2)
        assert len(blobs) == 2
        prov.close()
    print("[PASS] test_gige_provider_udp_and_zerocopy")


def test_multiprocess_pipeline_uvc_and_gige() -> None:
    for ptype, cfg in (
        ("uvc_mjpeg", {"num_cameras": 2, "width": 1280, "height": 1080, "downsample": 2.0, "target_fps": 120.0, "raw_mjpeg_passthrough": True, "loopback_mjpeg": True}),
        ("gige", {"num_cameras": 2, "width": 1280, "height": 1024, "downsample": 1.0, "target_fps": 92.8, "use_udp_loopback": True}),
    ):
        res = MultiprocessCameraPipeline(ptype, cfg).run_benchmark(duration_s=0.6)
        assert res["achieved_agg_fps"] > 50.0
        assert len(res["workers"]) == 2
        assert all(w["blob_ok_frames"] > 0 for w in res["workers"])
    print("[PASS] test_multiprocess_pipeline_uvc_and_gige")


if __name__ == "__main__":
    test_decode_mjpeg_fast_centroid_fidelity()
    test_gige_provider_udp_and_zerocopy()
    test_multiprocess_pipeline_uvc_and_gige()
    print("ALL PROVIDER & PIPELINE TESTS PASSED!")
