#!/usr/bin/env python3
"""Multi-level downsampling benchmark on the 1280x1080 6-camera optical MoCap pipeline.

Compares two real engineering protocols across 5 downsampling levels (1x, 1.5x, 2x, 3x, 4x):
  - Protocol A (Uniform): Both ChArUco init and 850nm IR wand BA run at downsampled resolution.
  - Protocol B (Dual-Stage): Static ChArUco init runs at native 1280x1080 (@ 30fps, low USB load),
    then intrinsics are scaled by 1/d and 850nm IR wand BA + 120fps tracking run at downsampled d×.
"""

from __future__ import annotations
import copy
import json
import os
import sys
import time
from typing import Any, Dict, List
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mocap_calib.ba_solver import detect_ir_blobs, run_joint_bundle_adjustment, triangulate_dlt
from mocap_calib.camera_provider import SimulatedUVCProvider
from mocap_calib.charuco_engine import CharucoEngine
from mocap_calib.templates import BA_SWEEP_PHASES, CHARUCO_GUIDED_POSES, DOWNSAMPLE_LEVELS, RIG_TEMPLATES


def _scale_init_result(init_native: Dict[str, Any], sx: float, sy: float) -> Dict[str, Any]:
    out = copy.deepcopy(init_native)
    for cid, c in out["cameras"].items():
        c["fx"] = float(c["fx"]) * sx
        c["cx"] = float(c["cx"]) * sx
        c["cy"] = float(c["cy"]) * sy
        if "K" in c:
            K = np.array(c["K"], dtype=float)
            K[0, 0] *= sx
            K[1, 1] *= sy
            K[0, 2] *= sx
            K[1, 2] *= sy
            c["K"] = K
    return out


def _scale_charuco_snapshots(snaps_native: List[Dict[str, Any]], sx: float, sy: float, eff_w: int, eff_h: int) -> List[Dict[str, Any]]:
    scaled = []
    for s in snaps_native:
        dets = {}
        for cid, d in s["detections"].items():
            pts = np.array(d["corners"], dtype=np.float64)
            if len(pts) > 0:
                pts = pts * np.array([[sx, sy]], dtype=np.float64)
            dets[cid] = {
                "corners": pts,
                "ids": np.array(d["ids"], dtype=np.int32),
                "count": int(d["count"]),
                "image_size": [eff_w, eff_h],
            }
        scaled.append({"pose_index": s["pose_index"], "pose_id": s["pose_id"], "detections": dets})
    return scaled


def _eval_gt(ba_res: Dict[str, Any], prov: SimulatedUVCProvider, bindings: Dict[str, str], sx: float):
    pos_errs, fx_errs, k1_errs = [], [], []
    for c in ba_res["cameras"]:
        dev = bindings[c["id"]]
        tc = prov.true_cams[dev]
        pos_errs.append(float(np.linalg.norm(np.array(c["world_pos_m"]) - tc["pos"]) * 1000.0))
        fx_gt = tc["fx"] * sx
        fx_errs.append(abs(c["K"][0][0] - fx_gt) / fx_gt * 100.0)
        k1_errs.append(abs(c["dist"][0] - tc["k1"]))
    return float(np.mean(pos_errs)), float(np.mean(fx_errs)), float(np.mean(k1_errs))


def main() -> None:
    tpl = RIG_TEMPLATES["6cam_ceiling_3.2m"]
    charuco = CharucoEngine()

    # Pre-capture native 1x ChArUco snapshots & init for Protocol B (Dual-Stage)
    prov_base = SimulatedUVCProvider(num_cameras=6, seed=2026)
    prov_base.set_camera_params("ALL", {"downsample": 1.0, "fps": 30, "ir_threshold": 60})
    devs_base = prov_base.list_devices()
    bindings_base = {tpl["cameras"][i]["id"]: devs_base[i]["device_id"] for i in range(6)}
    cam_ids = sorted(bindings_base.keys())

    native_snaps = []
    for p_idx, pose_spec in enumerate(CHARUCO_GUIDED_POSES):
        prov_base.set_scene_mode("charuco", charuco_pose_idx=p_idx, scene_source="preset")
        dets = {}
        valid_cams = 0
        for cid in cam_ids:
            det = charuco.detect(prov_base.get_frame(bindings_base[cid]))
            dets[cid] = det
            if det["count"] >= 6:
                valid_cams += 1
        if valid_cams >= pose_spec["min_cams"]:
            native_snaps.append({"pose_index": p_idx, "pose_id": pose_spec["id"], "detections": dets})
    native_init = charuco.initialize_rig(cam_ids, native_snaps, resolution=(1280, 1080))

    results = []
    for lvl in DOWNSAMPLE_LEVELS:
        factor = lvl["factor"]
        label = lvl["label"]
        prov = SimulatedUVCProvider(num_cameras=6, seed=2026)
        prov.set_camera_params("ALL", {"downsample": factor, "fps": 120, "ir_threshold": 60})
        devs = prov.list_devices()
        bindings = {tpl["cameras"][i]["id"]: devs[i]["device_id"] for i in range(6)}
        eff_w, eff_h = prov.get_effective_resolution(devs[0]["device_id"])
        sx, sy = eff_w / 1280.0, eff_h / 1080.0

        # 1. Measure real MJPG frame sizes & decode+blob latency
        prov.set_scene_mode("charuco", charuco_pose_idx=0, scene_source="preset")
        ch_sizes = []
        for cid in cam_ids:
            ok, buf = cv2.imencode(".jpg", prov.get_frame(bindings[cid]), [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            assert ok
            ch_sizes.append(len(buf))
        ch_kb = float(np.mean(ch_sizes)) / 1024.0

        prov.set_scene_mode("wand", wand_phase_idx=0, wand_step=3, scene_source="preset")
        ir_sizes, proc_ms = [], []
        for cid in cam_ids:
            ok, buf = cv2.imencode(".jpg", prov.get_frame(bindings[cid]), [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            assert ok
            ir_sizes.append(len(buf))
            raw = buf.tobytes()
            t0 = time.perf_counter()
            for _ in range(10):
                dec = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                _ = detect_ir_blobs(dec, thresh=60, max_blobs=2)
            proc_ms.append((time.perf_counter() - t0) * 1000.0 / 10.0)
        ir_kb = float(np.mean(ir_sizes)) / 1024.0
        dec_blob_ms = float(np.mean(proc_ms))

        bw_ch_30 = 6 * ch_kb * 1024 * 8 * 30 / 1e6
        bw_ch_60 = 6 * ch_kb * 1024 * 8 * 60 / 1e6
        bw_ir_60 = 6 * ir_kb * 1024 * 8 * 60 / 1e6
        bw_ir_120 = 6 * ir_kb * 1024 * 8 * 120 / 1e6

        # 2. Capture 54 downsampled IR wand frames (shared by Protocol A & B)
        wand_frames = []
        vis_counts = []
        for ph_idx, ph in enumerate(BA_SWEEP_PHASES):
            for step in range(ph["target_frames"]):
                prov.set_scene_mode("wand", wand_phase_idx=ph_idx, wand_step=step, scene_source="preset")
                frame_blobs = {}
                c2 = 0
                for cid in cam_ids:
                    blobs = detect_ir_blobs(prov.get_frame(bindings[cid]), thresh=60, max_blobs=2)
                    frame_blobs[cid] = blobs
                    if len(blobs) == 2:
                        c2 += 1
                if c2 >= 2:
                    wand_frames.append({"phase_index": ph_idx, "step": step, "blobs": frame_blobs})
                    vis_counts.append(c2)

        # 3. Protocol A: Uniform downsampled ChArUco + IR Wand BA
        snaps_a = []
        total_corners_a = 0
        for p_idx, pose_spec in enumerate(CHARUCO_GUIDED_POSES):
            prov.set_scene_mode("charuco", charuco_pose_idx=p_idx, scene_source="preset")
            dets = {}
            valid_cams = 0
            for cid in cam_ids:
                det = charuco.detect(prov.get_frame(bindings[cid]))
                dets[cid] = det
                total_corners_a += det["count"]
                if det["count"] >= 6:
                    valid_cams += 1
            if valid_cams >= pose_spec["min_cams"]:
                snaps_a.append({"pose_index": p_idx, "pose_id": pose_spec["id"], "detections": dets})

        proto_a: Dict[str, Any] = {
            "status": "CHARUCO_FAIL",
            "charuco_valid_poses": len(snaps_a),
            "charuco_total_corners": total_corners_a,
            "final_reproj_px": None,
            "final_reproj_native_eq_px": None,
            "wand_mean_mm": None,
            "wand_std_mm": None,
            "gt_pos_err_mm": None,
        }
        if any(s["pose_index"] == 0 for s in snaps_a):
            init_a = charuco.initialize_rig(cam_ids, snaps_a, resolution=(eff_w, eff_h))
            if len(init_a["missing_cams"]) == 0 and len(wand_frames) >= 10:
                ba_a = run_joint_bundle_adjustment(charuco, init_a, snaps_a, wand_frames, wand_length_mm=250.0)
                pos_e, fx_e, k1_e = _eval_gt(ba_a, prov, bindings, sx)
                proto_a.update({
                    "status": "OK",
                    "final_reproj_px": round(ba_a["mean_reproj_rmse_px"], 4),
                    "final_reproj_native_eq_px": round(ba_a["mean_reproj_rmse_px"] / sx, 4),
                    "wand_mean_mm": round(ba_a["wand_recovered_mean_mm"], 3),
                    "wand_std_mm": round(ba_a["wand_recovered_std_mm"], 3),
                    "gt_pos_err_mm": round(pos_e, 2),
                    "gt_fx_err_pct": round(fx_e, 3),
                    "gt_k1_err": round(k1_e, 4),
                })

        # 4. Protocol B: Dual-stage (Native 1x ChArUco init + Downsampled d× IR Wand BA & Tracking)
        init_b = _scale_init_result(native_init, sx, sy)
        snaps_b = _scale_charuco_snapshots(native_snaps, sx, sy, eff_w, eff_h)
        t_b0 = time.perf_counter()
        ba_b = run_joint_bundle_adjustment(charuco, init_b, snaps_b, wand_frames, wand_length_mm=250.0)
        ba_b_time = time.perf_counter() - t_b0
        pos_b, fx_b, k1_b = _eval_gt(ba_b, prov, bindings, sx)

        row = {
            "factor": factor,
            "label": label,
            "resolution": [eff_w, eff_h],
            "megapixels": round(eff_w * eff_h / 1e6, 3),
            "pixel_ratio_pct": round((eff_w * eff_h) / (1280 * 1080) * 100.0, 1),
            "wand_valid_frames": len(wand_frames),
            "wand_avg_cams_visible": round(float(np.mean(vis_counts)), 2) if vis_counts else 0.0,
            "mjpg_charuco_kb": round(ch_kb, 1),
            "mjpg_ir_kb": round(ir_kb, 1),
            "usb6_charuco_30fps_mbps": round(bw_ch_30, 1),
            "usb6_charuco_60fps_mbps": round(bw_ch_60, 1),
            "usb6_ir_60fps_mbps": round(bw_ir_60, 1),
            "usb6_ir_120fps_mbps": round(bw_ir_120, 1),
            "fits_single_usb2_ir120": bw_ir_120 <= 320.0,
            "decode_blob_ms_per_cam": round(dec_blob_ms, 2),
            "ba_solve_time_s": round(ba_b_time, 2),
            "protocol_a_uniform": proto_a,
            "protocol_b_dualstage": {
                "status": "OK",
                "final_reproj_px": round(ba_b["mean_reproj_rmse_px"], 4),
                "final_reproj_native_eq_px": round(ba_b["mean_reproj_rmse_px"] / sx, 4),
                "wand_mean_mm": round(ba_b["wand_recovered_mean_mm"], 3),
                "wand_std_mm": round(ba_b["wand_recovered_std_mm"], 3),
                "wand_bias_mm": round(abs(ba_b["wand_recovered_mean_mm"] - 250.0), 3),
                "gt_pos_err_mm": round(pos_b, 2),
                "gt_fx_err_pct": round(fx_b, 3),
                "gt_k1_err": round(k1_b, 4),
            },
        }
        results.append(row)
        print(
            f"{label:22s} | Wand {row['wand_valid_frames']}/54 (avg {row['wand_avg_cams_visible']} cam) | "
            f"USB6 IR@120={row['usb6_ir_120fps_mbps']:5.1f} Mbps | Dec+Blob={row['decode_blob_ms_per_cam']:4.2f} ms | "
            f"ProtoA={proto_a['status']} ({proto_a['charuco_valid_poses']}/7) | "
            f"ProtoB: eqRMSE={row['protocol_b_dualstage']['final_reproj_native_eq_px']:.3f}px, "
            f"Wand={row['protocol_b_dualstage']['wand_mean_mm']:.2f}±{row['protocol_b_dualstage']['wand_std_mm']:.3f}mm, "
            f"GTpos={row['protocol_b_dualstage']['gt_pos_err_mm']:.2f}mm"
        )

    out_dir = os.path.join(ROOT, "data", "experiments")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "downsample_1280x1080_results.json")
    payload = {
        "sensor_native": [1280, 1080],
        "rig_template": "6cam_ceiling_3.2m",
        "wand_length_mm": 250.0,
        "usb2_usable_limit_mbps": 384.0,
        "usb2_safe_margin_mbps": 320.0,
        "levels": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
