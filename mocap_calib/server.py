"""FastAPI backend for ARM Multi-Camera Optical MoCap Calibration Web GUI."""

from __future__ import annotations
import os
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from .ba_solver import detect_ir_blobs, run_joint_bundle_adjustment
from .camera_provider import CameraProvider, DEFAULT_CAM_PARAMS, SimulatedUVCProvider, UVCV4L2Provider
from .charuco_engine import CharucoEngine
from .profile_store import ProfileStore
from .templates import (
    BA_SWEEP_PHASES,
    CHARUCO_GUIDED_POSES,
    CHARUCO_SPEC,
    DOWNSAMPLE_LEVELS,
    RIG_TEMPLATES,
    SENSOR_NATIVE_RES,
    WAND_LENGTH_MM,
)


class TemplateSelectReq(BaseModel):
    template_id: str


class BindReq(BaseModel):
    slot_id: str
    device_id: str


class UnbindReq(BaseModel):
    slot_id: str


class CharucoPoseReq(BaseModel):
    pose_index: int


class BACapturePhaseReq(BaseModel):
    phase_index: int
    num_frames: Optional[int] = None


class SaveProfileReq(BaseModel):
    profile_name: str
    display_name: Optional[str] = None
    set_active: bool = True


class ActivateProfileReq(BaseModel):
    profile_name: str


class SystemModeReq(BaseModel):
    mode: str  # "sim" | "hardware"
    num_cameras: int = 6
    seed: int = 2026


class SimPosePayload(BaseModel):
    x: Optional[float] = None
    y: Optional[float] = None
    z: Optional[float] = None
    roll_deg: Optional[float] = None
    pitch_deg: Optional[float] = None
    yaw_deg: Optional[float] = None


class SimAutoSweepPayload(BaseModel):
    enabled: bool = False
    phase_index: int = 0
    speed_hz: float = 0.5



class CameraParamsReq(BaseModel):
    device_id: Optional[str] = "ALL"
    exposure_ms: Optional[float] = None
    gain_db: Optional[float] = None
    gamma: Optional[float] = None
    ir_threshold: Optional[int] = None
    fps: Optional[int] = None
    downsample: Optional[float] = None
    reset: bool = False


class SimSceneUpdateReq(BaseModel):
    object_type: Optional[str] = None  # "charuco" | "wand" | "idle"
    pose: Optional[SimPosePayload] = None
    auto_sweep: Optional[SimAutoSweepPayload] = None
    noise_enabled: Optional[bool] = None
    preset_id: Optional[str] = None


class CalibrationSession:
    def __init__(self, provider: CameraProvider, store: ProfileStore) -> None:
        self.provider = provider
        self.store = store
        self.charuco = CharucoEngine()
        self.template_id = "6cam_ceiling_3.2m"
        self.bindings: Dict[str, str] = {}
        self.current_charuco_pose = 0
        self.charuco_snapshots: Dict[int, Dict[str, Any]] = {}
        self.init_result: Optional[Dict[str, Any]] = None
        self.wand_frames: List[Dict[str, Any]] = []
        self.ba_phase_counts: Dict[int, int] = {p["index"]: 0 for p in BA_SWEEP_PHASES}
        self.last_solve: Optional[Dict[str, Any]] = None

    @property
    def is_simulated(self) -> bool:
        return isinstance(self.provider, SimulatedUVCProvider)

    def reset_captures(self) -> None:
        self.charuco_snapshots.clear()
        self.init_result = None
        self.wand_frames.clear()
        self.ba_phase_counts = {p["index"]: 0 for p in BA_SWEEP_PHASES}
        self.last_solve = None

    def switch_provider(self, mode: str, num_cameras: int = 6, seed: int = 2026) -> None:
        if mode == "sim":
            self.provider = SimulatedUVCProvider(num_cameras=num_cameras, seed=seed)
        elif mode == "hardware":
            self.provider = UVCV4L2Provider()
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        self.bindings.clear()
        self.reset_captures()

    def active_slots(self) -> List[Dict[str, Any]]:
        return RIG_TEMPLATES[self.template_id]["cameras"]

    def build_profile_payload(self, profile_name: str, display_name: Optional[str] = None) -> Dict[str, Any]:
        if not self.last_solve:
            raise ValueError("No solved calibration available yet.")
        tpl = RIG_TEMPLATES[self.template_id]
        slot_meta = {s["id"]: s for s in tpl["cameras"]}
        cams_json = []
        for c in self.last_solve["cameras"]:
            cid = c["id"]
            sm = slot_meta.get(cid, {})
            cams_json.append({
                "id": cid,
                "label": sm.get("label", cid),
                "usb_by_path": self.bindings.get(cid, f"unbound://{cid}"),
                "resolution": list(self.provider.get_effective_resolution(self.bindings.get(cid))),
                "fps": sm.get("fps", 120),
                "K": c["K"],
                "dist": c["dist"],
                "R": c["R"],
                "t": c["t"],
                "world_pos_m": c["world_pos_m"],
                "reproj_rmse_px": c["reproj_rmse_px"],
            })
        return {
            "schema_version": "1.0",
            "profile_name": profile_name,
            "display_name": display_name or profile_name,
            "rig_template": self.template_id,
            "volume_m": tpl["volume_m"],
            "calibration_meta": {
                "charuco": CHARUCO_SPEC,
                "wand_length_mm": WAND_LENGTH_MM,
                "mean_reproj_rmse_px": self.last_solve["mean_reproj_rmse_px"],
                "init_reproj_rmse_px": self.last_solve["init_reproj_rmse_px"],
                "scale_mean_mm": self.last_solve["wand_recovered_mean_mm"],
                "scale_std_mm": self.last_solve["wand_recovered_std_mm"],
                "num_charuco_obs": self.last_solve["num_charuco_obs"],
                "num_wand_frames": self.last_solve["num_wand_frames"],
            },
            "cameras": cams_json,
        }


def _compute_sim_visibility(session: CalibrationSession) -> Dict[str, Any]:
    """Run real OpenCV ChArUco / IR blob detection across simulated cameras to report live visibility."""
    prov = session.provider
    if not isinstance(prov, SimulatedUVCProvider):
        return {"visible_cams": 0, "total_cams": 0, "per_cam": {}}

    # Use active bindings if present; otherwise evaluate all virtual devices by their nominal slots
    cam_pairs = sorted(session.bindings.items()) if session.bindings else [
        (d["hint_slot"], d["device_id"]) for d in prov.list_devices()
    ]
    per_cam: Dict[str, int] = {}
    visible = 0
    for slot_id, dev_id in cam_pairs:
        frame = prov.get_frame(dev_id)
        if prov.mode == "charuco":
            cnt = session.charuco.detect(frame)["count"]
            per_cam[slot_id] = cnt
            if cnt >= 6:
                visible += 1
        elif prov.mode == "wand":
            th = int(prov.get_camera_params(dev_id).get('ir_threshold', 60))
            cnt = len(detect_ir_blobs(frame, thresh=th, max_blobs=2))
            per_cam[slot_id] = cnt
            if cnt == 2:
                visible += 1
        else:
            per_cam[slot_id] = 0
    return {
        "visible_cams": visible,
        "total_cams": len(cam_pairs),
        "unit": "pts" if prov.mode == "charuco" else "blobs",
        "per_cam": per_cam,
    }


def create_app(
    provider: Optional[CameraProvider] = None,
    data_dir: Optional[str] = None,
    web_dir: Optional[str] = None,
) -> FastAPI:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = data_dir or os.path.join(base_dir, "data", "calibrations")
    web_dir = web_dir or os.path.join(base_dir, "web")

    if provider is None:
        sim_env = os.environ.get("MOCAP_SIM", "auto").lower()
        if sim_env in ("1", "true", "sim"):
            provider = SimulatedUVCProvider(num_cameras=6)
        elif sim_env in ("0", "false", "hardware"):
            provider = UVCV4L2Provider()
        else:
            hw = UVCV4L2Provider()
            provider = hw if hw.list_devices() else SimulatedUVCProvider(num_cameras=6)

    store = ProfileStore(data_dir)
    session = CalibrationSession(provider, store)
    app = FastAPI(title="ARM MoCap Auto-Calibration Console", version="0.2.0")
    app.state.session = session

    @app.get("/")
    def index():
        idx_path = os.path.join(web_dir, "index.html")
        if not os.path.exists(idx_path):
            raise HTTPException(404, "web/index.html not found")
        return FileResponse(idx_path)

    @app.get("/vendor/{filename}")
    def vendor_asset(filename: str):
        safe_name = os.path.basename(filename)
        if safe_name != filename or not safe_name.endswith(".js"):
            raise HTTPException(404, "Vendor asset not found")
        asset_path = os.path.join(web_dir, "vendor", safe_name)
        if not os.path.isfile(asset_path):
            raise HTTPException(404, f"Vendor asset not found: {safe_name}")
        return FileResponse(asset_path, media_type="application/javascript")

    @app.get("/api/state")
    def get_state():
        tpl = RIG_TEMPLATES[session.template_id]
        active_name = store.get_active_name()
        active_profile_data = None
        if active_name:
            try:
                active_profile_data = store.load_profile(active_name)
            except FileNotFoundError:
                active_profile_data = None
        return {
            "provider_mode": "sim" if session.is_simulated else "hardware",
            "is_simulated": session.is_simulated,
            "sim_scene": session.provider.get_scene_state() if session.is_simulated else None,
            "camera_params": session.provider.get_camera_params(),
            "downsample_levels": DOWNSAMPLE_LEVELS,
            "sensor_native_res": SENSOR_NATIVE_RES,
            "template_id": session.template_id,
            "template": tpl,
            "templates": list(RIG_TEMPLATES.values()),
            "bindings": session.bindings,
            "current_charuco_pose": session.current_charuco_pose,
            "charuco_poses": CHARUCO_GUIDED_POSES,
            "captured_charuco_indices": sorted(session.charuco_snapshots.keys()),
            "has_init": session.init_result is not None,
            "ba_phases": BA_SWEEP_PHASES,
            "ba_phase_counts": session.ba_phase_counts,
            "total_wand_frames": len(session.wand_frames),
            "last_solve": session.last_solve,
            "active_profile": active_name,
            "active_profile_data": active_profile_data,
            "profiles": store.list_profiles(),
        }

    @app.post("/api/system/mode")
    def switch_system_mode(req: SystemModeReq):
        try:
            session.switch_provider(req.mode, num_cameras=req.num_cameras, seed=req.seed)
        except ValueError as e:
            raise HTTPException(400, str(e))
        devs = session.provider.list_devices()
        return {
            "ok": True,
            "mode": "sim" if session.is_simulated else "hardware",
            "is_simulated": session.is_simulated,
            "device_count": len(devs),
        }

    @app.post("/api/template")
    def select_template(req: TemplateSelectReq):
        if req.template_id not in RIG_TEMPLATES:
            raise HTTPException(400, f"Unknown template_id: {req.template_id}")
        session.template_id = req.template_id
        valid_slots = {s["id"] for s in RIG_TEMPLATES[req.template_id]["cameras"]}
        session.bindings = {k: v for k, v in session.bindings.items() if k in valid_slots}
        session.reset_captures()
        return {"ok": True, "template_id": session.template_id}

    @app.get("/api/devices")
    def list_devices():
        return {"devices": session.provider.list_devices()}

    @app.get("/api/cameras/params")
    def get_camera_params(device_id: Optional[str] = Query(None)):
        return {"ok": True, "defaults": DEFAULT_CAM_PARAMS, "params": session.provider.get_camera_params(device_id)}

    @app.post("/api/cameras/params")
    def set_camera_params(req: CameraParamsReq):
        if req.reset:
            updates = dict(DEFAULT_CAM_PARAMS)
        else:
            updates = {
                "exposure_ms": req.exposure_ms,
                "gain_db": req.gain_db,
                "gamma": req.gamma,
                "ir_threshold": req.ir_threshold,
                "fps": req.fps,
            }
        updated = session.provider.set_camera_params(req.device_id, updates)
        return {
            "ok": True,
            "params": updated,
            "visibility": _compute_sim_visibility(session) if session.is_simulated else None,
        }


    @app.post("/api/bind")
    def bind_camera(req: BindReq):
        valid_slots = {s["id"] for s in session.active_slots()}
        if req.slot_id not in valid_slots:
            raise HTTPException(400, f"Invalid slot_id {req.slot_id} for {session.template_id}")
        for k in list(session.bindings.keys()):
            if session.bindings[k] == req.device_id and k != req.slot_id:
                del session.bindings[k]
        session.bindings[req.slot_id] = req.device_id
        return {"ok": True, "bindings": session.bindings}

    @app.post("/api/unbind")
    def unbind_camera(req: UnbindReq):
        session.bindings.pop(req.slot_id, None)
        return {"ok": True, "bindings": session.bindings}

    @app.post("/api/bind/auto_sim")
    def auto_bind_sim():
        if not session.is_simulated:
            raise HTTPException(400, "auto_sim is only available in Virtual Mode.")
        devs = session.provider.list_devices()
        slots = session.active_slots()
        for i, slot in enumerate(slots):
            if i < len(devs):
                session.bindings[slot["id"]] = devs[i]["device_id"]
        return {"ok": True, "bindings": session.bindings}

    @app.get("/api/preview")
    def preview_device(
        device_id: str = Query(...),
        overlay: str = Query("none"),
        width: int = Query(480),
    ):
        frame = session.provider.get_frame(device_id)
        if overlay == "charuco":
            det = session.charuco.detect(frame)
            frame = session.charuco.draw_overlay(frame, det, cam_label=os.path.basename(device_id)[:14])
        elif overlay == "wand":
            th = int(session.provider.get_camera_params(device_id).get('ir_threshold', 60))
            blobs = detect_ir_blobs(frame, thresh=th, max_blobs=2)
            for b in blobs:
                cx, cy = int(round(b["u"])), int(round(b["v"]))
                cv2.circle(frame, (cx, cy), 10, (0, 187, 255), 2)
                cv2.line(frame, (cx - 14, cy), (cx + 14, cy), (0, 187, 255), 1)
                cv2.line(frame, (cx, cy - 14), (cx, cy + 14), (0, 187, 255), 1)
            cv2.putText(frame, f"IR Blobs: {len(blobs)}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 187, 255), 2)
        h, w = frame.shape[:2]
        if width and width < w:
            new_h = int(round(h * width / w))
            frame = cv2.resize(frame, (width, new_h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            raise HTTPException(500, "JPEG encode failed")
        return Response(content=buf.tobytes(), media_type="image/jpeg")

    # --- Standalone Virtual Scene Controller Endpoints ---
    @app.get("/api/sim/scene")
    def get_sim_scene():
        if not session.is_simulated:
            raise HTTPException(400, "Not in Virtual Mode.")
        return {
            "ok": True,
            "scene": session.provider.get_scene_state(),
            "visibility": _compute_sim_visibility(session),
        }

    @app.post("/api/sim/scene")
    def update_sim_scene(req: SimSceneUpdateReq):
        if not session.is_simulated:
            raise HTTPException(400, "Not in Virtual Mode.")
        prov: SimulatedUVCProvider = session.provider  # type: ignore[assignment]

        if req.noise_enabled is not None:
            prov.noise_enabled = bool(req.noise_enabled)

        if req.preset_id:
            for p in CHARUCO_GUIDED_POSES:
                if p["id"] == req.preset_id:
                    prov.set_scene_mode("charuco", charuco_pose_idx=p["index"], scene_source="preset")
                    break
            else:
                for ph in BA_SWEEP_PHASES:
                    if ph["id"] == req.preset_id:
                        prov.set_scene_mode("wand", wand_phase_idx=ph["index"], wand_step=prov.wand_step + 1, scene_source="preset")
                        break
        elif req.auto_sweep is not None and req.auto_sweep.enabled:
            prov.set_auto_sweep(True, req.auto_sweep.phase_index, req.auto_sweep.speed_hz)
        else:
            if req.auto_sweep is not None:
                prov.auto_sweep["enabled"] = False
            obj = req.object_type or prov.mode
            if obj == "idle":
                prov.set_scene_mode("idle", scene_source="custom")
            elif obj in ("charuco", "wand"):
                base = prov.custom_charuco_pose if obj == "charuco" else prov.custom_wand_pose
                p = dict(base)
                if req.pose is not None:
                    for k in ("x", "y", "z", "roll_deg", "pitch_deg", "yaw_deg"):
                        val = getattr(req.pose, k)
                        if val is not None:
                            p[k] = float(val)
                # Clamp safely inside the 3.2 x 3.2 x 1.8 m volume
                p["x"] = max(-1.6, min(1.6, p["x"]))
                p["y"] = max(0.0, min(1.8, p["y"]))
                p["z"] = max(-1.6, min(1.6, p["z"]))
                if obj == "charuco":
                    prov.set_custom_charuco_pose(**p)
                else:
                    prov.set_custom_wand_pose(**p)

        return {
            "ok": True,
            "scene": prov.get_scene_state(),
            "visibility": _compute_sim_visibility(session),
        }

    @app.post("/api/sim/scene/capture")
    def capture_sim_scene():
        if not session.is_simulated:
            raise HTTPException(400, "Not in Virtual Mode.")
        prov: SimulatedUVCProvider = session.provider  # type: ignore[assignment]
        if len(session.bindings) < 2:
            raise HTTPException(400, "请先至少绑定 2 台虚拟相机后再采集。")

        if prov.mode == "charuco":
            detections: Dict[str, Any] = {}
            valid_cams = 0
            for slot_id, dev_id in sorted(session.bindings.items()):
                det = session.charuco.detect(prov.get_frame(dev_id))
                detections[slot_id] = det
                if det["count"] >= 6:
                    valid_cams += 1
            if valid_cams < 2:
                return {"ok": False, "mode": "charuco", "valid_cams": valid_cams, "detail": "有效共视相机不足 2 台"}
            next_idx = max(session.charuco_snapshots.keys(), default=-1) + 1
            session.charuco_snapshots[next_idx] = {
                "pose_index": next_idx,
                "pose_id": f"custom_pose_{next_idx}",
                "detections": detections,
            }
            return {"ok": True, "mode": "charuco", "valid_cams": valid_cams, "captured_count": len(session.charuco_snapshots)}

        if prov.mode == "wand":
            frame_blobs: Dict[str, List[Dict[str, float]]] = {}
            cams_with_2 = 0
            for cid, dev_id in sorted(session.bindings.items()):
                th = int(prov.get_camera_params(dev_id).get('ir_threshold', 60))
                blobs = detect_ir_blobs(prov.get_frame(dev_id), thresh=th, max_blobs=2)
                frame_blobs[cid] = blobs
                if len(blobs) == 2:
                    cams_with_2 += 1
            if cams_with_2 < 2:
                return {"ok": False, "mode": "wand", "valid_cams": cams_with_2, "detail": "双球共视相机不足 2 台"}
            session.wand_frames.append({"phase_index": prov.wand_phase_idx, "step": prov.wand_step, "blobs": frame_blobs})
            return {"ok": True, "mode": "wand", "valid_cams": cams_with_2, "total_wand_frames": len(session.wand_frames)}

        raise HTTPException(400, "当前虚拟场景无标定物体（IDLE）。")

    @app.post("/api/charuco/select_pose")
    def select_charuco_pose(req: CharucoPoseReq):
        if not (0 <= req.pose_index < len(CHARUCO_GUIDED_POSES)):
            raise HTTPException(400, "pose_index out of range")
        session.current_charuco_pose = req.pose_index
        session.provider.set_scene_mode("charuco", charuco_pose_idx=req.pose_index, scene_source="preset")
        return {"ok": True, "pose": CHARUCO_GUIDED_POSES[req.pose_index]}

    @app.post("/api/charuco/capture")
    def capture_charuco(req: CharucoPoseReq):
        if not (0 <= req.pose_index < len(CHARUCO_GUIDED_POSES)):
            raise HTTPException(400, "pose_index out of range")
        if len(session.bindings) < 2:
            raise HTTPException(400, "Please bind at least 2 cameras before capturing.")
        session.current_charuco_pose = req.pose_index
        session.provider.set_scene_mode("charuco", charuco_pose_idx=req.pose_index, scene_source="preset")

        detections: Dict[str, Any] = {}
        summary: Dict[str, int] = {}
        valid_cams = 0
        for slot_id, dev_id in sorted(session.bindings.items()):
            frame = session.provider.get_frame(dev_id)
            det = session.charuco.detect(frame)
            detections[slot_id] = det
            summary[slot_id] = det["count"]
            if det["count"] >= 6:
                valid_cams += 1

        pose_spec = CHARUCO_GUIDED_POSES[req.pose_index]
        accepted = valid_cams >= pose_spec["min_cams"]
        if accepted:
            session.charuco_snapshots[req.pose_index] = {
                "pose_index": req.pose_index,
                "pose_id": pose_spec["id"],
                "detections": detections,
            }
        return {
            "ok": accepted,
            "pose_index": req.pose_index,
            "valid_cams": valid_cams,
            "required_cams": pose_spec["min_cams"],
            "corners_per_cam": summary,
            "captured_indices": sorted(session.charuco_snapshots.keys()),
        }

    @app.post("/api/charuco/init")
    def init_from_charuco():
        if 0 not in session.charuco_snapshots:
            raise HTTPException(400, "Origin pose (pose_index=0) must be captured first.")
        ordered_snaps = [session.charuco_snapshots[k] for k in sorted(session.charuco_snapshots.keys())]
        cam_ids = sorted(session.bindings.keys())
        res = session.charuco.initialize_rig(cam_ids, ordered_snaps)
        session.init_result = res
        return {
            "ok": len(res["missing_cams"]) == 0,
            "registered_cams": res["registered_cams"],
            "missing_cams": res["missing_cams"],
            "cameras": {
                cid: {
                    "world_pos_m": [round(float(v), 4) for v in c["world_pos_m"]],
                    "fx": round(c["fx"], 2),
                    "k1": round(c["k1"], 4),
                }
                for cid, c in res["cameras"].items()
            },
        }

    @app.post("/api/ba/capture_phase")
    def capture_ba_phase(req: BACapturePhaseReq):
        if not (0 <= req.phase_index < len(BA_SWEEP_PHASES)):
            raise HTTPException(400, "phase_index out of range")
        if len(session.bindings) < 2:
            raise HTTPException(400, "Bind at least 2 cameras first.")
        phase = BA_SWEEP_PHASES[req.phase_index]
        n_frames = req.num_frames or phase["target_frames"]

        added = 0
        per_cam_hits = {cid: 0 for cid in sorted(session.bindings.keys())}
        for step in range(n_frames):
            session.provider.set_scene_mode("wand", wand_phase_idx=req.phase_index, wand_step=step, scene_source="preset")
            frame_blobs: Dict[str, List[Dict[str, float]]] = {}
            cams_with_2 = 0
            for cid, dev_id in sorted(session.bindings.items()):
                frame = session.provider.get_frame(dev_id)
                th = int(session.provider.get_camera_params(dev_id).get('ir_threshold', 60))
                blobs = detect_ir_blobs(frame, thresh=th, max_blobs=2)
                frame_blobs[cid] = blobs
                if len(blobs) == 2:
                    cams_with_2 += 1
                    per_cam_hits[cid] += 1
            if cams_with_2 >= 2:
                session.wand_frames.append({"phase_index": req.phase_index, "step": step, "blobs": frame_blobs})
                added += 1

        session.ba_phase_counts[req.phase_index] = session.ba_phase_counts.get(req.phase_index, 0) + added
        return {
            "ok": added > 0,
            "phase_index": req.phase_index,
            "added_frames": added,
            "per_cam_hits": per_cam_hits,
            "ba_phase_counts": session.ba_phase_counts,
            "total_wand_frames": len(session.wand_frames),
        }

    @app.post("/api/ba/solve")
    def solve_ba():
        if session.init_result is None:
            if 0 not in session.charuco_snapshots:
                raise HTTPException(400, "Capture ChArUco poses (starting with Pose 0) before solving.")
            ordered_snaps = [session.charuco_snapshots[k] for k in sorted(session.charuco_snapshots.keys())]
            session.init_result = session.charuco.initialize_rig(sorted(session.bindings.keys()), ordered_snaps)

        if session.init_result["missing_cams"]:
            raise HTTPException(400, f"Unregistered cameras: {session.init_result['missing_cams']}")

        ordered_snaps = [session.charuco_snapshots[k] for k in sorted(session.charuco_snapshots.keys())]
        result = run_joint_bundle_adjustment(
            session.charuco,
            session.init_result,
            ordered_snaps,
            session.wand_frames,
            wand_length_mm=WAND_LENGTH_MM,
        )
        session.last_solve = result
        return result

    @app.get("/api/profiles")
    def list_profiles():
        return {"active": store.get_active_name(), "profiles": store.list_profiles()}

    @app.get("/api/profiles/{profile_name}")
    def get_profile(profile_name: str):
        try:
            return store.load_profile(profile_name)
        except FileNotFoundError:
            raise HTTPException(404, f"Profile {profile_name} not found")

    @app.post("/api/profiles/save")
    def save_profile(req: SaveProfileReq):
        try:
            payload = session.build_profile_payload(req.profile_name, req.display_name)
            saved = store.save_profile(req.profile_name, payload, set_active=req.set_active)
            return {"ok": True, "profile": saved, "profiles": store.list_profiles()}
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/profiles/activate")
    def activate_profile(req: ActivateProfileReq):
        try:
            prof = store.set_active(req.profile_name)
            return {"ok": True, "active": prof["profile_name"], "profile": prof}
        except FileNotFoundError:
            raise HTTPException(404, f"Profile {req.profile_name} not found")

    return app


app = create_app()
