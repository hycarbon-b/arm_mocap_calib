"""On-device JSON calibration profile storage with standard presets and active profile tracking."""

from __future__ import annotations
import datetime
import json
import math
import os
import re
from typing import Any, Dict, List, Optional
import numpy as np

from .templates import CHARUCO_SPEC, RIG_TEMPLATES, WAND_LENGTH_MM, AIM_CENTER, nominal_fx


def look_at_R(pos: List[float], target: List[float]) -> np.ndarray:
    """World-to-camera OpenCV rotation matrix (+Z forward, +X right, +Y down, det=+1)."""
    p = np.array(pos, dtype=float)
    tgt = np.array(target, dtype=float)
    z_axis = tgt - p
    z_axis /= np.linalg.norm(z_axis)
    up = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(z_axis, up)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0])
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.vstack([x_axis, y_axis, z_axis])
    return R


def build_standard_profile(template_id: str) -> Dict[str, Any]:
    tpl = RIG_TEMPLATES[template_id]
    cams = []
    for c in tpl["cameras"]:
        w, h = c["resolution"]
        fx = nominal_fx(w, c["nominal_hfov_deg"])
        R = look_at_R(c["nominal_pos_m"], AIM_CENTER)
        pos = np.array(c["nominal_pos_m"], dtype=float)
        t = -R @ pos
        cams.append({
            "id": c["id"],
            "label": c["label"],
            "usb_by_path": f"unbound://{c['id']}",
            "resolution": [w, h],
            "fps": c["fps"],
            "K": [[round(fx, 3), 0.0, w / 2.0], [0.0, round(fx, 3), h / 2.0], [0.0, 0.0, 1.0]],
            "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
            "R": [[round(float(v), 6) for v in row] for row in R],
            "t": [round(float(v), 6) for v in t],
            "world_pos_m": [round(float(v), 4) for v in pos],
            "reproj_rmse_px": 0.0,
        })
    short = "4cam" if tpl["num_cameras"] == 4 else "6cam"
    return {
        "schema_version": "1.0",
        "profile_name": f"standard_{short}",
        "display_name": f"标准预设 · {tpl['name']}",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "is_standard_preset": True,
        "rig_template": template_id,
        "volume_m": tpl["volume_m"],
        "calibration_meta": {
            "charuco": CHARUCO_SPEC,
            "wand_length_mm": WAND_LENGTH_MM,
            "mean_reproj_rmse_px": 0.0,
            "scale_std_mm": 0.0,
            "note": "Ideal nominal rig geometry preset (pre-calibration baseline).",
        },
        "cameras": cams,
    }


class ProfileStore:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)
        self.active_meta_path = os.path.join(self.data_dir, "_active.json")
        self._ensure_standard_presets()

    def _ensure_standard_presets(self) -> None:
        for tpl_id, fname in [
            ("4cam_ceiling_3.2m", "standard_4cam.json"),
            ("6cam_ceiling_3.2m", "standard_6cam.json"),
        ]:
            fpath = os.path.join(self.data_dir, fname)
            if not os.path.exists(fpath):
                with open(fpath, "w", encoding="utf-8") as fp:
                    json.dump(build_standard_profile(tpl_id), fp, ensure_ascii=False, indent=2)
        if not os.path.exists(self.active_meta_path):
            self.set_active("standard_6cam")

    @staticmethod
    def _sanitize(name: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", name.strip())
        if clean.endswith(".json"):
            clean = clean[:-5]
        return clean or "calib_profile"

    def list_profiles(self) -> List[Dict[str, Any]]:
        active = self.get_active_name()
        items = []
        for fn in sorted(os.listdir(self.data_dir)):
            if not fn.endswith(".json") or fn.startswith("_"):
                continue
            fpath = os.path.join(self.data_dir, fn)
            try:
                with open(fpath, "r", encoding="utf-8") as fp:
                    d = json.load(fp)
                pname = d.get("profile_name", fn[:-5])
                items.append({
                    "profile_name": pname,
                    "filename": fn,
                    "display_name": d.get("display_name", pname),
                    "rig_template": d.get("rig_template"),
                    "num_cameras": len(d.get("cameras", [])),
                    "is_standard_preset": bool(d.get("is_standard_preset", False)),
                    "is_active": pname == active,
                    "created_at": d.get("created_at", ""),
                    "mean_reproj_rmse_px": d.get("calibration_meta", {}).get("mean_reproj_rmse_px", 0.0),
                })
            except Exception:
                continue
        return items

    def get_active_name(self) -> str:
        if os.path.exists(self.active_meta_path):
            try:
                with open(self.active_meta_path, "r", encoding="utf-8") as fp:
                    return json.load(fp).get("active", "standard_6cam")
            except Exception:
                pass
        return "standard_6cam"

    def set_active(self, profile_name: str) -> Dict[str, Any]:
        clean = self._sanitize(profile_name)
        prof = self.load_profile(clean)
        with open(self.active_meta_path, "w", encoding="utf-8") as fp:
            json.dump({"active": clean}, fp, indent=2)
        return prof

    def load_profile(self, profile_name: str) -> Dict[str, Any]:
        clean = self._sanitize(profile_name)
        fpath = os.path.join(self.data_dir, f"{clean}.json")
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Profile not found: {clean}.json")
        with open(fpath, "r", encoding="utf-8") as fp:
            return json.load(fp)

    def save_profile(self, profile_name: str, payload: Dict[str, Any], set_active: bool = True) -> Dict[str, Any]:
        clean = self._sanitize(profile_name)
        payload = dict(payload)
        payload["profile_name"] = clean
        payload.setdefault("display_name", clean)
        payload["created_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        payload["is_standard_preset"] = False
        fpath = os.path.join(self.data_dir, f"{clean}.json")
        with open(fpath, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False, indent=2)
        if set_active:
            self.set_active(clean)
        return payload
