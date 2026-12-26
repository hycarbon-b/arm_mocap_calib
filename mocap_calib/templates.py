"""Preset 4-camera and 6-camera ceiling rig templates, ChArUco guided poses, and BA sweep phases."""

from __future__ import annotations
import math
from typing import Any, Dict, List

VOLUME_M = {"x": 3.2, "y": 1.8, "z": 3.2}
AIM_CENTER = [0.0, 1.0, 0.0]

# Physical ChArUco board spec: 7x5 squares, 95mm square / 72mm marker (~66.5cm x 47.5cm rigid board)
CHARUCO_SPEC = {
    "dict_name": "DICT_4X4_50",
    "squares_x": 5,
    "squares_y": 4,
    "square_mm": 140.0,
    "marker_mm": 108.0,
}

WAND_LENGTH_MM = 250.0
SENSOR_NATIVE_RES = [1280, 1080]

DOWNSAMPLE_LEVELS: List[Dict[str, Any]] = [
    {"factor": 1.0, "label": "1× (1280×1080 原生)", "resolution": [1280, 1080]},
    {"factor": 1.5, "label": "1.5× (854×720)", "resolution": [854, 720]},
    {"factor": 2.0, "label": "2× (640×540 Bin2)", "resolution": [640, 540]},
    {"factor": 3.0, "label": "3× (426×360 Bin3)", "resolution": [426, 360]},
    {"factor": 4.0, "label": "4× (320×270 Bin4)", "resolution": [320, 270]},
]


def resolve_downsample_res(factor: float, native_w: int = 1280, native_h: int = 1080):
    f = max(1.0, min(4.0, float(factor)))
    for lvl in DOWNSAMPLE_LEVELS:
        if abs(lvl["factor"] - f) < 0.05 and native_w == 1280 and native_h == 1080:
            return int(lvl["resolution"][0]), int(lvl["resolution"][1])
    w = max(160, int(round(native_w / f / 2.0)) * 2)
    h = max(120, int(round(native_h / f / 2.0)) * 2)
    return w, h


def _cam_slot(cid: str, label: str, pos: List[float], pitch: float, yaw: float, ui_xy: List[float]) -> Dict[str, Any]:
    return {
        "id": cid,
        "label": label,
        "nominal_pos_m": pos,
        "nominal_pitch_deg": pitch,
        "nominal_yaw_deg": yaw,
        "resolution": list(SENSOR_NATIVE_RES),
        "fps": 120,
        "nominal_hfov_deg": 72.0,
        "ui_schematic_xy": ui_xy,  # normalized [0..1, 0..1] for top-down SVG schematic
    }


RIG_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "4cam_ceiling_3.2m": {
        "id": "4cam_ceiling_3.2m",
        "name": "4 机吸顶四角外扩模板 (3.2×3.2m)",
        "num_cameras": 4,
        "volume_m": VOLUME_M,
        "cameras": [
            _cam_slot("C0", "左上角 (NW)", [-2.40, 3.00, -2.40], 30.5, 45.0, [0.14, 0.14]),
            _cam_slot("C1", "右上角 (NE)", [2.40, 3.00, -2.40], 30.5, 135.0, [0.86, 0.14]),
            _cam_slot("C2", "右下角 (SE)", [2.40, 3.00, 2.40], 30.5, -135.0, [0.86, 0.86]),
            _cam_slot("C3", "左下角 (SW)", [-2.40, 3.00, 2.40], 30.5, -45.0, [0.14, 0.86]),
        ],
    },
    "6cam_ceiling_3.2m": {
        "id": "6cam_ceiling_3.2m",
        "name": "6 机吸顶全覆盖推荐模板 (3.2×3.2m)",
        "num_cameras": 6,
        "volume_m": VOLUME_M,
        "cameras": [
            _cam_slot("C0", "左上角 (NW)", [-2.40, 3.00, -2.40], 30.5, 45.0, [0.14, 0.14]),
            _cam_slot("C1", "右上角 (NE)", [2.40, 3.00, -2.40], 30.5, 135.0, [0.86, 0.14]),
            _cam_slot("C2", "右下角 (SE)", [2.40, 3.00, 2.40], 30.5, -135.0, [0.86, 0.86]),
            _cam_slot("C3", "左下角 (SW)", [-2.40, 3.00, 2.40], 30.5, -45.0, [0.14, 0.86]),
            _cam_slot("C4", "北边中点 (N)", [0.00, 3.00, -2.40], 39.8, 0.0, [0.50, 0.10]),
            _cam_slot("C5", "南边中点 (S)", [0.00, 3.00, 2.40], 39.8, 180.0, [0.50, 0.90]),
        ],
    },
}

# Step 2: 7 Guided ChArUco Board Placement Poses
# Board local frame: +X right along board width, +Y down along board height, +Z normal out of board face.
# We define each pose by world center (m) and board face normal + board-right hint so ceiling cameras clearly see it.
CHARUCO_GUIDED_POSES: List[Dict[str, Any]] = [
    {
        "index": 0,
        "id": "pose_01_origin",
        "title": "第 1 张 · 地面中心原点 (Origin)",
        "instruction": "将 ChArUco 标定板平放在捕捉区正中心地面，板面朝上，长边沿 X 轴对齐，保持静止后点击 Capture。",
        "is_origin": True,
        "center_m": [0.0, 0.01, 0.0],
        "normal_dir": [0.0, 1.0, 0.0],
        "right_hint": [1.0, 0.0, 0.0],
        "min_cams": 2,
    },
    {
        "index": 1,
        "id": "pose_02_nw_tilt",
        "title": "第 2 张 · 西北象限倾斜面 (NW)",
        "instruction": "移至左上方象限约 0.8m 高度，板面朝向场地中心并向上仰起约 55°，点击 Capture。",
        "is_origin": False,
        "center_m": [-0.65, 0.80, -0.65],
        "normal_dir": [0.32, 0.88, 0.32],
        "right_hint": [1.0, 0.0, -0.3],
        "min_cams": 2,
    },
    {
        "index": 2,
        "id": "pose_03_ne_tilt",
        "title": "第 3 张 · 东北象限倾斜面 (NE)",
        "instruction": "移至右上方象限约 0.85m 高度，板面朝向中心偏上仰起，点击 Capture。",
        "is_origin": False,
        "center_m": [0.65, 0.85, -0.65],
        "normal_dir": [-0.32, 0.88, 0.32],
        "right_hint": [1.0, 0.0, 0.3],
        "min_cams": 2,
    },
    {
        "index": 3,
        "id": "pose_04_se_tilt",
        "title": "第 4 张 · 东南象限倾斜面 (SE)",
        "instruction": "移至右下方象限约 0.90m 高度，板面朝向中心偏上仰起，点击 Capture。",
        "is_origin": False,
        "center_m": [0.65, 0.90, 0.65],
        "normal_dir": [-0.32, 0.88, -0.32],
        "right_hint": [1.0, 0.0, -0.3],
        "min_cams": 2,
    },
    {
        "index": 4,
        "id": "pose_05_sw_tilt",
        "title": "第 5 张 · 西南象限倾斜面 (SW)",
        "instruction": "移至左下方象限约 0.85m 高度，板面朝向中心偏上仰起，点击 Capture。",
        "is_origin": False,
        "center_m": [-0.65, 0.85, 0.65],
        "normal_dir": [0.32, 0.88, -0.32],
        "right_hint": [1.0, 0.0, 0.3],
        "min_cams": 2,
    },
    {
        "index": 5,
        "id": "pose_06_mid_high",
        "title": "第 6 张 · 中心高位仰拍 (High Bridge)",
        "instruction": "将标定板平举至捕捉区中心约 1.35m 高度，略微旋转 20°，增强全机位共视约束，点击 Capture。",
        "is_origin": False,
        "center_m": [0.05, 1.35, -0.05],
        "normal_dir": [0.08, 0.98, 0.12],
        "right_hint": [0.92, 0.0, 0.38],
        "min_cams": 3,
    },
    {
        "index": 6,
        "id": "pose_07_low_pitch",
        "title": "第 7 张 · 低空大倾角畸变校验",
        "instruction": "将标定板放低至约 0.45m 高度并小幅倾斜，补充底部视差与边角畸变样本，点击 Capture。",
        "is_origin": False,
        "center_m": [-0.15, 0.45, 0.25],
        "normal_dir": [-0.18, 0.94, -0.25],
        "right_hint": [0.95, 0.0, -0.28],
        "min_cams": 3,
    },
]

# Step 3: 4 Guided BA Refinement Sweep Phases
BA_SWEEP_PHASES: List[Dict[str, Any]] = [
    {
        "index": 0,
        "id": "ba_low",
        "title": "阶段 A · 低空层 (0.25–0.65 m)",
        "instruction": "手持 250mm 标定杆在低空缓慢画 8 字扫过场地，采集 15 帧共视双球样本。",
        "target_frames": 15,
        "y_range": [0.25, 0.65],
        "radius_m": 1.25,
    },
    {
        "index": 1,
        "id": "ba_core",
        "title": "阶段 B · 核心工作层 (0.80–1.35 m)",
        "instruction": "在捕捉区核心高度匀速挥杆，确保多机同时捕获，采集 15 帧样本。",
        "target_frames": 15,
        "y_range": [0.80, 1.35],
        "radius_m": 1.35,
    },
    {
        "index": 2,
        "id": "ba_high",
        "title": "阶段 C · 高空层 (1.45–1.85 m)",
        "instruction": "举高标定杆覆盖顶部视差空间，采集 12 帧样本。",
        "target_frames": 12,
        "y_range": [1.45, 1.85],
        "radius_m": 1.15,
    },
    {
        "index": 3,
        "id": "ba_corners",
        "title": "阶段 D · 四角视场边缘补盲",
        "instruction": "重点扫过捕捉区四个边角，提供大视场径向畸变 k₁ 与焦距约束，采集 12 帧样本。",
        "target_frames": 12,
        "y_range": [0.40, 1.65],
        "radius_m": 1.50,
    },
]


def nominal_fx(width: int, hfov_deg: float) -> float:
    return (width / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
