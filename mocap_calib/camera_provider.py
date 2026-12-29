"""Unified CameraProvider abstraction:
- UVCV4L2Provider: Real Linux ARM USB UVC cameras bound by /dev/v4l/by-path/ with MJPG compression.
- SimulatedUVCProvider: Physics-accurate 3D robotics lab simulator rendering a realistic 3D lab room,
  perspective-warped + radially-distorted ChArUco boards, and 250mm IR wand markers with real
  exposure, analog gain, gamma, and IR threshold controls.
"""

from __future__ import annotations
import abc
import glob
import math
import os
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .profile_store import look_at_R
from .templates import (
    AIM_CENTER,
    BA_SWEEP_PHASES,
    CHARUCO_GUIDED_POSES,
    CHARUCO_SPEC,
    RIG_TEMPLATES,
    SENSOR_NATIVE_RES,
    WAND_LENGTH_MM,
    nominal_fx,
    resolve_downsample_res,
)

DEFAULT_CAM_PARAMS: Dict[str, Any] = {
    "exposure_ms": 4.0,
    "gain_db": 4.0,
    "gamma": 1.0,
    "ir_threshold": 60,
    "fps": 120,
    "downsample": 1.0,
}


class CameraProvider(abc.ABC):
    @abc.abstractmethod
    def list_devices(self) -> List[Dict[str, Any]]:
        """List detected USB UVC devices with stable by-path identifiers."""

    @abc.abstractmethod
    def get_frame(self, device_id: str) -> np.ndarray:
        """Return a BGR uint8 frame (H, W, 3) from the specified USB device."""

    @abc.abstractmethod
    def set_scene_mode(self, mode: str, **kwargs: Any) -> None:
        """Optional hook for simulated scene control (no-op on real hardware)."""

    def get_camera_params(self, device_id: Optional[str] = None) -> Dict[str, Any]:
        return dict(DEFAULT_CAM_PARAMS)

    def set_camera_params(self, device_id: Optional[str], updates: Dict[str, Any]) -> Dict[str, Any]:
        return dict(DEFAULT_CAM_PARAMS)

    def get_frame_gray(self, device_id: str) -> np.ndarray:
        """Return a 1-channel uint8 grayscale frame (override for native gray/MJPEG fast paths)."""
        fr = self.get_frame(device_id)
        return cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr

    def get_effective_resolution(self, device_id: Optional[str] = None) -> Tuple[int, int]:
        return (SENSOR_NATIVE_RES[0], SENSOR_NATIVE_RES[1])

    def close(self) -> None:
        return None


def make_synthetic_ir_frame(
    width: int, height: int, cam_idx: int, rng: np.random.Generator, channels: int = 1
) -> np.ndarray:
    """Generate a realistic dark-field 850nm IR frame with 2 Gaussian retroreflective blobs."""
    shape = (height, width) if channels == 1 else (height, width, channels)
    img = rng.integers(0, 7, size=shape, dtype=np.uint8)
    cx1, cy1 = int(width * (0.28 + 0.05 * cam_idx)), int(height * 0.38)
    cx2, cy2 = int(width * (0.62 + 0.04 * cam_idx)), int(height * 0.61)
    for (cx, cy) in ((cx1, cy1), (cx2, cy2)):
        rad = 10
        x0, x1 = max(0, cx - rad), min(width, cx + rad + 1)
        y0, y1 = max(0, cy - rad), min(height, cy + rad + 1)
        xs = np.arange(x0, x1, dtype=np.float32)[None, :]
        ys = np.arange(y0, y1, dtype=np.float32)[:, None]
        blob = (242.0 * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * 2.4 * 2.4))).astype(np.uint8)
        if channels == 1:
            img[y0:y1, x0:x1] = np.maximum(img[y0:y1, x0:x1], blob)
        else:
            for ch in range(channels):
                img[y0:y1, x0:x1, ch] = np.maximum(img[y0:y1, x0:x1, ch], blob)
    return img


def decode_mjpeg_fast(
    raw_buf: np.ndarray,
    target_w: int,
    target_h: int,
    grayscale: bool = True,
    source_w: int = 0,
    source_h: int = 0,
) -> np.ndarray:
    """Fast MJPEG decoder using luminance-only and DCT-domain 1/2 or 1/4 IDCT downscaling.

    Skips Cb/Cr chroma decoding and YCbCr->BGR->GRAY conversion when `grayscale=True`.
    When source MJPG resolution is >= 2x or >= 4x target resolution, uses OpenCV's
    IMREAD_REDUCED_GRAYSCALE_2 / _4 (DCT-domain downscale) to avoid full-res decode + resize.
    """
    buf = raw_buf.reshape(-1) if raw_buf.ndim > 1 else raw_buf
    scale_x = (source_w / target_w) if (source_w > 0 and target_w > 0) else 1.0
    scale_y = (source_h / target_h) if (source_h > 0 and target_h > 0) else 1.0
    eff_scale = min(scale_x, scale_y)

    if grayscale:
        if eff_scale >= 3.9:
            flag = cv2.IMREAD_REDUCED_GRAYSCALE_4
        elif eff_scale >= 1.9:
            flag = cv2.IMREAD_REDUCED_GRAYSCALE_2
        else:
            flag = cv2.IMREAD_GRAYSCALE
    else:
        if eff_scale >= 3.9:
            flag = cv2.IMREAD_REDUCED_COLOR_4
        elif eff_scale >= 1.9:
            flag = cv2.IMREAD_REDUCED_COLOR_2
        else:
            flag = cv2.IMREAD_COLOR

    frame = cv2.imdecode(buf, flag)
    if frame is None:
        return np.zeros((target_h, target_w), dtype=np.uint8) if grayscale else np.zeros((target_h, target_w, 3), dtype=np.uint8)
    if frame.shape[1] != target_w or frame.shape[0] != target_h:
        frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return frame


class UVCV4L2Provider(CameraProvider):
    """Optimized Linux / ARM USB UVC camera provider using V4L2 raw MJPEG passthrough.

    Key optimizations for high-FPS multi-camera 850nm IR MoCap:
    1. `CAP_PROP_BUFFERSIZE = 1` to eliminate V4L2 stale-frame ring buffer lag.
    2. `CAP_PROP_AUTO_EXPOSURE = 1` (manual) so dark 850nm IR scenes never throttle FPS.
    3. `CAP_PROP_CONVERT_RGB = 0` raw MJPEG passthrough -> `decode_mjpeg_fast()` decodes
       directly to 1-channel grayscale (`IMREAD_GRAYSCALE` / `IMREAD_REDUCED_GRAYSCALE_2/4`),
       skipping YCbCr->BGR->GRAY conversion and software resize.
    4. Optional `loopback_mjpeg=True` mode for real-time MJPEG decode+blob benchmarking
       without physical V4L2 hardware attached.
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 1080,
        fps: int = 120,
        raw_mjpeg_passthrough: bool = True,
        loopback_mjpeg: bool = False,
        num_loopback_cameras: int = 4,
        jpeg_quality: int = 82,
        seed: int = 2026,
    ):
        self.width = width
        self.height = height
        self.fps = fps
        self.raw_mjpeg_passthrough = raw_mjpeg_passthrough
        self.loopback_mjpeg = loopback_mjpeg
        self.num_loopback_cameras = num_loopback_cameras
        self.jpeg_quality = jpeg_quality
        self.seed = seed
        self._caps: Dict[str, cv2.VideoCapture] = {}
        self._raw_mode: Dict[str, bool] = {}
        self._params: Dict[str, Dict[str, Any]] = {}
        self._loopback_mjpeg_bufs: Dict[str, Tuple[np.ndarray, int, int]] = {}
        if self.loopback_mjpeg:
            self._init_loopback_mjpeg()

    def _init_loopback_mjpeg(self) -> None:
        """Pre-encode realistic 1280x1080 850nm IR frames to MJPEG byte buffers per camera."""
        rng = np.random.default_rng(self.seed)
        for idx in range(self.num_loopback_cameras):
            dev_id = f"/dev/v4l/by-path/usb-mjpeg-cam-{idx}"
            self._params[dev_id] = {
                **DEFAULT_CAM_PARAMS,
                "fps": self.fps,
                "downsample": 1.0,
                "ir_threshold": 60,
            }
            img = make_synthetic_ir_frame(self.width, self.height, cam_idx=idx, rng=rng, channels=3)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            assert ok
            self._loopback_mjpeg_bufs[dev_id] = (buf.reshape(-1), self.width, self.height)

    def list_devices(self) -> List[Dict[str, Any]]:
        if self.loopback_mjpeg:
            return [
                {
                    "device_id": dev_id,
                    "name": f"USB UVC MJPEG #{idx} (Loopback)",
                    "usb_by_path": dev_id,
                    "resolution": [self.width, self.height],
                    "fps": self.fps,
                    "pixel_format": "MJPG",
                    "simulated": True,
                }
                for idx, dev_id in enumerate(sorted(self._loopback_mjpeg_bufs.keys()))
            ]
        paths = sorted(glob.glob("/dev/v4l/by-path/*-video-index0"))
        if not paths:
            paths = sorted(glob.glob("/dev/video*"))
        devs = []
        for idx, p in enumerate(paths):
            devs.append({
                "device_id": p,
                "name": f"USB UVC Cam #{idx} ({os.path.basename(p)})",
                "usb_by_path": p,
                "resolution": [self.width, self.height],
                "fps": self.fps,
                "pixel_format": "MJPG",
                "simulated": False,
            })
        return devs

    def _open(self, device_id: str) -> cv2.VideoCapture:
        if device_id not in self._caps:
            cap = cv2.VideoCapture(device_id, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # V4L2 manual exposure prevents dark-room FPS drop
            if self.raw_mjpeg_passthrough:
                ok_raw = cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
                self._raw_mode[device_id] = bool(ok_raw)
            else:
                self._raw_mode[device_id] = False
            self._caps[device_id] = cap
        return self._caps[device_id]

    def get_camera_params(self, device_id: Optional[str] = None) -> Dict[str, Any]:
        if device_id and device_id != "ALL":
            return dict(self._params.get(device_id, DEFAULT_CAM_PARAMS))
        return {d["device_id"]: dict(self._params.get(d["device_id"], DEFAULT_CAM_PARAMS)) for d in self.list_devices()}

    def set_camera_params(self, device_id: Optional[str], updates: Dict[str, Any]) -> Dict[str, Any]:
        targets = [d["device_id"] for d in self.list_devices()] if (not device_id or device_id == "ALL") else [device_id]
        for dev in targets:
            cur = dict(self._params.get(dev, DEFAULT_CAM_PARAMS))
            for k, v in updates.items():
                if k in DEFAULT_CAM_PARAMS and v is not None:
                    cur[k] = float(v) if k in ("exposure_ms", "gain_db", "gamma", "downsample") else int(v)
            self._params[dev] = cur
            if dev in self._caps:
                cap = self._caps[dev]
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
                cap.set(cv2.CAP_PROP_EXPOSURE, cur["exposure_ms"] * 10.0)
                cap.set(cv2.CAP_PROP_GAIN, cur["gain_db"])
                cap.set(cv2.CAP_PROP_FPS, cur["fps"])
                dw, dh = resolve_downsample_res(cur.get("downsample", 1.0), self.width, self.height)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, dw)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, dh)
        return self.get_camera_params(device_id)

    def get_effective_resolution(self, device_id: Optional[str] = None) -> Tuple[int, int]:
        p = self._params.get(device_id, DEFAULT_CAM_PARAMS) if device_id else DEFAULT_CAM_PARAMS
        return resolve_downsample_res(p.get("downsample", 1.0), self.width, self.height)

    def _read_decoded(self, device_id: str, grayscale: bool) -> np.ndarray:
        dw, dh = self.get_effective_resolution(device_id)
        if self.loopback_mjpeg:
            entry = self._loopback_mjpeg_bufs.get(device_id)
            if entry is None:
                return np.zeros((dh, dw), dtype=np.uint8) if grayscale else np.zeros((dh, dw, 3), dtype=np.uint8)
            raw_buf, sw, sh = entry
            if self.raw_mjpeg_passthrough:
                return decode_mjpeg_fast(raw_buf, dw, dh, grayscale=grayscale, source_w=sw, source_h=sh)
            # Unoptimized baseline path (IMREAD_COLOR -> optional resize -> optional BGR2GRAY)
            fr = cv2.imdecode(raw_buf, cv2.IMREAD_COLOR)
            if fr is None:
                return np.zeros((dh, dw), dtype=np.uint8) if grayscale else np.zeros((dh, dw, 3), dtype=np.uint8)
            if fr.shape[1] != dw or fr.shape[0] != dh:
                fr = cv2.resize(fr, (dw, dh), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if grayscale else fr

        cap = self._open(device_id)
        ok, frame = cap.read()
        if not ok or frame is None:
            return np.zeros((dh, dw), dtype=np.uint8) if grayscale else np.zeros((dh, dw, 3), dtype=np.uint8)

        # Raw compressed MJPEG passthrough from V4L2 (1D or (1, N) uint8 JPEG payload)
        is_raw_jpeg = (frame.ndim == 1) or (frame.ndim == 2 and min(frame.shape) == 1)
        if is_raw_jpeg:
            return decode_mjpeg_fast(frame, dw, dh, grayscale=grayscale, source_w=self.width, source_h=self.height)

        # Fallback if driver ignored CONVERT_RGB=0 and already returned BGR
        if frame.shape[1] != dw or frame.shape[0] != dh:
            frame = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)
        if grayscale and frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def get_frame_gray(self, device_id: str) -> np.ndarray:
        """Fast 1-channel grayscale path for 850nm IR blob extraction (skips BGR conversion)."""
        return self._read_decoded(device_id, grayscale=True)

    def get_frame(self, device_id: str) -> np.ndarray:
        """Return a BGR uint8 frame (H, W, 3) for UI preview / ChArUco calibration."""
        return self._read_decoded(device_id, grayscale=False)

    def set_scene_mode(self, mode: str, **kwargs: Any) -> None:
        return None

    def close(self) -> None:
        for cap in self._caps.values():
            try:
                cap.release()
            except Exception:
                pass
        self._caps.clear()


def _build_charuco_texture() -> Tuple[np.ndarray, float, float]:
    """Generate crisp high-res ChArUco board texture (uint8 grayscale) and physical width/height (m)."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, CHARUCO_SPEC["dict_name"]))
    sx, sy = CHARUCO_SPEC["squares_x"], CHARUCO_SPEC["squares_y"]
    sq_m = CHARUCO_SPEC["square_mm"] / 1000.0
    mk_m = CHARUCO_SPEC["marker_mm"] / 1000.0
    board = cv2.aruco.CharucoBoard((sx, sy), sq_m, mk_m, aruco_dict)
    tex_w, tex_h = sx * 160, sy * 160
    img = board.generateImage((tex_w, tex_h), marginSize=0, borderBits=1)
    pad = 40
    bordered = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=245)
    phys_w = sx * sq_m * (bordered.shape[1] / tex_w)
    phys_h = sy * sq_m * (bordered.shape[0] / tex_h)
    return bordered, phys_w, phys_h


def _build_lab_floor_texture() -> np.ndarray:
    """Build a realistic 6.4m x 6.4m robotics lab epoxy floor + 3.2m x 3.2m capture mat texture."""
    sz = 640  # 100 px per meter -> 6.4 m
    rng = np.random.default_rng(77)
    base = np.full((sz, sz), 68, dtype=np.float32)
    # Subtle matte epoxy concrete mottling
    low_noise = cv2.resize(rng.normal(0.0, 5.5, (40, 40)).astype(np.float32), (sz, sz), interpolation=cv2.INTER_CUBIC)
    base += low_noise

    # 0.8 m floor expansion/tile grid lines
    for p in range(0, sz, 80):
        base[p : p + 2, :] -= 9
        base[:, p : p + 2] -= 9

    # Dark rubberized 3.2m x 3.2m capture mat in center (160..480)
    m0, m1 = 160, 480
    base[m0:m1, m0:m1] = 44 + low_noise[m0:m1, m0:m1] * 0.45
    # Subtle rubber mat interlocking seam grid (0.8m tiles)
    for p in range(m0, m1 + 1, 80):
        base[p : p + 1, m0:m1] -= 5
        base[m0:m1, p : p + 1] -= 5

    # Subtle hazard / boundary tape around capture volume
    tape_w = 5
    base[m0 : m0 + tape_w, m0:m1] = 108
    base[m1 - tape_w : m1, m0:m1] = 108
    base[m0:m1, m0 : m0 + tape_w] = 108
    base[m0:m1, m1 - tape_w : m1] = 108
    # Diagonal stripes on tape
    for d in range(m0, m1, 16):
        base[m0 : m0 + tape_w, d : min(m1, d + 7)] = 56
        base[m1 - tape_w : m1, d : min(m1, d + 7)] = 56
        base[d : min(m1, d + 7), m0 : m0 + tape_w] = 56
        base[d : min(m1, d + 7), m1 - tape_w : m1] = 56

    # Origin floor crosshair
    c = sz // 2
    base[c - 1 : c + 2, c - 26 : c + 27] = 88
    base[c - 26 : c + 27, c - 1 : c + 2] = 88

    # Soft overhead lab lighting falloff toward room edges
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    r2 = ((xx - c) / (sz * 0.55)) ** 2 + ((yy - c) / (sz * 0.55)) ** 2
    lighting = np.clip(1.08 - 0.34 * r2, 0.58, 1.10)
    return np.clip(base * lighting, 18, 130).astype(np.uint8)


def _pose_to_board_frame(center_m: List[float], normal_dir: List[float], right_hint: List[float]) -> Tuple[np.ndarray, np.ndarray]:
    z_b = -np.array(normal_dir, dtype=float)
    z_b /= np.linalg.norm(z_b)
    x_h = np.array(right_hint, dtype=float)
    x_b = x_h - np.dot(x_h, z_b) * z_b
    x_b /= np.linalg.norm(x_b)
    y_b = np.cross(z_b, x_b)
    y_b /= np.linalg.norm(y_b)
    R_wb = np.column_stack([x_b, y_b, z_b])
    return R_wb, np.array(center_m, dtype=float)


def _euler_to_board_frame(pose: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
    R_flat, _ = _pose_to_board_frame([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    R_user = Rotation.from_euler(
        "yxz",
        [float(pose.get("yaw_deg", 0.0)), float(pose.get("pitch_deg", 0.0)), float(pose.get("roll_deg", 0.0))],
        degrees=True,
    ).as_matrix()
    R_wb = R_user @ R_flat
    center = np.array([float(pose.get("x", 0.0)), float(pose.get("y", 0.05)), float(pose.get("z", 0.0))], dtype=float)
    return R_wb, center


class SimulatedUVCProvider(CameraProvider):
    """Physics-accurate simulated USB UVC provider in a realistic 3.2x3.2x1.8m robotics lab."""

    def __init__(self, num_cameras: int = 6, seed: int = 2026):
        self.num_cameras = num_cameras
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.width = 1280
        self.height = 1080
        self.mode = "charuco"
        self.scene_source = "preset"
        self.charuco_pose_idx = 0
        self.wand_phase_idx = 0
        self.wand_step = 0
        self.noise_enabled = True

        self.custom_charuco_pose: Dict[str, float] = {
            "x": 0.0, "y": 0.65, "z": 0.0,
            "roll_deg": 0.0, "pitch_deg": -15.0, "yaw_deg": 0.0,
        }
        self.custom_wand_pose: Dict[str, float] = {
            "x": 0.0, "y": 1.00, "z": 0.0,
            "roll_deg": 0.0, "pitch_deg": 18.0, "yaw_deg": 25.0,
        }
        self.auto_sweep: Dict[str, Any] = {
            "enabled": False,
            "phase_index": 0,
            "speed_hz": 0.5,
        }

        self.board_tex, self.board_phys_w, self.board_phys_h = _build_charuco_texture()
        self.floor_tex = _build_lab_floor_texture()
        self.pad_px = 40
        self.sx = CHARUCO_SPEC["squares_x"]
        self.sy = CHARUCO_SPEC["squares_y"]
        self.sq_m = CHARUCO_SPEC["square_mm"] / 1000.0

        # Precompute subtle optical vignette mask
        yy, xx = np.mgrid[0:self.height, 0:self.width].astype(np.float32)
        vn_r2 = ((xx - self.width * 0.5) / (self.width * 0.65)) ** 2 + ((yy - self.height * 0.5) / (self.height * 0.65)) ** 2
        self._vignette = np.clip(1.04 - 0.24 * vn_r2, 0.68, 1.04)

        tpl = RIG_TEMPLATES["6cam_ceiling_3.2m"]
        self.true_cams: Dict[str, Dict[str, Any]] = {}
        self.device_list: List[Dict[str, Any]] = []
        self._undistort_maps: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._cam_params: Dict[str, Dict[str, Any]] = {}
        self._lab_bg_cache: Dict[str, np.ndarray] = {}

        for i in range(num_cameras):
            slot = tpl["cameras"][i]
            dev_id = f"/dev/v4l/by-path/sim-usb-0:1.{i+1}:1.0-video-index0"
            pos_nom = np.array(slot["nominal_pos_m"], dtype=float)
            pos_true = pos_nom + self.rng.normal(0.0, 0.032, 3)
            R_nom = look_at_R(pos_nom.tolist(), AIM_CENTER)
            dR = Rotation.from_rotvec(np.radians(self.rng.normal(0.0, 2.0, 3))).as_matrix()
            R_true = dR @ R_nom
            t_true = -R_true @ pos_true

            fx_true = nominal_fx(self.width, slot["nominal_hfov_deg"]) * (1.0 + self.rng.normal(0.0, 0.022))
            cx_true = self.width / 2.0 + self.rng.normal(0.0, 7.0)
            cy_true = self.height / 2.0 + self.rng.normal(0.0, 7.0)
            k1_true = -0.075 + self.rng.normal(0.0, 0.015)

            K = np.array([[fx_true, 0.0, cx_true], [0.0, fx_true, cy_true], [0.0, 0.0, 1.0]], dtype=float)
            dist = np.array([k1_true, 0.0, 0.0, 0.0, 0.0], dtype=float)

            self.true_cams[dev_id] = {
                "device_id": dev_id,
                "nominal_slot": slot["id"],
                "pos": pos_true,
                "R": R_true,
                "t": t_true,
                "K": K,
                "fx": fx_true,
                "cx": cx_true,
                "cy": cy_true,
                "k1": k1_true,
                "dist": dist,
            }
            self._cam_params[dev_id] = dict(DEFAULT_CAM_PARAMS)
            self.device_list.append({
                "device_id": dev_id,
                "name": f"Sim UVC 1280×1080 IR #{i} (端口 1.{i+1})",
                "usb_by_path": dev_id,
                "resolution": [self.width, self.height],
                "fps": 120,
                "simulated": True,
                "hint_slot": slot["id"],
            })
            self._undistort_maps[dev_id] = self._build_distortion_remap(K, k1_true)
            self._lab_bg_cache[dev_id] = self._render_lab_pinhole_bg(self.true_cams[dev_id])

    def _build_distortion_remap(self, K: np.ndarray, k1: float) -> Tuple[np.ndarray, np.ndarray]:
        fx, cx, cy = K[0, 0], K[0, 2], K[1, 2]
        us = np.arange(self.width, dtype=np.float32)
        vs = np.arange(self.height, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)
        xd = (uu - cx) / fx
        yd = (vv - cy) / fx
        xu, yu = xd.copy(), yd.copy()
        for _ in range(4):
            r2 = xu * xu + yu * yu
            rad = 1.0 + k1 * r2
            xu = xd / rad
            yu = yd / rad
        map_x = (xu * fx + cx).astype(np.float32)
        map_y = (yu * fx + cy).astype(np.float32)
        return map_x, map_y

    def _project_pinhole_pts(self, cam: Dict[str, Any], pts_world: np.ndarray) -> Optional[np.ndarray]:
        Pc = (cam["R"] @ pts_world.T).T + cam["t"]
        if np.any(Pc[:, 2] <= 0.15):
            return None
        uv = (cam["K"] @ Pc.T).T
        return (uv[:, :2] / uv[:, 2:3]).astype(np.float32)

    def _render_lab_pinhole_bg(self, cam: Dict[str, Any]) -> np.ndarray:
        """Project a realistic robotics lab room (epoxy floor, capture mat, walls, workbench, truss) into pinhole view."""
        img = np.full((self.height, self.width), 30, dtype=np.uint8)

        # 1. Project 6.4m x 6.4m tiled epoxy floor + capture mat at Y = 0
        floor_world = np.array([
            [-3.2, 0.0, -3.2],
            [ 3.2, 0.0, -3.2],
            [ 3.2, 0.0,  3.2],
            [-3.2, 0.0,  3.2],
        ], dtype=float)
        uv_floor = self._project_pinhole_pts(cam, floor_world)
        if uv_floor is not None:
            fh, fw = self.floor_tex.shape[:2]
            src = np.array([[0, 0], [fw - 1, 0], [fw - 1, fh - 1], [0, fh - 1]], dtype=np.float32)
            H_fl = cv2.getPerspectiveTransform(src, uv_floor)
            warped_fl = cv2.warpPerspective(self.floor_tex, H_fl, (self.width, self.height), flags=cv2.INTER_LINEAR, borderValue=28)
            mask_fl = cv2.warpPerspective(np.full((fh, fw), 255, dtype=np.uint8), H_fl, (self.width, self.height), flags=cv2.INTER_NEAREST, borderValue=0)
            img[mask_fl > 0] = warped_fl[mask_fl > 0]

        # 2. Draw subtle perimeter walls & acoustic vertical seams + baseboards
        wall_defs = [
            (np.array([[-3.2, 0, -3.2], [3.2, 0, -3.2], [3.2, 3.1, -3.2], [-3.2, 3.1, -3.2]], float), 46),
            (np.array([[-3.2, 0,  3.2], [3.2, 0,  3.2], [3.2, 3.1,  3.2], [-3.2, 3.1,  3.2]], float), 42),
            (np.array([[-3.2, 0, -3.2], [-3.2, 0, 3.2], [-3.2, 3.1, 3.2], [-3.2, 3.1, -3.2]], float), 40),
            (np.array([[ 3.2, 0, -3.2], [ 3.2, 0, 3.2], [ 3.2, 3.1, 3.2], [ 3.2, 3.1, -3.2]], float), 44),
        ]
        for poly, shade in wall_defs:
            uv_w = self._project_pinhole_pts(cam, poly)
            if uv_w is not None:
                cv2.fillPoly(img, [uv_w.astype(np.int32)], int(shade))
                cv2.polylines(img, [uv_w.astype(np.int32)], True, int(shade - 12), 2)

        # Re-draw floor on top of walls so floor cleanly occludes wall bases
        if uv_floor is not None:
            img[mask_fl > 0] = warped_fl[mask_fl > 0]

        # 3. Draw robotics workbench along back wall (Z in [-3.1, -2.45], X in [-1.5, 0.9], Y = 0.82)
        bench_top = np.array([[-1.5, 0.82, -3.1], [0.9, 0.82, -3.1], [0.9, 0.82, -2.45], [-1.5, 0.82, -2.45]], float)
        bench_front = np.array([[-1.5, 0.0, -2.45], [0.9, 0.0, -2.45], [0.9, 0.82, -2.45], [-1.5, 0.82, -2.45]], float)
        for poly, shade in [(bench_front, 34), (bench_top, 64)]:
            uv_b = self._project_pinhole_pts(cam, poly)
            if uv_b is not None:
                cv2.fillPoly(img, [uv_b.astype(np.int32)], shade)
                cv2.polylines(img, [uv_b.astype(np.int32)], True, shade + 14, 1)

        # Dual monitor silhouette on workbench
        for mx0, mx1 in [(-0.95, -0.35), (-0.28, 0.32)]:
            mon = np.array([[mx0, 0.90, -2.92], [mx1, 0.90, -2.92], [mx1, 1.28, -2.92], [mx0, 1.28, -2.92]], float)
            uv_m = self._project_pinhole_pts(cam, mon)
            if uv_m is not None:
                cv2.fillPoly(img, [uv_m.astype(np.int32)], 26)
                cv2.polylines(img, [uv_m.astype(np.int32)], True, 78, 1)

        # Equipment rack on left side (X in [-3.1, -2.5], Z in [-1.2, 0.2], Y in [0, 1.7])
        rack_front = np.array([[-2.5, 0.0, -1.2], [-2.5, 0.0, 0.2], [-2.5, 1.7, 0.2], [-2.5, 1.7, -1.2]], float)
        uv_r = self._project_pinhole_pts(cam, rack_front)
        if uv_r is not None:
            cv2.fillPoly(img, [uv_r.astype(np.int32)], 32)
            cv2.polylines(img, [uv_r.astype(np.int32)], True, 56, 1)

        # 4. Corner vertical aluminum truss columns at (±2.65, Y, ±2.65)
        for sx in (-2.65, 2.65):
            for sz in (-2.65, 2.65):
                col_pts = np.array([[sx, 0.0, sz], [sx, 3.05, sz]], float)
                uv_c = self._project_pinhole_pts(cam, col_pts)
                if uv_c is not None:
                    cv2.line(img, tuple(uv_c[0].astype(int)), tuple(uv_c[1].astype(int)), 76, 3)

        # Apply subtle lens vignette
        return np.clip(img.astype(np.float32) * self._vignette, 10, 150).astype(np.uint8)

    def get_camera_params(self, device_id: Optional[str] = None) -> Dict[str, Any]:
        if device_id and device_id != "ALL":
            return dict(self._cam_params.get(device_id, DEFAULT_CAM_PARAMS))
        return {k: dict(v) for k, v in self._cam_params.items()}

    def set_camera_params(self, device_id: Optional[str], updates: Dict[str, Any]) -> Dict[str, Any]:
        targets = list(self._cam_params.keys()) if (not device_id or device_id == "ALL") else [device_id]
        for dev in targets:
            if dev not in self._cam_params:
                continue
            cur = self._cam_params[dev]
            if updates.get("exposure_ms") is not None:
                cur["exposure_ms"] = float(np.clip(float(updates["exposure_ms"]), 0.5, 20.0))
            if updates.get("gain_db") is not None:
                cur["gain_db"] = float(np.clip(float(updates["gain_db"]), 0.0, 24.0))
            if updates.get("gamma") is not None:
                cur["gamma"] = float(np.clip(float(updates["gamma"]), 0.6, 1.8))
            if updates.get("ir_threshold") is not None:
                cur["ir_threshold"] = int(np.clip(int(updates["ir_threshold"]), 25, 230))
            if updates.get("fps") is not None:
                cur["fps"] = int(np.clip(int(updates["fps"]), 30, 120))
            if updates.get("downsample") is not None:
                cur["downsample"] = float(np.clip(float(updates["downsample"]), 1.0, 4.0))
        return self.get_camera_params(device_id)

    def _apply_sensor_pipeline(self, gray_u8: np.ndarray, device_id: str, is_ir_mode: bool = False) -> np.ndarray:
        p = self._cam_params.get(device_id, DEFAULT_CAM_PARAMS)
        exp_scale = p["exposure_ms"] / DEFAULT_CAM_PARAMS["exposure_ms"]
        gain_scale = 10.0 ** ((p["gain_db"] - DEFAULT_CAM_PARAMS["gain_db"]) / 20.0)
        img = gray_u8.astype(np.float32) * (exp_scale * gain_scale)

        if abs(p["gamma"] - 1.0) > 1e-3:
            norm = np.clip(img / 255.0, 0.0, 1.0)
            img = (norm ** (1.0 / p["gamma"])) * 255.0

        if self.noise_enabled:
            base_sigma = 1.4 if is_ir_mode else 1.8
            noise_sigma = base_sigma * (0.7 + 0.3 * gain_scale)
            img = img + self.rng.normal(0.0, noise_sigma, img.shape)

        out_gray = np.clip(img, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out_gray, cv2.COLOR_GRAY2BGR)

    def list_devices(self) -> List[Dict[str, Any]]:
        out = []
        for d in self.device_list:
            item = dict(d)
            item["fps"] = self._cam_params[d["device_id"]]["fps"]
            item["resolution"] = list(self.get_effective_resolution(d["device_id"]))
            out.append(item)
        return out

    def set_scene_mode(self, mode: str, **kwargs: Any) -> None:
        self.mode = mode
        if "scene_source" in kwargs:
            self.scene_source = str(kwargs["scene_source"])
        else:
            self.scene_source = "preset"
        if "charuco_pose_idx" in kwargs:
            self.charuco_pose_idx = int(kwargs["charuco_pose_idx"]) % len(CHARUCO_GUIDED_POSES)
        if "wand_phase_idx" in kwargs:
            self.wand_phase_idx = int(kwargs["wand_phase_idx"]) % len(BA_SWEEP_PHASES)
        if "wand_step" in kwargs:
            self.wand_step = int(kwargs["wand_step"])

    def set_custom_charuco_pose(self, x: float, y: float, z: float, roll_deg: float, pitch_deg: float, yaw_deg: float) -> None:
        self.mode = "charuco"
        self.scene_source = "custom"
        self.auto_sweep["enabled"] = False
        self.custom_charuco_pose = {
            "x": float(x), "y": float(y), "z": float(z),
            "roll_deg": float(roll_deg), "pitch_deg": float(pitch_deg), "yaw_deg": float(yaw_deg),
        }

    def set_custom_wand_pose(self, x: float, y: float, z: float, roll_deg: float, pitch_deg: float, yaw_deg: float) -> None:
        self.mode = "wand"
        self.scene_source = "custom"
        self.auto_sweep["enabled"] = False
        self.custom_wand_pose = {
            "x": float(x), "y": float(y), "z": float(z),
            "roll_deg": float(roll_deg), "pitch_deg": float(pitch_deg), "yaw_deg": float(yaw_deg),
        }

    def set_auto_sweep(self, enabled: bool, phase_index: int = 0, speed_hz: float = 0.5) -> None:
        self.auto_sweep = {
            "enabled": bool(enabled),
            "phase_index": int(phase_index) % len(BA_SWEEP_PHASES),
            "speed_hz": float(speed_hz),
        }
        if enabled:
            self.mode = "wand"
            self.scene_source = "preset"
            self.wand_phase_idx = self.auto_sweep["phase_index"]
            self.wand_step += 1

    def current_charuco_world_corners(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.scene_source == "custom":
            R_wb, center = _euler_to_board_frame(self.custom_charuco_pose)
        else:
            pose = CHARUCO_GUIDED_POSES[self.charuco_pose_idx]
            R_wb, center = _pose_to_board_frame(pose["center_m"], pose["normal_dir"], pose["right_hint"])
        hw = self.board_phys_w / 2.0
        hh = self.board_phys_h / 2.0
        local_corners = np.array([
            [-hw, -hh, 0.0],
            [ hw, -hh, 0.0],
            [ hw,  hh, 0.0],
            [-hw,  hh, 0.0],
        ], dtype=float)
        world_corners = (R_wb @ local_corners.T).T + center
        return R_wb, center, world_corners

    def current_wand_world_endpoints(self) -> Tuple[np.ndarray, np.ndarray]:
        half_len = (WAND_LENGTH_MM / 1000.0) * 0.5
        if self.scene_source == "custom":
            p = self.custom_wand_pose
            center = np.array([p["x"], p["y"], p["z"]], dtype=float)
            R = Rotation.from_euler("yxz", [p["yaw_deg"], p["pitch_deg"], p["roll_deg"]], degrees=True).as_matrix()
            axis = R @ np.array([1.0, 0.0, 0.0], dtype=float)
            axis /= np.linalg.norm(axis)
            return center - half_len * axis, center + half_len * axis

        phase = BA_SWEEP_PHASES[self.wand_phase_idx]
        s = (self.wand_step % max(1, phase["target_frames"])) / max(1, phase["target_frames"]) * 2.0 * math.pi
        y_lo, y_hi = phase["y_range"]
        rad = phase["radius_m"]
        if phase["id"] == "ba_corners":
            corner_idx = self.wand_step % 4
            cx_sign = [-1, 1, 1, -1][corner_idx]
            cz_sign = [-1, -1, 1, 1][corner_idx]
            center = np.array([
                cx_sign * (1.15 + 0.25 * math.sin(s * 2.0)),
                y_lo + (y_hi - y_lo) * (0.5 + 0.45 * math.cos(s * 1.7 + corner_idx)),
                cz_sign * (1.15 + 0.25 * math.cos(s * 2.3)),
            ])
        else:
            center = np.array([
                rad * math.sin(s * 1.5 + 0.3 * self.wand_phase_idx),
                y_lo + (y_hi - y_lo) * (0.5 + 0.45 * math.sin(s * 2.5 + 0.6)),
                rad * math.cos(s * 1.0 - 0.4 * self.wand_phase_idx),
            ])
        axis = np.array([math.cos(s * 3.0 + 0.5), 0.55 * math.sin(s * 4.0), math.sin(s * 2.5)])
        axis /= np.linalg.norm(axis)
        return center - half_len * axis, center + half_len * axis

    def get_scene_state(self) -> Dict[str, Any]:
        pose = self.custom_charuco_pose if self.mode == "charuco" else self.custom_wand_pose
        _, board_center, board_corners = self.current_charuco_world_corners()
        pA, pB = self.current_wand_world_endpoints()
        return {
            "object_type": self.mode,
            "scene_source": self.scene_source,
            "pose": dict(pose),
            "charuco_pose": dict(self.custom_charuco_pose),
            "wand_pose": dict(self.custom_wand_pose),
            "board_corners_3d": [[round(float(v), 4) for v in pt] for pt in board_corners],
            "board_center_3d": [round(float(v), 4) for v in board_center],
            "wand_endpoints_3d": [
                [round(float(v), 4) for v in pA],
                [round(float(v), 4) for v in pB],
            ],
            "auto_sweep": dict(self.auto_sweep),
            "noise_enabled": self.noise_enabled,
            "charuco_pose_idx": self.charuco_pose_idx,
            "wand_phase_idx": self.wand_phase_idx,
            "wand_step": self.wand_step,
        }

    def _render_charuco_frame(self, cam: Dict[str, Any]) -> np.ndarray:
        _, _, world_corners = self.current_charuco_world_corners()
        pinhole = self._lab_bg_cache[cam["device_id"]].copy()

        # Soft projected floor shadow beneath board
        shadow_corners = world_corners.copy()
        shadow_corners[:, 1] = 0.002
        uv_sh = self._project_pinhole_pts(cam, shadow_corners)
        if uv_sh is not None:
            sh_mask = np.zeros_like(pinhole)
            cv2.fillPoly(sh_mask, [uv_sh.astype(np.int32)], 1)
            pinhole[sh_mask > 0] = (pinhole[sh_mask > 0].astype(np.float32) * 0.65).astype(np.uint8)

        # Perspective-warp ChArUco board on top of lab background
        cam_corners = (cam["R"] @ world_corners.T).T + cam["t"]
        if np.all(cam_corners[:, 2] > 0.3):
            uv = (cam["K"] @ cam_corners.T).T
            uv = (uv[:, :2] / uv[:, 2:3]).astype(np.float32)
            th, tw = self.board_tex.shape[:2]
            src_pts = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
            H_mat = cv2.getPerspectiveTransform(src_pts, uv)
            warped = cv2.warpPerspective(self.board_tex, H_mat, (self.width, self.height), flags=cv2.INTER_LINEAR, borderValue=34)
            mask = cv2.warpPerspective(np.full((th, tw), 255, dtype=np.uint8), H_mat, (self.width, self.height), flags=cv2.INTER_NEAREST, borderValue=0)
            pinhole[mask > 0] = warped[mask > 0]

        map_x, map_y = self._undistort_maps[cam["device_id"]]
        distorted = cv2.remap(pinhole, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=22)
        return self._apply_sensor_pipeline(distorted, cam["device_id"], is_ir_mode=False)

    def _project_distorted(self, cam: Dict[str, Any], P_world: np.ndarray) -> Optional[Tuple[float, float, float]]:
        Pc = cam["R"] @ P_world + cam["t"]
        if Pc[2] <= 0.25:
            return None
        xn, yn = Pc[0] / Pc[2], Pc[1] / Pc[2]
        rad = 1.0 + cam["k1"] * (xn * xn + yn * yn)
        u = cam["fx"] * xn * rad + cam["cx"]
        v = cam["fx"] * yn * rad + cam["cy"]
        if 4.0 <= u <= self.width - 4.0 and 4.0 <= v <= self.height - 4.0:
            return float(u), float(v), float(Pc[2])
        return None

    def _render_wand_frame(self, cam: Dict[str, Any]) -> np.ndarray:
        # 850nm bandpass-filtered IR view: heavily attenuated lab room silhouette (< 24 intensity) + bright retroreflective wand spheres
        map_x, map_y = self._undistort_maps[cam["device_id"]]
        bg_dist = cv2.remap(self._lab_bg_cache[cam["device_id"]], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=12)
        img = (bg_dist.astype(np.float32) * 0.22)  # subtle 850nm coaxial LED spill on lab floor/bench

        pA, pB = self.current_wand_world_endpoints()
        for pt in (pA, pB):
            proj = self._project_distorted(cam, pt)
            if proj is None:
                continue
            u, v, z = proj
            sigma = max(1.3, min(3.2, 7.5 / z))
            rad = int(math.ceil(sigma * 4.0))
            x0, x1 = max(0, int(u) - rad), min(self.width, int(u) + rad + 1)
            y0, y1 = max(0, int(v) - rad), min(self.height, int(v) + rad + 1)
            xs = np.arange(x0, x1, dtype=np.float32)[None, :]
            ys = np.arange(y0, y1, dtype=np.float32)[:, None]
            blob = 240.0 * np.exp(-((xs - u) ** 2 + (ys - v) ** 2) / (2.0 * sigma * sigma))
            img[y0:y1, x0:x1] = np.maximum(img[y0:y1, x0:x1], blob)

        return self._apply_sensor_pipeline(np.clip(img, 0, 255).astype(np.uint8), cam["device_id"], is_ir_mode=True)

    def get_effective_resolution(self, device_id: Optional[str] = None) -> Tuple[int, int]:
        if device_id and device_id in self._cam_params:
            ds = float(self._cam_params[device_id].get("downsample", 1.0))
        elif self._cam_params:
            ds = float(next(iter(self._cam_params.values())).get("downsample", 1.0))
        else:
            ds = 1.0
        return resolve_downsample_res(ds, self.width, self.height)

    def get_frame(self, device_id: str) -> np.ndarray:
        cam = self.true_cams.get(device_id)
        dw, dh = self.get_effective_resolution(device_id)
        if cam is None:
            return np.zeros((dh, dw, 3), dtype=np.uint8)
        if self.mode == "charuco":
            frame = self._render_charuco_frame(cam)
        elif self.mode == "wand":
            frame = self._render_wand_frame(cam)
        else:
            map_x, map_y = self._undistort_maps[device_id]
            bg_dist = cv2.remap(self._lab_bg_cache[device_id], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=18)
            frame = self._apply_sensor_pipeline(bg_dist, device_id, is_ir_mode=False)
        if dw != self.width or dh != self.height:
            frame = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)
        return frame


# Re-export HikGigEProvider for backward compatibility
from .gige_provider import HikGigEProvider  # noqa: E402,F401
