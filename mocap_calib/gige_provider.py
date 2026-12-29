"""Hikrobot GigE Vision camera provider (e.g. MV-CA013-A0GM: 1280x1024 Mono8 @ 92.8 fps).

Supports real Hikrobot MVS SDK (libMvCameraControl / MvCameraControl_class) when physical
GigE cameras are attached, plus a real UDP-loopback GVSP-chunked Mono8 transport (8192B
jumbo packets over 127.0.0.1) for deterministic real-time pipeline benchmarking.
"""

from __future__ import annotations
import ctypes
import os
import socket
import sys
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from .camera_provider import CameraProvider, DEFAULT_CAM_PARAMS, make_synthetic_ir_frame
from .templates import resolve_downsample_res


class HikGigEProvider(CameraProvider):
    """Hikrobot GigE Vision camera provider outputting native 1-channel Mono8 frames."""

    GIGE_PACKET_PAYLOAD = 8192  # ~8 KB GVSP jumbo payload per UDP datagram

    def __init__(
        self,
        num_cameras: int = 4,
        width: int = 1280,
        height: int = 1024,
        fps: float = 92.8,
        allow_loopback: bool = True,
        use_udp_loopback: bool = True,
        seed: int = 2026,
    ):
        self.num_cameras = num_cameras
        self.width = width
        self.height = height
        self.fps = float(fps)
        self.allow_loopback = allow_loopback
        self.use_udp_loopback = use_udp_loopback
        self.seed = seed
        self._params: Dict[str, Dict[str, Any]] = {}
        self._mvs_available = False
        self._mvs_cams: Dict[str, Any] = {}
        self._udp_socks: Dict[str, Tuple[socket.socket, socket.socket, int]] = {}
        self._loopback_frames: Dict[str, np.ndarray] = {}
        self._try_init_mvs()

        if not self._mvs_available and self.allow_loopback:
            self._init_loopback_devices()

    def _try_init_mvs(self) -> None:
        mvs_paths = [
            os.environ.get("MVS_PYTHON_PATH", ""),
            "/opt/MVS/Samples/64/Python/MvImport",
            "/opt/MVS/Samples/aarch64/Python/MvImport",
        ]
        for p in mvs_paths:
            if p and os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)
        try:
            from MvCameraControl_class import MV_CC_DEVICE_INFO_LIST, MV_GIGE_DEVICE, MvCamera  # type: ignore
            dev_list = MV_CC_DEVICE_INFO_LIST()
            ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE, dev_list)
            if ret == 0 and dev_list.nDeviceNum > 0:
                self._mvs_available = True
                self._mvs_dev_list = dev_list
                self._mvs_cls = MvCamera
        except Exception:
            self._mvs_available = False

    def _init_loopback_devices(self) -> None:
        rng = np.random.default_rng(self.seed)
        for idx in range(self.num_cameras):
            dev_id = f"gige://192.168.1.{101 + idx}/MV-CA013-A0GM"
            self._params[dev_id] = {
                **DEFAULT_CAM_PARAMS,
                "fps": self.fps,
                "downsample": 1.0,
                "ir_threshold": 60,
            }
            self._loopback_frames[dev_id] = make_synthetic_ir_frame(
                self.width, self.height, cam_idx=idx, rng=rng, channels=1
            )

    def _ensure_udp_pair(self, device_id: str) -> Tuple[socket.socket, socket.socket, int]:
        if device_id not in self._udp_socks:
            rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
            rx.bind(("127.0.0.1", 0))
            rx.settimeout(0.5)
            port = rx.getsockname()[1]
            tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            tx.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 * 1024 * 1024)
            self._udp_socks[device_id] = (tx, rx, port)
        return self._udp_socks[device_id]

    def list_devices(self) -> List[Dict[str, Any]]:
        if self._mvs_available:
            return [
                {
                    "device_id": f"gige://mvs_idx_{i}",
                    "name": f"Hikrobot GigE #{i} (MVS)",
                    "resolution": [self.width, self.height],
                    "fps": self.fps,
                    "pixel_format": "Mono8",
                    "simulated": False,
                }
                for i in range(self._mvs_dev_list.nDeviceNum)
            ]
        return [
            {
                "device_id": dev_id,
                "name": f"MV-CA013-A0GM #{idx} ({'UDP-Loopback' if self.use_udp_loopback else 'ZeroCopy-Mono8'})",
                "resolution": [self.width, self.height],
                "fps": self.fps,
                "pixel_format": "Mono8",
                "simulated": True,
            }
            for idx, dev_id in enumerate(sorted(self._loopback_frames.keys()))
        ]

    def get_camera_params(self, device_id: Optional[str] = None) -> Dict[str, Any]:
        if device_id and device_id != "ALL":
            return dict(self._params.get(device_id, DEFAULT_CAM_PARAMS))
        return {k: dict(v) for k, v in self._params.items()}

    def set_camera_params(self, device_id: Optional[str], updates: Dict[str, Any]) -> Dict[str, Any]:
        targets = list(self._params.keys()) if (not device_id or device_id == "ALL") else [device_id]
        for dev in targets:
            cur = dict(self._params.get(dev, DEFAULT_CAM_PARAMS))
            for k, v in updates.items():
                if k in DEFAULT_CAM_PARAMS and v is not None:
                    cur[k] = float(v) if k in ("exposure_ms", "gain_db", "gamma", "downsample", "fps") else int(v)
            self._params[dev] = cur
        return self.get_camera_params(device_id)

    def get_effective_resolution(self, device_id: Optional[str] = None) -> Tuple[int, int]:
        p = self._params.get(device_id, DEFAULT_CAM_PARAMS) if device_id else DEFAULT_CAM_PARAMS
        return resolve_downsample_res(float(p.get("downsample", 1.0)), self.width, self.height)

    def get_frame_gray(self, device_id: str) -> np.ndarray:
        """Return a native 1-channel Mono8 (H, W) uint8 frame."""
        dw, dh = self.get_effective_resolution(device_id)
        if not self._mvs_available:
            base = self._loopback_frames.get(device_id)
            if base is None:
                return np.zeros((dh, dw), dtype=np.uint8)
            frame = base if (dw == self.width and dh == self.height) else cv2.resize(base, (dw, dh), interpolation=cv2.INTER_AREA)
            if not self.use_udp_loopback:
                return frame
            return self._udp_roundtrip(device_id, frame, dw, dh)

        cam = self._mvs_cams.get(device_id)
        if cam is None:
            return np.zeros((dh, dw), dtype=np.uint8)
        from MvCameraControl_class import MV_FRAME_OUT  # type: ignore
        st_out = MV_FRAME_OUT()
        if cam.MV_CC_GetImageBuffer(st_out, 100) != 0:
            return np.zeros((dh, dw), dtype=np.uint8)
        try:
            buf_size = st_out.stFrameInfo.nFrameLen
            arr = np.ctypeslib.as_array(
                ctypes.cast(st_out.pBufAddr, ctypes.POINTER(ctypes.c_ubyte)), shape=(buf_size,)
            ).copy()
            return arr.reshape((st_out.stFrameInfo.nHeight, st_out.stFrameInfo.nWidth))
        finally:
            cam.MV_CC_FreeImageBuffer(st_out)

    def _udp_roundtrip(self, device_id: str, frame: np.ndarray, dw: int, dh: int) -> np.ndarray:
        tx, rx, port = self._ensure_udp_pair(device_id)
        mv = memoryview(frame).cast("B")
        total_bytes = len(mv)
        out = bytearray(total_bytes)
        out_mv = memoryview(out)
        chunk = self.GIGE_PACKET_PAYLOAD
        burst = 16
        offset = 0
        while offset < total_bytes:
            spans = []
            for _ in range(burst):
                if offset >= total_bytes:
                    break
                end = min(offset + chunk, total_bytes)
                tx.sendto(mv[offset:end], ("127.0.0.1", port))
                spans.append((offset, end))
                offset = end
            for s0, s1 in spans:
                if rx.recv_into(out_mv[s0:s1]) != (s1 - s0):
                    break
        return np.frombuffer(out, dtype=np.uint8).reshape((dh, dw))

    def get_frame(self, device_id: str) -> np.ndarray:
        """Return a 3-channel BGR frame (for UI preview compatibility)."""
        gray = self.get_frame_gray(device_id)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def set_scene_mode(self, mode: str, **kwargs: Any) -> None:
        return None

    def close(self) -> None:
        for tx, rx, _ in self._udp_socks.values():
            try:
                tx.close()
                rx.close()
            except Exception:
                pass
        self._udp_socks.clear()
