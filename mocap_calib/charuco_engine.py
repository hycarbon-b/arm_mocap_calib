"""ChArUco detection (OpenCV 4.11 CharucoDetector) and multi-camera pose-graph initialization."""

from __future__ import annotations
from collections import deque
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from .templates import CHARUCO_SPEC, nominal_fx


class CharucoEngine:
    def __init__(self) -> None:
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, CHARUCO_SPEC["dict_name"]))
        self.sx = CHARUCO_SPEC["squares_x"]
        self.sy = CHARUCO_SPEC["squares_y"]
        self.sq_m = CHARUCO_SPEC["square_mm"] / 1000.0
        self.mk_m = CHARUCO_SPEC["marker_mm"] / 1000.0
        self.board = cv2.aruco.CharucoBoard((self.sx, self.sy), self.sq_m, self.mk_m, self.aruco_dict)
        self.detector = cv2.aruco.CharucoDetector(self.board)

        # Center board coordinates so (0, 0, 0) is the center of the board face
        raw_obj = self.board.getChessboardCorners().astype(np.float64)
        self.board_center_offset = np.array([self.sx * self.sq_m * 0.5, self.sy * self.sq_m * 0.5, 0.0], dtype=np.float64)
        self.centered_obj_pts = raw_obj - self.board_center_offset

    def detect(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """Run real OpenCV CharucoDetector on a BGR frame."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        charuco_corners, charuco_ids, marker_corners, marker_ids = self.detector.detectBoard(gray)
        if charuco_corners is None or charuco_ids is None or len(charuco_ids) == 0:
            return {"count": 0, "corners": np.zeros((0, 2), dtype=np.float64), "ids": np.zeros((0,), dtype=np.int32)}
        pts = charuco_corners.reshape(-1, 2).astype(np.float64)
        ids = charuco_ids.reshape(-1).astype(np.int32)
        return {"count": int(len(ids)), "corners": pts, "ids": ids}

    def draw_overlay(self, frame_bgr: np.ndarray, det: Dict[str, Any], cam_label: str = "") -> np.ndarray:
        vis = frame_bgr.copy()
        n = det["count"]
        for (u, v), cid in zip(det["corners"], det["ids"]):
            cv2.circle(vis, (int(round(u)), int(round(v))), 5, (0, 240, 120), -1)
            cv2.circle(vis, (int(round(u)), int(round(v))), 8, (0, 180, 255), 1)
        color = (0, 230, 120) if n >= 6 else (60, 140, 255)
        cv2.putText(vis, f"{cam_label}  ChArUco: {n} corners", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        return vis

    def board_centered_points(self, ids: np.ndarray) -> np.ndarray:
        return self.centered_obj_pts[ids]

    def initialize_rig(
        self,
        cam_ids: List[str],
        snapshots: List[Dict[str, Any]],
        resolution: Tuple[int, int] = (1280, 1080),
        nominal_hfov: float = 72.0,
    ) -> Dict[str, Any]:
        """Compute initial intrinsics (K, dist) and unified world-frame extrinsics (R, t) for all N cameras.

        World frame is anchored to snapshot 0 (origin board lying flat on floor Y=0.01m, +X right, +Y up, +Z forward).
        """
        w, h = resolution
        for snap in snapshots:
            for det in snap.get("detections", {}).values():
                if det and det.get("image_size"):
                    w, h = int(det["image_size"][0]), int(det["image_size"][1])
                    break
            else:
                continue
            break
        fx0 = nominal_fx(w, nominal_hfov)
        K_default = np.array([[fx0, 0.0, w / 2.0], [0.0, fx0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        # 1. Per-camera initial intrinsics (or nominal fallback if insufficient views)
        intrinsics: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for cid in cam_ids:
            obj_list, img_list = [], []
            for snap in snapshots:
                det = snap["detections"].get(cid)
                if det is not None and det["count"] >= 8:
                    obj_list.append(self.board_centered_points(det["ids"]).astype(np.float32))
                    img_list.append(det["corners"].astype(np.float32).reshape(-1, 1, 2))
            if len(obj_list) >= 4:
                flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
                K_init = K_default.copy()
                dist_init = np.zeros((5, 1), dtype=np.float64)
                try:
                    rms, K_est, dist_est, _, _ = cv2.calibrateCamera(
                        obj_list, img_list, (w, h), K_init, dist_init, flags=flags
                    )
                    if np.isfinite(rms) and rms < 8.0 and 0.6 * fx0 < K_est[0, 0] < 1.5 * fx0:
                        intrinsics[cid] = (K_est, dist_est.ravel()[:5])
                    else:
                        intrinsics[cid] = (K_default.copy(), np.zeros(5, dtype=np.float64))
                except cv2.error:
                    intrinsics[cid] = (K_default.copy(), np.zeros(5, dtype=np.float64))
            else:
                intrinsics[cid] = (K_default.copy(), np.zeros(5, dtype=np.float64))

        # 2. Solve per-(snapshot, camera) board-to-camera transform T_cb (4x4)
        T_cb_map: Dict[Tuple[int, str], np.ndarray] = {}
        for s_idx, snap in enumerate(snapshots):
            for cid in cam_ids:
                det = snap["detections"].get(cid)
                if det is None or det["count"] < 6:
                    continue
                K, dist = intrinsics[cid]
                obj_pts = self.board_centered_points(det["ids"]).astype(np.float64)
                img_pts = det["corners"].astype(np.float64)
                ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
                if not ok:
                    continue
                R_cb, _ = cv2.Rodrigues(rvec)
                T_cb = np.eye(4, dtype=np.float64)
                T_cb[:3, :3] = R_cb
                T_cb[:3, 3] = tvec.ravel()
                T_cb_map[(s_idx, cid)] = T_cb

        # 3. Anchor Pose 0 (origin board on floor Y=0.01m: board +X -> world +X, board +Z normal -> world +Y, board +Y -> world -Z)
        # Wait: check right-handedness of _pose_to_board_frame([0,0.01,0], [0,1,0], [1,0,0]):
        # x_b = [1,0,0], z_b = [0,1,0], y_b = z_b x x_b = [0,1,0] x [1,0,0] = [0,0,-1].
        # So T_wb0 maps board-local point -> world point!
        T_wb: Dict[int, np.ndarray] = {}
        T_wb0 = np.eye(4, dtype=np.float64)
        T_wb0[:3, :3] = np.array([
            [1.0, 0.0,  0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0,  0.0],
        ], dtype=np.float64)
        T_wb0[:3, 3] = np.array([0.0, 0.01, 0.0], dtype=np.float64)
        T_wb[0] = T_wb0

        # 4. BFS across bipartite (pose <-> camera) graph to recover all T_cw (world-to-camera) and T_wb (board-to-world)
        T_cw: Dict[str, np.ndarray] = {}
        q: deque = deque([("pose", 0)])
        while q:
            kind, idx = q.popleft()
            if kind == "pose":
                T_wb_p = T_wb[idx]
                T_bw_p = np.linalg.inv(T_wb_p)
                for cid in cam_ids:
                    if cid not in T_cw and (idx, cid) in T_cb_map:
                        # T_cw = T_cb @ T_bw
                        T_cw[cid] = T_cb_map[(idx, cid)] @ T_bw_p
                        q.append(("cam", cid))
            else:
                T_cw_c = T_cw[idx]
                T_wc_c = np.linalg.inv(T_cw_c)
                for s_idx in range(len(snapshots)):
                    if s_idx not in T_wb and (s_idx, idx) in T_cb_map:
                        # T_wb = T_wc @ T_cb
                        T_wb[s_idx] = T_wc_c @ T_cb_map[(s_idx, idx)]
                        q.append(("pose", s_idx))

        cams_out: Dict[str, Dict[str, Any]] = {}
        for cid in cam_ids:
            if cid not in T_cw:
                continue
            K, dist = intrinsics[cid]
            T = T_cw[cid]
            R = T[:3, :3]
            t = T[:3, 3]
            pos = -R.T @ t
            cams_out[cid] = {
                "id": cid,
                "K": K,
                "fx": float(K[0, 0]),
                "cx": float(K[0, 2]),
                "cy": float(K[1, 2]),
                "k1": float(dist[0]),
                "dist": dist,
                "R": R,
                "t": t,
                "world_pos_m": pos,
            }

        return {
            "registered_cams": list(cams_out.keys()),
            "missing_cams": [c for c in cam_ids if c not in cams_out],
            "cameras": cams_out,
            "board_poses_wb": T_wb,
        }
