"""IR blob centroid extractor and Sparse LM + soft_l1 Joint Bundle Adjustment solver."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .charuco_engine import CharucoEngine
from .templates import WAND_LENGTH_MM


def detect_ir_blobs(frame_bgr: np.ndarray, thresh: int = 45, max_blobs: int = 2) -> List[Dict[str, float]]:
    """Extract sub-pixel intensity-weighted IR marker centroids from a dark IR frame."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    _, bw = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    blobs = []
    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        min_area = 1 if gray.shape[1] <= 480 else 2
        if area < min_area or area > 450:
            continue
        x0, y0 = int(stats[lbl, cv2.CC_STAT_LEFT]), int(stats[lbl, cv2.CC_STAT_TOP])
        w, h = int(stats[lbl, cv2.CC_STAT_WIDTH]), int(stats[lbl, cv2.CC_STAT_HEIGHT])
        patch = gray[y0 : y0 + h, x0 : x0 + w].astype(np.float64)
        mask = labels[y0 : y0 + h, x0 : x0 + w] == lbl
        weights = np.where(mask, np.maximum(0.0, patch - 10.0), 0.0)
        wsum = float(weights.sum())
        if wsum <= 1e-6:
            continue
        xs = np.arange(x0, x0 + w, dtype=np.float64)[None, :]
        ys = np.arange(y0, y0 + h, dtype=np.float64)[:, None]
        u = float((weights * xs).sum() / wsum)
        v = float((weights * ys).sum() / wsum)
        peak = float(patch[mask].max())
        blobs.append({"u": u, "v": v, "area": float(area), "peak": peak})
    blobs.sort(key=lambda b: b["peak"] * b["area"], reverse=True)
    return blobs[:max_blobs]


def _undistort_ray(cam: Dict[str, Any], uv: Tuple[float, float]) -> Tuple[float, float]:
    xd = (uv[0] - cam["cx"]) / cam["fx"]
    yd = (uv[1] - cam["cy"]) / cam["fx"]
    xn, yn = xd, yd
    k1 = cam["k1"]
    for _ in range(5):
        rad = 1.0 + k1 * (xn * xn + yn * yn)
        xn = xd / rad
        yn = yd / rad
    return xn, yn


def triangulate_dlt(cams_obs: List[Tuple[Dict[str, Any], Tuple[float, float]]]) -> Optional[np.ndarray]:
    if len(cams_obs) < 2:
        return None
    A = []
    for cam, uv in cams_obs:
        xn, yn = _undistort_ray(cam, uv)
        P = np.hstack([cam["R"], cam["t"].reshape(3, 1)])
        A.append(xn * P[2] - P[0])
        A.append(yn * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.array(A))
    Xh = Vt[-1]
    if abs(Xh[3]) < 1e-9:
        return None
    return Xh[:3] / Xh[3]


def _project_pt(cam: Dict[str, Any], P: np.ndarray) -> np.ndarray:
    Pc = cam["R"] @ P + cam["t"]
    z = max(0.1, float(Pc[2]))
    xn, yn = Pc[0] / z, Pc[1] / z
    rad = 1.0 + cam["k1"] * (xn * xn + yn * yn)
    return np.array([cam["fx"] * xn * rad + cam["cx"], cam["fx"] * yn * rad + cam["cy"]], dtype=np.float64)


def pair_wand_blobs_across_cameras(
    init_cams: Dict[str, Dict[str, Any]],
    frame_blobs: Dict[str, List[Dict[str, float]]],
) -> Optional[Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]]]:
    """Consistently label the 2 endpoints (A, B) of a rigid wand across all cameras seeing 2 blobs."""
    valid_cids = [cid for cid, bl in frame_blobs.items() if cid in init_cams and len(bl) == 2]
    if len(valid_cids) < 2:
        return None

    # Use the first two cameras to resolve the 2-way permutation ambiguity (minimizing epipolar/reproj residual)
    c0, c1 = valid_cids[0], valid_cids[1]
    b0 = [(frame_blobs[c0][0]["u"], frame_blobs[c0][0]["v"]), (frame_blobs[c0][1]["u"], frame_blobs[c0][1]["v"])]
    b1 = [(frame_blobs[c1][0]["u"], frame_blobs[c1][0]["v"]), (frame_blobs[c1][1]["u"], frame_blobs[c1][1]["v"])]

    best_cost = 1e18
    best_pair = None
    for swap in (False, True):
        p1A, p1B = (b1[1], b1[0]) if swap else (b1[0], b1[1])
        XA = triangulate_dlt([(init_cams[c0], b0[0]), (init_cams[c1], p1A)])
        XB = triangulate_dlt([(init_cams[c0], b0[1]), (init_cams[c1], p1B)])
        if XA is None or XB is None:
            continue
        err = (
            np.linalg.norm(_project_pt(init_cams[c0], XA) - b0[0])
            + np.linalg.norm(_project_pt(init_cams[c1], XA) - p1A)
            + np.linalg.norm(_project_pt(init_cams[c0], XB) - b0[1])
            + np.linalg.norm(_project_pt(init_cams[c1], XB) - p1B)
        )
        # Also weakly prefer physically plausible wand length (~0.25m)
        len_pen = abs(float(np.linalg.norm(XA - XB)) - WAND_LENGTH_MM / 1000.0) * 80.0
        if err + len_pen < best_cost:
            best_cost = err + len_pen
            best_pair = (XA, XB, {c0: b0[0], c1: p1A}, {c0: b0[1], c1: p1B})

    if best_pair is None or best_cost > 120.0:
        return None

    XA, XB, obsA, obsB = best_pair
    # Assign remaining cameras by nearest reprojection to (XA, XB)
    for cid in valid_cids[2:]:
        uv0 = (frame_blobs[cid][0]["u"], frame_blobs[cid][0]["v"])
        uv1 = (frame_blobs[cid][1]["u"], frame_blobs[cid][1]["v"])
        pA = _project_pt(init_cams[cid], XA)
        pB = _project_pt(init_cams[cid], XB)
        c_direct = np.linalg.norm(pA - uv0) + np.linalg.norm(pB - uv1)
        c_swap = np.linalg.norm(pA - uv1) + np.linalg.norm(pB - uv0)
        if c_direct <= c_swap:
            obsA[cid], obsB[cid] = uv0, uv1
        else:
            obsA[cid], obsB[cid] = uv1, uv0

    # Refine initial XA, XB using all assigned cameras
    XA_all = triangulate_dlt([(init_cams[c], uv) for c, uv in obsA.items()])
    XB_all = triangulate_dlt([(init_cams[c], uv) for c, uv in obsB.items()])
    if XA_all is None or XB_all is None:
        return None
    return XA_all, XB_all, obsA, obsB


def run_joint_bundle_adjustment(
    charuco_engine: CharucoEngine,
    init_result: Dict[str, Any],
    charuco_snapshots: List[Dict[str, Any]],
    wand_frames: List[Dict[str, Any]],
    wand_length_mm: float = WAND_LENGTH_MM,
) -> Dict[str, Any]:
    """Run Sparse LM + soft_l1 Joint Bundle Adjustment over:
    - All N cameras: (rvec[3], t[3], fx, cx, cy, k1) = 10 params/cam
    - All non-origin ChArUco board poses: (rvec[3], t[3]) = 6 params/pose (Origin pose 0 fixed as world ground plane!)
    - All 3D wand endpoints: 6 params/wand_frame (with exact rigid wand length constraint)
    """
    cam_ids = sorted(init_result["cameras"].keys())
    n_cams = len(cam_ids)
    cid_to_idx = {cid: i for i, cid in enumerate(cam_ids)}
    init_cams = init_result["cameras"]

    # Collect ChArUco observations
    # Origin pose 0 is fixed at T_wb[0]; other poses with T_wb are optimized
    opt_pose_indices = [s for s in sorted(init_result["board_poses_wb"].keys()) if s > 0]
    pose_to_opt = {s: idx for idx, s in enumerate(opt_pose_indices)}
    T_wb0 = init_result["board_poses_wb"][0]

    charuco_obs: List[Tuple[int, int, int, np.ndarray]] = []  # (snap_idx, cam_idx, corner_id, uv)
    for s_idx, snap in enumerate(charuco_snapshots):
        if s_idx not in init_result["board_poses_wb"]:
            continue
        for cid, det in snap["detections"].items():
            if cid not in cid_to_idx or det["count"] < 4:
                continue
            ci = cid_to_idx[cid]
            for corner_id, uv in zip(det["ids"], det["corners"]):
                charuco_obs.append((s_idx, ci, int(corner_id), uv))

    # Pair wand frames into consistent (XA, XB, obsA, obsB)
    paired_wands = []
    for wf in wand_frames:
        paired = pair_wand_blobs_across_cameras(init_cams, wf["blobs"])
        if paired is not None:
            paired_wands.append(paired)

    n_poses = len(opt_pose_indices)
    n_wands = len(paired_wands)
    n_cam_vars = n_cams * 10
    n_pose_vars = n_poses * 6
    n_wand_vars = n_wands * 6
    total_vars = n_cam_vars + n_pose_vars + n_wand_vars

    # Build initial parameter vector x0
    x0_parts = []
    for cid in cam_ids:
        c = init_cams[cid]
        rv = Rotation.from_matrix(c["R"]).as_rotvec()
        x0_parts.append(np.concatenate([rv, c["t"], [c["fx"], c["cx"], c["cy"], c["k1"]]]))
    for s_idx in opt_pose_indices:
        T = init_result["board_poses_wb"][s_idx]
        rv = Rotation.from_matrix(T[:3, :3]).as_rotvec()
        x0_parts.append(np.concatenate([rv, T[:3, 3]]))
    for XA, XB, _, _ in paired_wands:
        x0_parts.append(np.concatenate([XA, XB]))
    x0 = np.concatenate(x0_parts)

    # Flatten wand observations for fast residual evaluation
    wand_obs_flat: List[Tuple[int, int, int, Tuple[float, float]]] = []  # (wand_idx, end_idx 0/1, cam_idx, uv)
    for wi, (_, _, obsA, obsB) in enumerate(paired_wands):
        for cid, uv in obsA.items():
            wand_obs_flat.append((wi, 0, cid_to_idx[cid], uv))
        for cid, uv in obsB.items():
            wand_obs_flat.append((wi, 1, cid_to_idx[cid], uv))

    # Precompute Jacobian sparsity pattern
    n_res = len(charuco_obs) * 2 + len(wand_obs_flat) * 2 + n_wands
    S = lil_matrix((n_res, total_vars), dtype=int)
    row = 0
    for s_idx, ci, _, _ in charuco_obs:
        S[row : row + 2, ci * 10 : (ci + 1) * 10] = 1
        if s_idx in pose_to_opt:
            po = n_cam_vars + pose_to_opt[s_idx] * 6
            S[row : row + 2, po : po + 6] = 1
        row += 2
    for wi, end_i, ci, _ in wand_obs_flat:
        S[row : row + 2, ci * 10 : (ci + 1) * 10] = 1
        wo = n_cam_vars + n_pose_vars + wi * 6 + end_i * 3
        S[row : row + 2, wo : wo + 3] = 1
        row += 2
    for wi in range(n_wands):
        wo = n_cam_vars + n_pose_vars + wi * 6
        S[row, wo : wo + 6] = 1
        row += 1

    wand_len_m = wand_length_mm / 1000.0
    centered_pts = charuco_engine.centered_obj_pts

    def unpack_cams(x: np.ndarray) -> List[Dict[str, Any]]:
        cams = []
        for i in range(n_cams):
            o = i * 10
            R = Rotation.from_rotvec(x[o : o + 3]).as_matrix()
            t = x[o + 3 : o + 6]
            fx, cx, cy, k1 = x[o + 6], x[o + 7], x[o + 8], x[o + 9]
            cams.append({"R": R, "t": t, "fx": fx, "cx": cx, "cy": cy, "k1": k1})
        return cams

    def residuals(x: np.ndarray) -> np.ndarray:
        cams = unpack_cams(x)
        # Precompute board transforms
        pose_mats: Dict[int, Tuple[np.ndarray, np.ndarray]] = {0: (T_wb0[:3, :3], T_wb0[:3, 3])}
        for s_idx, pi in pose_to_opt.items():
            po = n_cam_vars + pi * 6
            pose_mats[s_idx] = (Rotation.from_rotvec(x[po : po + 3]).as_matrix(), x[po + 3 : po + 6])

        res = np.empty(n_res, dtype=np.float64)
        idx = 0
        for s_idx, ci, corner_id, uv in charuco_obs:
            R_wb, t_wb = pose_mats[s_idx]
            Pw = R_wb @ centered_pts[corner_id] + t_wb
            c = cams[ci]
            Pc = c["R"] @ Pw + c["t"]
            z = max(0.1, Pc[2])
            xn, yn = Pc[0] / z, Pc[1] / z
            rad = 1.0 + c["k1"] * (xn * xn + yn * yn)
            res[idx] = c["fx"] * xn * rad + c["cx"] - uv[0]
            res[idx + 1] = c["fx"] * yn * rad + c["cy"] - uv[1]
            idx += 2

        wand_base = n_cam_vars + n_pose_vars
        for wi, end_i, ci, uv in wand_obs_flat:
            wo = wand_base + wi * 6 + end_i * 3
            Pw = x[wo : wo + 3]
            c = cams[ci]
            Pc = c["R"] @ Pw + c["t"]
            z = max(0.1, Pc[2])
            xn, yn = Pc[0] / z, Pc[1] / z
            rad = 1.0 + c["k1"] * (xn * xn + yn * yn)
            res[idx] = c["fx"] * xn * rad + c["cx"] - uv[0]
            res[idx + 1] = c["fx"] * yn * rad + c["cy"] - uv[1]
            idx += 2

        for wi in range(n_wands):
            wo = wand_base + wi * 6
            d = float(np.linalg.norm(x[wo : wo + 3] - x[wo + 3 : wo + 6]))
            res[idx] = (d - wand_len_m) * 400.0
            idx += 1
        return res

    # Compute initial reprojection RMSE
    r0 = residuals(x0)
    n_px_res = len(charuco_obs) * 2 + len(wand_obs_flat) * 2
    init_rmse_px = float(np.sqrt(np.mean(r0[:n_px_res] ** 2))) if n_px_res > 0 else 0.0

    # Run Sparse LM + soft_l1 robust BA
    sol = least_squares(
        residuals,
        x0,
        jac_sparsity=S,
        x_scale="jac",
        method="trf",
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=80,
    )

    r_final = residuals(sol.x)
    final_rmse_px = float(np.sqrt(np.mean(r_final[:n_px_res] ** 2))) if n_px_res > 0 else 0.0

    # Per-camera reprojection RMSE
    per_cam_sq: Dict[int, List[float]] = {i: [] for i in range(n_cams)}
    pos_r = 0
    for _, ci, _, _ in charuco_obs:
        per_cam_sq[ci].append(float(r_final[pos_r] ** 2 + r_final[pos_r + 1] ** 2))
        pos_r += 2
    for _, _, ci, _ in wand_obs_flat:
        per_cam_sq[ci].append(float(r_final[pos_r] ** 2 + r_final[pos_r + 1] ** 2))
        pos_r += 2

    opt_cams = unpack_cams(sol.x)
    cams_out: List[Dict[str, Any]] = []
    for i, cid in enumerate(cam_ids):
        c = opt_cams[i]
        R, t = c["R"], c["t"]
        world_pos = -R.T @ t
        cam_rmse = float(np.sqrt(np.mean(per_cam_sq[i]))) if per_cam_sq[i] else 0.0
        K = [[round(float(c["fx"]), 3), 0.0, round(float(c["cx"]), 3)],
             [0.0, round(float(c["fx"]), 3), round(float(c["cy"]), 3)],
             [0.0, 0.0, 1.0]]
        cams_out.append({
            "id": cid,
            "K": K,
            "dist": [round(float(c["k1"]), 5), 0.0, 0.0, 0.0, 0.0],
            "R": [[round(float(v), 6) for v in row] for row in R],
            "t": [round(float(v), 6) for v in t],
            "world_pos_m": [round(float(v), 4) for v in world_pos],
            "reproj_rmse_px": round(cam_rmse, 3),
        })

    # Recover wand 3D points & scale statistics
    wand_base = n_cam_vars + n_pose_vars
    wand_pts_3d = []
    wand_lens_mm = []
    for wi in range(n_wands):
        wo = wand_base + wi * 6
        pA = sol.x[wo : wo + 3]
        pB = sol.x[wo + 3 : wo + 6]
        wand_pts_3d.append([[round(float(v), 4) for v in pA], [round(float(v), 4) for v in pB]])
        wand_lens_mm.append(float(np.linalg.norm(pA - pB) * 1000.0))

    wand_mean = float(np.mean(wand_lens_mm)) if wand_lens_mm else wand_length_mm
    wand_std = float(np.std(wand_lens_mm)) if wand_lens_mm else 0.0

    return {
        "success": True,
        "nfev": int(sol.nfev),
        "init_reproj_rmse_px": round(init_rmse_px, 3),
        "mean_reproj_rmse_px": round(final_rmse_px, 3),
        "num_charuco_obs": len(charuco_obs),
        "num_wand_frames": n_wands,
        "wand_recovered_mean_mm": round(wand_mean, 3),
        "wand_recovered_std_mm": round(wand_std, 3),
        "cameras": cams_out,
        "wand_points_3d": wand_pts_3d,
    }
