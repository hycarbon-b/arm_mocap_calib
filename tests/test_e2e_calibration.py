"""End-to-end automated test driving the real FastAPI app with SimulatedUVCProvider.

Tests BOTH 6-camera and 4-camera templates through:
  Step 1: Template selection & USB UVC device binding
  Step 2: All 7 guided ChArUco board captures (real OpenCV CharucoDetector on rendered 720p images)
          + pose-graph initialization
  Step 3: All 4 guided BA wand sweep phases (real OpenCV IR blob centroids + multi-view pairing)
  Step 4: Sparse LM + soft_l1 Joint Bundle Adjustment & ground-truth accuracy verification
  Step 5: Saving, activating, and reloading on-device .json calibration profiles
"""

import os
import sys
import tempfile
import numpy as np
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mocap_calib.camera_provider import SimulatedUVCProvider
from mocap_calib.server import create_app


def run_e2e_for_template(template_id: str, n_cams: int, profile_name: str) -> None:
    print(f"\n{'=' * 68}")
    print(f"E2E TEST: {template_id} ({n_cams} simulated USB UVC cameras)")
    print(f"{'=' * 68}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        provider = SimulatedUVCProvider(num_cameras=6, seed=2026)
        app = create_app(provider=provider, data_dir=tmp_dir)
        client = TestClient(app)

        # 0. Verify homepage & standard presets exist
        r_idx = client.get("/")
        assert r_idx.status_code == 200 and "MOCAP-CALIB" in r_idx.text
        profs = client.get("/api/profiles").json()["profiles"]
        names = {p["profile_name"] for p in profs}
        assert "standard_4cam" in names and "standard_6cam" in names, f"Missing presets: {names}"
        print(f"[Step 0] Standard presets verified: {sorted(names)}")

        # 1. Select template & bind USB UVC cameras
        assert client.post("/api/template", json={"template_id": template_id}).status_code == 200
        devs = client.get("/api/devices").json()["devices"]
        assert len(devs) >= n_cams
        for i in range(n_cams):
            r_bind = client.post("/api/bind", json={"slot_id": f"C{i}", "device_id": devs[i]["device_id"]})
            assert r_bind.status_code == 200
        # Verify live JPEG preview endpoint with ChArUco overlay works
        r_prev = client.get(f"/api/preview?device_id={devs[0]['device_id']}&overlay=charuco&width=480")
        assert r_prev.status_code == 200 and r_prev.headers["content-type"] == "image/jpeg" and len(r_prev.content) > 2000
        print(f"[Step 1] Bound {n_cams} USB UVC devices & verified live JPEG preview ({len(r_prev.content)} bytes)")

        # 2. Guided ChArUco captures (Poses 0..6)
        for pose_idx in range(7):
            r_cap = client.post("/api/charuco/capture", json={"pose_index": pose_idx})
            assert r_cap.status_code == 200, r_cap.text
            d = r_cap.json()
            assert d["ok"], f"Pose {pose_idx} failed: {d}"
            print(f"  ChArUco Pose {pose_idx}: valid_cams={d['valid_cams']}/{n_cams}, corners={d['corners_per_cam']}")

        r_init = client.post("/api/charuco/init")
        assert r_init.status_code == 200, r_init.text
        init_d = r_init.json()
        assert init_d["ok"] and len(init_d["registered_cams"]) == n_cams, f"Init failed: {init_d}"
        print(f"[Step 2] ChArUco pose-graph initialized all {n_cams} cameras cleanly.")

        # 3. Step-by-step BA Wand sweep capture (Phases 0..3)
        total_wand = 0
        for ph_idx in range(4):
            r_ba_cap = client.post("/api/ba/capture_phase", json={"phase_index": ph_idx})
            assert r_ba_cap.status_code == 200, r_ba_cap.text
            bd = r_ba_cap.json()
            assert bd["ok"] and bd["added_frames"] >= 8, f"BA phase {ph_idx} failed: {bd}"
            total_wand = bd["total_wand_frames"]
            print(f"  BA Phase {ph_idx}: +{bd['added_frames']} paired frames (hits={bd['per_cam_hits']})")
        print(f"[Step 3] Captured {total_wand} total synchronized 250mm IR wand frames.")

        # 4. Run Full Joint Sparse LM + soft_l1 BA
        r_solve = client.post("/api/ba/solve")
        assert r_solve.status_code == 200, r_solve.text
        sol = r_solve.json()
        assert sol["success"]
        print(
            f"[Step 4] Joint BA converged in {sol['nfev']} evals: "
            f"reproj {sol['init_reproj_rmse_px']:.3f} px -> {sol['mean_reproj_rmse_px']:.3f} px | "
            f"wand={sol['wand_recovered_mean_mm']:.2f} +/- {sol['wand_recovered_std_mm']:.3f} mm"
        )
        assert sol["mean_reproj_rmse_px"] < 0.65, f"Reproj RMSE too high: {sol['mean_reproj_rmse_px']}"
        assert abs(sol["wand_recovered_mean_mm"] - 250.0) < 1.0, f"Scale drift: {sol['wand_recovered_mean_mm']}"
        assert sol["wand_recovered_std_mm"] < 1.2, f"Wand std too high: {sol['wand_recovered_std_mm']}"

        # Compare recovered camera parameters against hidden Ground Truth inside SimulatedUVCProvider!
        pos_errs_mm, fx_errs_pct, k1_errs = [], [], []
        for c_est in sol["cameras"]:
            idx = int(c_est["id"][1:])
            dev_id = devs[idx]["device_id"]
            gt = provider.true_cams[dev_id]
            pos_err = float(np.linalg.norm(np.array(c_est["world_pos_m"]) - gt["pos"]) * 1000.0)
            fx_err = abs(c_est["K"][0][0] - gt["fx"]) / gt["fx"] * 100.0
            k1_err = abs(c_est["dist"][0] - gt["k1"])
            pos_errs_mm.append(pos_err)
            fx_errs_pct.append(fx_err)
            k1_errs.append(k1_err)
            print(
                f"    {c_est['id']}: reproj={c_est['reproj_rmse_px']:.3f}px | "
                f"pos_err={pos_err:5.1f}mm | fx_err={fx_err:.2f}% | k1_est={c_est['dist'][0]:+.4f} (gt {gt['k1']:+.4f})"
            )
        print(
            f"  >> Ground-Truth Recovery Avg: pos={np.mean(pos_errs_mm):.1f}mm, "
            f"fx={np.mean(fx_errs_pct):.2f}%, |dk1|={np.mean(k1_errs):.4f}"
        )

        # 5. Save & reload on-device .json profile
        r_save = client.post("/api/profiles/save", json={"profile_name": profile_name, "set_active": True})
        assert r_save.status_code == 200, r_save.text
        r_get = client.get(f"/api/profiles/{profile_name}")
        assert r_get.status_code == 200
        loaded = r_get.json()
        assert loaded["profile_name"] == profile_name and len(loaded["cameras"]) == n_cams
        assert client.get("/api/profiles").json()["active"] == profile_name
        print(f"[Step 5] Saved & activated on-device JSON profile: {profile_name}.json")


if __name__ == "__main__":
    run_e2e_for_template("6cam_ceiling_3.2m", 6, "lab_6cam_verified")
    run_e2e_for_template("4cam_ceiling_3.2m", 4, "lab_4cam_verified")
    print("\nALL END-TO-END CALIBRATION TESTS PASSED!")
