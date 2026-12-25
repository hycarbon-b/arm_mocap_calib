# ARM Multi-Camera Optical MoCap Calibration Console

轻量级多相机光学动捕标定与管理控制台，面向 **树莓派 / RK3588 / Jetson 等 ARM 边缘设备**（USB UVC 相机输入，LAN/Wi-Fi Web GUI 输出）。

## 核心特性
- **4 机 / 6 机吸顶模板**：俯视示意图点击机位编号（`C0–C5`）直接绑定 USB UVC 物理端口（`/dev/v4l/by-path/` 防重启错乱）。
- **双模式 CameraProvider**：
  - `SimulatedUVCProvider`：内置 3D 场景物理渲染器，将真实 7×5 ChArUco 标定板（透视 + 径向畸变 $k_1$）与 250 mm 红外标定杆实时渲染进 1280×720 虚拟 UVC 视频流，无真机即可全流程真测。
  - `UVCV4L2Provider`：真机 Linux V4L2 MJPG 压缩采集。
- **Caliscope 风格 5 步极简向导**：模板绑定 $\to$ ChArUco 7 姿态引导拍照 $\to$ BA 4 阶段分步采集 $\to$ 稀疏 LM + `soft_l1` 全参数联合 BA 与 **Three.js 3D 视场验收** $\to$ 机内可选 `.json` 档案保存与切换。

## 快速运行

```bash
pip install -r requirements.txt

# 1. 模拟 UVC 相机模式（默认，适合无真机测试）
MOCAP_SIM=1 uvicorn mocap_calib.server:app --host 0.0.0.0 --port 8000

# 2. 真机 ARM + USB UVC 相机模式
MOCAP_SIM=0 uvicorn mocap_calib.server:app --host 0.0.0.0 --port 8000
```

打开局域网浏览器访问：`http://<arm-ip>:8000`

## 运行端到端自动化测试

```bash
python3 tests/test_e2e_calibration.py
```
