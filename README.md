# ARM Multi-Camera Optical MoCap Calibration Console

轻量级多相机光学动捕标定与管理控制台，面向 **树莓派 / RK3588 / Jetson 等 ARM 边缘设备**（USB UVC 相机输入，LAN/Wi-Fi Web GUI 输出），同时支持 **Windows / Linux / macOS 独立虚拟模式** 零硬件体验与测试。

## 核心特性
- **工控级 Web UI（Betaflight 风格）**：低饱和深炭灰界面与单一琥珀强调色，6 大功能模块（`01 总览 / 3D`、`02 机位绑定`、`03 ChArUco`、`04 红外棒 BA`、`05 虚拟场景`、`06 档案管理`），所有说明收敛至 `[?]` 弹窗。
- **真实实验室 3D 渲染与双模式切换**：
  - `VIRTUAL`（虚拟模式）：内置 3D 机器人实验室环境（环氧地坪、捕捉地垫、铝型材龙门架、双屏实验台与设备机柜），支持在 `05 · 虚拟场景` 中 6-DOF 自由摆放 5×4 ChArUco 板或 250 mm 碳纤维红外棒，并按真实内外参与径向畸变 $k_1$ 实时投影至 6 路模拟相机画面。
  - `HARDWARE`（物理硬件模式）：Linux V4L2 MJPG 采集，按 `/dev/v4l/by-path/` 绑定防重启错乱，支持网页端免重启实时切换模式。
- **相机基础参数实时调节**：支持按全部相机 (`ALL`) 或单机 (`C0–C5`) 调节曝光、增益、Gamma、850 nm IR 阈值与帧率，虚拟仿真与 V4L2 物理硬件双兼容。
- **端到端稀疏 LM Joint BA 标定**：4 机 / 6 机吸顶模板 $\to$ ChArUco 7 姿态引导初始化 $\to$ 红外棒 4 阶段扫描 $\to$ `soft_l1` 全参数联合 BA $\to$ 机内 `.json` 档案保存与切换。

## 一键安装

### Linux / ARM SBC / macOS（Bash）

```bash
curl -fsSL https://raw.githubusercontent.com/hycarbon-b/arm_mocap_calib/main/install.sh | bash
```

安装完成后直接运行：

```bash
# 虚拟实验室模式（无 USB 相机即可体验完整 6 机标定与 3D 场景）
arm-mocap-calib --mode virtual --port 8000

# 真机 ARM + USB UVC 相机模式
arm-mocap-calib --mode hardware --port 8000
```

### Windows（Release 便携包或 PowerShell 一键安装）

- **方式 A（推荐，下载 Release 便携包）**：前往 [GitHub Releases](https://github.com/hycarbon-b/arm_mocap_calib/releases/latest) 下载 `arm_mocap_calib-v0.2.0-windows-portable.zip`，解压后直接双击 **`start_windows.bat`**（首次运行自动配置 `.venv` 并打开浏览器 `http://127.0.0.1:8000`）。
- **方式 B（PowerShell 一键安装）**：
  ```powershell
  irm https://raw.githubusercontent.com/hycarbon-b/arm_mocap_calib/main/install.ps1 | iex
  ```
- **方式 C（本地构建单文件目录 `.exe`）**：在 Windows PowerShell 中运行 `.\scripts\build_windows_exe.ps1`（基于 `arm_mocap_calib.spec` 与 PyInstaller）。

## 手动运行与测试

```bash
pip install -r requirements.txt
python3 run_app.py --mode virtual --port 8000 --open

# 运行 4 机 + 6 机端到端回归测试
python3 tests/test_e2e_calibration.py
```
