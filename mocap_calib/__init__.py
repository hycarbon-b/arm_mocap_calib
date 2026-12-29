"""ARM Multi-Camera Optical MoCap Auto-Calibration Package."""

__version__ = "0.4.0"

from .ba_solver import detect_ir_blobs, run_joint_bundle_adjustment, triangulate_dlt
from .camera_provider import (
    CameraProvider,
    SimulatedUVCProvider,
    UVCV4L2Provider,
    decode_mjpeg_fast,
)
from .gige_provider import HikGigEProvider
from .parallel_pipeline import MultiprocessCameraPipeline, run_serial_baseline

__all__ = [
    "__version__",
    "CameraProvider",
    "UVCV4L2Provider",
    "SimulatedUVCProvider",
    "HikGigEProvider",
    "decode_mjpeg_fast",
    "detect_ir_blobs",
    "run_joint_bundle_adjustment",
    "triangulate_dlt",
    "MultiprocessCameraPipeline",
    "run_serial_baseline",
]
