"""Mock adapter for testing without hardware."""

from __future__ import annotations

import uuid
from datetime import datetime

from ..models import LatestFrameMeta, ScanConfig, ScanStartResult, STMStatus, SurveyScanRequest


class MockAdapter:
    """In-memory mock that simulates a Nanonis STM for testing."""

    def __init__(self) -> None:
        self._connected = False
        self._bias_v = 0.1
        self._setpoint_a = 100e-12
        self._scan_running = False
        self._scan_config = ScanConfig()
        self._latest_frame: LatestFrameMeta | None = None

    def connect(self) -> None:
        self._connected = True

    def close(self) -> None:
        self._connected = False

    def get_status(self) -> STMStatus:
        return STMStatus(
            connected=self._connected,
            scan_running=self._scan_running,
            feedback_on=True,
            bias_v=self._bias_v,
            setpoint_a=self._setpoint_a,
            current_a=self._setpoint_a * 0.98,
            z_m=1.5e-9,
            x_m=self._scan_config.center_x_m,
            y_m=self._scan_config.center_y_m,
            timestamp=datetime.utcnow(),
        )

    def get_scan_config(self) -> ScanConfig:
        return self._scan_config.model_copy()

    def get_latest_frame_meta(self) -> LatestFrameMeta:
        if self._latest_frame is None:
            return LatestFrameMeta()
        return self._latest_frame.model_copy()

    def set_bias(self, bias_v: float) -> None:
        self._bias_v = bias_v

    def set_setpoint(self, current_a: float) -> None:
        self._setpoint_a = current_a

    def start_survey_scan(self, req: SurveyScanRequest) -> ScanStartResult:
        self._scan_running = True
        self._scan_config = ScanConfig(
            center_x_m=req.center_x_m,
            center_y_m=req.center_y_m,
            size_x_m=req.size_x_m,
            size_y_m=req.size_y_m,
            pixels_x=req.pixels_x,
            pixels_y=req.pixels_y,
            speed_lines_per_s=req.speed_lines_per_s,
        )
        scan_id = str(uuid.uuid4())[:8]
        return ScanStartResult(success=True, message="Mock scan started", scan_id=scan_id)

    def stop_scan(self) -> None:
        self._scan_running = False
        self._latest_frame = LatestFrameMeta(
            file_path="/mock/data/frame_001.sxm",
            acquired_at=datetime.utcnow(),
            channels=["Z", "Current"],
            width_m=self._scan_config.size_x_m,
            height_m=self._scan_config.size_y_m,
            center_x_m=self._scan_config.center_x_m,
            center_y_m=self._scan_config.center_y_m,
        )

    def withdraw_tip(self) -> None:
        self._scan_running = False
