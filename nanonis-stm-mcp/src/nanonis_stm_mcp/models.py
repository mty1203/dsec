"""Core data models for the Nanonis STM MCP server."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class STMStatus(BaseModel):
    """Current STM status snapshot."""

    connected: bool = False
    scan_running: bool = False
    feedback_on: bool = True
    bias_v: float = 0.0
    setpoint_a: float = 0.0
    current_a: float = 0.0
    z_m: float = 0.0
    x_m: float = 0.0
    y_m: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ScanConfig(BaseModel):
    """Current scan configuration."""

    center_x_m: float = 0.0
    center_y_m: float = 0.0
    size_x_m: float = 100e-9
    size_y_m: float = 100e-9
    angle_deg: float = 0.0
    pixels_x: int = 256
    pixels_y: int = 256
    speed_lines_per_s: float = 1.0


class LatestFrameMeta(BaseModel):
    """Metadata about the latest acquired frame."""

    file_path: Optional[str] = None
    preview_path: Optional[str] = None
    acquired_at: Optional[datetime] = None
    channels: list[str] = Field(default_factory=list)
    width_m: float = 0.0
    height_m: float = 0.0
    center_x_m: float = 0.0
    center_y_m: float = 0.0


class SurveyScanRequest(BaseModel):
    """Request to start a bounded survey scan."""

    center_x_m: float = 0.0
    center_y_m: float = 0.0
    size_x_m: float = 100e-9
    size_y_m: float = 100e-9
    pixels_x: int = 256
    pixels_y: int = 256
    speed_lines_per_s: float = 1.0
    comment: str = ""


class ScanStartResult(BaseModel):
    """Result from starting a scan."""

    success: bool
    message: str = ""
    scan_id: Optional[str] = None


class LimitsConfig(BaseModel):
    """Hard safety limits for STM operations."""

    max_abs_bias_v: float = 0.3
    max_setpoint_a: float = 500e-12
    max_scan_size_m: float = 300e-9
    max_speed_lines_per_s: float = 20.0
    max_pixels: int = 1024
    write_enabled: bool = False
    require_manual_approval: bool = False
    allow_withdraw_without_arm: bool = True
