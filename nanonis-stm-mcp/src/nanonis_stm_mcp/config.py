"""Configuration loading for the Nanonis STM MCP server."""

from __future__ import annotations

import os

from .models import LimitsConfig


def load_limits_from_env() -> LimitsConfig:
    """Load safety limits from environment variables, falling back to defaults."""
    return LimitsConfig(
        max_abs_bias_v=float(os.getenv("STM_MAX_ABS_BIAS_V", "0.3")),
        max_setpoint_a=float(os.getenv("STM_MAX_SETPOINT_A", "500e-12")),
        max_scan_size_m=float(os.getenv("STM_MAX_SCAN_SIZE_M", "300e-9")),
        max_speed_lines_per_s=float(os.getenv("STM_MAX_SPEED_LPS", "20.0")),
        max_pixels=int(os.getenv("STM_MAX_PIXELS", "1024")),
        allow_withdraw_without_arm=os.getenv("STM_ALLOW_WITHDRAW_WITHOUT_ARM", "true").lower()
        == "true",
    )
