"""Parameter validation against safety limits."""

from __future__ import annotations

from .models import LimitsConfig, SurveyScanRequest


class LimitViolationError(Exception):
    pass


def validate_bias(bias_v: float, limits: LimitsConfig) -> None:
    if abs(bias_v) > limits.max_abs_bias_v:
        raise LimitViolationError(
            f"Bias {bias_v} V exceeds limit ±{limits.max_abs_bias_v} V"
        )


def validate_setpoint(setpoint_a: float, limits: LimitsConfig) -> None:
    if setpoint_a <= 0:
        raise LimitViolationError(f"Setpoint must be positive, got {setpoint_a} A")
    if setpoint_a > limits.max_setpoint_a:
        raise LimitViolationError(
            f"Setpoint {setpoint_a} A exceeds limit {limits.max_setpoint_a} A"
        )


def validate_scan_request(req: SurveyScanRequest, limits: LimitsConfig) -> None:
    if req.size_x_m > limits.max_scan_size_m or req.size_y_m > limits.max_scan_size_m:
        raise LimitViolationError(
            f"Scan size ({req.size_x_m}, {req.size_y_m}) exceeds limit {limits.max_scan_size_m} m"
        )
    if req.speed_lines_per_s > limits.max_speed_lines_per_s:
        raise LimitViolationError(
            f"Speed {req.speed_lines_per_s} lps exceeds limit {limits.max_speed_lines_per_s} lps"
        )
    if req.pixels_x > limits.max_pixels or req.pixels_y > limits.max_pixels:
        raise LimitViolationError(
            f"Pixels ({req.pixels_x}, {req.pixels_y}) exceeds limit {limits.max_pixels}"
        )
