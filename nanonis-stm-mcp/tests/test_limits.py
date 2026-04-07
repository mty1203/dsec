"""Tests for parameter limit validation."""

import pytest

from nanonis_stm_mcp.limits import LimitViolationError, validate_bias, validate_scan_request, validate_setpoint
from nanonis_stm_mcp.models import LimitsConfig, SurveyScanRequest


@pytest.fixture
def limits() -> LimitsConfig:
    return LimitsConfig()


class TestValidateBias:
    def test_valid_bias(self, limits: LimitsConfig) -> None:
        validate_bias(0.1, limits)
        validate_bias(-0.1, limits)
        validate_bias(0.3, limits)
        validate_bias(-0.3, limits)

    def test_reject_bias_above_limit(self, limits: LimitsConfig) -> None:
        with pytest.raises(LimitViolationError, match="exceeds limit"):
            validate_bias(0.5, limits)

    def test_reject_negative_bias_above_limit(self, limits: LimitsConfig) -> None:
        with pytest.raises(LimitViolationError, match="exceeds limit"):
            validate_bias(-0.5, limits)

    def test_zero_bias_is_valid(self, limits: LimitsConfig) -> None:
        validate_bias(0.0, limits)


class TestValidateSetpoint:
    def test_valid_setpoint(self, limits: LimitsConfig) -> None:
        validate_setpoint(100e-12, limits)
        validate_setpoint(500e-12, limits)

    def test_reject_setpoint_above_limit(self, limits: LimitsConfig) -> None:
        with pytest.raises(LimitViolationError, match="exceeds limit"):
            validate_setpoint(1e-9, limits)

    def test_reject_zero_setpoint(self, limits: LimitsConfig) -> None:
        with pytest.raises(LimitViolationError, match="must be positive"):
            validate_setpoint(0.0, limits)

    def test_reject_negative_setpoint(self, limits: LimitsConfig) -> None:
        with pytest.raises(LimitViolationError, match="must be positive"):
            validate_setpoint(-100e-12, limits)


class TestValidateScanRequest:
    def test_valid_scan(self, limits: LimitsConfig) -> None:
        req = SurveyScanRequest(size_x_m=100e-9, size_y_m=100e-9)
        validate_scan_request(req, limits)

    def test_reject_scan_size_above_limit(self, limits: LimitsConfig) -> None:
        req = SurveyScanRequest(size_x_m=500e-9, size_y_m=100e-9)
        with pytest.raises(LimitViolationError, match="Scan size"):
            validate_scan_request(req, limits)

    def test_reject_speed_above_limit(self, limits: LimitsConfig) -> None:
        req = SurveyScanRequest(speed_lines_per_s=50.0)
        with pytest.raises(LimitViolationError, match="Speed"):
            validate_scan_request(req, limits)

    def test_reject_pixels_above_limit(self, limits: LimitsConfig) -> None:
        req = SurveyScanRequest(pixels_x=2048)
        with pytest.raises(LimitViolationError, match="Pixels"):
            validate_scan_request(req, limits)
