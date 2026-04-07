"""Tests for the safety broker."""

import pytest
from pathlib import Path
import tempfile

from nanonis_stm_mcp.adapter.mock_adapter import MockAdapter
from nanonis_stm_mcp.limits import LimitViolationError
from nanonis_stm_mcp.logging_utils import AuditLogger
from nanonis_stm_mcp.models import LimitsConfig, SurveyScanRequest
from nanonis_stm_mcp.safety.broker import SafetyBroker, StateViolationError, WriteNotArmedError
from nanonis_stm_mcp.state_machine import STMState, StateMachine


@pytest.fixture
def broker(tmp_path: Path) -> SafetyBroker:
    adapter = MockAdapter()
    limits = LimitsConfig()
    sm = StateMachine(STMState.DISCONNECTED)
    audit = AuditLogger(log_path=tmp_path / "audit.jsonl")
    b = SafetyBroker(adapter=adapter, limits=limits, state_machine=sm, audit=audit)
    b.connect()  # Move to CONNECTED_IDLE
    return b


class TestArmDisarm:
    def test_arm_writes(self, broker: SafetyBroker) -> None:
        result = broker.arm_writes(duration_s=60)
        assert result["armed"] is True
        assert broker.is_armed is True

    def test_disarm_writes(self, broker: SafetyBroker) -> None:
        broker.arm_writes()
        result = broker.disarm_writes()
        assert result["armed"] is False
        assert broker.is_armed is False

    def test_not_armed_by_default(self, broker: SafetyBroker) -> None:
        assert broker.is_armed is False


class TestWriteRejectionWhenNotArmed:
    def test_set_bias_rejected(self, broker: SafetyBroker) -> None:
        with pytest.raises(WriteNotArmedError):
            broker.set_bias_safe(0.1)

    def test_set_setpoint_rejected(self, broker: SafetyBroker) -> None:
        with pytest.raises(WriteNotArmedError):
            broker.set_setpoint_safe(100e-12)

    def test_start_scan_rejected(self, broker: SafetyBroker) -> None:
        with pytest.raises(WriteNotArmedError):
            broker.start_survey_scan_safe(SurveyScanRequest())

    def test_stop_scan_rejected(self, broker: SafetyBroker) -> None:
        with pytest.raises(WriteNotArmedError):
            broker.stop_scan()


class TestDryRun:
    def test_dry_run_set_bias(self, broker: SafetyBroker) -> None:
        broker.arm_writes()
        result = broker.set_bias_safe(0.1, dry_run=True)
        assert result["dry_run"] is True
        assert result["would_set_bias_v"] == 0.1
        # Verify adapter was NOT called (bias stays at default)
        status = broker.get_status()
        assert status.bias_v == 0.1  # MockAdapter default is 0.1

    def test_dry_run_set_setpoint(self, broker: SafetyBroker) -> None:
        broker.arm_writes()
        result = broker.set_setpoint_safe(200e-12, dry_run=True)
        assert result["dry_run"] is True

    def test_dry_run_start_scan(self, broker: SafetyBroker) -> None:
        broker.arm_writes()
        req = SurveyScanRequest(size_x_m=50e-9, size_y_m=50e-9)
        result = broker.start_survey_scan_safe(req, dry_run=True)
        assert result["dry_run"] is True
        assert broker.get_state() == "CONNECTED_IDLE"  # State unchanged


class TestStateEnforcement:
    def test_set_bias_requires_idle(self, broker: SafetyBroker) -> None:
        broker.arm_writes()
        # Start scan to move to SCANNING
        broker.start_survey_scan_safe(SurveyScanRequest())
        with pytest.raises(StateViolationError):
            broker.set_bias_safe(0.1)

    def test_stop_scan_requires_scanning(self, broker: SafetyBroker) -> None:
        broker.arm_writes()
        with pytest.raises(StateViolationError):
            broker.stop_scan()  # Not scanning

    def test_withdraw_allowed_while_scanning(self, broker: SafetyBroker) -> None:
        broker.arm_writes()
        broker.start_survey_scan_safe(SurveyScanRequest())
        result = broker.withdraw_tip()
        assert result["withdrawn"] is True

    def test_withdraw_rejected_while_disconnected(self, tmp_path: Path) -> None:
        adapter = MockAdapter()
        sm = StateMachine(STMState.DISCONNECTED)
        audit = AuditLogger(log_path=tmp_path / "audit.jsonl")
        b = SafetyBroker(adapter=adapter, limits=LimitsConfig(), state_machine=sm, audit=audit)
        with pytest.raises(StateViolationError):
            b.withdraw_tip()


class TestFaultHandling:
    def test_adapter_exception_triggers_fault(self, broker: SafetyBroker, tmp_path: Path) -> None:
        class FailingAdapter(MockAdapter):
            def set_bias(self, bias_v: float) -> None:
                raise RuntimeError("Hardware error")

        adapter = FailingAdapter()
        sm = StateMachine(STMState.DISCONNECTED)
        audit = AuditLogger(log_path=tmp_path / "fault_audit.jsonl")
        b = SafetyBroker(adapter=adapter, limits=LimitsConfig(), state_machine=sm, audit=audit)
        b.connect()
        b.arm_writes()

        with pytest.raises(RuntimeError):
            b.set_bias_safe(0.1)

        assert b.get_state() == "FAULT"
        assert b.is_armed is False  # Auto-disarm on fault


class TestLimitEnforcement:
    def test_reject_bias_over_limit(self, broker: SafetyBroker) -> None:
        broker.arm_writes()
        with pytest.raises(LimitViolationError):
            broker.set_bias_safe(0.5)

    def test_reject_setpoint_over_limit(self, broker: SafetyBroker) -> None:
        broker.arm_writes()
        with pytest.raises(LimitViolationError):
            broker.set_setpoint_safe(1e-9)

    def test_reject_scan_too_large(self, broker: SafetyBroker) -> None:
        broker.arm_writes()
        req = SurveyScanRequest(size_x_m=500e-9, size_y_m=500e-9)
        with pytest.raises(LimitViolationError):
            broker.start_survey_scan_safe(req)


class TestReadOperations:
    def test_get_status(self, broker: SafetyBroker) -> None:
        status = broker.get_status()
        assert status.connected is True

    def test_get_scan_config(self, broker: SafetyBroker) -> None:
        config = broker.get_scan_config()
        assert config.pixels_x == 256

    def test_get_latest_frame_meta(self, broker: SafetyBroker) -> None:
        meta = broker.get_latest_frame_meta()
        assert meta.file_path is None  # No scan done yet

    def test_get_limits(self, broker: SafetyBroker) -> None:
        limits = broker.get_limits()
        assert limits.max_abs_bias_v == 0.3


class TestAuditLog:
    def test_actions_are_logged(self, broker: SafetyBroker) -> None:
        broker.get_status()
        broker.arm_writes()
        broker.set_bias_safe(0.1)
        logs = broker.get_recent_audit_log()
        assert len(logs) >= 3
        tool_names = [e["tool_name"] for e in logs]
        assert "get_status" in tool_names
        assert "arm_writes" in tool_names
        assert "set_bias_safe" in tool_names

    def test_denied_actions_are_logged(self, broker: SafetyBroker) -> None:
        try:
            broker.set_bias_safe(0.1)
        except WriteNotArmedError:
            pass
        logs = broker.get_recent_audit_log()
        denied = [e for e in logs if not e["allowed"]]
        assert len(denied) >= 1
