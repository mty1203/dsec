"""Tests for MCP tool handlers (invoked directly, no MCP transport)."""

import pytest
from pathlib import Path

from nanonis_stm_mcp.adapter.mock_adapter import MockAdapter
from nanonis_stm_mcp.logging_utils import AuditLogger
from nanonis_stm_mcp.models import LimitsConfig
from nanonis_stm_mcp.safety.broker import SafetyBroker, WriteNotArmedError
from nanonis_stm_mcp.state_machine import STMState, StateMachine


@pytest.fixture
def broker(tmp_path: Path) -> SafetyBroker:
    adapter = MockAdapter()
    limits = LimitsConfig()
    sm = StateMachine(STMState.DISCONNECTED)
    audit = AuditLogger(log_path=tmp_path / "audit.jsonl")
    b = SafetyBroker(adapter=adapter, limits=limits, state_machine=sm, audit=audit)
    b.connect()
    return b


class TestToolSchemaAndResponses:
    """Verify that tool outputs are structured dicts suitable for JSON serialization."""

    def test_get_status_returns_dict(self, broker: SafetyBroker) -> None:
        status = broker.get_status()
        d = status.model_dump(mode="json")
        assert isinstance(d, dict)
        assert "connected" in d
        assert "bias_v" in d

    def test_get_scan_config_returns_dict(self, broker: SafetyBroker) -> None:
        config = broker.get_scan_config()
        d = config.model_dump(mode="json")
        assert isinstance(d, dict)
        assert "pixels_x" in d

    def test_get_limits_returns_dict(self, broker: SafetyBroker) -> None:
        limits = broker.get_limits()
        d = limits.model_dump(mode="json")
        assert isinstance(d, dict)
        assert "max_abs_bias_v" in d

    def test_arm_returns_dict(self, broker: SafetyBroker) -> None:
        result = broker.arm_writes()
        assert isinstance(result, dict)
        assert "armed" in result

    def test_set_bias_safe_returns_dict(self, broker: SafetyBroker) -> None:
        broker.arm_writes()
        result = broker.set_bias_safe(0.1)
        assert isinstance(result, dict)
        assert result["applied"] is True

    def test_dry_run_returns_structured_plan(self, broker: SafetyBroker) -> None:
        broker.arm_writes()
        result = broker.set_bias_safe(0.1, dry_run=True)
        assert isinstance(result, dict)
        assert result["dry_run"] is True

    def test_errors_are_exceptions(self, broker: SafetyBroker) -> None:
        with pytest.raises(WriteNotArmedError):
            broker.set_bias_safe(0.1)


class TestEndToEndWorkflow:
    """Simulate a full workflow through the broker."""

    def test_full_survey_workflow(self, broker: SafetyBroker) -> None:
        from nanonis_stm_mcp.models import SurveyScanRequest

        # 1. Check status
        status = broker.get_status()
        assert status.connected is True

        # 2. Arm writes
        broker.arm_writes(duration_s=60)
        assert broker.is_armed

        # 3. Dry-run bias
        result = broker.set_bias_safe(0.2, dry_run=True)
        assert result["dry_run"] is True

        # 4. Set bias for real
        result = broker.set_bias_safe(0.2)
        assert result["applied"] is True

        # 5. Dry-run survey
        req = SurveyScanRequest(size_x_m=50e-9, size_y_m=50e-9)
        result = broker.start_survey_scan_safe(req, dry_run=True)
        assert result["dry_run"] is True
        assert broker.get_state() == "CONNECTED_IDLE"

        # 6. Start real survey
        result = broker.start_survey_scan_safe(req)
        assert result["started"] is True
        assert broker.get_state() == "SCANNING"

        # 7. Stop scan
        result = broker.stop_scan()
        assert result["stopped"] is True
        assert broker.get_state() == "CONNECTED_IDLE"

        # 8. Withdraw tip
        result = broker.withdraw_tip()
        assert result["withdrawn"] is True

        # 9. Disarm
        broker.disarm_writes()
        assert not broker.is_armed

        # 10. Verify audit log
        logs = broker.get_recent_audit_log(limit=50)
        assert len(logs) > 5
