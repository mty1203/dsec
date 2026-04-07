"""Smoke test using mock adapter to simulate the full workflow."""

from pathlib import Path

import pytest

from nanonis_stm_mcp.adapter.mock_adapter import MockAdapter
from nanonis_stm_mcp.logging_utils import AuditLogger
from nanonis_stm_mcp.models import LimitsConfig, SurveyScanRequest
from nanonis_stm_mcp.safety.broker import SafetyBroker
from nanonis_stm_mcp.state_machine import STMState, StateMachine


@pytest.fixture
def broker(tmp_path: Path) -> SafetyBroker:
    adapter = MockAdapter()
    limits = LimitsConfig()
    sm = StateMachine(STMState.DISCONNECTED)
    audit = AuditLogger(log_path=tmp_path / "smoke_audit.jsonl")
    return SafetyBroker(adapter=adapter, limits=limits, state_machine=sm, audit=audit)


def test_smoke_workflow(broker: SafetyBroker) -> None:
    """Full integration smoke test:
    connect -> status -> arm -> dry-run bias -> dry-run survey ->
    real bias -> real survey -> stop -> withdraw -> disarm
    """
    # 1. Connect
    broker.connect()
    assert broker.get_state() == "CONNECTED_IDLE"

    # 2. Get status
    status = broker.get_status()
    assert status.connected is True

    # 3. Arm writes
    broker.arm_writes(duration_s=60)
    assert broker.is_armed

    # 4. Dry-run set bias
    result = broker.set_bias_safe(0.15, dry_run=True)
    assert result["dry_run"] is True

    # 5. Dry-run survey
    req = SurveyScanRequest(
        center_x_m=0.0,
        center_y_m=0.0,
        size_x_m=50e-9,
        size_y_m=50e-9,
        pixels_x=128,
        pixels_y=128,
        speed_lines_per_s=2.0,
        comment="smoke test",
    )
    result = broker.start_survey_scan_safe(req, dry_run=True)
    assert result["dry_run"] is True

    # 6. Real set bias
    result = broker.set_bias_safe(0.15)
    assert result["applied"] is True

    # 7. Start real survey
    result = broker.start_survey_scan_safe(req)
    assert result["started"] is True
    assert broker.get_state() == "SCANNING"

    # 8. Stop scan
    result = broker.stop_scan()
    assert result["stopped"] is True
    assert broker.get_state() == "CONNECTED_IDLE"

    # 9. Withdraw tip
    result = broker.withdraw_tip()
    assert result["withdrawn"] is True

    # 10. Disarm writes
    broker.disarm_writes()
    assert not broker.is_armed

    # Verify audit trail
    logs = broker.get_recent_audit_log(limit=50)
    assert len(logs) >= 10
    print(f"Smoke test passed with {len(logs)} audit entries")
