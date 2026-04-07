#!/usr/bin/env python3
"""Example: Demonstrating safety features of the broker.

Shows what happens when you:
- Try to write without arming
- Exceed safety limits
- Encounter adapter faults
- Attempt invalid state transitions
"""

from pathlib import Path

from nanonis_stm_mcp.adapter.mock_adapter import MockAdapter
from nanonis_stm_mcp.limits import LimitViolationError
from nanonis_stm_mcp.logging_utils import AuditLogger
from nanonis_stm_mcp.models import LimitsConfig, SurveyScanRequest
from nanonis_stm_mcp.safety.broker import SafetyBroker, StateViolationError, WriteNotArmedError
from nanonis_stm_mcp.state_machine import STMState, StateMachine


def main() -> None:
    adapter = MockAdapter()
    limits = LimitsConfig()
    sm = StateMachine(STMState.DISCONNECTED)
    audit = AuditLogger(log_path=Path("logs/safety_demo_audit.jsonl"))
    broker = SafetyBroker(adapter=adapter, limits=limits, state_machine=sm, audit=audit)
    broker.connect()

    # --- Demo 1: Write without arming ---
    print("Demo 1: Attempting write without arming...")
    try:
        broker.set_bias_safe(0.1)
    except WriteNotArmedError as e:
        print(f"  BLOCKED: {e}")

    # --- Demo 2: Exceed bias limit ---
    print("\nDemo 2: Exceeding bias limit...")
    broker.arm_writes()
    try:
        broker.set_bias_safe(0.5)  # Limit is 0.3 V
    except LimitViolationError as e:
        print(f"  BLOCKED: {e}")

    # --- Demo 3: Exceed setpoint limit ---
    print("\nDemo 3: Exceeding setpoint limit...")
    try:
        broker.set_setpoint_safe(1e-9)  # Limit is 500e-12 A
    except LimitViolationError as e:
        print(f"  BLOCKED: {e}")

    # --- Demo 4: Exceed scan size limit ---
    print("\nDemo 4: Exceeding scan size limit...")
    try:
        req = SurveyScanRequest(size_x_m=500e-9, size_y_m=500e-9)
        broker.start_survey_scan_safe(req)
    except LimitViolationError as e:
        print(f"  BLOCKED: {e}")

    # --- Demo 5: Invalid state transition ---
    print("\nDemo 5: Stopping scan when not scanning...")
    try:
        broker.stop_scan()  # Not currently scanning
    except StateViolationError as e:
        print(f"  BLOCKED: {e}")

    # --- Demo 6: Adapter fault triggers FAULT state ---
    print("\nDemo 6: Simulating adapter fault...")

    class FailingAdapter(MockAdapter):
        def set_bias(self, bias_v: float) -> None:
            raise RuntimeError("Simulated hardware communication error")

    fault_adapter = FailingAdapter()
    fault_sm = StateMachine(STMState.DISCONNECTED)
    fault_audit = AuditLogger(log_path=Path("logs/fault_demo_audit.jsonl"))
    fault_broker = SafetyBroker(
        adapter=fault_adapter, limits=limits, state_machine=fault_sm, audit=fault_audit
    )
    fault_broker.connect()
    fault_broker.arm_writes()
    try:
        fault_broker.set_bias_safe(0.1)
    except RuntimeError as e:
        print(f"  FAULT: {e}")
        print(f"  State: {fault_broker.get_state()}")
        print(f"  Armed: {fault_broker.is_armed}")

    # --- Summary ---
    print(f"\nAll safety demos passed! Audit log has {len(broker.get_recent_audit_log(50))} entries.")


if __name__ == "__main__":
    main()
