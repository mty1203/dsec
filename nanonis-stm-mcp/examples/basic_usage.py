#!/usr/bin/env python3
"""Example: Basic usage of the Nanonis STM MCP safety broker.

This example demonstrates the full workflow using the mock adapter:
1. Connect to the instrument
2. Read status and configuration
3. Arm writes
4. Dry-run operations (preview before executing)
5. Execute real operations within safety limits
6. Stop and withdraw
7. Review audit log
"""

from pathlib import Path

from nanonis_stm_mcp.adapter.mock_adapter import MockAdapter
from nanonis_stm_mcp.logging_utils import AuditLogger
from nanonis_stm_mcp.models import LimitsConfig, SurveyScanRequest
from nanonis_stm_mcp.safety.broker import SafetyBroker
from nanonis_stm_mcp.state_machine import STMState, StateMachine


def main() -> None:
    # --- Setup ---
    adapter = MockAdapter()
    limits = LimitsConfig(
        max_abs_bias_v=0.3,
        max_setpoint_a=500e-12,
        max_scan_size_m=300e-9,
    )
    sm = StateMachine(STMState.DISCONNECTED)
    audit = AuditLogger(log_path=Path("logs/example_audit.jsonl"))
    broker = SafetyBroker(adapter=adapter, limits=limits, state_machine=sm, audit=audit)

    # --- 1. Connect ---
    print("Connecting...")
    broker.connect()
    print(f"  State: {broker.get_state()}")

    # --- 2. Read status ---
    status = broker.get_status()
    print(f"\nSTM Status:")
    print(f"  Connected: {status.connected}")
    print(f"  Bias: {status.bias_v} V")
    print(f"  Setpoint: {status.setpoint_a} A")
    print(f"  Z: {status.z_m} m")

    # --- 3. Read scan config ---
    config = broker.get_scan_config()
    print(f"\nScan Config:")
    print(f"  Size: {config.size_x_m*1e9:.0f} x {config.size_y_m*1e9:.0f} nm")
    print(f"  Pixels: {config.pixels_x} x {config.pixels_y}")

    # --- 4. Check safety limits ---
    lim = broker.get_limits()
    print(f"\nSafety Limits:")
    print(f"  Max bias: +/-{lim.max_abs_bias_v} V")
    print(f"  Max setpoint: {lim.max_setpoint_a} A")
    print(f"  Max scan size: {lim.max_scan_size_m*1e9:.0f} nm")

    # --- 5. Arm writes ---
    print("\nArming writes for 60 seconds...")
    result = broker.arm_writes(duration_s=60)
    print(f"  Armed: {result['armed']}")

    # --- 6. Dry-run: set bias ---
    print("\nDry-run: set bias to 0.2 V...")
    result = broker.set_bias_safe(0.2, dry_run=True)
    print(f"  Result: {result}")

    # --- 7. Real: set bias ---
    print("\nSetting bias to 0.2 V...")
    result = broker.set_bias_safe(0.2)
    print(f"  Result: {result}")

    # --- 8. Set setpoint ---
    print("\nSetting setpoint to 200 pA...")
    result = broker.set_setpoint_safe(200e-12)
    print(f"  Result: {result}")

    # --- 9. Dry-run: survey scan ---
    req = SurveyScanRequest(
        center_x_m=0.0,
        center_y_m=0.0,
        size_x_m=100e-9,
        size_y_m=100e-9,
        pixels_x=256,
        pixels_y=256,
        speed_lines_per_s=2.0,
        comment="Example survey",
    )
    print(f"\nDry-run: survey scan ({req.size_x_m*1e9:.0f} nm)...")
    result = broker.start_survey_scan_safe(req, dry_run=True)
    print(f"  Result: {result}")

    # --- 10. Real: start survey ---
    print("\nStarting survey scan...")
    result = broker.start_survey_scan_safe(req)
    print(f"  Result: {result}")
    print(f"  State: {broker.get_state()}")

    # --- 11. Stop scan ---
    print("\nStopping scan...")
    result = broker.stop_scan()
    print(f"  Result: {result}")

    # --- 12. Check latest frame ---
    meta = broker.get_latest_frame_meta()
    print(f"\nLatest Frame:")
    print(f"  File: {meta.file_path}")
    print(f"  Size: {meta.width_m*1e9:.0f} x {meta.height_m*1e9:.0f} nm")
    print(f"  Channels: {meta.channels}")

    # --- 13. Withdraw tip ---
    print("\nWithdrawing tip...")
    result = broker.withdraw_tip()
    print(f"  Result: {result}")

    # --- 14. Disarm ---
    print("\nDisarming writes...")
    broker.disarm_writes()
    print(f"  Armed: {broker.is_armed}")

    # --- 15. Review audit log ---
    print(f"\n{'='*60}")
    print("Audit Log (last 20 entries):")
    print(f"{'='*60}")
    for entry in broker.get_recent_audit_log(limit=20):
        dry = " [DRY-RUN]" if entry.get("dry_run") else ""
        allowed = "ALLOWED" if entry.get("allowed") else "DENIED"
        err = f" ERROR: {entry['error']}" if entry.get("error") else ""
        print(f"  {entry['timestamp']} | {entry['tool_name']:30s} | {allowed}{dry}{err}")

    print("\nDone!")


if __name__ == "__main__":
    main()
