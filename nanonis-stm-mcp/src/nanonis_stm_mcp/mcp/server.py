"""MCP server exposing STM tools, resources, and prompts."""

from __future__ import annotations

import json
from typing import Any

from ..adapter.mock_adapter import MockAdapter
from ..config import load_limits_from_env
from ..logging_utils import setup_stderr_logging
from ..models import SurveyScanRequest
from ..safety.broker import SafetyBroker
from ..state_machine import STMState, StateMachine

logger = setup_stderr_logging()


def create_broker(adapter: Any | None = None) -> SafetyBroker:
    """Create a SafetyBroker with defaults (mock adapter if none provided)."""
    if adapter is None:
        adapter = MockAdapter()
    limits = load_limits_from_env()
    sm = StateMachine(STMState.DISCONNECTED)
    return SafetyBroker(adapter=adapter, limits=limits, state_machine=sm)


def create_mcp_app(broker: SafetyBroker | None = None):
    """Create and configure the FastMCP application."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        raise ImportError(
            "MCP SDK not installed. Install with: pip install 'mcp>=1.0.0'"
        )

    if broker is None:
        broker = create_broker()

    mcp = FastMCP("nanonis-stm-mcp", instructions="Nanonis STM MCP Server for safe AI-assisted STM control")

    # --- Read-only tools ---

    @mcp.tool()
    def stm_ping() -> dict[str, Any]:
        """Health check - verify the MCP server is running."""
        return {"status": "ok", "server": "nanonis-stm-mcp"}

    @mcp.tool()
    def stm_get_status() -> dict[str, Any]:
        """Get current STM status (bias, setpoint, position, scan state)."""
        return broker.get_status().model_dump(mode="json")

    @mcp.tool()
    def stm_get_scan_config() -> dict[str, Any]:
        """Get current scan configuration."""
        return broker.get_scan_config().model_dump(mode="json")

    @mcp.tool()
    def stm_get_latest_frame_meta() -> dict[str, Any]:
        """Get metadata for the latest acquired frame."""
        return broker.get_latest_frame_meta().model_dump(mode="json")

    @mcp.tool()
    def stm_get_limits() -> dict[str, Any]:
        """Get current safety limits configuration."""
        return broker.get_limits().model_dump(mode="json")

    @mcp.tool()
    def stm_get_state_machine_state() -> dict[str, str]:
        """Get the current state machine state."""
        return {"state": broker.get_state()}

    @mcp.tool()
    def stm_get_recent_audit_log(limit: int = 20) -> list[dict[str, Any]]:
        """Get recent audit log entries."""
        return broker.get_recent_audit_log(limit)

    # --- Control tools ---

    @mcp.tool()
    def stm_arm_writes(duration_s: int = 300) -> dict[str, Any]:
        """Arm write operations for a limited duration (default 300s)."""
        return broker.arm_writes(duration_s)

    @mcp.tool()
    def stm_disarm_writes() -> dict[str, Any]:
        """Disarm write operations immediately."""
        return broker.disarm_writes()

    @mcp.tool()
    def stm_set_bias_safe(bias_v: float, dry_run: bool = False) -> dict[str, Any]:
        """Set tip bias voltage within safety limits. Requires armed writes."""
        return broker.set_bias_safe(bias_v, dry_run=dry_run)

    @mcp.tool()
    def stm_set_setpoint_safe(setpoint_a: float, dry_run: bool = False) -> dict[str, Any]:
        """Set tunneling current setpoint within safety limits. Requires armed writes."""
        return broker.set_setpoint_safe(setpoint_a, dry_run=dry_run)

    @mcp.tool()
    def stm_start_survey_scan_safe(
        center_x_m: float = 0.0,
        center_y_m: float = 0.0,
        size_x_m: float = 100e-9,
        size_y_m: float = 100e-9,
        pixels_x: int = 256,
        pixels_y: int = 256,
        speed_lines_per_s: float = 1.0,
        comment: str = "",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Start a bounded survey scan within safety limits. Requires armed writes."""
        req = SurveyScanRequest(
            center_x_m=center_x_m,
            center_y_m=center_y_m,
            size_x_m=size_x_m,
            size_y_m=size_y_m,
            pixels_x=pixels_x,
            pixels_y=pixels_y,
            speed_lines_per_s=speed_lines_per_s,
            comment=comment,
        )
        return broker.start_survey_scan_safe(req, dry_run=dry_run)

    @mcp.tool()
    def stm_stop_scan(dry_run: bool = False) -> dict[str, Any]:
        """Stop the current scan. Requires armed writes."""
        return broker.stop_scan(dry_run=dry_run)

    @mcp.tool()
    def stm_withdraw_tip(dry_run: bool = False) -> dict[str, Any]:
        """Withdraw the tip. May work without arming depending on config."""
        return broker.withdraw_tip(dry_run=dry_run)

    @mcp.tool()
    def stm_reconnect() -> dict[str, Any]:
        """Reconnect to the Nanonis instrument."""
        return broker.reconnect()

    # --- Resources ---

    @mcp.resource("stm://status/live")
    def status_live() -> str:
        """Live STM status."""
        return json.dumps(broker.get_status().model_dump(mode="json"), indent=2)

    @mcp.resource("stm://limits/config")
    def limits_config() -> str:
        """Current safety limits."""
        return json.dumps(broker.get_limits().model_dump(mode="json"), indent=2)

    @mcp.resource("stm://latest-frame/meta")
    def latest_frame_meta() -> str:
        """Latest frame metadata."""
        return json.dumps(broker.get_latest_frame_meta().model_dump(mode="json"), indent=2)

    @mcp.resource("stm://audit/recent")
    def audit_recent() -> str:
        """Recent audit log."""
        return json.dumps(broker.get_recent_audit_log(), indent=2)

    # --- Prompts ---

    @mcp.prompt()
    def survey_surface_prompt() -> str:
        """Guide the AI to survey the surface safely."""
        return (
            "You are assisting an STM operator. First call stm_get_status to check "
            "the current state. If the system is idle, suggest a safe survey scan with "
            "conservative parameters. Always use dry_run=True first to preview the action "
            "before executing. Never exceed the safety limits."
        )

    @mcp.prompt()
    def suggest_next_scan_prompt() -> str:
        """Suggest the next scan based on current state."""
        return (
            "Review the latest frame metadata with stm_get_latest_frame_meta and the "
            "current scan config with stm_get_scan_config. Based on the results, suggest "
            "a next scan that explores an adjacent or interesting region. Always verify "
            "parameters are within safety limits before suggesting."
        )

    @mcp.prompt()
    def safe_operator_prompt() -> str:
        """System prompt for safe STM operation."""
        return (
            "You are a cautious STM operator assistant. Rules:\n"
            "1. Always check status before any action\n"
            "2. Always dry-run write operations first\n"
            "3. Never exceed safety limits\n"
            "4. Arm writes only when needed, disarm when done\n"
            "5. Withdraw tip if anything seems wrong\n"
            "6. Log all observations for the operator"
        )

    return mcp
