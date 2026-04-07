"""Safety broker - the core policy enforcement layer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..adapter.base import BaseNanonisAdapter
from ..limits import (
    LimitViolationError,
    validate_bias,
    validate_scan_request,
    validate_setpoint,
)
from ..logging_utils import AuditLogger
from ..models import (
    LatestFrameMeta,
    LimitsConfig,
    ScanConfig,
    ScanStartResult,
    STMStatus,
    SurveyScanRequest,
)
from ..state_machine import STMState, StateMachine


class WriteNotArmedError(Exception):
    pass


class StateViolationError(Exception):
    pass


@dataclass
class SafetyBroker:
    """Enforces safety policies on all adapter interactions.

    All write operations must go through this layer.
    """

    adapter: BaseNanonisAdapter
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    state_machine: StateMachine = field(default_factory=StateMachine)
    audit: AuditLogger = field(default_factory=AuditLogger)

    _armed: bool = field(default=False, init=False)
    _arm_expires: float = field(default=0.0, init=False)

    # --- Arm / Disarm ---

    def arm_writes(self, duration_s: int = 300) -> dict[str, Any]:
        self._armed = True
        self._arm_expires = time.time() + duration_s
        self.audit.log(tool_name="arm_writes", args={"duration_s": duration_s})
        return {"armed": True, "expires_in_s": duration_s}

    def disarm_writes(self) -> dict[str, Any]:
        self._armed = False
        self._arm_expires = 0.0
        self.audit.log(tool_name="disarm_writes")
        return {"armed": False}

    @property
    def is_armed(self) -> bool:
        if self._armed and time.time() > self._arm_expires:
            self._armed = False
        return self._armed

    # --- Read operations (no arming required) ---

    def get_status(self) -> STMStatus:
        result = self.adapter.get_status()
        self.audit.log(tool_name="get_status", adapter_result=result)
        return result

    def get_scan_config(self) -> ScanConfig:
        result = self.adapter.get_scan_config()
        self.audit.log(tool_name="get_scan_config", adapter_result=result)
        return result

    def get_latest_frame_meta(self) -> LatestFrameMeta:
        result = self.adapter.get_latest_frame_meta()
        self.audit.log(tool_name="get_latest_frame_meta", adapter_result=result)
        return result

    def get_limits(self) -> LimitsConfig:
        return self.limits

    def get_state(self) -> str:
        return self.state_machine.state.value

    # --- Write operations (arming + state checks required) ---

    def _require_armed(self, tool_name: str) -> None:
        if not self.is_armed:
            self.audit.log(tool_name=tool_name, allowed=False, error="Writes not armed")
            raise WriteNotArmedError(f"Writes must be armed before calling {tool_name}")

    def _require_state(self, tool_name: str, *allowed: STMState) -> None:
        if self.state_machine.state not in allowed:
            self.audit.log(
                tool_name=tool_name,
                allowed=False,
                error=f"State {self.state_machine.state.value} not in {[s.value for s in allowed]}",
            )
            raise StateViolationError(
                f"{tool_name} not allowed in state {self.state_machine.state.value}"
            )

    def set_bias_safe(self, bias_v: float, dry_run: bool = False) -> dict[str, Any]:
        self._require_armed("set_bias_safe")
        self._require_state("set_bias_safe", STMState.CONNECTED_IDLE)
        validate_bias(bias_v, self.limits)

        pre = self.state_machine.state.value
        if dry_run:
            self.audit.log(
                tool_name="set_bias_safe",
                args={"bias_v": bias_v},
                dry_run=True,
                pre_state=pre,
                post_state=pre,
            )
            return {"dry_run": True, "would_set_bias_v": bias_v}

        try:
            self.adapter.set_bias(bias_v)
        except Exception as e:
            self._enter_fault("set_bias_safe", e)
            raise

        self.audit.log(
            tool_name="set_bias_safe",
            args={"bias_v": bias_v},
            pre_state=pre,
            post_state=self.state_machine.state.value,
        )
        return {"bias_v": bias_v, "applied": True}

    def set_setpoint_safe(self, setpoint_a: float, dry_run: bool = False) -> dict[str, Any]:
        self._require_armed("set_setpoint_safe")
        self._require_state("set_setpoint_safe", STMState.CONNECTED_IDLE)
        validate_setpoint(setpoint_a, self.limits)

        pre = self.state_machine.state.value
        if dry_run:
            self.audit.log(
                tool_name="set_setpoint_safe",
                args={"setpoint_a": setpoint_a},
                dry_run=True,
                pre_state=pre,
                post_state=pre,
            )
            return {"dry_run": True, "would_set_setpoint_a": setpoint_a}

        try:
            self.adapter.set_setpoint(setpoint_a)
        except Exception as e:
            self._enter_fault("set_setpoint_safe", e)
            raise

        self.audit.log(
            tool_name="set_setpoint_safe",
            args={"setpoint_a": setpoint_a},
            pre_state=pre,
            post_state=self.state_machine.state.value,
        )
        return {"setpoint_a": setpoint_a, "applied": True}

    def start_survey_scan_safe(
        self, req: SurveyScanRequest, dry_run: bool = False
    ) -> dict[str, Any]:
        self._require_armed("start_survey_scan_safe")
        self._require_state("start_survey_scan_safe", STMState.CONNECTED_IDLE)
        validate_scan_request(req, self.limits)

        pre = self.state_machine.state.value
        if dry_run:
            self.audit.log(
                tool_name="start_survey_scan_safe",
                args=req.model_dump(),
                dry_run=True,
                pre_state=pre,
                post_state=pre,
            )
            return {"dry_run": True, "would_start_scan": req.model_dump()}

        try:
            result = self.adapter.start_survey_scan(req)
            self.state_machine.transition(STMState.SCANNING)
        except Exception as e:
            self._enter_fault("start_survey_scan_safe", e)
            raise

        self.audit.log(
            tool_name="start_survey_scan_safe",
            args=req.model_dump(),
            pre_state=pre,
            post_state=self.state_machine.state.value,
            adapter_result=result,
        )
        return {"started": True, "scan_id": result.scan_id}

    def stop_scan(self, dry_run: bool = False) -> dict[str, Any]:
        self._require_armed("stop_scan")
        self._require_state("stop_scan", STMState.SCANNING)

        pre = self.state_machine.state.value
        if dry_run:
            self.audit.log(
                tool_name="stop_scan", dry_run=True, pre_state=pre, post_state=pre
            )
            return {"dry_run": True, "would_stop_scan": True}

        try:
            self.adapter.stop_scan()
            self.state_machine.transition(STMState.CONNECTED_IDLE)
        except Exception as e:
            self._enter_fault("stop_scan", e)
            raise

        self.audit.log(
            tool_name="stop_scan",
            pre_state=pre,
            post_state=self.state_machine.state.value,
        )
        return {"stopped": True}

    def withdraw_tip(self, dry_run: bool = False) -> dict[str, Any]:
        # Withdraw is allowed without arming if configured
        if not self.limits.allow_withdraw_without_arm:
            self._require_armed("withdraw_tip")

        if self.state_machine.state == STMState.DISCONNECTED:
            raise StateViolationError("Cannot withdraw tip while disconnected")

        pre = self.state_machine.state.value
        if dry_run:
            self.audit.log(
                tool_name="withdraw_tip", dry_run=True, pre_state=pre, post_state=pre
            )
            return {"dry_run": True, "would_withdraw": True}

        try:
            self.adapter.withdraw_tip()
        except Exception as e:
            self._enter_fault("withdraw_tip", e)
            raise

        self.audit.log(
            tool_name="withdraw_tip",
            pre_state=pre,
            post_state=self.state_machine.state.value,
        )
        return {"withdrawn": True}

    # --- Connect / Disconnect ---

    def connect(self) -> dict[str, Any]:
        try:
            self.adapter.connect()
            self.state_machine.transition(STMState.CONNECTED_IDLE)
        except Exception as e:
            self._enter_fault("connect", e)
            raise
        self.audit.log(tool_name="connect", post_state=self.state_machine.state.value)
        return {"connected": True}

    def reconnect(self) -> dict[str, Any]:
        try:
            self.adapter.close()
        except Exception:
            pass
        # Reset state machine to disconnected, then reconnect
        self.state_machine = StateMachine(STMState.DISCONNECTED)
        return self.connect()

    # --- Fault handling ---

    def _enter_fault(self, tool_name: str, error: Exception) -> None:
        self.state_machine.force_fault()
        self._armed = False
        self.audit.log(
            tool_name=tool_name,
            allowed=False,
            error=str(error),
            post_state=STMState.FAULT.value,
        )

    # --- Audit ---

    def get_recent_audit_log(self, limit: int = 20) -> list[dict[str, Any]]:
        return self.audit.recent(limit)
