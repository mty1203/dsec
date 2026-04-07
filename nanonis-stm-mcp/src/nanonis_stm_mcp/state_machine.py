"""State machine for STM broker states."""

from __future__ import annotations

from enum import Enum


class STMState(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    CONNECTED_IDLE = "CONNECTED_IDLE"
    SCANNING = "SCANNING"
    PAUSED = "PAUSED"
    FAULT = "FAULT"


# Allowed transitions: current_state -> set of valid next states
_TRANSITIONS: dict[STMState, set[STMState]] = {
    STMState.DISCONNECTED: {STMState.CONNECTED_IDLE, STMState.FAULT},
    STMState.CONNECTED_IDLE: {STMState.SCANNING, STMState.DISCONNECTED, STMState.FAULT},
    STMState.SCANNING: {STMState.CONNECTED_IDLE, STMState.PAUSED, STMState.FAULT},
    STMState.PAUSED: {STMState.SCANNING, STMState.CONNECTED_IDLE, STMState.FAULT},
    STMState.FAULT: {STMState.DISCONNECTED, STMState.CONNECTED_IDLE},
}


class StateMachine:
    """Tracks and enforces STM state transitions."""

    def __init__(self, initial: STMState = STMState.DISCONNECTED) -> None:
        self._state = initial

    @property
    def state(self) -> STMState:
        return self._state

    def can_transition(self, target: STMState) -> bool:
        return target in _TRANSITIONS.get(self._state, set())

    def transition(self, target: STMState) -> None:
        if not self.can_transition(target):
            raise InvalidTransitionError(
                f"Cannot transition from {self._state.value} to {target.value}"
            )
        self._state = target

    def force_fault(self) -> None:
        """Unconditionally enter FAULT state."""
        self._state = STMState.FAULT


class InvalidTransitionError(Exception):
    pass
