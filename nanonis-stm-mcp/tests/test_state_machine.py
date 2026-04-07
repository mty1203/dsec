"""Tests for the STM state machine."""

import pytest

from nanonis_stm_mcp.state_machine import InvalidTransitionError, STMState, StateMachine


class TestStateMachine:
    def test_initial_state_is_disconnected(self) -> None:
        sm = StateMachine()
        assert sm.state == STMState.DISCONNECTED

    def test_connect_from_disconnected(self) -> None:
        sm = StateMachine()
        sm.transition(STMState.CONNECTED_IDLE)
        assert sm.state == STMState.CONNECTED_IDLE

    def test_start_scan_from_idle(self) -> None:
        sm = StateMachine(STMState.CONNECTED_IDLE)
        sm.transition(STMState.SCANNING)
        assert sm.state == STMState.SCANNING

    def test_cannot_start_scan_from_disconnected(self) -> None:
        sm = StateMachine(STMState.DISCONNECTED)
        with pytest.raises(InvalidTransitionError):
            sm.transition(STMState.SCANNING)

    def test_cannot_start_second_scan(self) -> None:
        sm = StateMachine(STMState.SCANNING)
        with pytest.raises(InvalidTransitionError):
            sm.transition(STMState.SCANNING)

    def test_stop_scan_to_idle(self) -> None:
        sm = StateMachine(STMState.SCANNING)
        sm.transition(STMState.CONNECTED_IDLE)
        assert sm.state == STMState.CONNECTED_IDLE

    def test_fault_from_any_state(self) -> None:
        for state in [STMState.DISCONNECTED, STMState.CONNECTED_IDLE, STMState.SCANNING, STMState.PAUSED]:
            sm = StateMachine(state)
            sm.transition(STMState.FAULT)
            assert sm.state == STMState.FAULT

    def test_force_fault(self) -> None:
        sm = StateMachine(STMState.CONNECTED_IDLE)
        sm.force_fault()
        assert sm.state == STMState.FAULT

    def test_recover_from_fault(self) -> None:
        sm = StateMachine(STMState.FAULT)
        sm.transition(STMState.CONNECTED_IDLE)
        assert sm.state == STMState.CONNECTED_IDLE

    def test_can_transition_check(self) -> None:
        sm = StateMachine(STMState.CONNECTED_IDLE)
        assert sm.can_transition(STMState.SCANNING) is True
        assert sm.can_transition(STMState.PAUSED) is False
