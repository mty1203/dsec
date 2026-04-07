"""Tests for the mock adapter."""

from nanonis_stm_mcp.adapter.mock_adapter import MockAdapter
from nanonis_stm_mcp.models import SurveyScanRequest


class TestMockAdapter:
    def test_connect_disconnect(self) -> None:
        adapter = MockAdapter()
        assert adapter.get_status().connected is False
        adapter.connect()
        assert adapter.get_status().connected is True
        adapter.close()
        assert adapter.get_status().connected is False

    def test_get_status_returns_consistent_values(self) -> None:
        adapter = MockAdapter()
        adapter.connect()
        status = adapter.get_status()
        assert status.connected is True
        assert status.bias_v == 0.1
        assert status.setpoint_a == 100e-12

    def test_set_bias(self) -> None:
        adapter = MockAdapter()
        adapter.connect()
        adapter.set_bias(0.2)
        assert adapter.get_status().bias_v == 0.2

    def test_set_setpoint(self) -> None:
        adapter = MockAdapter()
        adapter.connect()
        adapter.set_setpoint(200e-12)
        assert adapter.get_status().setpoint_a == 200e-12

    def test_start_stop_scan(self) -> None:
        adapter = MockAdapter()
        adapter.connect()
        req = SurveyScanRequest(size_x_m=50e-9, size_y_m=50e-9, pixels_x=128, pixels_y=128)
        result = adapter.start_survey_scan(req)
        assert result.success is True
        assert result.scan_id is not None
        assert adapter.get_status().scan_running is True

        adapter.stop_scan()
        assert adapter.get_status().scan_running is False
        # After stop, latest frame should be populated
        meta = adapter.get_latest_frame_meta()
        assert meta.file_path is not None
        assert meta.width_m == 50e-9

    def test_scan_config_updated_on_scan_start(self) -> None:
        adapter = MockAdapter()
        adapter.connect()
        req = SurveyScanRequest(center_x_m=10e-9, center_y_m=20e-9, size_x_m=80e-9, size_y_m=80e-9)
        adapter.start_survey_scan(req)
        config = adapter.get_scan_config()
        assert config.center_x_m == 10e-9
        assert config.center_y_m == 20e-9
        assert config.size_x_m == 80e-9

    def test_withdraw_tip_stops_scan(self) -> None:
        adapter = MockAdapter()
        adapter.connect()
        adapter.start_survey_scan(SurveyScanRequest())
        assert adapter.get_status().scan_running is True
        adapter.withdraw_tip()
        assert adapter.get_status().scan_running is False
