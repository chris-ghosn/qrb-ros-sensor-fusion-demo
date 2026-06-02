"""Unit tests for IMUProcessor."""

import numpy as np
import pytest
from sensor_fusion.imu_processor import IMUProcessor


class TestInitialization:
    def test_default_sample_rate(self):
        proc = IMUProcessor()
        assert proc.sample_rate == 100.0

    def test_custom_sample_rate(self):
        proc = IMUProcessor(sample_rate=200.0)
        assert proc.sample_rate == 200.0

    def test_initial_biases_are_zero(self):
        proc = IMUProcessor()
        assert np.allclose(proc.gyro_bias, [0, 0, 0])
        assert np.allclose(proc.accel_bias, [0, 0, 0])

    def test_not_calibrated_initially(self):
        proc = IMUProcessor()
        assert not proc.is_calibrated


class TestCalibration:
    def test_calibration_sets_calibrated_flag(self):
        proc = IMUProcessor()
        gyro = np.zeros((50, 3))
        accel = np.tile([0, 0, 9.81], (50, 1))
        proc.calibrate(gyro, accel)
        assert proc.is_calibrated

    def test_gyro_bias_near_zero_for_static_sensor(self):
        proc = IMUProcessor()
        rng = np.random.default_rng(42)
        gyro = rng.normal([0.005, -0.003, 0.001], 0.001, (100, 3))
        accel = np.tile([0, 0, 9.81], (100, 1))
        proc.calibrate(gyro, accel)
        assert np.linalg.norm(proc.gyro_bias) < 0.1

    def test_accel_bias_near_zero_for_flat_surface(self):
        proc = IMUProcessor()
        gyro = np.zeros((100, 3))
        accel = np.tile([0, 0, 9.81], (100, 1))
        proc.calibrate(gyro, accel)
        assert np.linalg.norm(proc.accel_bias) < 0.01

    def test_invalid_gyro_shape_raises(self):
        proc = IMUProcessor()
        with pytest.raises(ValueError):
            proc.calibrate(np.zeros((10, 2)), np.zeros((10, 3)))

    def test_invalid_accel_shape_raises(self):
        proc = IMUProcessor()
        with pytest.raises(ValueError):
            proc.calibrate(np.zeros((10, 3)), np.zeros(3))


class TestTemperatureCompensation:
    def test_temp_coeff_computed_correctly(self):
        proc = IMUProcessor()
        cold = np.tile([0.010, 0.0, 0.0], (50, 1))
        hot = np.tile([0.020, 0.0, 0.0], (50, 1))
        proc.calibrate_temperature(cold, hot, temp_cold=20.0, temp_hot=60.0)
        expected_coeff = (0.020 - 0.010) / (60.0 - 20.0)
        assert abs(proc.gyro_temp_coeff[0] - expected_coeff) < 1e-6

    def test_invalid_temp_order_raises(self):
        proc = IMUProcessor()
        with pytest.raises(ValueError):
            proc.calibrate_temperature(
                np.zeros((10, 3)), np.zeros((10, 3)),
                temp_cold=60.0, temp_hot=20.0
            )

    def test_process_applies_temp_compensation(self):
        proc = IMUProcessor()
        cold = np.tile([0.010, 0.0, 0.0], (50, 1))
        hot = np.tile([0.020, 0.0, 0.0], (50, 1))
        proc.calibrate_temperature(cold, hot, temp_cold=20.0, temp_hot=60.0)
        g_no_temp, _ = proc.process([0.0, 0.0, 0.0], [0.0, 0.0, 9.81])
        g_with_temp, _ = proc.process([0.0, 0.0, 0.0], [0.0, 0.0, 9.81], temperature=60.0)
        assert not np.allclose(g_no_temp, g_with_temp)

    def test_process_at_reference_temp_unchanged(self):
        proc = IMUProcessor()
        cold = np.tile([0.010, 0.0, 0.0], (50, 1))
        hot = np.tile([0.020, 0.0, 0.0], (50, 1))
        proc.calibrate_temperature(cold, hot, temp_cold=20.0, temp_hot=60.0)
        g_no_temp, _ = proc.process([0.1, 0.0, 0.0], [0.0, 0.0, 9.81])
        g_ref_temp, _ = proc.process(
            [0.1, 0.0, 0.0], [0.0, 0.0, 9.81],
            temperature=IMUProcessor.TEMP_REFERENCE
        )
        assert np.allclose(g_no_temp, g_ref_temp)


class TestProcessing:
    def test_process_returns_two_arrays(self):
        proc = IMUProcessor()
        g, a = proc.process([0.1, 0.0, 0.0], [0.0, 0.0, 9.81])
        assert len(g) == 3
        assert len(a) == 3

    def test_process_subtracts_bias(self):
        proc = IMUProcessor()
        gyro = np.zeros((50, 3))
        accel = np.tile([0, 0, 9.81], (50, 1))
        proc.calibrate(gyro, accel)
        g_out, _ = proc.process([0.0, 0.0, 0.0], [0.0, 0.0, 9.81])
        assert np.allclose(g_out, [0.0, 0.0, 0.0], atol=1e-6)

    def test_angular_delta_scales_with_dt(self):
        proc = IMUProcessor()
        gyro = [0.1, 0.0, 0.0]
        delta_1 = proc.compute_angular_delta(gyro, dt=0.01)
        delta_2 = proc.compute_angular_delta(gyro, dt=0.02)
        assert np.allclose(delta_2, 2 * delta_1)

    def test_angular_delta_negative_dt_raises(self):
        proc = IMUProcessor()
        with pytest.raises(ValueError):
            proc.compute_angular_delta([0.1, 0.0, 0.0], dt=-0.01)
