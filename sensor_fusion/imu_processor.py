"""IMU sensor data processor for QRB-ROS navigation stack.

Provides calibration and real-time processing of IMU data
from Qualcomm sensor services, compatible with the ROS 2
nav2 stack and qrb_ros_imu message types.
"""

import numpy as np
from typing import Tuple


class IMUProcessor:
    """Process and calibrate IMU sensor data.

    Handles gyroscope and accelerometer bias correction
    for 6-DOF inertial measurement units on Qualcomm
    robotics platforms.
    """

    GRAVITY = 9.81  # m/s^2
    TEMP_REFERENCE = 25.0  # degrees C

    def __init__(self, sample_rate: float = 100.0):
        """Initialize IMU processor.

        Args:
            sample_rate: IMU sample rate in Hz (default 100 Hz)
        """
        self.sample_rate = sample_rate
        self.gyro_bias = np.zeros(3)
        self.accel_bias = np.zeros(3)
        self.gyro_temp_coeff = np.zeros(3)
        self._calibrated = False

    def calibrate(
        self,
        gyro_samples: np.ndarray,
        accel_samples: np.ndarray
    ) -> None:
        """Compute bias estimates from static calibration samples.

        Args:
            gyro_samples: (N, 3) array of gyroscope readings (rad/s)
            accel_samples: (N, 3) array of accelerometer readings (m/s^2)
        """
        gyro_samples = np.asarray(gyro_samples)
        accel_samples = np.asarray(accel_samples)

        if gyro_samples.ndim != 2 or gyro_samples.shape[1] != 3:
            raise ValueError("gyro_samples must be shape (N, 3)")
        if accel_samples.ndim != 2 or accel_samples.shape[1] != 3:
            raise ValueError("accel_samples must be shape (N, 3)")

        self.gyro_bias = np.mean(gyro_samples, axis=0)
        gravity_vec = np.array([0.0, 0.0, self.GRAVITY])
        self.accel_bias = np.mean(accel_samples, axis=0) - gravity_vec
        self._calibrated = True

    def calibrate_temperature(
        self,
        gyro_samples_cold: np.ndarray,
        gyro_samples_hot: np.ndarray,
        temp_cold: float,
        temp_hot: float
    ) -> None:
        """Estimate gyroscope temperature drift coefficients.

        Computes a linear temperature compensation model by comparing
        gyro bias at two temperatures. Useful for Qualcomm platforms
        where die temperature varies significantly under load.

        Args:
            gyro_samples_cold: (N, 3) gyro readings at lower temperature
            gyro_samples_hot: (N, 3) gyro readings at higher temperature
            temp_cold: temperature in degrees C for cold samples
            temp_hot: temperature in degrees C for hot samples
        """
        if temp_hot <= temp_cold:
            raise ValueError("temp_hot must be greater than temp_cold")

        bias_cold = np.mean(np.asarray(gyro_samples_cold), axis=0)
        bias_hot = np.mean(np.asarray(gyro_samples_hot), axis=0)
        delta_temp = temp_hot - temp_cold
        self.gyro_temp_coeff = (bias_hot - bias_cold) / delta_temp

    def process(
        self,
        gyro: np.ndarray,
        accel: np.ndarray,
        temperature: float = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply bias correction to a single IMU sample.

        Args:
            gyro: 3-element gyroscope reading (rad/s)
            accel: 3-element accelerometer reading (m/s^2)
            temperature: optional current temperature in degrees C;
                         applies temperature compensation if provided

        Returns:
            Tuple of (corrected_gyro, corrected_accel)
        """
        corrected_gyro = np.asarray(gyro, dtype=float) - self.gyro_bias
        corrected_accel = np.asarray(accel, dtype=float) - self.accel_bias

        if temperature is not None:
            temp_delta = temperature - self.TEMP_REFERENCE
            corrected_gyro -= self.gyro_temp_coeff * temp_delta

        return corrected_gyro, corrected_accel

    def compute_angular_delta(
        self,
        gyro: np.ndarray,
        dt: float,
        temperature: float = None
    ) -> np.ndarray:
        """Integrate gyroscope reading to get angular delta.

        Args:
            gyro: 3-element gyroscope reading (rad/s)
            dt: time delta in seconds
            temperature: optional temperature for compensation (degrees C)

        Returns:
            Angular delta in radians (3-element array)
        """
        if dt <= 0:
            raise ValueError("dt must be positive")
        corrected, _ = self.process(gyro, np.zeros(3), temperature=temperature)
        return corrected * dt

    @property
    def is_calibrated(self) -> bool:
        """Return whether the processor has been calibrated."""
        return self._calibrated
