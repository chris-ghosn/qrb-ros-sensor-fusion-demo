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

    def __init__(self, sample_rate: float = 100.0):
        """Initialize IMU processor.

        Args:
            sample_rate: IMU sample rate in Hz (default 100 Hz)
        """
        self.sample_rate = sample_rate
        self.gyro_bias = np.zeros(3)
        self.accel_bias = np.zeros(3)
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

    def process(
        self,
        gyro: np.ndarray,
        accel: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply bias correction to a single IMU sample.

        Args:
            gyro: 3-element gyroscope reading (rad/s)
            accel: 3-element accelerometer reading (m/s^2)

        Returns:
            Tuple of (corrected_gyro, corrected_accel)
        """
        corrected_gyro = np.asarray(gyro, dtype=float) - self.gyro_bias
        corrected_accel = np.asarray(accel, dtype=float) - self.accel_bias
        return corrected_gyro, corrected_accel

    def compute_angular_delta(
        self,
        gyro: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """Integrate gyroscope reading to get angular delta.

        Args:
            gyro: 3-element gyroscope reading (rad/s)
            dt: time delta in seconds

        Returns:
            Angular delta in radians (3-element array)
        """
        if dt <= 0:
            raise ValueError("dt must be positive")
        corrected, _ = self.process(gyro, np.zeros(3))
        return corrected * dt

    @property
    def is_calibrated(self) -> bool:
        """Return whether the processor has been calibrated."""
        return self._calibrated
