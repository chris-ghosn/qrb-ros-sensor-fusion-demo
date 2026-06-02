# qrb-ros-sensor-fusion-demo

Demo CI/CD pipeline for a QRB-ROS sensor fusion package, orchestrated by Claude via Slack.

This package provides IMU sensor data processing for the ROS 2 navigation stack on Qualcomm robotics platforms, mirroring patterns from [qrb_ros_imu](https://github.com/qualcomm-qrb-ros/qrb_ros_imu).

## Package Structure

```
qrb-ros-sensor-fusion-demo/
├── sensor_fusion/
│   ├── __init__.py
│   └── imu_processor.py      # IMU calibration and data processing
├── tests/
│   └── test_imu_processor.py # Unit tests
└── .github/workflows/
    └── ci.yml                # CI/CD pipeline
```

## CI/CD Pipeline

The pipeline runs on every push and PR, and can be triggered manually via `workflow_dispatch` (used for Claude-orchestrated demos).

**Steps:**
1. Lint — `flake8` code style check
2. Test — `pytest` unit tests

## Demo

This repo is used to demonstrate Claude acting as a CI/CD orchestration engine:
- Claude triggers CI via GitHub MCP
- Claude monitors run status and extracts logs on failure
- Claude posts results to Slack
- Claude merges the PR on human approval from Slack
