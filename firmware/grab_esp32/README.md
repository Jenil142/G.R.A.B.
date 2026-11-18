# ESP32 Firmware Boundary

Status: DRAFT. Pending CAD and protocol freeze.

## Ownership

The ESP32 low-level real-time control firmware is owned and maintained by the firmware teammate. This directory serves as the integration boundary marker and documentation placeholder inside the `GRAB-ROBOT` repository.

## Responsibilities

- Closed-loop motor velocity control and encoder feedback
- Servo and actuator PWM control for material handling
- Hardware emergency stop monitoring and safe state enforcement
- Battery voltage and current telemetry acquisition
- Serial/UART or micro-ROS packet exchange with the ROS 2 `grab_hardware` node

## Interface Contract

The host-to-ESP32 wire protocol will be defined in [ESP32_COMMUNICATION_PROTOCOL.md](../../docs/interfaces/ESP32_COMMUNICATION_PROTOCOL.md). Do not duplicate ROS 2 high-level navigation or perception logic inside firmware.
