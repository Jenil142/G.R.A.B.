# ESP32 Communication Protocol

Status: DRAFT. Pending CAD and protocol freeze.

## 1. Ownership Boundary

- Host side: `grab_hardware` (ROS 2 Lyrical)
- Firmware side: `firmware/grab_esp32` (owned by firmware teammate)

## 2. Transport Layer

- Physical link (UART/USB serial or Wi-Fi/micro-ROS) pending freeze
- Framing, checksum/CRC, sequence numbering, and endianness pending freeze

## 3. Command and Telemetry Payloads

- Host -> ESP32: Base velocity setpoints, actuator/servo commands, mode/estop flags
- ESP32 -> Host: Encoder ticks/velocities, actuator states, battery telemetry, fault flags

## 4. Watchdog and Failsafe

- Command timeout triggers motor stop in ESP32 firmware independent of host state.
