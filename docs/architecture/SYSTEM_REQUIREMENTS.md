# System Requirements

Status: DRAFT. Pending CAD and protocol freeze.

## 1. Mission Scope

Autonomous mobile warehouse robot for box localization, QR identification, pickup/manipulation, and material transport.

## 2. Functional Requirements

- Autonomous mapping and localization in warehouse environments
- Dynamic obstacle avoidance during navigation
- Box detection and QR code identification
- Material pickup, transport, and placement actuation
- Mission state management and failure recovery

## 3. Non-Functional Requirements

- Compute split between high-level ROS 2 host and real-time ESP32 controller
- Deterministic safety interlocks and emergency stop behavior
- Simulation parity prior to hardware deployment

## 4. Constraints and Open Decisions

- Chassis geometry, payload envelope, and sensor mounting poses (pending CAD freeze)
- Compute hardware specification and power budget (pending hardware freeze)
- Communication transport and baud/rate parameters (pending protocol freeze)
