# Safety

Status: DRAFT. Pending CAD and protocol freeze.

## 1. Hardware Safety Interlocks

- Physical emergency stop removes actuator/drive power or asserts hardware disable
- ESP32 firmware enforces command watchdog timeout independent of ROS 2 host

## 2. Software Safety Limits

- Velocity and acceleration clamping at `grab_hardware` boundary
- Collision avoidance via Nav2 costmaps and sensor freshness monitoring
- Diagnostic fault escalation to `grab_mission_manager` safe stop state

## 3. Operational Rules

- Bench tests with wheels elevated before ground trials
- Battery undervoltage and overcurrent thresholds (pending power electronics freeze)
