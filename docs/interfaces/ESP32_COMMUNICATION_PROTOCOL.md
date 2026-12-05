# ESP32 Communication Protocol

Status: ACTIVE (Day-1 ASCII Serial Protocol Freeze — `RMCS-3013` 100 RPM drive + manipulator/vacuum commands).

## 1. Ownership Boundary

- Host side: `grab_hardware` (`grab_hardware/GrabSystemHardware`, `ros2_control` `SystemInterface` plugin)
- Firmware side: `firmware/grab_esp32` (ESP32 DevKit V1 running `SerialCommand`, `MotorControl`, `Encoder`, manipulator stepper/servo, and vacuum drivers)

## 2. Transport Layer

- Physical link: USB-UART bridge (`CP210x`, host symlink `/dev/grab_esp32`)
- Serial configuration: `115200` baud, `8N1` (8 data bits, no parity, 1 stop bit), raw mode, no hardware or software flow control
- Framing: Newline-terminated (`\n`) ASCII lines. Firmware reads commands with `Serial.readStringUntil('\n')`, trims whitespace, and uppercases the line before matching; every host command MUST end with `\n` to avoid the 1000 ms Arduino stream timeout.

## 3. Command Payloads (Host -> ESP32)

| Command | Format | Meaning | Notes |
| :--- | :--- | :--- | :--- |
| Left wheel setpoint | `SET A <int_rpm>\n` | Target speed for left drive wheel in signed RPM | Clamped to `[-100, +100]` RPM (`RMCS-3013`) |
| Right wheel setpoint | `SET B <int_rpm>\n` | Target speed for right drive wheel in signed RPM | Clamped to `[-100, +100]` RPM (`RMCS-3013`) |
| Emergency stop | `STOP\n` | Immediately zeroes PWM duty, clears direction pins, resets PID setpoints to `0` | Sent by host on `on_deactivate()` and shutdown |
| Home manipulator | `HOME\n` | Run manipulator homing sequence for mast, lift, and slide axes | Uses `format_home()` |
| Mast rotation setpoint | `SET MAST <int_deg>\n` | Target mast rotation angle in integer degrees | Sent by host only when target changes by `>= 1 deg` |
| Lift height setpoint | `SET LIFT <int_mm>\n` | Target lift carriage height in integer millimeters | Sent by host only when target changes by `>= 1 mm` |
| Suction slide setpoint | `SET SLIDE <int_mm>\n` | Target suction head slide extension in integer millimeters | Sent by host only when target changes by `>= 1 mm` |
| Vacuum pump control | `VAC <0\|1>\n` | Enable (`VAC 1\n`) or disable (`VAC 0\n`) suction vacuum pump | Uses `format_set_vacuum(bool)` |

### Notes on Protocol Behavior

- Drive motors (`RMCS-3013`) are rated at `100 RPM`; wheel setpoints are clamped to `[-100, +100]` RPM by default (`kDefaultMaxWheelRpm = 100`, overridable via `max_wheel_rpm`).
- Because firmware updates `SetA` and `SetB` independently using measured encoder RPM, the host issues `SET A <left_rpm>\n` and `SET B <right_rpm>\n` as a pair whenever transmitting wheel commands.
- Manipulator joints (`mast_rotation_joint`, `lift_joint`, `suction_slide_joint`) transmit `SET MAST`, `SET LIFT`, and `SET SLIDE` only when the quantized integer target (`rad_to_deg_int`, `meters_to_mm_int`) changes by `>= 1 deg` or `>= 1 mm`, avoiding serial flooding. Until firmware adds manipulator position feedback, `GrabSystemHardware` continues to mirror commanded manipulator positions into their state interfaces.

## 4. Telemetry Payloads (ESP32 -> Host)

Firmware prints feedback and diagnostic lines at 10 Hz (`ENCODER_UPDATE_MS = 100`, `PID_UPDATE_MS = 100`):

- **Encoder feedback (10 Hz):**
  `[Encoder] L:<int> RPM  R:<int> RPM\n`
  Signed integer RPM for the left and right wheels (e.g. `[Encoder] L:-45 RPM  R:46 RPM\n`).
- **Diagnostic / informational lines (ignored by host parser):**
  - Startup banner (`======...`, `GRAB: Goods Retrieval Autonomous Bot (ESP32)`) and `[INIT] ...`
  - `[MotorControl] ...`
  - `[CMD] ...`
  - `[PID] L actual:<int> target:<float> PWM:<int> | R actual:<int> target:<float> PWM:<int>`
  - `[WATCHDOG] ...`

## 5. Unit Conversion (`rad/s` <-> `RPM`, `rad` -> `deg`, `m` -> `mm`)

- Host (`ros2_control` / `diff_drive_controller`) operates in wheel angular velocity (`rad/s`), wheel angular position (`rad`), mast angle (`rad`), and linear axes (`m`).
- Wheel velocity Host -> ESP32:
  `rpm = round(rad_per_sec * 60.0 / (2.0 * pi))`, clamped to `[-max_wheel_rpm, +max_wheel_rpm]` (default `100`).
- Wheel velocity ESP32 -> Host:
  `rad_per_sec = rpm * (2.0 * pi) / 60.0`.
- Manipulator Host -> ESP32:
  - `deg = round(rad * 180.0 / pi)` (`rad_to_deg_int`)
  - `mm = round(m * 1000.0)` (`meters_to_mm_int`)
- Wheel positions are integrated on the host from measured wheel angular velocity over the `read()` period `dt`.

## 6. Watchdog, Keepalive Rate, and Failsafe

- **ESP32 target watchdog (`500 ms`):** If no valid drive target command arrives within `500 ms`, ESP32 firmware halts drive motors safely.
- **Host rate limit and keepalive:** `GrabSystemHardware` rate-limits wheel command updates to `command_rate_hz` (default `10.0 Hz`, 100 ms interval) when target RPMs change, and forces a wheel keepalive transmission every `keepalive_period_sec` (default `0.25 s`, clamped to `<= 0.45 s`) even when target RPMs remain constant (including `0 RPM`). This guarantees the `500 ms` ESP32 target watchdog never triggers during normal active operation, while cutting drive power within `500 ms` if the host process crashes or disconnects.
- **Deactivation failsafe:** `GrabSystemHardware::on_deactivate()` transmits `STOP\n` immediately and resets target wheel velocities to zero.
