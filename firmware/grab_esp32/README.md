# GRAB ESP32 Control Firmware (`grab_esp32`)

Low-level real-time ESP32 firmware bridging the physical GRAB robot hardware with the ROS 2 `grab_hardware` `SystemInterface` plugin.

- **Target Board:** `esp32doit-devkit-v1` (PlatformIO + Arduino framework)
- **Wire Protocol:** [ESP32_COMMUNICATION_PROTOCOL.md](../../docs/interfaces/ESP32_COMMUNICATION_PROTOCOL.md) (`115200` baud, `8N1`, newline-terminated ASCII)

## Upgrades Over v0 Baseline

1. **Signed Dual-PWM PID (`[-255, +255]`):** Fixed unsigned `[0, 255]` clamping so reverse commands (`SET A -50`) compute and apply negative output cleanly.
2. **BTS7960 Dual-PWM Drive (`RPWM` + `LPWM`):** Replaced single `PWM + DIR` control with independent left/right half-bridge channels (`LEDC ch 0..3`, 20 kHz, 8-bit) and isolated `setLeftTarget()` / `setRightTarget()` updates so `SET A` never overwrites `SET B`.
3. **Keepalive-Safe Integral & Anti-Windup:** `PID::setSetpoint()` preserves `_integral` across repeated `250 ms` keepalive packets (`fabsf(sp - _setpoint) < 1e-4f`) and clamps `_integral` to `[-180.0f, +180.0f]` with feedforward `kff = 255 / 100`.
4. **RMCS-3013 4x Quadrature & Atomic Reads:** Fixed encoder CPR division to `ENCODER_CPR_OUTPUT = 9360` (`13 PPR * 4x quadrature * 180:1 gearbox`), atomic `_count` snapshot via `noInterrupts()`/`interrupts()`, and `INPUT` mode for input-only pins `>= 34`.
5. **Non-Blocking Serial Parser & Full 8-Command Set:** Replaced blocking `Serial.readStringUntil('\n')` with a byte-wise 96-byte ring line buffer supporting `SET A`, `SET B`, `STOP`, `HOME`, `SET MAST`, `SET LIFT`, `SET SLIDE`, and `VAC`.
6. **ROS 2 Timing & Watchdog Alignment:** Updated drive watchdog to `500 ms` (matching `grab_hardware` `250 ms` keepalive), PID rate to `50 Hz` (`20 ms`), encoder telemetry to `10 Hz` (`100 ms`, `[Encoder] L:<int> RPM  R:<int> RPM`), and `MAX_WHEEL_RPM = 100`.
7. **Non-Blocking Manipulator & Vacuum Drivers:** Added `micros()`-driven TB6600 step/dir pulse generators for Mast and Lift, 50 Hz 16-bit LEDC PWM for the dual TD-8120MG suction slide servos (`0..165 mm` -> `1000..2000 us`), and IRF520 MOSFET vacuum control (`VAC 0/1`).

## Hardware Pinout (`include/config.h`)

| Subsystem | Function | ESP32 GPIO | Driver / Electrical Config |
|---|---|---|---|
| Drive Left | `RPWM` (Forward) | `18` | BTS7960, LEDC Ch 0, 20 kHz, 8-bit |
| Drive Left | `LPWM` (Reverse) | `19` | BTS7960, LEDC Ch 1, 20 kHz, 8-bit |
| Drive Right | `RPWM` (Forward) | `21` | BTS7960, LEDC Ch 2, 20 kHz, 8-bit |
| Drive Right | `LPWM` (Reverse) | `22` | BTS7960, LEDC Ch 3, 20 kHz, 8-bit |
| Left Encoder | Channel A / B | `32` / `33` | `INPUT_PULLUP`, 4x quadrature (`CHANGE`) |
| Right Encoder | Channel A / B | `34` / `35` | `INPUT` (**external pull-ups required**), 4x quadrature |
| Mast Stepper | `STEP` / `DIR` | `25` / `26` | TB6600 (`8.8889 steps/deg`, `[-180, 180] deg`) |
| Lift Stepper | `STEP` / `DIR` | `27` / `14` | TB6600 (`200.0 steps/mm`, `[-172, 140] mm`) |
| Suction Slide | Servo L / R | `16` / `17` | 2x TD-8120MG, LEDC Ch 4 / 5, 50 Hz, 16-bit (`1000..2000 us`) |
| Vacuum Pump | MOSFET Gate | `23` | IRF520 (`HIGH` = ON, `LOW` = OFF) |
| Status | Built-in LED | `2` | 1 Hz heartbeat blink (500 ms toggle) |

### BTS7960 Wiring Notes

- Connect `PIN_LEFT_RPWM` (`18`) and `PIN_LEFT_LPWM` (`19`) to the left BTS7960 `RPWM` and `LPWM` inputs; connect `PIN_RIGHT_RPWM` (`21`) and `PIN_RIGHT_LPWM` (`22`) to the right BTS7960 `RPWM` and `LPWM` inputs.
- Tie `R_EN` and `L_EN` on both BTS7960 boards to logic HIGH (`3.3V` or `5V` enable rail per board logic level), and tie `VCC` to `3.3V` (or `5V` if logic inputs accept `3.3V` CMOS thresholds; verify BTS7960 `74HC244` high-level threshold at `5V` vs `3.3V` during bench bringup).
- Share a solid common ground (`GND`) between the ESP32 DevKit V1, both BTS7960 modules, TB6600 logic `-` pins (`PUL-`, `DIR-`), servo supply, IRF520 module, and main battery negative.

### Important Hardware Note: GPIO 34 & GPIO 35 External Pull-Ups

ESP32 GPIOs `34` through `39` are **input-only** and **do not possess internal pull-up or pull-down resistors** in silicon. Calling `INPUT_PULLUP` on `34`/`35` has no effect.

- Wire **external `4.7 kOhm` to `10 kOhm` pull-up resistors to `3.3V`** on `ENC_RIGHT_A` (GPIO `34`) and `ENC_RIGHT_B` (GPIO `35`) if the encoder outputs are open-collector/open-drain.
- If the RMCS-3013 encoder outputs `5V` TTL signals, use a resistor voltage divider (e.g., `1 kOhm` series + `2 kOhm` to GND) on **all four** encoder lines (`32`, `33`, `34`, `35`) to protect the `3.3V` ESP32 GPIOs.

### RMCS-3013 CPR Calibration Check

`ENCODER_CPR_OUTPUT` is configured as `9360` counts per output shaft revolution:

$$\text{CPR}_{\text{output}} = 13\text{ PPR} \times 4\text{ (quadrature)} \times 180\text{ (gearbox)} = 9360\text{ counts/rev}$$

To verify on the bench before closed-loop driving:
1. Temporarily print `_encLeft.getCount()` / `_encRight.getCount()` or command a low speed (`SET A 10` / `SET B 10` repeatedly).
2. Mark the wheel tire with tape and rotate the wheel exactly **1 full revolution** by hand (or measure `10 RPM` = `1 rev every 6 s` over a timed window).
3. Verify the reported count delta is `~9360` counts/rev (`+/- 1%`) and that positive forward wheel rotation produces **positive** `[Encoder]` RPM values on both `L:` and `R:`. If a wheel reports negative RPM while spinning forward, swap its `A`/`B` encoder wires or pass `invert = true` in `MotorControl::begin()`.

## Build, Flash, and Host Tests

### Build & Upload (PlatformIO)

```bash
cd /home/jenil/GRAB-ROBOT/firmware/grab_esp32
pio run -e esp32doit-devkit-v1
pio run -e esp32doit-devkit-v1 -t upload
pio device monitor -b 115200
```

### Host C++17 Unit Tests (Zero Arduino Dependency)

```bash
g++ -std=c++17 -Wall -Wextra -Werror \
  -I/home/jenil/GRAB-ROBOT/firmware/grab_esp32/include \
  /home/jenil/GRAB-ROBOT/firmware/grab_esp32/test/test_firmware_host.cpp \
  /home/jenil/GRAB-ROBOT/firmware/grab_esp32/src/pid.cpp \
  /home/jenil/GRAB-ROBOT/firmware/grab_esp32/src/SerialCommand.cpp \
  -o /tmp/test_firmware_host && /tmp/test_firmware_host
```

### Serial Bench Test Commands

When testing manually over a serial terminal (`115200` baud, newline `LF` line ending):
- Note that the **500 ms drive watchdog** will automatically stop drive motors if `SET A` / `SET B` is not re-sent within `500 ms` (in production, `grab_hardware` sends keepalives every `250 ms`).
- Supported ASCII commands:
  ```text
  SET A 30
  SET B 30
  SET A -25
  SET B -25
  STOP
  HOME
  SET MAST 45
  SET LIFT 100
  SET SLIDE 80
  VAC 1
  VAC 0
  ```
- Expected periodic telemetry (`10 Hz`):
  ```text
  [Encoder] L:30 RPM  R:30 RPM
  ```
