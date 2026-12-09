#pragma once

#include <cstdint>

// =============================================================================
// GRAB ESP32 Hardware Pinout & Control Configuration (Single Source of Truth)
// Target: ESP32-DOIT-DevKit-V1
// Protocol: docs/interfaces/ESP32_COMMUNICATION_PROTOCOL.md
// =============================================================================

namespace grab_fw {

// ---- Serial & Timing ----
constexpr uint32_t SERIAL_BAUD_RATE = 115200;
constexpr uint32_t WATCHDOG_TIMEOUT_MS = 500;    // Matches grab_hardware 250 ms keepalive
constexpr uint32_t PID_UPDATE_MS = 20;           // 50 Hz drive wheel PID loop
constexpr uint32_t ENCODER_TELEMETRY_MS = 100;   // 10 Hz [Encoder] telemetry rate
constexpr uint32_t HEARTBEAT_INTERVAL_MS = 500;  // 1 Hz LED blink (500 ms toggle)

// ---- Status LED ----
constexpr uint8_t PIN_LED = 2;

// ---- BTS7960 Dual-PWM Drive Motor Drivers ----
// Left & Right motors use true dual-PWM (RPWM = forward, LPWM = reverse).
// Tie R_EN and L_EN on each BTS7960 to logic HIGH (or a shared enable rail).
constexpr uint8_t PIN_LEFT_RPWM = 18;
constexpr uint8_t PIN_LEFT_LPWM = 19;
constexpr uint8_t PIN_RIGHT_RPWM = 21;
constexpr uint8_t PIN_RIGHT_LPWM = 22;

constexpr uint8_t LEDC_CH_LEFT_RPWM = 0;
constexpr uint8_t LEDC_CH_LEFT_LPWM = 1;
constexpr uint8_t LEDC_CH_RIGHT_RPWM = 2;
constexpr uint8_t LEDC_CH_RIGHT_LPWM = 3;

constexpr uint32_t PWM_FREQ_HZ = 20000;
constexpr uint8_t PWM_RES_BITS = 8;
constexpr int32_t PWM_MAX_DUTY = 255;

// ---- Quadrature Encoders (Robokits RMCS-3013) ----
// NOTE: ESP32 GPIOs 34-39 are input-only and DO NOT have internal pull-up or
// pull-down resistors. ENC_RIGHT_A (34) and ENC_RIGHT_B (35) MUST have
// external 4.7k-10k pull-up resistors to 3.3V if using open-collector outputs.
constexpr uint8_t ENC_LEFT_A = 32;
constexpr uint8_t ENC_LEFT_B = 33;
constexpr uint8_t ENC_RIGHT_A = 34;
constexpr uint8_t ENC_RIGHT_B = 35;

// RMCS-3013: 13 PPR * 4x quadrature * 180:1 gearbox = 9360 counts/output rev
constexpr uint32_t ENCODER_CPR_OUTPUT = 9360U;
constexpr int16_t MAX_WHEEL_RPM = 100;

// ---- Drive Wheel PID Gains ----
constexpr float DRIVE_PID_KFF = static_cast<float>(PWM_MAX_DUTY) / static_cast<float>(MAX_WHEEL_RPM);
constexpr float DRIVE_PID_KP = 1.5f;
constexpr float DRIVE_PID_KI = 0.8f;
constexpr float DRIVE_PID_KD = 0.02f;

// ---- Mast Stepper (TB6600) ----
constexpr uint8_t PIN_MAST_STEP = 25;
constexpr uint8_t PIN_MAST_DIR = 26;
constexpr float MAST_STEPS_PER_DEG = 8.8889f;  // 1600 microsteps/rev * 2:1 reduction / 360 deg
constexpr int16_t MAST_MIN_DEG = -360;
constexpr int16_t MAST_MAX_DEG = 32767;  // Signed negative sweep/alignment + continuous forward rotation
constexpr uint32_t MAST_STEP_INTERVAL_US = 1000U;

// ---- Lift Stepper (TB6600) ----
constexpr uint8_t PIN_LIFT_STEP = 27;
constexpr uint8_t PIN_LIFT_DIR = 14;
constexpr float LIFT_STEPS_PER_MM = 200.0f;    // T8 8mm leadscrew, 1600 microsteps/rev
constexpr int16_t LIFT_MIN_MM = -172;
constexpr int16_t LIFT_MAX_MM = 597;
constexpr uint32_t LIFT_STEP_INTERVAL_US = 250U;

constexpr uint32_t STEP_PULSE_WIDTH_US = 10U;  // TB6600 requires >= 2.2 us pulse width

// ---- Suction Slide DC Gear Motor (25GA-370 12V 60 RPM via 2x SPDT Relays) ----
// Two channels of a 4-relay optocoupler module wired as an SPDT H-bridge:
//   NC -> GND, NO -> +12V, COM_EXTEND -> Motor+, COM_RETRACT -> Motor-.
// Standard optocoupler boards are active-low (LOW = ON, HIGH = OFF).
// Break-before-make dead-time ensures both relays are NEVER energized together.
constexpr uint8_t PIN_SLIDE_RELAY_EXTEND = 16;
constexpr uint8_t PIN_SLIDE_RELAY_RETRACT = 17;
constexpr bool SLIDE_RELAY_ACTIVE_LOW = true;
constexpr uint32_t SLIDE_RELAY_DEADTIME_MS = 50U;
constexpr float SLIDE_MM_PER_SEC = 40.0f;
constexpr float SLIDE_POS_TOLERANCE_MM = 1.5f;
constexpr int16_t SLIDE_MIN_MM = 0;
constexpr int16_t SLIDE_MAX_MM = 165;

// ---- Vacuum Pump MOSFET (IRF520) ----
constexpr uint8_t PIN_VACUUM_MOSFET = 23;

}  // namespace grab_fw
