#include <Arduino.h>

#include "SerialCommand.h"
#include "config.h"
#include "manipulator_control.h"
#include "motor_control.h"
#include "watchdog.h"

namespace {

constexpr uint8_t kMaxCommandsPerLoop = 16;

MotorControl motor;
ManipulatorControl manipulator;
SerialCommand serialCmd;

uint32_t lastHeartbeatMs = 0;
uint32_t lastEncoderMs = 0;
uint32_t lastPidMs = 0;
bool ledState = false;
grab_fw::HostWatchdog hostWatchdog(grab_fw::WATCHDOG_TIMEOUT_MS);

void dispatchCommand(const SerialCommand::Command& cmd, uint32_t nowMs) {
    int32_t minVal = 0;
    int32_t maxVal = 0;
    if (!SerialCommand::validateCommandRange(cmd, &minVal, &maxVal)) {
        Serial.printf("[ERR] Command value %ld out of range [%ld, %ld]\n",
                      static_cast<long>(cmd.value),
                      static_cast<long>(minVal),
                      static_cast<long>(maxVal));
        return;
    }

    switch (cmd.type) {
        case SerialCommand::CommandType::SetA: {
            const int16_t prev = motor.getLeftTarget();
            motor.setLeftTarget(static_cast<int16_t>(cmd.value));
            hostWatchdog.feed(nowMs);
            if (motor.getLeftTarget() != prev) {
                Serial.printf("[CMD] Left target RPM: %d\n", motor.getLeftTarget());
            }
            break;
        }
        case SerialCommand::CommandType::SetB: {
            const int16_t prev = motor.getRightTarget();
            motor.setRightTarget(static_cast<int16_t>(cmd.value));
            hostWatchdog.feed(nowMs);
            if (motor.getRightTarget() != prev) {
                Serial.printf("[CMD] Right target RPM: %d\n", motor.getRightTarget());
            }
            break;
        }
        case SerialCommand::CommandType::Stop:
            motor.emergencyStop();
            manipulator.emergencyStop();
            hostWatchdog.disarm();
            Serial.println("[CMD] STOP executed");
            break;
        case SerialCommand::CommandType::Home:
            manipulator.home();
            hostWatchdog.feed(nowMs);
            Serial.println("[CMD] HOME initiated");
            break;
        case SerialCommand::CommandType::SetMast:
            manipulator.setMastDeg(static_cast<int16_t>(cmd.value));
            hostWatchdog.feed(nowMs);
            Serial.printf("[CMD] Mast target deg: %d\n", manipulator.getMastTargetDeg());
            break;
        case SerialCommand::CommandType::SetLift:
            manipulator.setLiftMm(static_cast<int16_t>(cmd.value));
            hostWatchdog.feed(nowMs);
            Serial.printf("[CMD] Lift target mm: %d\n", manipulator.getLiftTargetMm());
            break;
        case SerialCommand::CommandType::SetSlide:
            manipulator.setSlideMm(static_cast<int16_t>(cmd.value));
            hostWatchdog.feed(nowMs);
            Serial.printf("[CMD] Slide target mm: %d\n", manipulator.getSlideTargetMm());
            break;
        case SerialCommand::CommandType::Vacuum:
            manipulator.setVacuum(cmd.value != 0);
            hostWatchdog.feed(nowMs);
            Serial.printf("[CMD] Vacuum: %s\n", manipulator.isVacuumOn() ? "ON" : "OFF");
            break;
        case SerialCommand::CommandType::None:
        default:
            break;
    }
}

}  // namespace

void setup() {
    Serial.begin(grab_fw::SERIAL_BAUD_RATE);
    delay(500);

    pinMode(grab_fw::PIN_LED, OUTPUT);
    digitalWrite(grab_fw::PIN_LED, LOW);

    Serial.println();
    Serial.println("==================================================");
    Serial.println("   GRAB: Goods Retrieval Autonomous Bot (ESP32)   ");
    Serial.println("   ROS 2 grab_hardware Bridge + Manipulator Ctrl  ");
    Serial.println("==================================================");
    Serial.println("[INIT] Firmware initialized.");

    motor.begin();
    manipulator.begin();
    serialCmd.begin();

    const uint32_t now = millis();
    lastHeartbeatMs = now;
    lastEncoderMs = now;
    lastPidMs = now;
    hostWatchdog.disarm();
}

void loop() {
    const uint32_t now = millis();

    for (uint8_t i = 0; i < kMaxCommandsPerLoop && serialCmd.process(); ++i) {
        dispatchCommand(serialCmd.getCommand(), now);
    }

    if (hostWatchdog.checkTimeout(now)) {
        motor.emergencyStop();
        manipulator.emergencyStop();
        Serial.println("[WATCHDOG] No host command for 500 ms - drive & manipulator stopped");
    }

    if (now - lastPidMs >= grab_fw::PID_UPDATE_MS) {
        const float dtSec = static_cast<float>(now - lastPidMs) / 1000.0f;
        lastPidMs = now;
        motor.updateControl(dtSec);
    }

    if (now - lastEncoderMs >= grab_fw::ENCODER_TELEMETRY_MS) {
        lastEncoderMs = now;
        int16_t lRpm = 0;
        int16_t rRpm = 0;
        motor.getFeedback(lRpm, rRpm);
        Serial.printf("[Encoder] L:%d RPM  R:%d RPM\n", lRpm, rRpm);
        Serial.printf("[Manip] M:%d L:%d S:%d V:%d\n",
                      manipulator.getMastCurrentDeg(),
                      manipulator.getLiftCurrentMm(),
                      manipulator.getSlideCurrentMm(),
                      manipulator.isVacuumOn() ? 1 : 0);
    }

    manipulator.update();

    if (now - lastHeartbeatMs >= grab_fw::HEARTBEAT_INTERVAL_MS) {
        lastHeartbeatMs = now;
        ledState = !ledState;
        digitalWrite(grab_fw::PIN_LED, ledState ? HIGH : LOW);
    }
}
