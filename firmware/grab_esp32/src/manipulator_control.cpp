#include "manipulator_control.h"

#include <Arduino.h>
#include <cmath>

#include "config.h"
#include "ledc_compat.h"

ManipulatorControl::ManipulatorControl()
    : _mast{
          grab_fw::PIN_MAST_STEP,
          grab_fw::PIN_MAST_DIR,
          grab_fw::MAST_STEPS_PER_DEG,
          grab_fw::MAST_MIN_DEG,
          grab_fw::MAST_MAX_DEG,
          grab_fw::MAST_STEP_INTERVAL_US,
          0,
          0,
          0,
          0U,
          0,
          false,
      },
      _lift{
          grab_fw::PIN_LIFT_STEP,
          grab_fw::PIN_LIFT_DIR,
          grab_fw::LIFT_STEPS_PER_MM,
          grab_fw::LIFT_MIN_MM,
          grab_fw::LIFT_MAX_MM,
          grab_fw::LIFT_STEP_INTERVAL_US,
          0,
          0,
          0,
          0U,
          0,
          false,
      },
      _slideTargetMm(0),
      _vacuumOn(false) {}

void ManipulatorControl::begin() {
    _initAxis(_mast);
    _initAxis(_lift);

    grab_fw::ledcSetupPin(grab_fw::PIN_SLIDE_SERVO_L, grab_fw::LEDC_CH_SLIDE_L,
                          grab_fw::SERVO_PWM_FREQ_HZ, grab_fw::SERVO_PWM_RES_BITS);
    grab_fw::ledcSetupPin(grab_fw::PIN_SLIDE_SERVO_R, grab_fw::LEDC_CH_SLIDE_R,
                          grab_fw::SERVO_PWM_FREQ_HZ, grab_fw::SERVO_PWM_RES_BITS);

    pinMode(grab_fw::PIN_VACUUM_MOSFET, OUTPUT);
    setVacuum(false);
    setSlideMm(grab_fw::SLIDE_MIN_MM);

    Serial.println("[Manipulator] Mast/Lift TB6600, Slide servos, and Vacuum MOSFET initialized.");
}

void ManipulatorControl::home() {
    setMastDeg(0);
    setLiftMm(0);
    setSlideMm(grab_fw::SLIDE_MIN_MM);
    setVacuum(false);
}

void ManipulatorControl::setMastDeg(int16_t deg) {
    _setAxisTarget(_mast, deg);
}

void ManipulatorControl::setLiftMm(int16_t mm) {
    _setAxisTarget(_lift, mm);
}

void ManipulatorControl::setSlideMm(int16_t mm) {
    const int16_t clamped = _clampInt16(mm, grab_fw::SLIDE_MIN_MM, grab_fw::SLIDE_MAX_MM);
    _slideTargetMm = clamped;

    const float spanMm = static_cast<float>(grab_fw::SLIDE_MAX_MM - grab_fw::SLIDE_MIN_MM);
    const float ratio = (spanMm > 0.0f)
                            ? (static_cast<float>(clamped - grab_fw::SLIDE_MIN_MM) / spanMm)
                            : 0.0f;
    const float spanUs = static_cast<float>(grab_fw::SERVO_MAX_US - grab_fw::SERVO_MIN_US);
    const uint32_t pulseL =
        grab_fw::SERVO_MIN_US + static_cast<uint32_t>(lroundf(ratio * spanUs));
    const uint32_t pulseR =
        grab_fw::SLIDE_SERVO_R_INVERTED
            ? (grab_fw::SERVO_MAX_US - (pulseL - grab_fw::SERVO_MIN_US))
            : pulseL;

    _writeServoUs(grab_fw::PIN_SLIDE_SERVO_L, grab_fw::LEDC_CH_SLIDE_L, pulseL);
    _writeServoUs(grab_fw::PIN_SLIDE_SERVO_R, grab_fw::LEDC_CH_SLIDE_R, pulseR);
}

void ManipulatorControl::setVacuum(bool enable) {
    _vacuumOn = enable;
    digitalWrite(grab_fw::PIN_VACUUM_MOSFET, enable ? HIGH : LOW);
}

void ManipulatorControl::emergencyStop() {
    _stopAxis(_mast);
    _stopAxis(_lift);
    setVacuum(false);
}

void ManipulatorControl::update() {
    const uint32_t nowUs = micros();
    _updateAxis(_mast, nowUs);
    _updateAxis(_lift, nowUs);
}

int16_t ManipulatorControl::getMastCurrentDeg() const {
    return _stepsToUnit(_mast);
}

int16_t ManipulatorControl::getLiftCurrentMm() const {
    return _stepsToUnit(_lift);
}

int16_t ManipulatorControl::_clampInt16(int16_t val, int16_t minVal, int16_t maxVal) {
    if (val < minVal) {
        return minVal;
    }
    if (val > maxVal) {
        return maxVal;
    }
    return val;
}

void ManipulatorControl::_initAxis(StepperAxis& axis) {
    pinMode(axis.stepPin, OUTPUT);
    pinMode(axis.dirPin, OUTPUT);
    digitalWrite(axis.stepPin, LOW);
    digitalWrite(axis.dirPin, LOW);
    axis.targetUnit = 0;
    axis.currentSteps = 0;
    axis.targetSteps = 0;
    axis.lastEdgeUs = micros();
    axis.currentDir = 0;
    axis.pulseHigh = false;
}

void ManipulatorControl::_setAxisTarget(StepperAxis& axis, int16_t unitVal) {
    const int16_t clamped = _clampInt16(unitVal, axis.minUnit, axis.maxUnit);
    axis.targetUnit = clamped;
    axis.targetSteps = static_cast<int32_t>(lroundf(static_cast<float>(clamped) * axis.stepsPerUnit));
}

void ManipulatorControl::_updateAxis(StepperAxis& axis, uint32_t nowUs) {
    if (axis.pulseHigh) {
        if ((nowUs - axis.lastEdgeUs) >= grab_fw::STEP_PULSE_WIDTH_US) {
            digitalWrite(axis.stepPin, LOW);
            axis.pulseHigh = false;
            axis.currentSteps += axis.currentDir;
            axis.lastEdgeUs = nowUs;
        }
        return;
    }

    if (axis.currentSteps == axis.targetSteps) {
        return;
    }

    if ((nowUs - axis.lastEdgeUs) < axis.stepIntervalUs) {
        return;
    }

    const int8_t desiredDir = (axis.targetSteps > axis.currentSteps) ? 1 : -1;
    if (desiredDir != axis.currentDir) {
        digitalWrite(axis.dirPin, (desiredDir > 0) ? HIGH : LOW);
        axis.currentDir = desiredDir;
        // Enforce non-blocking DIR-to-STEP setup time (>= stepIntervalUs) before first pulse.
        axis.lastEdgeUs = nowUs;
        return;
    }

    digitalWrite(axis.stepPin, HIGH);
    axis.pulseHigh = true;
    axis.lastEdgeUs = nowUs;
}

void ManipulatorControl::_stopAxis(StepperAxis& axis) {
    digitalWrite(axis.stepPin, LOW);
    axis.pulseHigh = false;
    axis.targetSteps = axis.currentSteps;
    if (axis.stepsPerUnit > 0.0f) {
        axis.targetUnit = _stepsToUnit(axis);
    }
}

int16_t ManipulatorControl::_stepsToUnit(const StepperAxis& axis) {
    if (axis.stepsPerUnit <= 0.0f) {
        return 0;
    }
    return static_cast<int16_t>(
        lroundf(static_cast<float>(axis.currentSteps) / axis.stepsPerUnit));
}

void ManipulatorControl::_writeServoUs(uint8_t pin, uint8_t channel, uint32_t pulseUs) {
    constexpr uint32_t kPeriodUs = 1000000UL / grab_fw::SERVO_PWM_FREQ_HZ;
    constexpr uint32_t kMaxDuty = (1UL << grab_fw::SERVO_PWM_RES_BITS) - 1UL;
    uint32_t duty = static_cast<uint32_t>(
        lroundf((static_cast<float>(pulseUs) * static_cast<float>(kMaxDuty + 1UL)) /
                static_cast<float>(kPeriodUs)));
    if (duty > kMaxDuty) {
        duty = kMaxDuty;
    }
    grab_fw::ledcWriteDuty(pin, channel, duty);
}
