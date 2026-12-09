#include "manipulator_control.h"

#include <Arduino.h>
#include <cmath>

#include "config.h"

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
      _slide(grab_fw::SLIDE_MIN_MM,
             grab_fw::SLIDE_MAX_MM,
             grab_fw::SLIDE_MM_PER_SEC,
             grab_fw::SLIDE_POS_TOLERANCE_MM,
             grab_fw::SLIDE_RELAY_DEADTIME_MS,
             grab_fw::SLIDE_RELAY_ACTIVE_LOW),
      _vacuumOn(false) {}

void ManipulatorControl::begin() {
    _initAxis(_mast);
    _initAxis(_lift);

    // Pre-drive OFF state before pinMode(OUTPUT) so active-low relays never glitch ON at boot.
    constexpr uint8_t kRelayOff = grab_fw::SLIDE_RELAY_ACTIVE_LOW ? HIGH : LOW;
    digitalWrite(grab_fw::PIN_SLIDE_RELAY_EXTEND, kRelayOff);
    digitalWrite(grab_fw::PIN_SLIDE_RELAY_RETRACT, kRelayOff);
    pinMode(grab_fw::PIN_SLIDE_RELAY_EXTEND, OUTPUT);
    pinMode(grab_fw::PIN_SLIDE_RELAY_RETRACT, OUTPUT);
    _slide.reset(millis(), static_cast<float>(grab_fw::SLIDE_MIN_MM));
    _applySlideRelays(_slide.outputs());

    pinMode(grab_fw::PIN_VACUUM_MOSFET, OUTPUT);
    setVacuum(false);

    Serial.println("[Manipulator] Mast/Lift TB6600, Slide 25GA-370 relays, and Vacuum MOSFET initialized.");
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
    _slide.setTargetMm(mm);
    _applySlideRelays(_slide.update(millis()));
}

void ManipulatorControl::setVacuum(bool enable) {
    _vacuumOn = enable;
    digitalWrite(grab_fw::PIN_VACUUM_MOSFET, enable ? HIGH : LOW);
}

void ManipulatorControl::emergencyStop() {
    _stopAxis(_mast);
    _stopAxis(_lift);
    _slide.emergencyStop(millis());
    _applySlideRelays(_slide.outputs());
    setVacuum(false);
}

void ManipulatorControl::update() {
    const uint32_t nowUs = micros();
    _updateAxis(_mast, nowUs);
    _updateAxis(_lift, nowUs);
    _applySlideRelays(_slide.update(millis()));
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

void ManipulatorControl::_applySlideRelays(const grab_fw::SlideRelayOutputs& out) {
    digitalWrite(grab_fw::PIN_SLIDE_RELAY_EXTEND, out.extendPinHigh ? HIGH : LOW);
    digitalWrite(grab_fw::PIN_SLIDE_RELAY_RETRACT, out.retractPinHigh ? HIGH : LOW);
}
