#include "pid.h"

#include <cmath>

namespace {

inline float clampFloat(float value, float minVal, float maxVal) {
    if (value < minVal) {
        return minVal;
    }
    if (value > maxVal) {
        return maxVal;
    }
    return value;
}

}  // namespace

PID::PID(float kp, float ki, float kd, float kff)
    : _kp(kp),
      _ki(ki),
      _kd(kd),
      _kff(kff),
      _setpoint(0.0f),
      _integral(0.0f),
      _prevError(0.0f) {}

void PID::setSetpoint(float sp) {
    if (!std::isfinite(sp)) {
        sp = 0.0f;
    }

    // Preserve integral across identical keepalive setpoints (e.g., 250 ms keepalives).
    if (std::fabs(sp - _setpoint) < 1e-4f) {
        return;
    }

    if (sp == 0.0f || std::fabs(sp) < 1e-6f) {
        _setpoint = 0.0f;
        _integral = 0.0f;
        _prevError = 0.0f;
        return;
    }

    // Clear accumulated integral on direction reversal so old momentum does not fight braking.
    if ((_setpoint > 0.0f && sp < 0.0f) || (_setpoint < 0.0f && sp > 0.0f)) {
        _integral = 0.0f;
    }

    _setpoint = sp;
}

float PID::compute(float measurement, float dt_sec) {
    if (!std::isfinite(measurement) || !std::isfinite(dt_sec) || dt_sec <= 0.0f) {
        return 0.0f;
    }

    const float error = _setpoint - measurement;
    _integral = clampFloat(_integral + error * dt_sec, -kIntegralLimit, kIntegralLimit);

    const float derivative = (error - _prevError) / dt_sec;
    _prevError = error;

    const float output =
        (_kff * _setpoint) + (_kp * error) + (_ki * _integral) + (_kd * derivative);
    return clampFloat(output, -kOutputLimit, kOutputLimit);
}

void PID::reset() {
    _setpoint = 0.0f;
    _integral = 0.0f;
    _prevError = 0.0f;
}
