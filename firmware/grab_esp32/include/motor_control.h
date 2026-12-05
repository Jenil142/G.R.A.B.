#pragma once

#include <cstdint>

#include "encoder.h"
#include "pid.h"

/**
 * Dual-wheel closed-loop controller for BTS7960 H-bridges + RMCS-3013 encoders.
 * Maintains independent left/right velocity targets and drives true dual-PWM
 * (RPWM / LPWM) per wheel.
 */
class MotorControl {
public:
    MotorControl();

    void begin();
    void setLeftTarget(int16_t rpm);
    void setRightTarget(int16_t rpm);
    void emergencyStop();
    void updateControl(float dt_sec);

    void getFeedback(int16_t& leftRpm, int16_t& rightRpm) const;
    int16_t getLeftRpm() const { return _encLeft.getRPM(); }
    int16_t getRightRpm() const { return _encRight.getRPM(); }
    int16_t getLeftTarget() const { return _leftTargetRpm; }
    int16_t getRightTarget() const { return _rightTargetRpm; }

private:
    static int16_t _clampRpm(int16_t rpm);
    static void _applyMotorPwm(uint8_t pinRpwm, uint8_t chRpwm,
                               uint8_t pinLpwm, uint8_t chLpwm,
                               float signedPwm);

    Encoder _encLeft;
    Encoder _encRight;
    PID _pidLeft;
    PID _pidRight;
    int16_t _leftTargetRpm;
    int16_t _rightTargetRpm;
};
