#pragma once

/**
 * Signed PID + Feedforward velocity controller (pure C++, no Arduino dependency).
 * Output is clamped to [-255.0f, +255.0f] for dual-PWM H-bridge control.
 */
class PID {
public:
    static constexpr float kIntegralLimit = 180.0f;
    static constexpr float kOutputLimit = 255.0f;

    PID(float kp = 1.5f, float ki = 0.8f, float kd = 0.02f, float kff = 0.0f);

    void setSetpoint(float sp);
    float getSetpoint() const { return _setpoint; }
    float getIntegral() const { return _integral; }
    float getPrevError() const { return _prevError; }

    float compute(float measurement, float dt_sec);
    void reset();

private:
    float _kp;
    float _ki;
    float _kd;
    float _kff;
    float _setpoint;
    float _integral;
    float _prevError;
};
