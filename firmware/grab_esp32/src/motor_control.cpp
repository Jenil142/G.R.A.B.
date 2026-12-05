#include "motor_control.h"

#include <Arduino.h>
#include <cmath>

#include "config.h"
#include "ledc_compat.h"

MotorControl::MotorControl()
    : _encLeft(),
      _encRight(),
      _pidLeft(grab_fw::DRIVE_PID_KP, grab_fw::DRIVE_PID_KI, grab_fw::DRIVE_PID_KD,
               grab_fw::DRIVE_PID_KFF),
      _pidRight(grab_fw::DRIVE_PID_KP, grab_fw::DRIVE_PID_KI, grab_fw::DRIVE_PID_KD,
                grab_fw::DRIVE_PID_KFF),
      _leftTargetRpm(0),
      _rightTargetRpm(0) {}

void MotorControl::begin() {
    grab_fw::ledcSetupPin(grab_fw::PIN_LEFT_RPWM, grab_fw::LEDC_CH_LEFT_RPWM,
                          grab_fw::PWM_FREQ_HZ, grab_fw::PWM_RES_BITS);
    grab_fw::ledcSetupPin(grab_fw::PIN_LEFT_LPWM, grab_fw::LEDC_CH_LEFT_LPWM,
                          grab_fw::PWM_FREQ_HZ, grab_fw::PWM_RES_BITS);
    grab_fw::ledcSetupPin(grab_fw::PIN_RIGHT_RPWM, grab_fw::LEDC_CH_RIGHT_RPWM,
                          grab_fw::PWM_FREQ_HZ, grab_fw::PWM_RES_BITS);
    grab_fw::ledcSetupPin(grab_fw::PIN_RIGHT_LPWM, grab_fw::LEDC_CH_RIGHT_LPWM,
                          grab_fw::PWM_FREQ_HZ, grab_fw::PWM_RES_BITS);

    _encLeft.begin(grab_fw::ENC_LEFT_A, grab_fw::ENC_LEFT_B, grab_fw::ENCODER_CPR_OUTPUT);
    _encRight.begin(grab_fw::ENC_RIGHT_A, grab_fw::ENC_RIGHT_B, grab_fw::ENCODER_CPR_OUTPUT);

    emergencyStop();
    Serial.println("[MotorControl] BTS7960 dual-PWM + RMCS-3013 PID initialized.");
}

void MotorControl::setLeftTarget(int16_t rpm) {
    _leftTargetRpm = _clampRpm(rpm);
    _pidLeft.setSetpoint(static_cast<float>(_leftTargetRpm));
}

void MotorControl::setRightTarget(int16_t rpm) {
    _rightTargetRpm = _clampRpm(rpm);
    _pidRight.setSetpoint(static_cast<float>(_rightTargetRpm));
}

void MotorControl::emergencyStop() {
    _applyMotorPwm(grab_fw::PIN_LEFT_RPWM, grab_fw::LEDC_CH_LEFT_RPWM,
                   grab_fw::PIN_LEFT_LPWM, grab_fw::LEDC_CH_LEFT_LPWM, 0.0f);
    _applyMotorPwm(grab_fw::PIN_RIGHT_RPWM, grab_fw::LEDC_CH_RIGHT_RPWM,
                   grab_fw::PIN_RIGHT_LPWM, grab_fw::LEDC_CH_RIGHT_LPWM, 0.0f);
    _leftTargetRpm = 0;
    _rightTargetRpm = 0;
    _pidLeft.reset();
    _pidRight.reset();
}

void MotorControl::updateControl(float dt_sec) {
    _encLeft.update();
    _encRight.update();

    const float actualL = _encLeft.getRpmFloat();
    const float actualR = _encRight.getRpmFloat();

    float pwmL = _pidLeft.compute(actualL, dt_sec);
    float pwmR = _pidRight.compute(actualR, dt_sec);

    if (_leftTargetRpm == 0 && std::fabs(actualL) < 1.0f) {
        pwmL = 0.0f;
    }
    if (_rightTargetRpm == 0 && std::fabs(actualR) < 1.0f) {
        pwmR = 0.0f;
    }

    _applyMotorPwm(grab_fw::PIN_LEFT_RPWM, grab_fw::LEDC_CH_LEFT_RPWM,
                   grab_fw::PIN_LEFT_LPWM, grab_fw::LEDC_CH_LEFT_LPWM, pwmL);
    _applyMotorPwm(grab_fw::PIN_RIGHT_RPWM, grab_fw::LEDC_CH_RIGHT_RPWM,
                   grab_fw::PIN_RIGHT_LPWM, grab_fw::LEDC_CH_RIGHT_LPWM, pwmR);
}

void MotorControl::getFeedback(int16_t& leftRpm, int16_t& rightRpm) const {
    leftRpm = _encLeft.getRPM();
    rightRpm = _encRight.getRPM();
}

int16_t MotorControl::_clampRpm(int16_t rpm) {
    if (rpm > grab_fw::MAX_WHEEL_RPM) {
        return grab_fw::MAX_WHEEL_RPM;
    }
    if (rpm < -grab_fw::MAX_WHEEL_RPM) {
        return -grab_fw::MAX_WHEEL_RPM;
    }
    return rpm;
}

void MotorControl::_applyMotorPwm(uint8_t pinRpwm, uint8_t chRpwm,
                                  uint8_t pinLpwm, uint8_t chLpwm,
                                  float signedPwm) {
    int32_t pwm = static_cast<int32_t>(lroundf(signedPwm));
    if (pwm > grab_fw::PWM_MAX_DUTY) {
        pwm = grab_fw::PWM_MAX_DUTY;
    } else if (pwm < -grab_fw::PWM_MAX_DUTY) {
        pwm = -grab_fw::PWM_MAX_DUTY;
    }

    // Always zero the inactive half-bridge channel before driving the active one.
    if (pwm > 0) {
        grab_fw::ledcWriteDuty(pinLpwm, chLpwm, 0U);
        grab_fw::ledcWriteDuty(pinRpwm, chRpwm, static_cast<uint32_t>(pwm));
    } else if (pwm < 0) {
        grab_fw::ledcWriteDuty(pinRpwm, chRpwm, 0U);
        grab_fw::ledcWriteDuty(pinLpwm, chLpwm, static_cast<uint32_t>(-pwm));
    } else {
        grab_fw::ledcWriteDuty(pinRpwm, chRpwm, 0U);
        grab_fw::ledcWriteDuty(pinLpwm, chLpwm, 0U);
    }
}
