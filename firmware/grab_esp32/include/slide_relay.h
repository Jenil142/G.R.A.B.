#pragma once

#include <cmath>
#include <cstdint>

#include "config.h"

namespace grab_fw {

enum class SlideRelayState : uint8_t {
    Idle = 0,
    Extending,
    Retracting,
    DeadTime,
};

struct SlideRelayOutputs {
    bool extendOn = false;
    bool retractOn = false;
    bool extendPinHigh = SLIDE_RELAY_ACTIVE_LOW;
    bool retractPinHigh = SLIDE_RELAY_ACTIVE_LOW;
};

/**
 * Pure, Arduino-independent SPDT 2-relay H-bridge state machine for the
 * 25GA-370 12V 60 RPM suction slide DC gear motor.
 *
 * Enforces:
 *  - Active-low (or active-high) relay pin polarity
 *  - Mutual exclusion: extend and retract relays are never energized together
 *  - Break-before-make dead-time when reversing motor direction
 *  - Open-loop timed position integration at configurable mm/s
 */
class SlideRelayController {
public:
    SlideRelayController(
        int16_t minMm = SLIDE_MIN_MM,
        int16_t maxMm = SLIDE_MAX_MM,
        float mmPerSec = SLIDE_MM_PER_SEC,
        float toleranceMm = SLIDE_POS_TOLERANCE_MM,
        uint32_t deadtimeMs = SLIDE_RELAY_DEADTIME_MS,
        bool activeLow = SLIDE_RELAY_ACTIVE_LOW)
        : _minMm(minMm),
          _maxMm(maxMm),
          _mmPerSec(mmPerSec > 0.0f ? mmPerSec : SLIDE_MM_PER_SEC),
          _toleranceMm(toleranceMm >= 0.0f ? toleranceMm : 0.0f),
          _deadtimeMs(deadtimeMs),
          _activeLow(activeLow),
          _targetMm(minMm),
          _currentMm(static_cast<float>(minMm)) {}

    void reset(uint32_t nowMs, float positionMm = 0.0f) {
        const float clamped = _clampFloat(positionMm);
        _currentMm = clamped;
        _targetMm = _clampInt16(static_cast<int16_t>(std::lround(clamped)));
        _state = SlideRelayState::Idle;
        _pendingDir = 0;
        _lastUpdateMs = nowMs;
        _deadtimeStartMs = nowMs;
        _initialized = true;
    }

    void setTargetMm(int16_t targetMm) {
        _targetMm = _clampInt16(targetMm);
    }

    void emergencyStop(uint32_t nowMs) {
        _state = SlideRelayState::Idle;
        _pendingDir = 0;
        _targetMm = _clampInt16(static_cast<int16_t>(std::lround(_currentMm)));
        _lastUpdateMs = nowMs;
        _deadtimeStartMs = nowMs;
        _initialized = true;
    }

    SlideRelayOutputs update(uint32_t nowMs) {
        if (!_initialized) {
            _lastUpdateMs = nowMs;
            _deadtimeStartMs = nowMs;
            _initialized = true;
        }

        const uint32_t dtMs = nowMs - _lastUpdateMs;
        _lastUpdateMs = nowMs;

        const float targetF = static_cast<float>(_targetMm);
        const float prevMm = _currentMm;
        const float deltaMm = _mmPerSec * (static_cast<float>(dtMs) / 1000.0f);

        if (_state == SlideRelayState::Extending) {
            _currentMm += deltaMm;
            if (prevMm <= targetF && _currentMm >= targetF) {
                _currentMm = targetF;
            }
            _currentMm = _clampFloat(_currentMm);
        } else if (_state == SlideRelayState::Retracting) {
            _currentMm -= deltaMm;
            if (prevMm >= targetF && _currentMm <= targetF) {
                _currentMm = targetF;
            }
            _currentMm = _clampFloat(_currentMm);
        }

        const float err = targetF - _currentMm;
        int8_t desiredDir = 0;
        if (std::fabs(err) > _toleranceMm) {
            desiredDir = (err > 0.0f) ? 1 : -1;
        }

        switch (_state) {
            case SlideRelayState::Idle:
                if (desiredDir > 0) {
                    _state = SlideRelayState::Extending;
                } else if (desiredDir < 0) {
                    _state = SlideRelayState::Retracting;
                }
                _pendingDir = 0;
                break;

            case SlideRelayState::Extending:
                if (desiredDir == 0) {
                    _state = SlideRelayState::Idle;
                    _pendingDir = 0;
                } else if (desiredDir < 0) {
                    _state = SlideRelayState::DeadTime;
                    _pendingDir = -1;
                    _deadtimeStartMs = nowMs;
                }
                break;

            case SlideRelayState::Retracting:
                if (desiredDir == 0) {
                    _state = SlideRelayState::Idle;
                    _pendingDir = 0;
                } else if (desiredDir > 0) {
                    _state = SlideRelayState::DeadTime;
                    _pendingDir = 1;
                    _deadtimeStartMs = nowMs;
                }
                break;

            case SlideRelayState::DeadTime:
                _pendingDir = desiredDir;
                if (desiredDir == 0) {
                    _state = SlideRelayState::Idle;
                } else if ((nowMs - _deadtimeStartMs) >= _deadtimeMs) {
                    _state = (desiredDir > 0) ? SlideRelayState::Extending
                                              : SlideRelayState::Retracting;
                    _pendingDir = 0;
                }
                break;
        }

        return outputs();
    }

    SlideRelayOutputs outputs() const {
        SlideRelayOutputs out;
        out.extendOn = (_state == SlideRelayState::Extending);
        out.retractOn = (_state == SlideRelayState::Retracting);
        if (out.extendOn && out.retractOn) {
            out.extendOn = false;
            out.retractOn = false;
        }
        out.extendPinHigh = _activeLow ? !out.extendOn : out.extendOn;
        out.retractPinHigh = _activeLow ? !out.retractOn : out.retractOn;
        return out;
    }

    SlideRelayState getState() const { return _state; }
    int16_t getTargetMm() const { return _targetMm; }
    int16_t getCurrentMm() const {
        return _clampInt16(static_cast<int16_t>(std::lround(_currentMm)));
    }
    float getCurrentMmFloat() const { return _currentMm; }

private:
    int16_t _clampInt16(int16_t val) const {
        if (val < _minMm) {
            return _minMm;
        }
        if (val > _maxMm) {
            return _maxMm;
        }
        return val;
    }

    float _clampFloat(float val) const {
        const float minF = static_cast<float>(_minMm);
        const float maxF = static_cast<float>(_maxMm);
        if (val < minF) {
            return minF;
        }
        if (val > maxF) {
            return maxF;
        }
        return val;
    }

    int16_t _minMm;
    int16_t _maxMm;
    float _mmPerSec;
    float _toleranceMm;
    uint32_t _deadtimeMs;
    bool _activeLow;

    SlideRelayState _state = SlideRelayState::Idle;
    int8_t _pendingDir = 0;
    int16_t _targetMm;
    float _currentMm;
    uint32_t _lastUpdateMs = 0U;
    uint32_t _deadtimeStartMs = 0U;
    bool _initialized = false;
};

}  // namespace grab_fw
