#pragma once

#include <cstdint>

namespace grab_fw {

class HostWatchdog {
public:
    explicit HostWatchdog(uint32_t timeoutMs) : _timeoutMs(timeoutMs) {}

    void feed(uint32_t nowMs) {
        _lastCmdMs = nowMs;
        _armed = true;
    }

    void disarm() { _armed = false; }

    bool isArmed() const { return _armed; }

    bool checkTimeout(uint32_t nowMs) {
        if (_armed && (nowMs - _lastCmdMs >= _timeoutMs)) {
            _armed = false;
            return true;
        }
        return false;
    }

private:
    uint32_t _timeoutMs;
    uint32_t _lastCmdMs = 0;
    bool _armed = false;
};

}  // namespace grab_fw
