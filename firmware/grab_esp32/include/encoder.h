#pragma once

#include <Arduino.h>
#include <cstdint>

#include "config.h"

/**
 * 4x quadrature encoder driver for ESP32 using gray-code phase state decoding.
 * Supports input-only pins (>= 34) without internal pull-ups and output-shaft
 * CPR (e.g. Robokits RMCS-3013 = 9360 counts/rev).
 */
class Encoder {
public:
    Encoder()
        : _pinA(0),
          _pinB(0),
          _cprOutput(grab_fw::ENCODER_CPR_OUTPUT),
          _invert(false),
          _prevPhase(0),
          _count(0),
          _prevCount(0),
          _lastMs(0),
          _rpm(0),
          _rpmFloat(0.0f) {}

    void begin(uint8_t pinA, uint8_t pinB, uint32_t cprOutput, bool invert = false);
    void update();

    int16_t getRPM() const { return _rpm; }
    float getRpmFloat() const { return _rpmFloat; }
    int32_t getCount() const;
    void reset();

    static void IRAM_ATTR isrA(void* arg);
    static void IRAM_ATTR isrB(void* arg);

private:
    void IRAM_ATTR handleIsr();

    uint8_t _pinA;
    uint8_t _pinB;
    uint32_t _cprOutput;
    bool _invert;
    volatile uint8_t _prevPhase;
    volatile int32_t _count;
    int32_t _prevCount;
    uint32_t _lastMs;
    int16_t _rpm;
    float _rpmFloat;
};
