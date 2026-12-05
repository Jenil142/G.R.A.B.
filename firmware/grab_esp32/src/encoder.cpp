#include "encoder.h"

#include <cmath>

void Encoder::begin(uint8_t pinA, uint8_t pinB, uint32_t cprOutput, bool invert) {
    _pinA = pinA;
    _pinB = pinB;
    _cprOutput = (cprOutput > 0U) ? cprOutput : 1U;
    _invert = invert;

    // ESP32 GPIOs >= 34 are input-only and lack internal pull-up resistors.
    pinMode(_pinA, (_pinA >= 34) ? INPUT : INPUT_PULLUP);
    pinMode(_pinB, (_pinB >= 34) ? INPUT : INPUT_PULLUP);

    const uint8_t a = (digitalRead(_pinA) != 0) ? 1U : 0U;
    const uint8_t b = (digitalRead(_pinB) != 0) ? 1U : 0U;

    noInterrupts();
    _prevPhase = static_cast<uint8_t>((a << 1U) | (a ^ b));
    _count = 0;
    _prevCount = 0;
    _rpm = 0;
    _rpmFloat = 0.0f;
    _lastMs = millis();
    interrupts();

    attachInterruptArg(digitalPinToInterrupt(_pinA), Encoder::isrA, this, CHANGE);
    attachInterruptArg(digitalPinToInterrupt(_pinB), Encoder::isrB, this, CHANGE);
}

void IRAM_ATTR Encoder::isrA(void* arg) {
    static_cast<Encoder*>(arg)->handleIsr();
}

void IRAM_ATTR Encoder::isrB(void* arg) {
    static_cast<Encoder*>(arg)->handleIsr();
}

void IRAM_ATTR Encoder::handleIsr() {
    const uint8_t a = (digitalRead(_pinA) != 0) ? 1U : 0U;
    const uint8_t b = (digitalRead(_pinB) != 0) ? 1U : 0U;
    const uint8_t phase = static_cast<uint8_t>((a << 1U) | (a ^ b));
    const int8_t diff = static_cast<int8_t>(phase) - static_cast<int8_t>(_prevPhase);

    int32_t step = 0;
    if (diff == 1 || diff == -3) {
        step = 1;
    } else if (diff == -1 || diff == 3) {
        step = -1;
    }

    if (step != 0) {
        _count += _invert ? -step : step;
    }
    _prevPhase = phase;
}

void Encoder::update() {
    const uint32_t now = millis();
    const uint32_t dtMs = now - _lastMs;
    if (dtMs == 0U) {
        return;
    }

    noInterrupts();
    const int32_t currentCount = _count;
    interrupts();

    const int32_t delta =
        static_cast<int32_t>(static_cast<uint32_t>(currentCount) - static_cast<uint32_t>(_prevCount));
    const float revs = static_cast<float>(delta) / static_cast<float>(_cprOutput);
    _rpmFloat = revs * (60000.0f / static_cast<float>(dtMs));
    _rpm = static_cast<int16_t>(lroundf(_rpmFloat));

    _prevCount = currentCount;
    _lastMs = now;
}

int32_t Encoder::getCount() const {
    noInterrupts();
    const int32_t snapshot = _count;
    interrupts();
    return snapshot;
}

void Encoder::reset() {
    noInterrupts();
    _count = 0;
    _prevCount = 0;
    _rpm = 0;
    _rpmFloat = 0.0f;
    _lastMs = millis();
    interrupts();
}
