#pragma once

#include <Arduino.h>
#include <cstdint>

namespace grab_fw {

inline void ledcSetupPin(uint8_t pin, uint8_t channel, uint32_t freqHz, uint8_t resBits) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
    ledcAttachChannel(pin, freqHz, resBits, channel);
#else
    (void)ledcSetup(channel, freqHz, resBits);
    ledcAttachPin(pin, channel);
#endif
}

inline void ledcWriteDuty(uint8_t pin, uint8_t channel, uint32_t duty) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
    (void)channel;
    ledcWrite(pin, duty);
#else
    (void)pin;
    ledcWrite(channel, duty);
#endif
}

}  // namespace grab_fw
