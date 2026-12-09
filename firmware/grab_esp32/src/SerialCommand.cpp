#include "SerialCommand.h"
#include "config.h"

#include <cctype>
#include <climits>
#include <cstring>

#ifdef ARDUINO
#include <Arduino.h>
#endif

namespace {

struct TokenSpan {
    const char* ptr = nullptr;
    size_t len = 0;
};

inline bool isAsciiSpace(char c) {
    return std::isspace(static_cast<unsigned char>(c)) != 0;
}

bool tokenEqualsIgnoreCase(const TokenSpan& tok, const char* expected) {
    const size_t expectedLen = std::strlen(expected);
    if (tok.len != expectedLen) {
        return false;
    }
    for (size_t i = 0; i < expectedLen; ++i) {
        const char a = static_cast<char>(std::toupper(static_cast<unsigned char>(tok.ptr[i])));
        const char b = static_cast<char>(std::toupper(static_cast<unsigned char>(expected[i])));
        if (a != b) {
            return false;
        }
    }
    return true;
}

bool parseSignedInt32Token(const TokenSpan& tok, int32_t& out) {
    if (tok.ptr == nullptr || tok.len == 0) {
        return false;
    }

    size_t idx = 0;
    bool negative = false;
    if (tok.ptr[idx] == '-') {
        negative = true;
        ++idx;
    } else if (tok.ptr[idx] == '+') {
        ++idx;
    }

    if (idx >= tok.len) {
        return false;
    }

    int64_t acc = 0;
    for (; idx < tok.len; ++idx) {
        const char ch = tok.ptr[idx];
        if (ch < '0' || ch > '9') {
            return false;
        }
        acc = (acc * 10) + static_cast<int64_t>(ch - '0');
        const int64_t signedVal = negative ? -acc : acc;
        if (signedVal < INT32_MIN || signedVal > INT32_MAX) {
            return false;
        }
    }

    out = static_cast<int32_t>(negative ? -acc : acc);
    return true;
}

}  // namespace

SerialCommand::SerialCommand() = default;

bool SerialCommand::parseCommandLine(const char* line, Command& out) {
    if (line == nullptr) {
        return false;
    }

    TokenSpan tokens[4];
    size_t tokenCount = 0;
    const char* p = line;

    while (*p != '\0') {
        while (*p != '\0' && isAsciiSpace(*p)) {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        if (tokenCount >= 4) {
            return false;
        }
        const char* start = p;
        while (*p != '\0' && !isAsciiSpace(*p)) {
            ++p;
        }
        tokens[tokenCount].ptr = start;
        tokens[tokenCount].len = static_cast<size_t>(p - start);
        ++tokenCount;
    }

    if (tokenCount == 1) {
        if (tokenEqualsIgnoreCase(tokens[0], "STOP")) {
            out = {CommandType::Stop, 0};
            return true;
        }
        if (tokenEqualsIgnoreCase(tokens[0], "HOME")) {
            out = {CommandType::Home, 0};
            return true;
        }
        return false;
    }

    if (tokenCount == 2) {
        if (tokenEqualsIgnoreCase(tokens[0], "VAC")) {
            int32_t val = 0;
            if (!parseSignedInt32Token(tokens[1], val) || (val != 0 && val != 1)) {
                return false;
            }
            out = {CommandType::Vacuum, val};
            return true;
        }
        return false;
    }

    if (tokenCount == 3 && tokenEqualsIgnoreCase(tokens[0], "SET")) {
        int32_t val = 0;
        if (!parseSignedInt32Token(tokens[2], val)) {
            return false;
        }

        if (tokenEqualsIgnoreCase(tokens[1], "A")) {
            out = {CommandType::SetA, val};
            return true;
        }
        if (tokenEqualsIgnoreCase(tokens[1], "B")) {
            out = {CommandType::SetB, val};
            return true;
        }
        if (tokenEqualsIgnoreCase(tokens[1], "MAST")) {
            out = {CommandType::SetMast, val};
            return true;
        }
        if (tokenEqualsIgnoreCase(tokens[1], "LIFT")) {
            out = {CommandType::SetLift, val};
            return true;
        }
        if (tokenEqualsIgnoreCase(tokens[1], "SLIDE")) {
            out = {CommandType::SetSlide, val};
            return true;
        }
        return false;
    }

    return false;
}

bool SerialCommand::validateCommandRange(
    const Command& cmd,
    int32_t* minValOut,
    int32_t* maxValOut) {
    int32_t minVal = 0;
    int32_t maxVal = 0;

    switch (cmd.type) {
        case CommandType::SetA:
        case CommandType::SetB:
            minVal = -static_cast<int32_t>(grab_fw::MAX_WHEEL_RPM);
            maxVal = static_cast<int32_t>(grab_fw::MAX_WHEEL_RPM);
            break;
        case CommandType::SetMast:
            minVal = static_cast<int32_t>(grab_fw::MAST_MIN_DEG);
            maxVal = static_cast<int32_t>(grab_fw::MAST_MAX_DEG);
            break;
        case CommandType::SetLift:
            minVal = static_cast<int32_t>(grab_fw::LIFT_MIN_MM);
            maxVal = static_cast<int32_t>(grab_fw::LIFT_MAX_MM);
            break;
        case CommandType::SetSlide:
            minVal = static_cast<int32_t>(grab_fw::SLIDE_MIN_MM);
            maxVal = static_cast<int32_t>(grab_fw::SLIDE_MAX_MM);
            break;
        case CommandType::Vacuum:
            minVal = 0;
            maxVal = 1;
            break;
        case CommandType::Stop:
        case CommandType::Home:
        case CommandType::None:
        default:
            if (minValOut != nullptr) {
                *minValOut = 0;
            }
            if (maxValOut != nullptr) {
                *maxValOut = 0;
            }
            return true;
    }

    if (minValOut != nullptr) {
        *minValOut = minVal;
    }
    if (maxValOut != nullptr) {
        *maxValOut = maxVal;
    }
    return cmd.value >= minVal && cmd.value <= maxVal;
}

#ifdef ARDUINO

void SerialCommand::begin() {
    _lineLen = 0;
    _overflow = false;
    _lastCommandTime = millis();
    _cmd = Command{};
}

bool SerialCommand::process() {
    while (Serial.available() > 0) {
        const int raw = Serial.read();
        if (raw < 0) {
            break;
        }
        const char c = static_cast<char>(raw);
        if (c == '\r') {
            continue;
        }
        if (c == '\n') {
            if (_overflow) {
                _overflow = false;
                _lineLen = 0;
                continue;
            }
            _lineBuf[_lineLen] = '\0';
            _lineLen = 0;
            Command parsed;
            if (parseCommandLine(_lineBuf, parsed)) {
                _cmd = parsed;
                _lastCommandTime = millis();
                return true;
            }
            continue;
        }

        if (_overflow) {
            continue;
        }
        if (_lineLen + 1 < kLineBufferSize) {
            _lineBuf[_lineLen++] = c;
        } else {
            _overflow = true;
            _lineLen = 0;
        }
    }
    return false;
}

uint32_t SerialCommand::timeSinceLastCommand() const {
    return millis() - _lastCommandTime;
}

#endif  // ARDUINO
