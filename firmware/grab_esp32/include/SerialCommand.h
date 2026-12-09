#pragma once

#include <cstddef>
#include <cstdint>

/**
 * Non-blocking ASCII serial command parser for GRAB ESP32 firmware.
 * Pure C++ parsing entry point (parseCommandLine) compiles without Arduino.h
 * for host unit testing.
 */
class SerialCommand {
public:
    enum class CommandType {
        None,
        SetA,
        SetB,
        Stop,
        Home,
        SetMast,
        SetLift,
        SetSlide,
        Vacuum
    };

    struct Command {
        CommandType type = CommandType::None;
        int32_t value = 0;
    };

    SerialCommand();

    static bool parseCommandLine(const char* line, Command& out);
    static bool validateCommandRange(
        const Command& cmd,
        int32_t* minValOut = nullptr,
        int32_t* maxValOut = nullptr);

#ifdef ARDUINO
    void begin();
    bool process();
    Command getCommand() const { return _cmd; }
    uint32_t timeSinceLastCommand() const;
#endif

private:
#ifdef ARDUINO
    static constexpr size_t kLineBufferSize = 96;
    char _lineBuf[kLineBufferSize]{};
    size_t _lineLen = 0;
    bool _overflow = false;
    uint32_t _lastCommandTime = 0;
    Command _cmd{};
#endif
};

inline bool parseCommandLine(const char* line, SerialCommand::Command& out) {
    return SerialCommand::parseCommandLine(line, out);
}
