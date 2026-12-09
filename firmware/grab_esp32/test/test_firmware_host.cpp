#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>

#include "SerialCommand.h"
#include "config.h"
#include "pid.h"
#include "slide_relay.h"
#include "watchdog.h"

namespace {

int gTestsRun = 0;

#define RUN_TEST(fn)                     \
    do {                                 \
        fn();                            \
        ++gTestsRun;                     \
        std::printf("[PASS] %s\n", #fn); \
    } while (false)

void testConfigConstantsAndPins() {
    assert(grab_fw::ENCODER_CPR_OUTPUT == 9360U);
    assert(grab_fw::MAX_WHEEL_RPM == 100);
    assert(grab_fw::WATCHDOG_TIMEOUT_MS == 500U);
    assert(grab_fw::PID_UPDATE_MS == 20U);
    assert(grab_fw::ENCODER_TELEMETRY_MS == 100U);
    assert(grab_fw::ENC_RIGHT_A >= 34U);
    assert(grab_fw::ENC_RIGHT_B >= 34U);

    const uint8_t usedPins[] = {
        grab_fw::PIN_LED,
        grab_fw::PIN_LEFT_RPWM,
        grab_fw::PIN_LEFT_LPWM,
        grab_fw::PIN_RIGHT_RPWM,
        grab_fw::PIN_RIGHT_LPWM,
        grab_fw::ENC_LEFT_A,
        grab_fw::ENC_LEFT_B,
        grab_fw::ENC_RIGHT_A,
        grab_fw::ENC_RIGHT_B,
        grab_fw::PIN_MAST_STEP,
        grab_fw::PIN_MAST_DIR,
        grab_fw::PIN_LIFT_STEP,
        grab_fw::PIN_LIFT_DIR,
        grab_fw::PIN_SLIDE_RELAY_EXTEND,
        grab_fw::PIN_SLIDE_RELAY_RETRACT,
        grab_fw::PIN_VACUUM_MOSFET,
    };
    std::set<uint8_t> pinSet;
    for (uint8_t p : usedPins) {
        assert(pinSet.insert(p).second && "Duplicate GPIO assignment in config.h");
    }

    const uint8_t usedChannels[] = {
        grab_fw::LEDC_CH_LEFT_RPWM,
        grab_fw::LEDC_CH_LEFT_LPWM,
        grab_fw::LEDC_CH_RIGHT_RPWM,
        grab_fw::LEDC_CH_RIGHT_LPWM,
    };
    std::set<uint8_t> chSet;
    for (uint8_t ch : usedChannels) {
        assert(chSet.insert(ch).second && "Duplicate LEDC channel assignment in config.h");
    }
}

void testPidForwardAndClamp() {
    PID pid(grab_fw::DRIVE_PID_KP, grab_fw::DRIVE_PID_KI, grab_fw::DRIVE_PID_KD,
            grab_fw::DRIVE_PID_KFF);
    pid.setSetpoint(50.0f);

    const float out = pid.compute(25.0f, 0.02f);
    assert(out > 0.0f);
    assert(out <= 255.0f);

    // Saturated forward demand must clamp at +255.0f
    pid.setSetpoint(100.0f);
    const float maxOut = pid.compute(-100.0f, 0.02f);
    assert(std::fabs(maxOut - 255.0f) < 1e-4f);
}

void testPidReverseNegativeRpm() {
    PID pid(grab_fw::DRIVE_PID_KP, grab_fw::DRIVE_PID_KI, grab_fw::DRIVE_PID_KD,
            grab_fw::DRIVE_PID_KFF);
    pid.setSetpoint(-50.0f);

    const float out = pid.compute(-20.0f, 0.02f);
    assert(out < 0.0f);
    assert(out >= -255.0f);

    // Saturated reverse demand must clamp at -255.0f
    pid.setSetpoint(-100.0f);
    const float minOut = pid.compute(100.0f, 0.02f);
    assert(std::fabs(minOut + 255.0f) < 1e-4f);
}

void testPidKeepalivePreservesIntegral() {
    PID pid(1.5f, 0.8f, 0.02f, grab_fw::DRIVE_PID_KFF);
    pid.setSetpoint(40.0f);

    for (int i = 0; i < 15; ++i) {
        (void)pid.compute(30.0f, 0.02f);
    }
    const float integralBefore = pid.getIntegral();
    assert(integralBefore > 2.5f);

    // Simulate 250 ms keepalive re-sending identical setpoint
    pid.setSetpoint(40.0f);
    assert(std::fabs(pid.getIntegral() - integralBefore) < 1e-6f);

    // Close-enough float value (< 1e-4f) also keeps integral intact
    pid.setSetpoint(40.00005f);
    assert(std::fabs(pid.getIntegral() - integralBefore) < 1e-6f);
}

void testPidAntiWindupClamp() {
    PID pid(1.5f, 0.8f, 0.02f, grab_fw::DRIVE_PID_KFF);
    pid.setSetpoint(100.0f);
    for (int i = 0; i < 1000; ++i) {
        const float out = pid.compute(0.0f, 0.02f);
        assert(out <= 255.0f && out >= -255.0f);
    }
    assert(std::fabs(pid.getIntegral() - PID::kIntegralLimit) < 1e-4f);

    // Reverse windup clamp
    pid.setSetpoint(-100.0f);
    assert(pid.getIntegral() == 0.0f);  // direction flip cleared positive windup
    for (int i = 0; i < 1000; ++i) {
        const float out = pid.compute(0.0f, 0.02f);
        assert(out <= 255.0f && out >= -255.0f);
    }
    assert(std::fabs(pid.getIntegral() + PID::kIntegralLimit) < 1e-4f);
}

void testPidZeroAndReset() {
    PID pid(1.5f, 0.8f, 0.02f, grab_fw::DRIVE_PID_KFF);
    pid.setSetpoint(60.0f);
    (void)pid.compute(10.0f, 0.02f);
    assert(pid.getIntegral() > 0.0f);
    assert(pid.getPrevError() > 0.0f);

    // Setting setpoint to 0 clears integral and prevError
    pid.setSetpoint(0.0f);
    assert(pid.getSetpoint() == 0.0f);
    assert(pid.getIntegral() == 0.0f);
    assert(pid.getPrevError() == 0.0f);
    assert(pid.compute(0.0f, 0.02f) == 0.0f);

    // reset() zeroes everything
    pid.setSetpoint(-40.0f);
    (void)pid.compute(0.0f, 0.02f);
    pid.reset();
    assert(pid.getSetpoint() == 0.0f);
    assert(pid.getIntegral() == 0.0f);
    assert(pid.getPrevError() == 0.0f);
    assert(pid.compute(0.0f, 0.02f) == 0.0f);

    // Invalid dt or NaN measurement returns 0 safely
    pid.setSetpoint(30.0f);
    assert(pid.compute(10.0f, 0.0f) == 0.0f);
    assert(pid.compute(10.0f, -0.02f) == 0.0f);
    assert(pid.compute(std::numeric_limits<float>::quiet_NaN(), 0.02f) == 0.0f);
}

void testParseAllValidCommands() {
    SerialCommand::Command cmd;

    assert(parseCommandLine("SET A 85", cmd));
    assert(cmd.type == SerialCommand::CommandType::SetA && cmd.value == 85);

    assert(parseCommandLine("SET A -100", cmd));
    assert(cmd.type == SerialCommand::CommandType::SetA && cmd.value == -100);

    assert(parseCommandLine("SET B 0", cmd));
    assert(cmd.type == SerialCommand::CommandType::SetB && cmd.value == 0);

    assert(parseCommandLine("SET B -60", cmd));
    assert(cmd.type == SerialCommand::CommandType::SetB && cmd.value == -60);

    assert(parseCommandLine("STOP", cmd));
    assert(cmd.type == SerialCommand::CommandType::Stop && cmd.value == 0);

    assert(parseCommandLine("HOME", cmd));
    assert(cmd.type == SerialCommand::CommandType::Home && cmd.value == 0);

    assert(parseCommandLine("SET MAST -90", cmd));
    assert(cmd.type == SerialCommand::CommandType::SetMast && cmd.value == -90);

    assert(parseCommandLine("SET LIFT 125", cmd));
    assert(cmd.type == SerialCommand::CommandType::SetLift && cmd.value == 125);

    assert(parseCommandLine("SET LIFT -172", cmd));
    assert(cmd.type == SerialCommand::CommandType::SetLift && cmd.value == -172);

    assert(parseCommandLine("SET SLIDE 145", cmd));
    assert(cmd.type == SerialCommand::CommandType::SetSlide && cmd.value == 145);

    assert(parseCommandLine("VAC 1", cmd));
    assert(cmd.type == SerialCommand::CommandType::Vacuum && cmd.value == 1);

    assert(parseCommandLine("VAC 0", cmd));
    assert(cmd.type == SerialCommand::CommandType::Vacuum && cmd.value == 0);
}

void testParseWhitespaceAndMixedCase() {
    SerialCommand::Command cmd;

    assert(parseCommandLine("  set   a   -45 \r\n", cmd));
    assert(cmd.type == SerialCommand::CommandType::SetA && cmd.value == -45);

    assert(parseCommandLine("\tsEt\tB\t+42  ", cmd));
    assert(cmd.type == SerialCommand::CommandType::SetB && cmd.value == 42);

    assert(parseCommandLine("  sToP \r", cmd));
    assert(cmd.type == SerialCommand::CommandType::Stop && cmd.value == 0);

    assert(parseCommandLine(" hOmE ", cmd));
    assert(cmd.type == SerialCommand::CommandType::Home && cmd.value == 0);

    assert(parseCommandLine("set  mAsT  +180", cmd));
    assert(cmd.type == SerialCommand::CommandType::SetMast && cmd.value == 180);

    assert(parseCommandLine("Set\tLift\t0", cmd));
    assert(cmd.type == SerialCommand::CommandType::SetLift && cmd.value == 0);

    assert(parseCommandLine("  SET   slide  165\n", cmd));
    assert(cmd.type == SerialCommand::CommandType::SetSlide && cmd.value == 165);

    assert(parseCommandLine("  vAc   1 ", cmd));
    assert(cmd.type == SerialCommand::CommandType::Vacuum && cmd.value == 1);
}

void testParseRejectsInvalidLines() {
    const SerialCommand::Command sentinel{SerialCommand::CommandType::SetA, 77};
    SerialCommand::Command cmd = sentinel;

    const char* invalidLines[] = {
        nullptr,
        "",
        "   \t\r\n",
        "UNKNOWN",
        "SET",
        "SET A",
        "SET B",
        "SET C 10",
        "SET A abc",
        "SET A 12abc",
        "SET A 12.5",
        "SET A +",
        "SET A -",
        "SET A 999999999999999",
        "SET MAST",
        "SET LIFT 10 extra",
        "SET SLIDE 20 30",
        "STOP now",
        "HOME 1",
        "VAC",
        "VAC 2",
        "VAC -1",
        "VAC true",
        "VAC 1 extra",
    };

    for (const char* line : invalidLines) {
        const bool ok = parseCommandLine(line, cmd);
        assert(!ok && "Invalid line should have been rejected");
        assert(cmd.type == sentinel.type && cmd.value == sentinel.value);
    }
}

void testCommandRangeValidationRejectsOverflow() {
    SerialCommand::Command cmd;
    int32_t minVal = 0;
    int32_t maxVal = 0;

    // Int16 wrap-around hazard: 40000 would narrow to -25536 if not validated in int32_t.
    assert(parseCommandLine("SET A 40000", cmd));
    assert(!SerialCommand::validateCommandRange(cmd, &minVal, &maxVal));
    assert(minVal == -grab_fw::MAX_WHEEL_RPM && maxVal == grab_fw::MAX_WHEEL_RPM);

    assert(parseCommandLine("SET B -40000", cmd));
    assert(!SerialCommand::validateCommandRange(cmd, &minVal, &maxVal));

    assert(parseCommandLine("SET A 100", cmd));
    assert(SerialCommand::validateCommandRange(cmd));
    assert(parseCommandLine("SET A -100", cmd));
    assert(SerialCommand::validateCommandRange(cmd));
    assert(parseCommandLine("SET A 101", cmd));
    assert(!SerialCommand::validateCommandRange(cmd));

    // Signed mast range [-360, 32767] and 92 cm lift range [-172, 597]
    assert(grab_fw::MAST_MIN_DEG == -360);
    assert(grab_fw::MAST_MAX_DEG == 32767);
    assert(grab_fw::LIFT_MAX_MM == 597);

    assert(parseCommandLine("SET MAST -27", cmd));
    assert(SerialCommand::validateCommandRange(cmd));
    assert(parseCommandLine("SET MAST -360", cmd));
    assert(SerialCommand::validateCommandRange(cmd));
    assert(parseCommandLine("SET MAST -361", cmd));
    assert(!SerialCommand::validateCommandRange(cmd));
    assert(parseCommandLine("SET MAST 40000", cmd));
    assert(!SerialCommand::validateCommandRange(cmd));

    assert(parseCommandLine("SET LIFT 597", cmd));
    assert(SerialCommand::validateCommandRange(cmd));
    assert(parseCommandLine("SET LIFT 598", cmd));
    assert(!SerialCommand::validateCommandRange(cmd));
    assert(parseCommandLine("SET LIFT -173", cmd));
    assert(!SerialCommand::validateCommandRange(cmd));

    assert(parseCommandLine("SET SLIDE 165", cmd));
    assert(SerialCommand::validateCommandRange(cmd));
    assert(parseCommandLine("SET SLIDE 166", cmd));
    assert(!SerialCommand::validateCommandRange(cmd));
    assert(parseCommandLine("SET SLIDE -1", cmd));
    assert(!SerialCommand::validateCommandRange(cmd));

    SerialCommand::Command badVac{SerialCommand::CommandType::Vacuum, 2};
    assert(!SerialCommand::validateCommandRange(badVac));
    SerialCommand::Command okVac{SerialCommand::CommandType::Vacuum, 1};
    assert(SerialCommand::validateCommandRange(okVac));
}

void testHostWatchdogStopsDriveAndManipulator() {
    grab_fw::HostWatchdog wd(grab_fw::WATCHDOG_TIMEOUT_MS);
    assert(!wd.isArmed());
    assert(!wd.checkTimeout(1000));

    // Armed by any host command (drive or manipulator/vacuum)
    wd.feed(1000);
    assert(wd.isArmed());
    assert(!wd.checkTimeout(1499));
    // Re-fed before timeout
    wd.feed(1400);
    assert(!wd.checkTimeout(1899));
    // Fires at >= 500 ms without commands and disarms
    assert(wd.checkTimeout(1900));
    assert(!wd.isArmed());
    assert(!wd.checkTimeout(2500));

    // Disarm (STOP) prevents firing
    wd.feed(3000);
    wd.disarm();
    assert(!wd.checkTimeout(4000));
}

void testSlideRelayControllerActiveLowAndTimedMotion() {
    grab_fw::SlideRelayController ctrl;
    ctrl.reset(1000U, 0.0f);

    // 1. Active-low outputs: both OFF on boot (HIGH = OFF, LOW = ON)
    grab_fw::SlideRelayOutputs out = ctrl.outputs();
    assert(!out.extendOn && !out.retractOn);
    assert(out.extendPinHigh && out.retractPinHigh);
    assert(ctrl.getState() == grab_fw::SlideRelayState::Idle);
    assert(ctrl.getCurrentMm() == 0);

    // 2. Timed position integration at 40 mm/s: 0 -> 120 mm takes 3.0 s (3000 ms)
    ctrl.setTargetMm(120);
    out = ctrl.update(1000U);
    assert(out.extendOn && !out.retractOn);
    assert(!out.extendPinHigh && out.retractPinHigh);
    assert(ctrl.getState() == grab_fw::SlideRelayState::Extending);

    // Halfway at +1500 ms -> 60 mm
    out = ctrl.update(2500U);
    assert(ctrl.getCurrentMm() == 60);
    assert(out.extendOn && !out.retractOn);

    // At +3000 ms -> 120 mm, stops automatically with both relays OFF
    out = ctrl.update(4000U);
    assert(ctrl.getCurrentMm() == 120);
    assert(ctrl.getState() == grab_fw::SlideRelayState::Idle);
    assert(!out.extendOn && !out.retractOn);
    assert(out.extendPinHigh && out.retractPinHigh);
}

void testSlideRelayBreakBeforeMakeDeadtimeAndEstop() {
    grab_fw::SlideRelayController ctrl;
    ctrl.reset(0U, 0.0f);

    // Start extending toward 120 mm
    ctrl.setTargetMm(120);
    grab_fw::SlideRelayOutputs out = ctrl.update(0U);
    assert(out.extendOn && !out.retractOn);

    // Advance 1000 ms -> 40 mm while extending
    out = ctrl.update(1000U);
    assert(ctrl.getCurrentMm() == 40);
    assert(out.extendOn && !out.retractOn);

    // Reverse immediately to 0 mm -> MUST enter 50 ms break-before-make dead-time
    ctrl.setTargetMm(0);
    out = ctrl.update(1000U);
    assert(ctrl.getState() == grab_fw::SlideRelayState::DeadTime);
    assert(!out.extendOn && !out.retractOn);
    assert(out.extendPinHigh && out.retractPinHigh);

    // Still inside 50 ms dead-time at +25 ms and +49 ms: both relays OFF, position frozen
    out = ctrl.update(1025U);
    assert(ctrl.getState() == grab_fw::SlideRelayState::DeadTime);
    assert(!out.extendOn && !out.retractOn);
    assert(ctrl.getCurrentMm() == 40);

    out = ctrl.update(1049U);
    assert(ctrl.getState() == grab_fw::SlideRelayState::DeadTime);
    assert(!out.extendOn && !out.retractOn);

    // At +50 ms dead-time expires -> retract relay energizes alone
    out = ctrl.update(1050U);
    assert(ctrl.getState() == grab_fw::SlideRelayState::Retracting);
    assert(!out.extendOn && out.retractOn);
    assert(out.extendPinHigh && !out.retractPinHigh);

    // Retract for 500 ms -> 40 - 20 = 20 mm
    out = ctrl.update(1550U);
    assert(ctrl.getCurrentMm() == 20);
    assert(!out.extendOn && out.retractOn);

    // Emergency stop turns both relays OFF immediately and snaps target to current mm
    ctrl.emergencyStop(1550U);
    out = ctrl.outputs();
    assert(ctrl.getState() == grab_fw::SlideRelayState::Idle);
    assert(!out.extendOn && !out.retractOn);
    assert(out.extendPinHigh && out.retractPinHigh);
    assert(ctrl.getCurrentMm() == 20);
    assert(ctrl.getTargetMm() == 20);

    // Subsequent update remains stopped
    out = ctrl.update(2000U);
    assert(!out.extendOn && !out.retractOn);
    assert(ctrl.getCurrentMm() == 20);
}

}  // namespace

int main() {
    RUN_TEST(testConfigConstantsAndPins);
    RUN_TEST(testPidForwardAndClamp);
    RUN_TEST(testPidReverseNegativeRpm);
    RUN_TEST(testPidKeepalivePreservesIntegral);
    RUN_TEST(testPidAntiWindupClamp);
    RUN_TEST(testPidZeroAndReset);
    RUN_TEST(testParseAllValidCommands);
    RUN_TEST(testParseWhitespaceAndMixedCase);
    RUN_TEST(testParseRejectsInvalidLines);
    RUN_TEST(testCommandRangeValidationRejectsOverflow);
    RUN_TEST(testHostWatchdogStopsDriveAndManipulator);
    RUN_TEST(testSlideRelayControllerActiveLowAndTimedMotion);
    RUN_TEST(testSlideRelayBreakBeforeMakeDeadtimeAndEstop);

    std::printf("All %d host firmware tests passed.\n", gTestsRun);
    return 0;
}
