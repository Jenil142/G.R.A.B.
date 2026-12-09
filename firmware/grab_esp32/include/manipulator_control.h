#pragma once

#include <cstdint>

/**
 * Non-blocking manipulator and vacuum actuator controller:
 *  - Mast rotation stepper (TB6600 STEP/DIR)
 *  - Lift carriage stepper (TB6600 STEP/DIR)
 *  - Suction slide dual servos (TD-8120MG on 50 Hz 16-bit LEDC)
 *  - Vacuum pump MOSFET (IRF520 digital output)
 */
class ManipulatorControl {
public:
    ManipulatorControl();

    void begin();
    void home();
    void setMastDeg(int16_t deg);
    void setLiftMm(int16_t mm);
    void setSlideMm(int16_t mm);
    void setVacuum(bool enable);
    void emergencyStop();
    void update();

    int16_t getMastTargetDeg() const { return _mast.targetUnit; }
    int16_t getLiftTargetMm() const { return _lift.targetUnit; }
    int16_t getSlideTargetMm() const { return _slideTargetMm; }
    int16_t getMastCurrentDeg() const;
    int16_t getLiftCurrentMm() const;
    int16_t getSlideCurrentMm() const { return _slideTargetMm; }
    bool isVacuumOn() const { return _vacuumOn; }

private:
    struct StepperAxis {
        uint8_t stepPin;
        uint8_t dirPin;
        float stepsPerUnit;
        int16_t minUnit;
        int16_t maxUnit;
        uint32_t stepIntervalUs;
        int16_t targetUnit;
        int32_t currentSteps;
        int32_t targetSteps;
        uint32_t lastEdgeUs;
        int8_t currentDir;
        bool pulseHigh;
    };

    static int16_t _clampInt16(int16_t val, int16_t minVal, int16_t maxVal);
    static void _initAxis(StepperAxis& axis);
    static void _setAxisTarget(StepperAxis& axis, int16_t unitVal);
    static void _updateAxis(StepperAxis& axis, uint32_t nowUs);
    static void _stopAxis(StepperAxis& axis);
    static int16_t _stepsToUnit(const StepperAxis& axis);
    static void _writeServoUs(uint8_t pin, uint8_t channel, uint32_t pulseUs);

    StepperAxis _mast;
    StepperAxis _lift;
    int16_t _slideTargetMm;
    bool _vacuumOn;
};
