#pragma once
// Rule-based baseline driver: Intelligent Driver Model for car following, plus a simple
// first-come-first-served rule at merges/crossings. Stateless, so one instance can drive
// any number of vehicles.

#include "control/control_hub.hpp"
#include "control/controller.hpp"

struct IdmParams {
    float desiredSpeed = 12.0f;  // v0 [m/s]
    float timeHeadway = 1.5f;    // T  [s]
    float minGap = 2.0f;         // s0 [m]
    float accel = 1.5f;          // a  [m/s²]
    float comfortDecel = 2.0f;   // b  [m/s²]
    float delta = 4.0f;
    // Lane keeping (pure pursuit): aim at the path point lookaheadBase + lookaheadGain * v ahead.
    float lookaheadBase = 2.0f;  // [m]
    float lookaheadGain = 0.3f;  // [s]

    // Typical driving style for each vehicle type.
    static constexpr IdmParams forType(VehicleType t) {
        switch (t) {
            // nimble: short headway and gaps, quick acceleration
            case VehicleType::Motorcycle: return {11.0f, 1.0f, 1.0f, 2.0f, 2.5f, 4.0f, 1.5f, 0.25f};
            // heavy: slow, long headway, gentle acceleration/braking, steers from further ahead
            case VehicleType::Bus: return {9.0f, 2.0f, 3.0f, 0.8f, 1.5f, 4.0f, 5.0f, 0.3f};
            case VehicleType::Car: break;
        }
        return {};
    }
};

class IdmController : public Controller {
public:
    explicit IdmController(IdmParams params = {}) : params_(params) {}

    VehicleCommand act(const Perception& p) override;
    std::string name() const override { return "IDM"; }

    // IDM acceleration for speed v behind an obstacle at `gap` moving at `obstacleSpeed`
    // (gap = infinity: free road).
    static float idm(const IdmParams& prm, float v, float v0, float gap, float obstacleSpeed);
    // Should the vehicle perceiving `p` give way to vehicle `otherId`?
    static bool mustYield(const Perception& p, int otherId);
    // Steering angle that follows the lane centre line.
    float laneKeepingSteer(const Perception& p) const;

    IdmParams& params() { return params_; }

private:
    IdmParams params_;
};

// ControlHub factory: drives every vehicle with an IDM tuned for its type
// (one shared controller per type).
ControlHub::Factory makeIdmFactory();
