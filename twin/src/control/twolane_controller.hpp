#pragma once
// TwoLaneController: the two behaviour-cloned networks of the TwoLaneSim Unity project (car and motorcycle,
// Assets/Models/*.onnx, 13 inputs -> 96 -> 96 -> 8 mode logits + 2 tanh controls), driving in this simulator
// (traffic_ppo --driver twolane), with the rules their AIFVehicleAgent applies around them. The weights come from
// twin/models/twolane/*.json (extract_weights.py reads the .onnx files). Buses use the car network.
// The scene they were made for is twin/models/twolane/twolane.street.json (make_scene.py).
//
// Inputs, as AIFVehicleAgent.PredictAIPolicy builds them, measured here from a Perception:
//   0 speed / 30     1 gap to what is in front of my body / 50 (their front rays: any vehicle in my corridor,
//   oncoming ones too; 50 with none)    2 (its speed along my heading - mine) / 15    3 (target - speed) / target
//   4 offset from my lane centre / 3.4 (+ = right, their sign)   5 (free distance right - left) / 5, beside me
//   6 the vehicle in front is braking (its speed fell faster than 0.5 m/s2)   7 pedestrian ahead: 0 (none here)
//   8 vehicles within 5 m along my route / 10    9 free distance ahead on the opposite-direction lane beside me / 50
//   (0 with none)   10 overtaking on the opposite side   11 changing lane
//   12 free distance ahead on the same-direction lane I could change to / 50 (0 if neither side may be used)
// Outputs: mode = argmax of the 8 logits (FreeFlow, CarFollowing, ActiveEvasion, SafeYielding, EmergencyShield,
// OppositeOvertake, AbortLaneChange, CreepForward); accel = out[8] x max accel (car 8, clipped to [-8, 4];
// motorcycle 12, [-10, 12]); steer = out[9] x 0.45 / 0.70.
//
// Around the network, as in their agent (FixedUpdate):
//   target speed 15 m/s x lerp(1, hurry, 0.6), hurry in [0.75, 1.35] per vehicle; accel x sqrt(hurry); no
//   acceleration at or above the target speed.
//   Lane change: on ActiveEvasion, or a stopped / slow (< 0.7 x target) vehicle within 14 m, after the cooldown,
//   to a same-direction lane beside me with 0.5 m free beside me, > 7 m free ahead and > 5 m behind (the freer
//   side); AbortLaneChange cancels it (back to where I came from if I have not crossed yet).
//   Opposite overtake: on OppositeOvertake with the opposite lane free >= 35 m ahead and 0.55 m free on that
//   side; back home when it is free < 30 m ahead or the vehicle in front is < 28 m away, or once my lane is free
//   > 16 m ahead and > 18 m in front; at least 1.5 m/s2 while the opposite lane is free > 30 m.
//   Brakes: emergency (max decel) within max(2.5, v^2 / 48 + 1.5..2.2) m, < 1 s to contact or < 1.8 m; within
//   16 m of a slower vehicle at least -4 m/s2. CreepForward: at least 0.45 m/s2. Open road (nothing within 16 m
//   in front) below 1.5 m/s: at least 1.8 m/s2. A vehicle < 0.5 m beside me
//   pushes my steering away from it.
//   Steering: their heading command (+ = right) x 18 / 28 deg on top of my lane's direction: while changing lane
//   or overtaking clamp(0.8 x metres to the target position + 0.40 / 0.55 x steer, +-0.65 / 0.85 (0.80 / 0.95
//   overtaking)), otherwise clamp(0.35 / 0.50 x steer, +-0.3). Their road is straight; here "my lane's direction"
//   is the lane ahead, so the same command follows curves.

#include <array>
#include <filesystem>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "control/control_hub.hpp"
#include "control/controller.hpp"

class TwoLaneController : public Controller {
public:
    // `dir` holds traffic_aif_agent.json (car, bus) and traffic_motorcycle_agent.json.
    TwoLaneController(const std::filesystem::path& dir, uint64_t seed, float targetSpeed = 15.0f);

    VehicleCommand act(const Perception& p) override;
    std::string name() const override { return "TwoLane"; }
    std::string describe(int vehicleId) const override;

    struct Mlp {
        std::vector<std::vector<std::vector<float>>> W;  // per layer [out][in]: trunk..., modes, control
        std::vector<std::vector<float>> b;
        std::string source;
        std::array<float, 10> forward(const std::array<float, 13>& x) const;
        static Mlp load(const std::filesystem::path& path);  // also checks the stored test input / output
    };

private:
    struct State {
        float hurry = 1;
        float time = -1;
        int front = -1;
        float frontSpeed = 0;
        // manoeuvres
        bool changing = false, overtaking = false;
        int fromLane = -1, toLane = -1;
        float laneCooldown = 0, oppositeCooldown = 0;
        // last decision, for describe()
        std::array<float, 13> in{};
        std::array<float, 10> out{};
        int mode = 0;
        float accel = 0, steer = 0;
        const char* rule = "";
    };
    Mlp car_, motorcycle_;
    float targetSpeed_;
    std::mt19937_64 rng_;
    std::unordered_map<int, State> state_;
    float now_ = 0;
};

ControlHub::Factory makeTwoLaneFactory(std::shared_ptr<TwoLaneController> controller);
