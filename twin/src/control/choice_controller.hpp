#pragma once
// Choice model, ported from the digital-twin project (twin/behaviour/choice.py, ChoiceModel /
// CoreChoiceModel "choice-core"). Parameters come from a twin parameter file such as fitcore.json
// (runs/twin/fitcore/fitted.params.json: the choice-core model with its 10 core parameters fitted).
//
// Each step every driver compares 30 actions (6 accelerations x 5 sideways speeds), predicts where
// it and the vehicles around it will be over the next `tau` seconds (others keep their velocity)
// and takes the cheapest. Costs: progress, risk (closeness to others), open road (being behind
// something slower), keep clear (coming to rest in a waiting crosser's way), position across the
// road, road edges, effort. See choice.py for the full description.
//
// Differences from the twin, because this simulation differs:
//   - The twin moves vehicles sideways directly (Decision.vd). Here vehicles steer, so the chosen
//     sideways speed is turned into a steering angle (pure pursuit towards the point the vehicle
//     would reach). A standing vehicle cannot move sideways (the twin lets it shuffle).
//   - Road edges are each lane's +-width/2; the twin uses the drivable edges of its routes.
//   - No traffic signals here, so the stop-line term is not ported.
//   - Candidate accelerations are clipped to the vehicle type's VehicleParams limits (the twin has
//     none), so what the driver predicts is what the World will execute.
//   - Random draws (desired speed, caution, preferred position) use this controller's own seeded
//     generator, drawn when a vehicle is first seen. A vehicle replayed from video (preset()) takes
//     v0_seen x its seen speed as desired speed and its entry offset as preferred position, as the
//     twin's sample_driver does.
//
// As a teacher for the neural networks (behaviour cloning, see ppo/pretrain.hpp), ChoiceOptions
// make it decide from what the networks can know:
//   - observedOnly: it reacts to exactly the vehicles in the networks' observation (the leader, the
//     conflict slots and the 8 nearest in the spatial perception area: ObservationEncoder::observedIds),
//     on its route or not, instead of every vehicle within routeCorridor of its route.
//   - randomDrivers = false: every driver of a type has the type's parameters (no drawn desired
//     speed or caution, the middle of the lane as preferred position), so nothing about a driver
//     is hidden from the network.
//   - drivableEdges: the edge cost uses the paved road's border instead of the lane edges (the
//     twin uses the drivable edges too), so it may pass on either side or cut a corner on road.

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>

#include "control/control_hub.hpp"
#include "control/controller.hpp"

// One driver's parameters (twin/behaviour/params.py SPECS; defaults are the twin's).
struct ChoiceParams {
    float v0 = 8.0f;          // desired speed on a free road [m/s]
    float v0_spread = 0.15f;  // spread of desired speed between drivers (log-normal sigma)
    float v0_seen = 1.1f;     // desired speed as a multiple of the speed seen on video (replayed demand)
    float a = 1.8f;           // acceleration when pulling away [m/s2]
    float b = 2.5f;           // comfortable braking [m/s2]
    float T = 0.8f;           // time gap wanted to whatever is ahead [s]
    float s0 = 0.8f;          // gap wanted at standstill [m]
    float clat = 0.3f;        // sideways clearance wanted when passing [m]
    float vlat = 0.8f;        // fastest sideways drift [m/s]
    float w_pos = 0.05f;      // pull back to the driver's own position across the road [cost per m2]
    float tau = 2.0f;         // how far ahead the driver predicts [s]
    float w_risk = 3.0f;      // weight of closeness to others against making progress
    float T_imp = 15.0f;      // waiting time that doubles the urge to make progress [s]
};

struct ChoiceOptions {
    bool randomDrivers = true;   // draw desired speed, caution, preferred position per driver
    bool observedOnly = false;   // react only to the vehicles in the neural networks' observation
    bool drivableEdges = false;  // road edges = the paved surface's border (Perception::roadLeft /
                                 // roadRight), not the lane's: it may swerve onto any paved area
                                 // (its preferred position stays in its lane)
};

// A twin parameter file: base values (the motorcycle's) and per-kind ratios.
struct ChoiceModelConfig {
    std::string model = "choice";
    ChoiceParams base;
    // ratios[type][name]: another kind's value = motorcycle's value * ratio (missing = 1).
    std::array<std::unordered_map<std::string, float>, kVehicleTypeCount> ratios{};

    ChoiceParams forType(VehicleType t) const;
    // Reads {"schema": "twin-params", "values": {...}, "ratios": {...}}. Throws on errors.
    static ChoiceModelConfig load(const std::filesystem::path& path);
};

class ChoiceController : public Controller {
public:
    explicit ChoiceController(ChoiceModelConfig cfg, uint64_t seed = 1, ChoiceOptions options = {});

    VehicleCommand act(const Perception& p) override;
    std::string name() const override;
    std::string describe(int vehicleId) const override;

    const ChoiceModelConfig& config() const { return cfg_; }
    const ChoiceOptions& options() const { return options_; }

    // What the model decided last for a vehicle (for inspection / debugging).
    struct Decision {
        int action = -1;   // 0..29 = accelerationLevel * 5 + sidewaysLevel
        float acc = 0;     // [m/s2]
        float vd = 0;      // sideways speed [m/s], + = left
        float cost = 0;
    };
    const Decision* lastDecision(int vehicleId) const;

    // What is known of a vehicle from video (replayed demand, env/demand.hpp), before it first drives:
    // desired speed = v0_seen x seenSpeed, preferred position = offset [m left of the lane centre].
    // Either may be missing (then drawn as for any driver).
    void preset(int vehicleId, std::optional<float> seenSpeed, std::optional<float> offset);

private:
    // Per-driver state (the twin's per-slot arrays).
    struct Driver {
        ChoiceParams prm;
        float caution = 1;   // multiplies w_risk
        float pref = 0.5f;   // preferred position across the road, as a share of its width (0 = right edge)
        float wait = 0;      // time spent waiting [s]
        float lastTime = -1;
        int last = -1;       // last chosen action
        Decision decision;
    };

    Driver& driverFor(const Perception& p);
    float urge(const Driver& d) const;
    float steerFor(const Perception& p, float vd) const;
    void forgetStale(float now);

    ChoiceModelConfig cfg_;
    ChoiceOptions options_;
    std::mt19937_64 rng_;
    std::unordered_map<int, Driver> drivers_;
    struct Preset { std::optional<float> seenSpeed, offset; };
    std::unordered_map<int, Preset> presets_;  // consumed when the vehicle first drives
    float lastPrune_ = 0;
};

// ControlHub factory: every vehicle driven by one shared ChoiceController.
ControlHub::Factory makeChoiceFactory(std::shared_ptr<ChoiceController> controller);
