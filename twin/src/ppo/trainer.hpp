#pragma once
// PPO training on the traffic simulation, headless.
//
// Several independent worlds run side by side. Every vehicle in them is an agent; vehicles of one
// type share that type's network (parameter sharing), so a rollout gives many trajectories per
// network. Each iteration:
//   1. collect  rolloutSteps steps in every world: each vehicle perceives, samples an action from its
//               type's policy, the worlds step, each vehicle gets its reward
//   2. GAE      per vehicle trajectory. A trajectory ends with exit / crash / off-road (terminal) or
//               is cut off (timeout, end of the rollout) and bootstrapped with the critic's value
//   3. update   one PPO update per vehicle type
//
// Recurrent networks (TrainerConfig::lstm > 0): every vehicle has a memory (LSTM state), zero when it
// appears, updated each step it acts (also when its type is frozen), kept across rollouts while it
// drives and dropped when it leaves the road. Its trajectories record the memory before each step,
// so PPO can replay them in sequence chunks (see ppo.hpp).
//
// Balanced training (TrainerConfig::balance): the amount of training is counted per vehicle type in
// samples (vehicle steps PPO trains on). A type that has trained on samplesPerType samples is frozen:
// its weights are no longer updated and its vehicles drive with the mean action (no exploration
// noise), so they stay realistic traffic for the types still learning. Its last batch is trimmed to
// land exactly on samplesPerType, and its learning rate is annealed over its own budget. Training is
// done when every type that drives in the clips is frozen. Types that never do are left out.
//
// Reward per vehicle and step (RewardConfig):
//   + progress * metres driven along its route
//   - lateral * (offset from lane centre / half lane width)^2
//   - steering * (steer / maxSteer)^2
//   - border * (1 - clearance / borderMargin)^2 while my body's clearance to the paved road's border
//            (sideways, Perception::roadLeft / roadRight minus half my width) is under borderMargin
//   - danger * (1 - ttc / rayHorizon)^2 * min(speed / rayMinSpeed, 1): ttc = the shortest predicted
//            time to collision (Perception::rays) within dangerAngle of straight ahead. Driving at
//            someone is costly before the crash; standing still and waiting costs nothing here
//   - time (every step: standing still is not free)
//   - stall (every step it is slower than stallSpeed with nothing on its path within stallGap and
//            no vehicle to give way to: none heading for a conflict point (crossing / merge) on its path
//            with both of them within stallYield of that point:
//            stopping for no reason costs extra; waiting behind a vehicle does not)
//   + reachedExit on reaching its destination; + crash / + offRoad (negative) when that ends it;
//            + crashVictim instead of crash when the other vehicle drove into it (WorldEvent::atFault)
//   + stuck (negative) when it has been slower than stallSpeed for stuckSeconds in a row (for any
//            reason, queueing included): it is removed and the episode ends (terminal)
//   + timeout (negative) when it is still on the road after maxEpisodeSeconds. With timeout != 0 a
//            timeout is a failure (terminal); with 0 it is a cut-off, bootstrapped with the critic.

#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "env/road.hpp"
#include "env/demand.hpp"
#include "env/vehicle_specs.hpp"
#include "env/world.hpp"

class Controller;
#include "ppo/checkpoint.hpp"
#include "ppo/ppo.hpp"

namespace ppo {

struct RewardConfig {
    float progress = 0.1f;      // per metre along the route
    float reachedExit = 5.0f;   // reaching the destination
    float crash = -5.0f;        // crashing into another vehicle or a wreck (at fault, see World::step)
    float crashVictim = -5.0f;  // crashing because another vehicle drove into me (config default: = crash)
    float offRoad = -5.0f;
    float lateral = 0.02f;      // per step, x (offset / half lane width)^2
    float steering = 0.0f;      // per step, x (steer / maxSteer)^2
    float time = 0.0f;          // per step, subtracted (makes waiting cost something)
    float stall = 0.0f;         // per step, subtracted while stalled (slow with a free path)
    float stallSpeed = 1.0f;    // [m/s] slower than this counts as stopped
    float stallGap = 15.0f;     // [m] the path counts as free if the leader is farther than this
    float stallYield = 0.0f;    // [m] not stalled while giving way: a vehicle and I are both this close
                                //     to a conflict point on my path (0 = never: waiting there counts)
    float timeout = 0.0f;       // at maxEpisodeSeconds; != 0 makes a timeout terminal
    float stuck = -25.0f;       // when removed for being stuck (TrainerConfig::stuckSeconds)
    float border = 0.0f;        // per step, x (1 - clearance / borderMargin)^2 while my body is closer
    float borderMargin = 1.0f;  //   than borderMargin [m] to the paved road's border (either side)
    float danger = 0.0f;        // per step, x (1 - ttc / rayHorizon)^2 x min(speed / rayMinSpeed, 1)
    float dangerAngle = 20.0f;  //   [deg] rays this close to straight ahead count (also for stallRays)
    float stallRays = 0.0f;     // != 0: not stalled while the rays within dangerAngle see a body closer
                                //   than stallGap or a predicted collision (waiting for someone off-lane)
};

// Every RewardConfig value with its config key and a one-line meaning (for editors and logs).
struct RewardField {
    const char* key;
    float RewardConfig::*member;
    const char* help;
};
inline constexpr RewardField kRewardFields[] = {
    {"progress", &RewardConfig::progress, "per metre driven along the route"},
    {"reachedExit", &RewardConfig::reachedExit, "once, on reaching the destination"},
    {"crash", &RewardConfig::crash, "once, on crashing into someone (at fault, negative)"},
    {"crashVictim", &RewardConfig::crashVictim, "once, on being crashed into (not at fault, negative)"},
    {"offRoad", &RewardConfig::offRoad, "once, on leaving the road (negative)"},
    {"lateral", &RewardConfig::lateral, "per step, subtracted x (offset / half lane width)^2"},
    {"steering", &RewardConfig::steering, "per step, subtracted x (steer / maxSteer)^2"},
    {"time", &RewardConfig::time, "per step, subtracted (waiting costs something)"},
    {"stall", &RewardConfig::stall, "per step, subtracted while stopped with a free path"},
    {"stallSpeed", &RewardConfig::stallSpeed, "[m/s] slower than this counts as stopped"},
    {"stallGap", &RewardConfig::stallGap, "[m] the path is free if the leader is farther"},
    {"stallYield", &RewardConfig::stallYield, "[m] waiting for a vehicle this close to a conflict point is not stalling"},
    {"timeout", &RewardConfig::timeout, "once, at maxEpisodeSeconds (!= 0: terminal)"},
    {"stuck", &RewardConfig::stuck, "once, when removed for being stuck (negative)"},
    {"border", &RewardConfig::border, "per step, subtracted x (1 - clearance / borderMargin)^2 near the road border"},
    {"borderMargin", &RewardConfig::borderMargin, "[m] body closer than this to the paved border is penalised"},
    {"danger", &RewardConfig::danger, "per step, subtracted x (1 - ttc / rayHorizon)^2 for a predicted collision ahead"},
    {"dangerAngle", &RewardConfig::dangerAngle, "[deg] rays this close to straight ahead count for danger / stallRays"},
    {"stallRays", &RewardConfig::stallRays, "!= 0: waiting for a body / predicted collision seen by the rays ahead is not stalling"},
};

// Evaluation with the mean action (no exploration noise), the way a trained policy drives: a
// separate world that plays `demand` (the clips in order, looping) from the start, so every evaluation
// sees the same traffic. Driven vehicles that enter after `warmup` and leave the road before `seconds`
// are counted; the stuck / timeout rules of training apply.
struct EvalConfig {
    int every = 0;            // iterations between evaluations (0 = never); also one at the end
    float seconds = 300;      // simulated time per evaluation
    float warmup = 30;        // [s] the road fills up first; earlier vehicles are not counted
    uint64_t seed = 12345;
    std::vector<std::filesystem::path> demand;  // video clips to play (empty: the training's first clip)
};

struct TypeEvalStats {
    int episodes = 0, exits = 0, crashes = 0, crashesAtFault = 0, offRoads = 0, timeouts = 0, stucks = 0;
    double seconds = 0;  // summed episode lengths [s]
};

struct EvalStats {
    std::array<TypeEvalStats, kVehicleTypeCount> types{};
    float wallSeconds = 0;
};

struct TrainerConfig {
    int worlds = 4;                 // simulations run side by side
    int rolloutSteps = 256;         // steps per world per iteration
    float dt = 0.1f;
    int resetEvery = 20;            // iterations between world resets (0 = never)
    float maxEpisodeSeconds = 120;  // a vehicle is removed after this long (see RewardConfig::timeout)
    float stuckSeconds = 0;         // removed after this long slower than reward.stallSpeed (0 = never)
    PerceptionConfig perception;    // what vehicles see (ranges)
    float crashHoldSeconds = 0;     // crashed vehicles stay on the road this long (0: removed at once)
    bool offRoadOnSurface = false;  // env.offRoad "surface": off road only off the paved surface
                                    // ("lane": outside the route lane; World::setOffRoadOnSurface)
    uint64_t seed = 1;
    std::vector<int> hidden{64, 64};
    int lstm = 0;                   // > 0: recurrent networks, an LSTM of this many units (see ActorCritic)
    // Exploration noise of new networks (log std): one value for every action, or one per action
    // ([longitudinal, steering], see kActionSize).
    std::vector<float> initialLogStd{-0.5f};
    bool annealLearningRate = true; // linearly to 0 over the run (per type over its budget when balanced)
    // Entropy bonus annealed linearly from ppo.entropyCoef to this over the same span as the
    // learning rate (NaN: constant ppo.entropyCoef).
    float entropyCoefEnd = std::numeric_limits<float>::quiet_NaN();
    EvalConfig eval;
    // The first this many iterations train only the critic (the policy stays as it started, e.g.
    // from behaviour cloning, until the critic knows its values). They don't use the sample budget.
    int criticWarmupIterations = 0;
    bool balance = false;           // train every vehicle type on the same number of samples
    long long samplesPerType = 0;   // with balance: each type's training budget [samples]
    PpoConfig ppo;
    RewardConfig reward;
    VehicleSpecs vehicles;                      // each type's physical parameters
    // The traffic: video clips (twin-demand files, env/demand.hpp) every world replays in a shuffled loop.
    std::vector<std::filesystem::path> demand;
};

struct TypeIterationStats {
    int samples = 0;                 // samples trained on this iteration (0 when frozen)
    bool criticOnly = false;         // a critic warm-up iteration (ppo.criticWarmupIterations)
    long long trainedSamples = 0;    // total so far
    bool frozen = false;             // no longer trained (budget reached, or never spawns)
    float learningRate = 0;
    int episodes = 0, exits = 0, crashes = 0, crashesAtFault = 0, offRoads = 0, timeouts = 0, stucks = 0;
    float meanReturn = 0, meanLength = 0;   // over episodes that ended this iteration (length in steps)
    UpdateStats update;
};

struct IterationStats {
    int iteration = 0;
    float seconds = 0, learningRate = 0;  // learningRate: the highest of the types still training
    std::array<TypeIterationStats, kVehicleTypeCount> types{};
};

class Trainer {
public:
    // `initial`: start from these networks (e.g. a saved policy) instead of random ones.
    Trainer(const RoadNetwork& road, TrainerConfig cfg, std::optional<Policy> initial = std::nullopt);
    ~Trainer();

    // One collect + update. `iteration` counts from 0; `total` is used for learning-rate annealing
    // (unbalanced training only).
    IterationStats iterate(int iteration, int total);

    // Drives the current policy with mean actions (see EvalConfig). Does not change the training.
    // With `driver`, that controller drives every vehicle instead (e.g. the choice model, to
    // compare with the same traffic); pass a fresh one, it is used for this evaluation only.
    EvalStats evaluate(Controller* driver = nullptr) const;
    static std::string evalCsvHeader();
    std::string evalCsvRow(int iteration, const EvalStats& e) const;

    // Balanced training: every type that drives in the clips has used its budget.
    bool done() const;
    bool frozen(VehicleType t) const { return frozen_[static_cast<size_t>(index(t))]; }
    bool spawns(VehicleType t) const { return spawns_[static_cast<size_t>(index(t))]; }
    long long trainedSamples(VehicleType t) const { return trained_[static_cast<size_t>(index(t))]; }

    // Rewards used from the next iterate() on (e.g. edited by hand while training).
    void setReward(const RewardConfig& r) { cfg_.reward = r; }

    const Policy& policy() const { return policy_; }
    const TrainerConfig& config() const { return cfg_; }

    static std::string csvHeader();
    static std::string csvRow(const IterationStats& s);

private:
    struct Track;    // one vehicle's trajectory in the current rollout
    struct Env;      // one world

    void collect(Env& env, std::array<Batch, kVehicleTypeCount>& batches,
                 std::array<TypeIterationStats, kVehicleTypeCount>& stats);
    void finish(Track& t, float nextValue, Batch& batch) const;
    void resetEnv(Env& env);

    const RoadNetwork& road_;
    TrainerConfig cfg_;
    Policy policy_;
    std::vector<std::unique_ptr<PpoUpdater>> updaters_;
    std::vector<std::unique_ptr<Env>> envs_;
    std::mt19937_64 rng_;
    uint64_t resets_ = 0;
    std::array<long long, kVehicleTypeCount> trained_{};
    std::array<bool, kVehicleTypeCount> frozen_{};
    std::array<bool, kVehicleTypeCount> spawns_{};
    std::vector<std::shared_ptr<const Demand>> clips_, evalClips_;
};

}  // namespace ppo
