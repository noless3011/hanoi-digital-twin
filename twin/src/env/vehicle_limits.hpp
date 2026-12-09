#pragma once
// The training run's removal rules, for simulation loops outside training (headless runs, the
// viewer and its recordings), so they show the same traffic the networks were trained in:
//   stuck    slower than stuckSpeed for stuckSeconds in a row (for any reason) -> removed
//   timeout  on the road longer than timeoutSeconds                            -> removed
// The trainer applies the same two rules itself (with their rewards): ppo/trainer.cpp.
// Wrecks held on the road (World::setCrashHoldSeconds) are not checked; they have their own timer.

#include <unordered_map>
#include <vector>

#include "env/world.hpp"

struct VehicleLimits {
    float timeoutSeconds = 0;  // 0 = never (training: env.maxEpisodeSeconds)
    float stuckSeconds = 0;    // 0 = never (training: env.stuckSeconds)
    float stuckSpeed = 1.0f;   // [m/s] (training: reward.stallSpeed)
};

enum class LimitReason { Stuck, TimedOut };

struct LimitRemoval {
    int vehicle;
    VehicleType type;
    LimitReason reason;
};

class LimitEnforcer {
public:
    explicit LimitEnforcer(VehicleLimits limits = {}) : limits_(limits) {}

    const VehicleLimits& limits() const { return limits_; }
    void setLimits(const VehicleLimits& limits) { limits_ = limits; }
    void reset() { stuckFor_.clear(); }

    // Call once right after each World::step(dt). Removes the vehicles over a limit and returns them.
    std::vector<LimitRemoval> apply(World& world, float dt) {
        std::vector<LimitRemoval> out;
        std::unordered_map<int, float> next;  // only vehicles still on the road
        for (const Vehicle& v : world.vehicles()) {
            if (v.crashed || v.scripted()) continue;  // recordings leave when their path ends
            auto it = stuckFor_.find(v.id);
            float s = v.speed < limits_.stuckSpeed ? (it != stuckFor_.end() ? it->second : 0.0f) + dt : 0.0f;
            bool stuck = limits_.stuckSeconds > 0 && s >= limits_.stuckSeconds - 1e-4f;
            bool timedOut = !stuck && limits_.timeoutSeconds > 0 && world.time() - v.spawnTime > limits_.timeoutSeconds;
            if (stuck || timedOut) out.push_back({v.id, v.params.type, stuck ? LimitReason::Stuck : LimitReason::TimedOut});
            else next[v.id] = s;
        }
        for (const LimitRemoval& r : out) world.remove(r.vehicle);
        stuckFor_ = std::move(next);
        return out;
    }

private:
    VehicleLimits limits_;
    std::unordered_map<int, float> stuckFor_;  // per vehicle: seconds slower than stuckSpeed in a row
};
