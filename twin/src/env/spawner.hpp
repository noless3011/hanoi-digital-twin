#pragma once
// Restored from ppo__manual on 27 Nov 2026 as the viewer's "Random spawner" traffic source; video demand
// (env/demand.hpp) stays the default and is what the twin is measured on.
// Spawner: random traffic demand. Each spawn node emits vehicles as a Poisson process
// towards a random reachable exit, with a random vehicle type drawn from the type weights.
// Rate and type weights are global, and each spawn node can override them (`spawnPoints`).
// Only types that fit the lanes out of a node are drawn there.
// Each arrival brings 1..groupSize vehicles at once (uniform). Due vehicles wait in a queue at their spawn point;
// every step as many of them as fit are placed side by side across the first lane: the slots are spread over the
// lane's width for each vehicle's own width plus lateralGap, so bodies stay inside the lane, and World::spawnRoom
// keeps them from overlapping anything (0.3 m kept between a body and the lane's edges; a vehicle placed off the
// centre line is off the road only when it leaves the paved surface, like a video-replayed one). A queued vehicle
// keeps its type and target until it is in.

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json_fwd.hpp>

#include "env/road.hpp"
#include "env/vehicle.hpp"
#include "env/world.hpp"

using TypeWeights = std::array<float, kVehicleTypeCount>;  // indexed by index(VehicleType)

// Settings for one spawn node; anything left unset uses the global value.
struct SpawnPointConfig {
    std::optional<float> rate;                // vehicles per second from this node
    std::optional<TypeWeights> typeWeights;   // vehicle type mix at this node
};

struct SpawnerConfig {
    float rate = 0.15f;         // vehicles per second, per spawn node
    float initialSpeed = 8.0f;  // [m/s], capped at each type's maxSpeed
    int groupSize = 1;          // each arrival brings 1..groupSize vehicles, placed side by side
    float lateralGap = 0.3f;    // [m] between vehicles placed side by side
    // Relative frequency of each type. Need not sum to 1; 0 = never.
    TypeWeights typeWeights{0.5f, 0.4f, 0.1f};  // car, motorcycle, bus
    // Per spawn node overrides, keyed by node index in street.json.
    std::map<int, SpawnPointConfig> spawnPoints;
    // Physical parameters used for each type. (Which exits each type can reach is computed
    // from the widths at construction; changing widths later doesn't update it.)
    std::array<VehicleParams, kVehicleTypeCount> params{
        VehicleParams::forType(VehicleType::Car),
        VehicleParams::forType(VehicleType::Motorcycle),
        VehicleParams::forType(VehicleType::Bus),
    };

    float rateAt(int node) const;
    const TypeWeights& typeWeightsAt(int node) const;

    // Traffic format (see traffic.json): rate, initialSpeed, typeWeights, spawns, and optional
    // "vehicles" overrides of each type's physical parameters. Missing fields keep the defaults
    // above; in a "typeWeights" object, types that are not listed get weight 0. Unknown keys and
    // wrong types are errors (`where` names the source in messages).
    static SpawnerConfig fromJson(const nlohmann::json& j, const std::string& where);
    static SpawnerConfig load(const std::filesystem::path& path);
    // The same format. Vehicle parameters are written where they differ from the type's preset
    // (all of them with allVehicles).
    nlohmann::ordered_json toJson(bool allVehicles = false) const;
    // Writes toJson() to a file. Comments in an existing file are not kept. Throws on errors.
    void save(const std::filesystem::path& path) const;
};

// Live status of one spawn point (for UIs and debugging).
struct SpawnPointStatus {
    int node;
    int spawned = 0;            // vehicles spawned since the last reset
    bool waiting = false;       // vehicles are due but have not fitted in yet
    int queued = 0;             // how many
    VehicleType waitingType = VehicleType::Car;
    int waitingTarget = -1;
    float timeToNext = 0;       // [s] until the next vehicle is due (when not waiting; may be inf)
    std::array<std::vector<int>, kVehicleTypeCount> reachableExits;  // per type; empty = type can't use it
};

class Spawner {
public:
    Spawner(const RoadNetwork& road, SpawnerConfig cfg, uint64_t seed);

    void reset(uint64_t seed);
    // Returns the ids of the vehicles spawned during this call.
    std::vector<int> update(World& world, float dt);
    // Make the next vehicle at this spawn node due now (it still waits for space).
    void spawnNow(int node);
    std::vector<SpawnPointStatus> status() const;
    // Whether this type can appear at all with the current settings: some spawn point with a
    // positive rate and weight for it, and lanes it fits.
    bool canSpawn(VehicleType t) const;

    SpawnerConfig& config() { return cfg_; }
    const SpawnerConfig& config() const { return cfg_; }

private:
    struct Queued {
        VehicleType type;
        int target;
    };
    struct Source {
        int node;
        // Exits reachable from node, per vehicle type (empty: that type can't use this node).
        std::array<std::vector<int>, kVehicleTypeCount> exits;
        float timer = 0;         // seconds until the next arrival is due
        std::vector<Queued> queue;  // due, not in yet (oldest first)
        int spawned = 0;
        float rate = 0;          // rate the timer was drawn at
    };

    static constexpr size_t kMaxQueue = 16;  // per spawn point; later arrivals are dropped while it is full
    float sampleInterval(int node);
    // Sideways offsets [m, + = left] across `lane` for a vehicle of `width`, centre first, then outwards.
    std::vector<float> slots(const RoadNetwork& road, int lane, float width) const;
    std::optional<VehicleType> sampleType(const Source& s);

    SpawnerConfig cfg_;
    std::vector<Source> sources_;
    std::mt19937_64 rng_;
};
