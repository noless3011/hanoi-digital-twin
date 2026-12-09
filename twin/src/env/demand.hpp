#pragma once
// Demand from video: every vehicle the video tracked is put into the simulation where and when it was
// seen. There is no random traffic.
//
// A demand file (one clip) is written by the Python measurement code (python -m twin.measure.demand):
//   {"schema": "twin-demand", "version": 2, "feed", "video", "duration_s", "sample_dt",
//    "vehicles": [{"track_id", "kind", "t0", "route": ["Lane 2", "Lane 13", ...] or null,
//                  "seen_speed_mps": 7.1 or null, "xz": [x0, z0, x1, z1, ...]}]}
// One entry per (stitched) track: its smoothed ground positions [Unity x, z, metres] every sample_dt
// seconds from t0 (clip time = video time), the route the measurement matched it to (lane names of the
// street file, which is exported from the same Unity scene; null when it follows no drawn route) and its
// free speed on video.
//
// How each vehicle is played (Demand::load decides):
//   driven     it travels (at least kMinTravel metres) and is on the paved road for at least half of its
//              track and at least kMinDrivenSeconds: it enters where it is first seen on the road, at
//              that time, at the speed and heading seen, and leaves where it is last seen on the road
//              (its target, anywhere). In between the driver model drives it along the lanes from the
//              one it starts on to the one it leaves on (the matched route's, else the shortest path).
//              If its spot is taken when it is due, it tries again every step at where the real vehicle
//              is by then, until its track ends (then it gives up).
//   scripted   anything else - off the road (sidewalks, parking), standing, too short to drive: it is
//              played back exactly as recorded (World::spawnScripted). Drivers see it and must avoid it.
//
// Video kinds are mapped to the simulator's three types: bicycle -> motorcycle, van -> car, truck -> bus.

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "env/road.hpp"
#include "env/vehicle.hpp"
#include "env/vehicle_specs.hpp"
#include "env/world.hpp"

struct DemandVehicle {
    int trackId = -1;
    std::string kind;                         // as on video
    VehicleType type = VehicleType::Motorcycle;
    std::shared_ptr<const ScriptPath> path;   // as seen; times in clip seconds
    std::optional<float> seenSpeed;           // its free speed on video [m/s]
    bool scripted = false;                    // played back as recorded (else driven)
    std::string reason;                       // scripted: why
    // Driven: when it is on the road, the lanes it drives, and where along the last one it leaves.
    float start = 0, end = 0;                 // [clip s] first / last seen on the road
    std::vector<int> route;
    float targetS = 0;

    float due() const { return scripted ? path->start() : start; }
};

struct Demand {
    static constexpr float kMinTravel = 3.0f;          // [m] first to last position: less is standing
    static constexpr float kMinRoadShare = 0.5f;       // share of its samples on the paved road
    static constexpr float kMinDrivenSeconds = 1.0f;   // [s] on the road

    std::filesystem::path file;
    std::string feed, video;
    float duration = 0;                        // [s] clip length
    std::vector<DemandVehicle> vehicles;       // in order of due time
    std::map<std::string, int> scriptedWhy;    // reason -> count
    std::map<std::string, int> mapped;         // "van -> car" -> count
    std::map<std::string, int> dropped;        // reason -> count

    int drivenCount() const;
    int scriptedCount() const { return static_cast<int>(vehicles.size()) - drivenCount(); }

    static Demand load(const std::filesystem::path& path, const RoadNetwork& road);
    // A file, a folder (its *.demand.json, by name) or a file pattern with * (in the file name only).
    // Throws if nothing matches.
    static std::vector<std::filesystem::path> expand(const std::string& pattern);
};

// Plays demand clips into a world, one after another: a clip starts when the previous one's duration is
// over (vehicles of the previous clip still on the road just carry on). With `loop` it starts again after
// the last clip, in a new order if `shuffle`.
class DemandPlayer {
public:
    struct Options {
        bool loop = false;
        bool shuffle = false;   // play the clips in a random order (seeded), anew on every pass
        uint64_t seed = 1;
        // Driven vehicles are off the road only when they leave the paved surface, not their lane (real
        // riders use the whole road). false: the world's rule (World::setOffRoadOnSurface), as in training.
        bool surfaceRule = true;
    };

    DemandPlayer(const RoadNetwork& road, std::vector<std::shared_ptr<const Demand>> clips, VehicleSpecs specs,
                 Options options);

    struct Entered {
        int vehicle;
        const DemandVehicle* source;
        float delay;    // [s] later than seen, waiting for room (driven)
        float offset;   // [m] where it entered, left of its lane's centre (driven)
    };
    // Puts in the vehicles due by the middle of this step (call before World::step).
    std::vector<Entered> update(World& world, float dt);
    // From the start again (after World::reset), clips reshuffled with this seed.
    void reset(uint64_t seed);

    // Since the last reset:
    int enteredDriven() const { return enteredDriven_; }
    int enteredScripted() const { return enteredScripted_; }
    int gaveUp() const { return gaveUp_; }          // driven ones that never found room before their track ended
    int missedRecordings() const { return missedScripted_; }  // scripted ones never in (no room until their path ended)
    float totalDelay() const { return totalDelay_; }
    float maxDelay() const { return maxDelay_; }
    int waiting() const { return static_cast<int>(pending_.size()); }  // due, not in yet
    int notDue() const;                             // still to come this pass
    bool finished() const { return finished_; }     // every clip played (never with loop)
    float length() const;                           // all clips, once [s]
    const Demand& current() const { return *clips_[order_[pos_]]; }
    float clipStart() const { return clipStart_; }
    // Whether any clip has a driven vehicle of this type.
    bool drives(VehicleType t) const;
    size_t clipCount() const { return clips_.size(); }
    size_t clipNumber() const { return pos_; }      // of the current clip in this pass, from 0

private:
    struct Pending {
        const DemandVehicle* v;
        float clipStart;      // world time of its clip's time 0
        size_t progress = 0;  // route lanes it has passed (driven)
    };
    bool trySpawn(World& world, Pending& p, std::vector<Entered>& out);  // true: done with it
    void shuffleOrder();

    const RoadNetwork& road_;
    std::vector<std::shared_ptr<const Demand>> clips_;
    VehicleSpecs specs_;
    Options options_;
    std::mt19937_64 rng_;
    std::vector<size_t> order_;
    size_t pos_ = 0, next_ = 0;
    float clipStart_ = 0;
    bool finished_ = false;
    std::vector<Pending> pending_;
    int enteredDriven_ = 0, enteredScripted_ = 0, gaveUp_ = 0, missedScripted_ = 0;
    float totalDelay_ = 0, maxDelay_ = 0;
};
