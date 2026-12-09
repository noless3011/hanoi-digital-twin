#pragma once
// TrajectoryRecorder: writes a run as a vehicle-trajectories JSON, the schema video tracking exports.
// Unity's TrajectoryPlayer (simulation/Assets/Scripts/Replay/TrajectoryPlayer.cs) plays it back, and the
// Python measurement code (twin/measure: tracks.load, image.from_simulation_file) reads it like a video.
//
//   {"schema": "vehicle-trajectories", "version": 1, "source": "simulation", "feed": <scene>,
//    "duration_s", "fps", "world_coordinate_system": "unity_xz_metres",
//    "vehicles": [{"track_id", "kind", "agent": "driven" | "scripted", "source_track_id" (the video track it
//                  replays, if any), "route": "<lane name>|<lane name>|...",
//                  "termination": "exited" | "crashed" | "off_road" | "stuck" | "timed_out" | "end_of_run",
//                  "observations": [{"time_s", "world_position": [x, ground y, z], "speed_mps",
//                                    "heading": [unit x, unit z], "station_m", "offset_m"}]}]}
//
// station_m is the distance along the vehicle's whole route (lanes before the current one plus s on it),
// offset_m its distance from the lane centre line (+ = left). Each sample is the state at time_s.

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "env/road.hpp"
#include "env/vehicle.hpp"

class World;

class TrajectoryRecorder {
public:
    // `road` must outlive the recorder. `everySteps`: keep one sample every that many record() calls.
    TrajectoryRecorder(const RoadNetwork& road, float groundY, float dt, int everySteps = 1);

    // Sample every vehicle on the road at world.time(). Call once per simulation step, after World::step.
    void record(const World& world);
    // How a vehicle left the road (otherwise it is "end_of_run").
    void ended(int vehicle, const std::string& termination);

    void save(const std::filesystem::path& path, const std::string& feed, float duration) const;
    std::size_t vehicleCount() const { return order_.size(); }

private:
    struct Sample {
        float t, x, z, speed, hx, hz, station, offset;
    };
    struct Track {
        VehicleType type;
        bool scripted = false;   // played back as recorded (else driven)
        int sourceId = -1;       // the video track it replays (-1: none)
        std::string route;
        std::string termination = "end_of_run";
        std::vector<Sample> samples;
    };

    const RoadNetwork& road_;
    float groundY_;
    float dt_;
    int every_;
    long long calls_ = 0;
    std::unordered_map<int, Track> tracks_;
    std::vector<int> order_;  // vehicle ids in order of first appearance
};
