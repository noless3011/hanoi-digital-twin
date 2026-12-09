#pragma once
// WorldSnapshot: a cheap, self-contained copy of what the renderers need from a World.
// Renderers draw snapshots, never the World itself, so the same code works when the
// simulation runs on another thread (training) or is replayed.

#include <vector>

#include "common.hpp"
#include "env/world.hpp"

namespace viz {

struct VehicleView {
    int id;
    VehicleType type;
    tr::Vec2 pos;
    float heading;
    float speed;
    float steer;
    float length, width, wheelbase, maxSpeed;
    int lane;
    bool crashed;  // a wreck held on the road
    bool scripted; // played back as recorded on video, not driven
};

struct WorldSnapshot {
    float time = 0;
    std::vector<VehicleView> vehicles;
    std::vector<WorldEvent> events;  // events of the step that produced this snapshot

    const VehicleView* find(int id) const;
};

WorldSnapshot makeSnapshot(const World& world);

// Blend two consecutive snapshots (t in [0,1]) for smooth motion between sim steps.
// Vehicles only in `b` are taken as is; events come from `b`.
WorldSnapshot interpolate(const WorldSnapshot& a, const WorldSnapshot& b, float t);

}  // namespace viz
