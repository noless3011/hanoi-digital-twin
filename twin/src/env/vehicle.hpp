#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "common.hpp"

enum class VehicleType { Car, Motorcycle, Bus };
inline constexpr int kVehicleTypeCount = 3;
inline constexpr std::array<VehicleType, kVehicleTypeCount> kVehicleTypes{
    VehicleType::Car, VehicleType::Motorcycle, VehicleType::Bus};

inline const char* toString(VehicleType t) {
    switch (t) {
        case VehicleType::Car: return "car";
        case VehicleType::Motorcycle: return "motorcycle";
        case VehicleType::Bus: return "bus";
    }
    return "?";
}
inline constexpr int index(VehicleType t) { return static_cast<int>(t); }

struct VehicleParams {
    VehicleType type = VehicleType::Car;
    float length = 4.5f;     // [m]
    float width = 1.9f;      // [m]
    float wheelbase = 2.7f;  // [m]  for the bicycle model
    float maxAccel = 3.0f;   // [m/s²]  accel commands are clipped to [-maxDecel, maxAccel]
    float maxDecel = 8.0f;   // [m/s²]
    float maxSpeed = 20.0f;  // [m/s]
    float maxSteer = 0.6f;   // [rad]   steer commands are clipped to [-maxSteer, maxSteer]

    // Typical physical parameters for each vehicle type.
    static constexpr VehicleParams forType(VehicleType t) {
        switch (t) {
            case VehicleType::Motorcycle: return {t, 2.0f, 0.8f, 1.3f, 4.0f, 7.0f, 18.0f, 0.7f};
            case VehicleType::Bus: return {t, 12.0f, 2.5f, 6.5f, 1.2f, 5.0f, 15.0f, 0.6f};
            case VehicleType::Car: break;
        }
        return {};
    }
};

// A recorded path, e.g. a vehicle seen on video: positions at increasing times, with the speed and
// direction of motion they imply. A scripted vehicle (World::spawnScripted) plays one back as is.
struct ScriptPath {
    std::vector<float> t;         // [s], increasing
    std::vector<tr::Vec2> pos;
    std::vector<float> heading;   // [rad] direction of motion; held through standstills
    std::vector<float> speed;     // [m/s]

    struct Sample {
        tr::Vec2 pos;
        float heading = 0, speed = 0;
    };

    bool empty() const { return t.empty(); }
    float start() const { return t.front(); }
    float end() const { return t.back(); }

    // The state at `time` (linear between samples, clamped to the ends).
    Sample at(float time) const {
        if (t.size() == 1 || time <= t.front()) return {pos.front(), heading.front(), speed.front()};
        if (time >= t.back()) return {pos.back(), heading.back(), speed.back()};
        size_t k = static_cast<size_t>(std::upper_bound(t.begin(), t.end(), time) - t.begin());  // t[k-1] <= time < t[k]
        float f = (time - t[k - 1]) / std::max(t[k] - t[k - 1], 1e-6f);
        float dh = heading[k] - heading[k - 1];
        while (dh > tr::kPi) dh -= 2 * tr::kPi;
        while (dh < -tr::kPi) dh += 2 * tr::kPi;
        return {tr::lerp(pos[k - 1], pos[k], f), heading[k - 1] + dh * f, speed[k - 1] + (speed[k] - speed[k - 1]) * f};
    }

    // Speeds and headings from the positions (central differences). Below `movingSpeed` the heading
    // is the last one while moving (the first one before the vehicle first moves).
    static ScriptPath fromPositions(std::vector<float> times, std::vector<tr::Vec2> points, float movingSpeed = 0.5f) {
        ScriptPath p;
        p.t = std::move(times);
        p.pos = std::move(points);
        const size_t n = p.pos.size();
        p.heading.assign(n, 0.0f);
        p.speed.assign(n, 0.0f);
        std::vector<bool> moving(n, false);
        for (size_t i = 0; i < n && n > 1; ++i) {
            size_t a = i > 0 ? i - 1 : 0, b = i + 1 < n ? i + 1 : n - 1;
            tr::Vec2 d = p.pos[b] - p.pos[a];
            float dt = std::max(p.t[b] - p.t[a], 1e-6f);
            p.speed[i] = d.length() / dt;
            moving[i] = p.speed[i] >= movingSpeed;
            if (moving[i]) p.heading[i] = d.angle();
        }
        // Hold the heading through standstills: forward from the last moving sample, and before the first
        // one, the first moving heading (or the overall direction of travel if it never moves).
        size_t first = n;
        for (size_t i = 0; i < n; ++i)
            if (moving[i]) { first = i; break; }
        float held = first < n ? p.heading[first] : (n > 1 ? (p.pos.back() - p.pos.front()).angle() : 0.0f);
        for (size_t i = 0; i < n; ++i) {
            if (moving[i]) held = p.heading[i];
            else p.heading[i] = held;
        }
        return p;
    }
};

// What a controller sends to the world. This is the whole control interface.
struct VehicleCommand {
    float accel = 0.0f;  // longitudinal acceleration [m/s²]
    float steer = 0.0f;  // front-wheel steering angle [rad], + = turn left. Rotates the vehicle
                         // (changes its tilt relative to the lane) as it drives.
    int nextLane = -1;   // successor lane to take at the end of the current lane (-1 = keep planned route)
};

// Vehicle state, owned by World.
// Motion is a kinematic bicycle model in the top-down (x, z) plane: `pos` and `heading` are
// the real state. After each step the vehicle is projected onto its lane, giving the
// lane-relative coordinates (s, lateralOffset, headingError).
struct Vehicle {
    int id = -1;
    VehicleParams params;

    // World state
    tr::Vec2 pos;
    float heading = 0;  // atan2(dz, dx)
    float speed = 0;
    float accel = 0;    // applied last step (after clipping)
    float steer = 0;    // applied last step (after clipping)

    // Lane-relative state (derived from pos/heading)
    int lane = -1;
    float s = 0;              // distance along the lane centre line [m]
    float lateralOffset = 0;  // signed distance from the centre line [m], + = left
    float headingError = 0;   // heading minus lane direction [rad], + = tilted left

    // Route
    int destination = -1;     // target node (usually an exit)
    std::vector<int> route;   // planned lanes; route[routeIdx] == lane
    std::size_t routeIdx = 0;
    // Where it leaves the road: on reaching targetS along targetLane (the last lane of its route), wherever
    // that is (World::spawnAt). targetLane < 0: at the end of its route, if that is an exit.
    int targetLane = -1;
    float targetS = 0;
    // It started outside its lane (placed where it was seen): until its centre is inside the lane, it is
    // off the road only when it leaves the paved surface.
    bool outsideLane = false;
    // Off the road only when it leaves the paved surface, wherever it is (a vehicle replayed from video:
    // real riders use the whole road), whatever the world's rule (World::setOffRoadOnSurface).
    bool surfaceRule = false;

    // Scripted: plays `script` back as recorded instead of being driven (World::spawnScripted). Its path
    // time 0 is world time scriptStart. Off the lane network its lane is -1.
    std::shared_ptr<const ScriptPath> script;
    float scriptStart = 0;
    bool scripted() const { return script != nullptr; }
    int sourceId = -1;        // what it replays, e.g. the video track id (-1: none)

    VehicleCommand command;   // last command received (held until replaced)

    float spawnTime = 0;
    float odometer = 0;       // total distance driven [m]

    // Where it has been: a position (with its time) at least every kTrailInterval seconds, the last
    // kTrailSize of them (ring buffer, trail[trailHead] = newest). At spawn it is filled as if it had
    // driven in straight at its initial speed. Read it with pastPosition().
    static constexpr int kTrailSize = 40;
    static constexpr float kTrailInterval = 0.2f;   // [s]  -> at least 40 * 0.2 = 8 s of history
    std::array<tr::Vec2, kTrailSize> trail{};
    std::array<float, kTrailSize> trailTime{};      // when each trail point was recorded
    int trailHead = 0;
    // Position `seconds` before `now`, interpolated between trail points (the oldest point if the
    // trail doesn't reach that far back).
    tr::Vec2 pastPosition(float now, float seconds) const {
        const float t = now - seconds;
        auto at = [&](int k) { return static_cast<size_t>((trailHead - k + kTrailSize) % kTrailSize); };
        if (t >= trailTime[at(0)]) {  // between the newest point and now
            float span = now - trailTime[at(0)];
            float f = span > 1e-6f ? (t - trailTime[at(0)]) / span : 0.0f;
            return trail[at(0)] + (pos - trail[at(0)]) * f;
        }
        for (int k = 0; k + 1 < kTrailSize; ++k) {
            size_t newer = at(k), older = at(k + 1);
            if (trailTime[older] <= t) {
                float span = trailTime[newer] - trailTime[older];
                float f = span > 1e-6f ? (t - trailTime[older]) / span : 0.0f;
                return trail[older] + (trail[newer] - trail[older]) * f;
            }
        }
        return trail[at(kTrailSize - 1)];
    }

    // Crashed and held on the road as a stopped obstacle (World::setCrashHoldSeconds > 0).
    // It no longer moves or takes commands, and is removed crashHoldSeconds after the crash.
    bool crashed = false;
    float crashTime = 0;

    int plannedNextLane() const { return routeIdx + 1 < route.size() ? route[routeIdx + 1] : -1; }
};
