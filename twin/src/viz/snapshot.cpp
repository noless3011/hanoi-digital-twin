#include "viz/snapshot.hpp"

#include <unordered_map>

namespace viz {

const VehicleView* WorldSnapshot::find(int id) const {
    for (const VehicleView& v : vehicles)
        if (v.id == id) return &v;
    return nullptr;
}

WorldSnapshot makeSnapshot(const World& world) {
    WorldSnapshot s;
    s.time = world.time();
    s.events = world.lastEvents();
    s.vehicles.reserve(world.vehicles().size());
    for (const Vehicle& v : world.vehicles())
        s.vehicles.push_back({v.id, v.params.type, v.pos, v.heading, v.speed, v.steer, v.params.length, v.params.width,
                              v.params.wheelbase, v.params.maxSpeed, v.lane, v.crashed, v.scripted()});
    return s;
}

WorldSnapshot interpolate(const WorldSnapshot& a, const WorldSnapshot& b, float t) {
    std::unordered_map<int, const VehicleView*> prev;
    for (const VehicleView& v : a.vehicles) prev[v.id] = &v;

    WorldSnapshot out;
    out.time = a.time + (b.time - a.time) * t;
    out.events = b.events;
    out.vehicles.reserve(b.vehicles.size());
    for (const VehicleView& v : b.vehicles) {
        VehicleView r = v;
        if (auto it = prev.find(v.id); it != prev.end()) {
            const VehicleView& p = *it->second;
            r.pos = tr::lerp(p.pos, v.pos, t);
            float dh = v.heading - p.heading;
            while (dh > tr::kPi) dh -= 2 * tr::kPi;
            while (dh < -tr::kPi) dh += 2 * tr::kPi;
            r.heading = p.heading + dh * t;
            r.speed = p.speed + (v.speed - p.speed) * t;
        }
        out.vehicles.push_back(r);
    }
    return out;
}

}  // namespace viz
