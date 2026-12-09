#include "env/trajectory_recorder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

#include "env/world.hpp"

namespace {

// JSON string body: quotes, backslashes and control characters escaped.
std::string escaped(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (static_cast<unsigned char>(c) < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", c);
            out += buf;
        } else out += c;
    }
    return out;
}

std::string routeName(const RoadNetwork& road, const std::vector<int>& route) {
    std::string out;
    for (int lane : route) {
        if (!out.empty()) out += '|';
        const std::string& name = road.lane(lane).name;
        out += name.empty() ? std::to_string(lane) : name;
    }
    return out;
}

}  // namespace

TrajectoryRecorder::TrajectoryRecorder(const RoadNetwork& road, float groundY, float dt, int everySteps)
    : road_(road), groundY_(groundY), dt_(dt), every_(std::max(1, everySteps)) {}

void TrajectoryRecorder::record(const World& world) {
    if (calls_++ % every_ != 0) return;
    const float t = world.time();
    for (const Vehicle& v : world.vehicles()) {
        auto [it, isNew] = tracks_.try_emplace(v.id);
        Track& tr = it->second;
        if (isNew) {
            tr.type = v.params.type;
            tr.scripted = v.scripted();
            tr.sourceId = v.sourceId;
            order_.push_back(v.id);
        }
        tr.route = routeName(road_, v.route);  // the latest plan (a driver may change it on the way)
        float station = v.s;
        for (std::size_t k = 0; k < v.routeIdx && k < v.route.size(); ++k) station += road_.lane(v.route[k]).length;
        tr.samples.push_back({t, v.pos.x, v.pos.y, v.speed, std::cos(v.heading), std::sin(v.heading), station,
                              v.lateralOffset});
    }
}

void TrajectoryRecorder::ended(int vehicle, const std::string& termination) {
    auto it = tracks_.find(vehicle);
    if (it != tracks_.end()) it->second.termination = termination;
}

void TrajectoryRecorder::save(const std::filesystem::path& path, const std::string& feed, float duration) const {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());

    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "{\"schema\": \"vehicle-trajectories\", \"version\": 1, \"source\": \"simulation\", \"feed\": \"%s\", "
                  "\"duration_s\": %.3f, \"fps\": %.3f, \"world_coordinate_system\": \"unity_xz_metres\", \"vehicles\": [",
                  escaped(feed).c_str(), duration, 1.0 / (dt_ * static_cast<float>(every_)));
    out << buf;
    bool firstVehicle = true;
    for (int id : order_) {
        const Track& tr = tracks_.at(id);
        out << (firstVehicle ? "" : ", ") << "{\"track_id\": " << id << ", \"kind\": \"" << toString(tr.type)
            << "\", \"agent\": \"" << (tr.scripted ? "scripted" : "driven") << "\"";
        if (tr.sourceId >= 0) out << ", \"source_track_id\": " << tr.sourceId;
        out << ", \"route\": \"" << escaped(tr.route) << "\", \"termination\": \"" << tr.termination
            << "\", \"observations\": [";
        firstVehicle = false;
        for (std::size_t k = 0; k < tr.samples.size(); ++k) {
            const Sample& s = tr.samples[k];
            std::snprintf(buf, sizeof buf,
                          "%s{\"time_s\": %.3f, \"world_position\": [%.3f, %.3f, %.3f], \"speed_mps\": %.3f, "
                          "\"heading\": [%.4f, %.4f], \"station_m\": %.3f, \"offset_m\": %.3f}",
                          k ? ", " : "", s.t, s.x, groundY_, s.z, s.speed, s.hx, s.hz, s.station, s.offset);
            out << buf;
        }
        out << "]}";
    }
    out << "]}\n";
    if (!out) throw std::runtime_error("error writing " + path.string());
}
