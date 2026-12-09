#include "env/spawner.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#include "json_util.hpp"

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

float SpawnerConfig::rateAt(int node) const {
    auto it = spawnPoints.find(node);
    return it != spawnPoints.end() && it->second.rate ? *it->second.rate : rate;
}

const TypeWeights& SpawnerConfig::typeWeightsAt(int node) const {
    auto it = spawnPoints.find(node);
    return it != spawnPoints.end() && it->second.typeWeights ? *it->second.typeWeights : typeWeights;
}

namespace {

TypeWeights readWeights(const nlohmann::json& j, const std::string& where) {
    if (!j.is_object()) throw std::runtime_error(where + ": typeWeights must be an object like {\"car\": 0.5}");
    TypeWeights w{};  // unlisted types: never
    for (const auto& [name, value] : j.items()) {
        bool found = false;
        for (VehicleType t : kVehicleTypes)
            if (name == toString(t)) {
                if (!value.is_number()) throw std::runtime_error(where + "." + name + ": expected a number");
                w[static_cast<size_t>(index(t))] = value.get<float>();
                found = true;
            }
        if (!found) throw std::runtime_error(where + ": unknown vehicle type \"" + name + "\" (car, motorcycle, bus)");
    }
    return w;
}

// Overrides of one type's physical parameters, on top of its preset.
void readVehicle(const nlohmann::json& j, const std::string& where, VehicleParams& p) {
    jsonutil::Reader r(j, where);
    r.get("length", p.length);
    r.get("width", p.width);
    r.get("wheelbase", p.wheelbase);
    r.get("maxAccel", p.maxAccel);
    r.get("maxDecel", p.maxDecel);
    r.get("maxSpeed", p.maxSpeed);
    r.get("maxSteer", p.maxSteer);
    r.finish();
    if (p.length <= 0 || p.width <= 0 || p.wheelbase <= 0 || p.maxAccel <= 0 || p.maxDecel <= 0 || p.maxSpeed <= 0 ||
        p.maxSteer <= 0)
        throw std::runtime_error(where + ": vehicle parameters must be positive");
}

double num(float x) { return std::round(static_cast<double>(x) * 1000.0) / 1000.0; }

}  // namespace

SpawnerConfig SpawnerConfig::fromJson(const nlohmann::json& j, const std::string& where) {
    SpawnerConfig cfg;
    jsonutil::Reader r(j, where);
    r.get("rate", cfg.rate);
    r.get("initialSpeed", cfg.initialSpeed);
    r.get("groupSize", cfg.groupSize);
    r.get("lateralGap", cfg.lateralGap);
    if (const auto* w = r.sub("typeWeights")) cfg.typeWeights = readWeights(*w, r.path("typeWeights"));
    if (const auto* spawns = r.sub("spawns")) {
        if (!spawns->is_object()) throw std::runtime_error(r.path("spawns") + ": expected an object");
        for (const auto& [key, sp] : spawns->items()) {
            int node = 0;
            try {
                size_t used = 0;
                node = std::stoi(key, &used);
                if (used != key.size()) throw std::invalid_argument(key);
            } catch (const std::exception&) {
                throw std::runtime_error(r.path("spawns") + ": keys must be node numbers, like \"3\" (got \"" + key + "\")");
            }
            jsonutil::Reader rs(sp, r.path("spawns") + "." + key);
            SpawnPointConfig pc;
            float rate = 0;
            if (rs.get("rate", rate)) pc.rate = rate;
            if (const auto* w = rs.sub("typeWeights")) pc.typeWeights = readWeights(*w, rs.path("typeWeights"));
            rs.finish();
            cfg.spawnPoints[node] = pc;
        }
    }
    if (const auto* vehicles = r.sub("vehicles")) {
        jsonutil::Reader rv(*vehicles, r.path("vehicles"));
        for (VehicleType t : kVehicleTypes)
            if (const auto* v = rv.sub(toString(t)))
                readVehicle(*v, rv.path(toString(t)), cfg.params[static_cast<size_t>(index(t))]);
        rv.finish();
    }
    r.finish();
    if (cfg.rate < 0 || cfg.initialSpeed < 0) throw std::runtime_error(r.path("rate") + " and initialSpeed must be >= 0");
    if (cfg.groupSize < 1) throw std::runtime_error(r.path("groupSize") + " must be >= 1");
    if (cfg.lateralGap < 0) throw std::runtime_error(r.path("lateralGap") + " must be >= 0");
    return cfg;
}

SpawnerConfig SpawnerConfig::load(const std::filesystem::path& path) {
    return fromJson(jsonutil::parseFile(path), path.string() + ":");
}

nlohmann::ordered_json SpawnerConfig::toJson(bool allVehicles) const {
    using Json = nlohmann::ordered_json;  // keeps the order written below
    auto weightsJson = [&](const TypeWeights& w) {
        Json o = Json::object();
        for (VehicleType t : kVehicleTypes) o[toString(t)] = num(w[static_cast<size_t>(index(t))]);
        return o;
    };
    Json j;
    j["rate"] = num(rate);
    j["initialSpeed"] = num(initialSpeed);
    j["groupSize"] = groupSize;
    j["lateralGap"] = num(lateralGap);
    j["typeWeights"] = weightsJson(typeWeights);
    Json spawns = Json::object();
    for (const auto& [node, pc] : spawnPoints) {  // std::map: ascending node order
        Json o = Json::object();
        if (pc.rate) o["rate"] = num(*pc.rate);
        if (pc.typeWeights) o["typeWeights"] = weightsJson(*pc.typeWeights);
        if (!o.empty()) spawns[std::to_string(node)] = o;
    }
    j["spawns"] = spawns;

    Json vehicles = Json::object();
    for (VehicleType t : kVehicleTypes) {
        const VehicleParams& p = params[static_cast<size_t>(index(t))];
        const VehicleParams d = VehicleParams::forType(t);
        Json o = Json::object();
        auto field = [&](const char* name, float value, float def) {
            if (allVehicles || value != def) o[name] = num(value);
        };
        field("length", p.length, d.length);
        field("width", p.width, d.width);
        field("wheelbase", p.wheelbase, d.wheelbase);
        field("maxAccel", p.maxAccel, d.maxAccel);
        field("maxDecel", p.maxDecel, d.maxDecel);
        field("maxSpeed", p.maxSpeed, d.maxSpeed);
        field("maxSteer", p.maxSteer, d.maxSteer);
        if (!o.empty()) vehicles[toString(t)] = o;
    }
    if (!vehicles.empty()) j["vehicles"] = vehicles;
    return j;
}

void SpawnerConfig::save(const std::filesystem::path& path) const {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("traffic file: cannot write " + path.string());
    f << "// Traffic demand for street.json (saved from the viewer's Spawner panel).\n" << toJson().dump(4) << "\n";
}

// ---------------------------------------------------------------------------
// Spawner
// ---------------------------------------------------------------------------

Spawner::Spawner(const RoadNetwork& road, SpawnerConfig cfg, uint64_t seed) : cfg_(cfg) {
    for (int node : road.spawns()) {
        Source src{};
        src.node = node;
        bool any = false;
        for (VehicleType t : kVehicleTypes) {
            auto& exits = src.exits[static_cast<size_t>(index(t))];
            exits = road.reachableExits(node, cfg_.params[static_cast<size_t>(index(t))].width);
            any = any || !exits.empty();
        }
        if (any) sources_.push_back(std::move(src));
    }
    reset(seed);
}

void Spawner::reset(uint64_t seed) {
    rng_.seed(seed);
    for (Source& s : sources_) {
        s.timer = sampleInterval(s.node);
        s.rate = cfg_.rateAt(s.node);
        s.queue.clear();
        s.spawned = 0;
    }
}

void Spawner::spawnNow(int node) {
    for (Source& s : sources_)
        if (s.node == node) s.timer = 0;
}

bool Spawner::canSpawn(VehicleType t) const {
    const size_t i = static_cast<size_t>(index(t));
    for (const Source& s : sources_)
        if (!s.exits[i].empty() && cfg_.rateAt(s.node) > 0 && cfg_.typeWeightsAt(s.node)[i] > 0) return true;
    return false;
}

std::vector<SpawnPointStatus> Spawner::status() const {
    std::vector<SpawnPointStatus> out;
    for (const Source& s : sources_) {
        SpawnPointStatus st;
        st.node = s.node;
        st.spawned = s.spawned;
        st.waiting = !s.queue.empty();
        st.queued = static_cast<int>(s.queue.size());
        if (st.waiting) {
            st.waitingType = s.queue.front().type;
            st.waitingTarget = s.queue.front().target;
        }
        st.timeToNext = s.timer;
        st.reachableExits = s.exits;
        out.push_back(std::move(st));
    }
    return out;
}

float Spawner::sampleInterval(int node) {
    float rate = cfg_.rateAt(node);
    if (rate <= 0) return std::numeric_limits<float>::infinity();
    return std::exponential_distribution<float>(rate)(rng_);
}

std::optional<VehicleType> Spawner::sampleType(const Source& s) {
    const TypeWeights& weights = cfg_.typeWeightsAt(s.node);
    auto weight = [&](VehicleType t) {
        size_t i = static_cast<size_t>(index(t));
        return s.exits[i].empty() ? 0.0f : std::max(weights[i], 0.0f);
    };
    float total = 0;
    for (VehicleType t : kVehicleTypes) total += weight(t);
    if (total <= 0) return std::nullopt;
    float r = std::uniform_real_distribution<float>(0, total)(rng_);
    std::optional<VehicleType> last;
    for (VehicleType t : kVehicleTypes) {
        if (weight(t) <= 0) continue;
        last = t;
        r -= weight(t);
        if (r < 0) return t;
    }
    return last;
}

std::vector<float> Spawner::slots(const RoadNetwork& road, int lane, float width) const {
    constexpr float kMargin = 0.3f;  // [m] between a body and the lane's edges
    const float usable = road.lane(lane).width - 2.0f * kMargin;
    const float pitch = width + std::max(cfg_.lateralGap, 0.0f);
    const int n = std::max(1, static_cast<int>(std::floor((usable + cfg_.lateralGap) / pitch)));
    std::vector<float> out;
    for (int k = 0; k < n; ++k) out.push_back((static_cast<float>(k) - 0.5f * static_cast<float>(n - 1)) * pitch);
    std::stable_sort(out.begin(), out.end(), [](float a, float b) { return std::abs(a) < std::abs(b); });
    return out;
}

std::vector<int> Spawner::update(World& world, float dt) {
    std::vector<int> spawned;
    const RoadNetwork& road = world.road();
    for (Source& s : sources_) {
        // Rate changed (e.g. from the UI): rescale the remaining wait. Arrivals are memoryless, so this is
        // the same as having drawn it at the new rate.
        const float rate = cfg_.rateAt(s.node);
        if (rate != s.rate) {
            s.timer = s.rate > 0 && rate > 0 && std::isfinite(s.timer) ? s.timer * s.rate / rate : sampleInterval(s.node);
            s.rate = rate;
        }
        // Arrivals due by now (several can fall into one step), each bringing 1..groupSize vehicles.
        s.timer -= dt;
        while (s.timer <= 0) {
            const int group = std::uniform_int_distribution<int>(1, std::max(cfg_.groupSize, 1))(rng_);
            for (int k = 0; k < group && s.queue.size() < kMaxQueue; ++k) {
                auto type = sampleType(s);
                if (!type) break;  // no allowed type here (all weights 0)
                const auto& exits = s.exits[static_cast<size_t>(index(*type))];
                s.queue.push_back({*type, exits[std::uniform_int_distribution<size_t>(0, exits.size() - 1)(rng_)]});
            }
            const float next = sampleInterval(s.node);
            if (!std::isfinite(next)) { s.timer = next; break; }
            s.timer += next;
        }
        // Put in as many queued vehicles as fit, side by side across the lane (oldest first).
        for (size_t q = 0; q < s.queue.size();) {
            const Queued& v = s.queue[q];
            const VehicleParams& params = cfg_.params[static_cast<size_t>(index(v.type))];
            SpawnSpec spec;
            spec.route = road.routeFromNode(s.node, v.target, params.width);
            spec.speed = std::min(cfg_.initialSpeed, params.maxSpeed);
            if (spec.route.empty()) { s.queue.erase(s.queue.begin() + static_cast<long>(q)); continue; }  // unreachable
            std::optional<int> id;
            for (float offset : slots(road, spec.route.front(), params.width)) {
                spec.offset = offset;
                // off the centre line: off the road only when it leaves the paved surface (as video-replayed vehicles)
                spec.surfaceRule = offset != 0.0f;
                if ((id = world.spawnAt(spec, params))) break;
            }
            if (!id) { ++q; continue; }
            spawned.push_back(*id);
            ++s.spawned;
            s.queue.erase(s.queue.begin() + static_cast<long>(q));
        }
    }
    return spawned;
}
