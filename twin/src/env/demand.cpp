#include "env/demand.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "json_util.hpp"

namespace fs = std::filesystem;

namespace {

// The matched route's lanes explain the first position worse than this [m, as RoadNetwork::locate's
// cost]: the route is not used, any lane is.
constexpr float kMaxRouteCost = 4.0f;
// A clip shorter than this still takes this long, so clips without vehicles can't spin the player.
constexpr float kMinClipSeconds = 1.0f;

// Video kind -> vehicle type here.
std::optional<VehicleType> typeOfKind(const std::string& kind) {
    if (kind == "motorcycle" || kind == "motorbike" || kind == "bicycle") return VehicleType::Motorcycle;
    if (kind == "car" || kind == "van") return VehicleType::Car;
    if (kind == "bus" || kind == "truck") return VehicleType::Bus;
    return std::nullopt;
}

std::vector<int> reachableFrom(const RoadNetwork& road, int from) {
    std::vector<int> out{from};
    std::vector<bool> seen(static_cast<size_t>(road.laneCount()), false);
    seen[static_cast<size_t>(from)] = true;
    for (size_t i = 0; i < out.size(); ++i)
        for (int n : road.lane(out[i]).next)
            if (!seen[static_cast<size_t>(n)]) {
                seen[static_cast<size_t>(n)] = true;
                out.push_back(n);
            }
    return out;
}

// How the vehicle is played (see demand.hpp) and, when driven, its lanes and target. `matched`: the lanes
// of the route the measurement matched it to (empty: none).
void plan(DemandVehicle& v, const RoadNetwork& road, const std::vector<int>& matched) {
    const ScriptPath& p = *v.path;
    const size_t n = p.t.size();
    auto script = [&](const char* why) {
        v.scripted = true;
        v.reason = why;
    };
    std::vector<bool> onRoad(n);
    size_t count = 0;
    for (size_t k = 0; k < n; ++k) {
        onRoad[k] = road.onSurface(p.pos[k]);
        count += onRoad[k] ? 1 : 0;
    }
    if (n < 2) return script("too short on the road");
    if (static_cast<float>(count) < Demand::kMinRoadShare * static_cast<float>(n)) return script("mostly off the road");
    if (tr::distance(p.pos.front(), p.pos.back()) < Demand::kMinTravel) return script("standing");
    size_t i0 = 0, i1 = n - 1;
    while (!onRoad[i0]) ++i0;
    while (!onRoad[i1]) --i1;
    if (p.t[i1] - p.t[i0] < Demand::kMinDrivenSeconds) return script("too short on the road");

    // Start: the lane that best explains where and which way it goes when first on the road.
    std::vector<int> lanes = matched;
    RoadNetwork::Placement start = road.locate(p.pos[i0], p.heading[i0], lanes);
    if (lanes.empty() || start.cost > kMaxRouteCost) {
        lanes.clear();
        start = road.locate(p.pos[i0], p.heading[i0]);
    }
    if (start.lane < 0) return script("no lane");
    // Target: where it is last on the road, on a lane it can reach from the start.
    std::vector<int> ahead;
    if (!lanes.empty()) ahead.assign(std::find(lanes.begin(), lanes.end(), start.lane), lanes.end());
    else ahead = reachableFrom(road, start.lane);
    const RoadNetwork::Placement end = road.locate(p.pos[i1], p.heading[i1], ahead);
    if (end.lane < 0) return script("no lane");
    std::vector<int> route;
    if (!lanes.empty()) {
        auto a = std::find(lanes.begin(), lanes.end(), start.lane);
        auto b = std::find(a, lanes.end(), end.lane);  // there: end.lane is one of `ahead`
        route.assign(a, b + 1);
    } else {
        route = road.lanePath(start.lane, end.lane);
    }
    if (route.empty()) return script("no lane path");
    if (route.size() == 1 && end.at.s < start.at.s + 1.0f) return script("not moving along a lane");
    v.start = p.t[i0];
    v.end = p.t[i1];
    v.route = std::move(route);
    v.targetS = end.at.s;
}

// '*' (any run of characters) and '?' (one character).
bool wildcard(const std::string& name, const std::string& pattern) {
    size_t n = 0, p = 0, star = std::string::npos, mark = 0;
    while (n < name.size()) {
        if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == name[n])) { ++n; ++p; }
        else if (p < pattern.size() && pattern[p] == '*') { star = p++; mark = n; }
        else if (star != std::string::npos) { p = star + 1; n = ++mark; }
        else return false;
    }
    while (p < pattern.size() && pattern[p] == '*') ++p;
    return p == pattern.size();
}

}  // namespace

int Demand::drivenCount() const {
    return static_cast<int>(std::count_if(vehicles.begin(), vehicles.end(), [](const DemandVehicle& v) { return !v.scripted; }));
}

Demand Demand::load(const fs::path& path, const RoadNetwork& road) {
    const nlohmann::json j = jsonutil::parseFile(path);
    const std::string where = path.string();
    if (!j.is_object() || j.value("schema", "") != "twin-demand")
        throw std::runtime_error(where + ": not a twin-demand file (write one with python -m twin.measure.demand)");
    const int version = j.value("version", 0);
    if (version != 2)
        throw std::runtime_error(where + ": twin-demand version " + std::to_string(version) +
                                 "; this simulator reads version 2 (write it again with python -m twin.measure.demand)");
    Demand d;
    d.file = path;
    d.feed = j.value("feed", "");
    d.video = j.value("video", "");
    d.duration = j.value("duration_s", 0.0f);
    const float dt = j.value("sample_dt", 0.0f);
    if (!(dt > 0)) throw std::runtime_error(where + ": sample_dt must be > 0");
    std::unordered_map<std::string, int> laneByName;
    for (int i = 0; i < road.laneCount(); ++i) laneByName[road.lane(i).name] = i;

    const auto rows = j.find("vehicles");
    if (rows == j.end() || !rows->is_array()) throw std::runtime_error(where + ": vehicles must be an array");
    for (size_t k = 0; k < rows->size(); ++k) {
        const auto& a = (*rows)[k];
        try {
            DemandVehicle v;
            v.trackId = a.value("track_id", -1);
            v.kind = a.at("kind").get<std::string>();
            const float t0 = a.at("t0").get<float>();
            const auto& xz = a.at("xz");
            if (!xz.is_array() || xz.size() < 2 || xz.size() % 2 != 0)
                throw std::runtime_error("xz must be a list of x, z pairs");
            std::vector<float> times;
            std::vector<tr::Vec2> points;
            for (size_t i = 0; i + 1 < xz.size(); i += 2) {
                times.push_back(t0 + dt * static_cast<float>(i / 2));
                points.push_back({xz[i].get<float>(), xz[i + 1].get<float>()});
            }
            if (auto s = a.find("seen_speed_mps"); s != a.end() && s->is_number()) v.seenSpeed = s->get<float>();
            auto type = typeOfKind(v.kind);
            if (!type) {
                ++d.dropped["unknown kind \"" + v.kind + "\""];
                continue;
            }
            v.type = *type;
            if (v.kind != toString(*type)) ++d.mapped[v.kind + " -> " + toString(*type)];
            std::vector<int> matched;
            if (auto r = a.find("route"); r != a.end() && r->is_array())
                for (const auto& name : *r) {
                    auto lane = laneByName.find(name.get<std::string>());
                    if (lane == laneByName.end()) {  // not this street's lanes: drive it by its positions only
                        matched.clear();
                        break;
                    }
                    matched.push_back(lane->second);
                }
            v.path = std::make_shared<const ScriptPath>(ScriptPath::fromPositions(std::move(times), std::move(points)));
            plan(v, road, matched);
            if (v.scripted) ++d.scriptedWhy[v.reason];
            d.vehicles.push_back(std::move(v));
        } catch (const nlohmann::json::exception& e) {
            throw std::runtime_error(where + ": vehicles[" + std::to_string(k) + "]: " + e.what());
        } catch (const std::runtime_error& e) {
            throw std::runtime_error(where + ": vehicles[" + std::to_string(k) + "]: " + e.what());
        }
    }
    std::stable_sort(d.vehicles.begin(), d.vehicles.end(),
                     [](const DemandVehicle& x, const DemandVehicle& y) { return x.due() < y.due(); });
    for (const DemandVehicle& v : d.vehicles) d.duration = std::max(d.duration, v.path->end());
    d.duration = std::max(d.duration, kMinClipSeconds);
    return d;
}

std::vector<fs::path> Demand::expand(const std::string& pattern) {
    std::vector<fs::path> out;
    const fs::path p(pattern);
    if (pattern.find_first_of("*?") != std::string::npos) {
        fs::path dir = p.parent_path();
        if (dir.empty()) dir = ".";
        const std::string pat = p.filename().string();
        if (fs::is_directory(dir))
            for (const auto& e : fs::directory_iterator(dir))
                if (e.is_regular_file() && wildcard(e.path().filename().string(), pat)) out.push_back(e.path());
    } else if (fs::is_directory(p)) {
        for (const auto& e : fs::directory_iterator(p)) {
            const std::string name = e.path().filename().string();
            const std::string suffix = ".demand.json";
            if (e.is_regular_file() && name.size() > suffix.size() &&
                name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
                out.push_back(e.path());
        }
    } else if (fs::exists(p)) {
        out.push_back(p);
    }
    std::sort(out.begin(), out.end());
    if (out.empty()) throw std::runtime_error("demand: nothing matches \"" + pattern + "\"");
    return out;
}

// ---------------------------------------------------------------------------
// DemandPlayer
// ---------------------------------------------------------------------------

DemandPlayer::DemandPlayer(const RoadNetwork& road, std::vector<std::shared_ptr<const Demand>> clips, VehicleSpecs specs,
                           Options options)
    : road_(road), clips_(std::move(clips)), specs_(specs), options_(options) {
    if (clips_.empty()) throw std::invalid_argument("DemandPlayer: no demand clips");
    reset(options_.seed);
}

void DemandPlayer::shuffleOrder() {
    order_.resize(clips_.size());
    std::iota(order_.begin(), order_.end(), size_t{0});
    if (options_.shuffle) std::shuffle(order_.begin(), order_.end(), rng_);
}

void DemandPlayer::reset(uint64_t seed) {
    rng_.seed(seed);
    shuffleOrder();
    pos_ = next_ = 0;
    clipStart_ = 0;
    finished_ = false;
    pending_.clear();
    enteredDriven_ = enteredScripted_ = gaveUp_ = missedScripted_ = 0;
    totalDelay_ = maxDelay_ = 0;
}

std::vector<DemandPlayer::Entered> DemandPlayer::update(World& world, float dt) {
    const float due = world.time() + dt * 0.5f;
    while (!finished_) {
        const Demand& clip = current();
        while (next_ < clip.vehicles.size() && clipStart_ + clip.vehicles[next_].due() < due)
            pending_.push_back({&clip.vehicles[next_++], clipStart_});
        if (next_ < clip.vehicles.size() || due < clipStart_ + clip.duration) break;
        // This clip is over: the next one starts where it ended.
        clipStart_ += clip.duration;
        next_ = 0;
        if (pos_ + 1 < order_.size()) {
            ++pos_;
        } else if (options_.loop) {
            shuffleOrder();
            pos_ = 0;
        } else {
            finished_ = true;
        }
    }
    std::vector<Entered> out;
    std::erase_if(pending_, [&](Pending& p) { return trySpawn(world, p, out); });
    return out;
}

bool DemandPlayer::trySpawn(World& world, Pending& p, std::vector<Entered>& out) {
    const DemandVehicle& v = *p.v;
    const VehicleParams& params = specs_.of(v.type);
    const float clipTime = world.time() - p.clipStart;
    if (v.scripted) {
        if (auto id = world.spawnScripted(v.path, p.clipStart, params, v.trackId)) {
            ++enteredScripted_;
            out.push_back({*id, &v, std::max(clipTime - v.path->start(), 0.0f), 0.0f});
            return true;
        }
        if (clipTime < v.path->end()) return false;  // someone is in its way: try again next step
        ++missedScripted_;
        return true;
    }
    if (clipTime > v.end) {  // its track is over: it never found room
        ++gaveUp_;
        return true;
    }
    // Where the real vehicle is now, on the lanes still ahead of it.
    const ScriptPath::Sample now = v.path->at(std::max(clipTime, v.start));
    if (!road_.onSurface(now.pos)) return false;  // just off the road: try again next step
    const std::vector<int> ahead(v.route.begin() + static_cast<std::ptrdiff_t>(p.progress), v.route.end());
    const RoadNetwork::Placement at = road_.locate(now.pos, now.heading, ahead);
    if (at.lane < 0) return false;
    p.progress += static_cast<size_t>(std::find(ahead.begin(), ahead.end(), at.lane) - ahead.begin());
    if (p.progress + 1 == v.route.size() && at.at.s >= v.targetS - 0.5f) {  // it would leave at once
        ++gaveUp_;
        return true;
    }
    SpawnSpec spec;
    spec.route.assign(v.route.begin() + static_cast<std::ptrdiff_t>(p.progress), v.route.end());
    spec.s = at.at.s;
    spec.offset = at.at.offset;
    spec.heading = now.heading;
    spec.speed = now.speed;
    spec.targetS = v.targetS;
    spec.surfaceRule = options_.surfaceRule;
    spec.sourceId = v.trackId;
    const std::optional<int> id = world.spawnAt(spec, params);
    if (!id) return false;  // no room: try again next step
    const float delay = std::max(clipTime - v.start, 0.0f);
    ++enteredDriven_;
    totalDelay_ += delay;
    maxDelay_ = std::max(maxDelay_, delay);
    out.push_back({*id, &v, delay, spec.offset});
    return true;
}

int DemandPlayer::notDue() const {
    if (finished_) return 0;
    int n = static_cast<int>(current().vehicles.size() - next_);
    if (!options_.loop)
        for (size_t i = pos_ + 1; i < order_.size(); ++i) n += static_cast<int>(clips_[order_[i]]->vehicles.size());
    return n;
}

float DemandPlayer::length() const {
    float total = 0;
    for (const auto& c : clips_) total += c->duration;
    return total;
}

bool DemandPlayer::drives(VehicleType t) const {
    for (const auto& c : clips_)
        for (const DemandVehicle& v : c->vehicles)
            if (!v.scripted && v.type == t) return true;
    return false;
}
