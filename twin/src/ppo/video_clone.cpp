#include "ppo/video_clone.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "env/demand.hpp"
#include "env/json_loader.hpp"
#include "env/road.hpp"
#include "env/vehicle_specs.hpp"
#include "env/world.hpp"
#include "json_util.hpp"
#include "ppo/checkpoint.hpp"
#include "ppo/network.hpp"
#include "ppo/observation.hpp"
#include "ppo/train_config.hpp"

namespace ppo {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Print = std::function<void(const std::string&)>;

namespace {

float secondsSince(Clock::time_point t) { return std::chrono::duration<float>(Clock::now() - t).count(); }
float wrapAngle(float a) {
    while (a > tr::kPi) a -= 2 * tr::kPi;
    while (a < -tr::kPi) a += 2 * tr::kPi;
    return a;
}

std::vector<fs::path> expandAll(const nlohmann::json& j, const fs::path& base, const std::string& where) {
    std::vector<std::string> items;
    if (j.is_string()) items.push_back(j.get<std::string>());
    else if (j.is_array()) items = j.get<std::vector<std::string>>();
    else throw std::runtime_error(where + ": a path or a list of paths");
    std::vector<fs::path> out;
    for (const std::string& s : items) {
        fs::path p(s);
        if (p.is_relative()) p = base / p;
        for (const fs::path& f : Demand::expand(p.lexically_normal().string())) out.push_back(f);
    }
    return out;
}

}  // namespace

VideoCloneSpec VideoCloneSpec::load(const fs::path& path, const fs::path& defaultStreet, const fs::path& defaultVehicles) {
    nlohmann::json j = jsonutil::parseFile(path);
    const fs::path base = fs::absolute(path).parent_path();
    const std::string where = path.string() + ":";
    auto resolve = [&](const std::string& s) {
        fs::path p(s);
        return (p.is_relative() ? base / p : p).lexically_normal();
    };
    VideoCloneSpec c;
    c.street = defaultStreet;
    c.vehicles = defaultVehicles;
    jsonutil::Reader r(j, where);
    std::string s;
    if (r.get("street", s)) c.street = resolve(s);
    if (r.get("vehicles", s)) c.vehicles = resolve(s);
    if (!r.get("output", s)) throw std::runtime_error(where + " output is required");
    c.output = resolve(s);
    if (r.get("init", s)) c.init = resolve(s);
    const auto* d = r.sub("demand");
    if (!d) throw std::runtime_error(where + " demand is required (the training clips' *.demand.json)");
    c.demand = expandAll(*d, base, r.path("demand"));
    if (const auto* e = r.sub("evalDemand")) c.evalDemand = expandAll(*e, base, r.path("evalDemand"));
    r.get("seed", c.seed);
    r.get("dropBeforeFailure", c.dropBeforeFailure);
    r.get("overtime", c.overtime);
    r.get("samplesPerType", c.samplesPerType);
    if (const auto* n = r.sub("network")) {
        jsonutil::Reader rn(*n, r.path("network"));
        if (const auto* h = rn.sub("hidden")) c.hidden = h->get<std::vector<int>>();
        rn.get("lstm", c.lstm);
        rn.finish();
    }
    if (const auto* t = r.sub("teacher")) {
        jsonutil::Reader rt(*t, r.path("teacher"));
        rt.get("maxLead", c.teacher.maxLead);
        rt.get("gapTime", c.teacher.gapTime);
        rt.get("speedTau", c.teacher.speedTau);
        rt.get("lookTime", c.teacher.lookTime);
        rt.get("minLook", c.teacher.minLook);
        rt.get("accelWindow", c.teacher.accelWindow);
        rt.finish();
    }
    if (const auto* k = r.sub("clone")) {
        jsonutil::Reader rc(*k, r.path("clone"));
        CloneConfig& cc = c.clone;
        rc.get("epochs", cc.epochs);
        rc.get("learningRate", cc.learningRate);
        rc.get("minibatchSize", cc.minibatchSize);
        rc.get("sequenceLength", cc.sequenceLength);
        rc.get("validation", cc.validation);
        rc.get("maxGradNorm", cc.maxGradNorm);
        rc.get("patience", cc.patience);
        if (const auto* ls = rc.sub("logStd"))
            cc.logStd = ls->is_number() ? std::vector<float>{ls->get<float>()} : ls->get<std::vector<float>>();
        rc.finish();
    }
    if (const auto* g = r.sub("dagger")) {
        jsonutil::Reader rd(*g, r.path("dagger"));
        rd.get("rounds", c.dagger.rounds);
        rd.get("samplesPerType", c.dagger.samplesPerType);
        if (const auto* b = rd.sub("beta"))
            c.dagger.beta = b->is_number() ? std::vector<float>{b->get<float>()} : b->get<std::vector<float>>();
        rd.finish();
    }
    r.finish();
    auto check = [&](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error(where + " " + what);
    };
    check(!c.demand.empty(), "demand matched no files");
    check(c.dagger.rounds >= 0, "dagger.rounds must be >= 0");
    check(!c.dagger.beta.empty(), "dagger.beta needs a value");
    for (float b : c.dagger.beta) check(b >= 0 && b <= 1, "dagger.beta values must be in [0, 1]");
    check(c.clone.epochs >= 1 && c.clone.learningRate > 0 && c.clone.minibatchSize >= 2 && c.clone.patience >= 1,
          "clone: epochs >= 1, learningRate > 0, minibatchSize >= 2, patience >= 1");
    check(c.clone.validation > 0 && c.clone.validation < 1, "clone.validation must be in (0, 1)");
    check(c.clone.logStd.size() == 1 || c.clone.logStd.size() == static_cast<size_t>(kActionSize),
          "clone.logStd: one number, or one per action [longitudinal, steering]");
    check(c.teacher.gapTime > 0 && c.teacher.speedTau > 0 && c.teacher.accelWindow > 0, "teacher times must be > 0");
    return c;
}

namespace {

// ---------------------------------------------------------------------------
// The teacher: follow the vehicle's own video track
// ---------------------------------------------------------------------------

struct TrackGeometry {
    const ScriptPath* path = nullptr;
    std::vector<float> arc;  // distance along the track at each sample [m]

    explicit TrackGeometry(const ScriptPath& p) : path(&p), arc(p.pos.size(), 0.0f) {
        for (size_t i = 1; i < arc.size(); ++i) arc[i] = arc[i - 1] + tr::distance(p.pos[i - 1], p.pos[i]);
    }
    size_t indexAt(float t) const {
        const auto& ts = path->t;
        size_t k = static_cast<size_t>(std::upper_bound(ts.begin(), ts.end(), t) - ts.begin());
        return k == 0 ? 0 : k - 1;
    }
    float arcAt(float t) const {
        const auto& ts = path->t;
        if (ts.size() == 1 || t <= ts.front()) return 0;
        if (t >= ts.back()) return arc.back();
        size_t k = indexAt(t);
        float f = (t - ts[k]) / std::max(ts[k + 1] - ts[k], 1e-6f);
        return arc[k] + (arc[k + 1] - arc[k]) * f;
    }
    // The point `s` metres along the track (past its end: straight on along its last heading).
    tr::Vec2 pointAt(float s) const {
        const auto& pos = path->pos;
        if (s <= 0 || pos.size() == 1) return pos.front();
        if (s >= arc.back()) return pos.back() + tr::Vec2::fromAngle(path->heading.back(), s - arc.back());
        size_t k = static_cast<size_t>(std::upper_bound(arc.begin(), arc.end(), s) - arc.begin()) - 1;
        float f = (s - arc[k]) / std::max(arc[k + 1] - arc[k], 1e-6f);
        return tr::lerp(pos[k], pos[k + 1], f);
    }
    // Nearest point of the track to x, on segments from-3 .. from+40. Returns (distance along, segment).
    std::pair<float, size_t> project(tr::Vec2 x, size_t from) const {
        const auto& pos = path->pos;
        if (pos.size() < 2) return {0.0f, 0};
        size_t lo = from > 3 ? from - 3 : 0, hi = std::min(pos.size() - 2, from + 40);
        float best = std::numeric_limits<float>::infinity(), bestS = 0;
        size_t bestK = lo;
        for (size_t k = lo; k <= hi; ++k) {
            tr::Vec2 a = pos[k], d = pos[k + 1] - a;
            float len2 = d.lengthSq();
            float f = len2 > 1e-8f ? std::clamp((x - a).dot(d) / len2, 0.0f, 1.0f) : 0.0f;
            float dist = tr::distanceSq(x, a + d * f);
            if (dist < best) {
                best = dist;
                bestS = arc[k] + (arc[k + 1] - arc[k]) * f;
                bestK = k;
            }
        }
        return {bestS, bestK};
    }
};

VehicleCommand videoTeacher(const Vehicle& v, const TrackGeometry& g, size_t& idx, float clipTime, const VideoTeacherConfig& c) {
    const ScriptPath& p = *g.path;
    auto [sv, k] = g.project(v.pos, idx);
    idx = k;
    const float lead = g.arcAt(clipTime) - sv;  // how far the real vehicle is ahead of me along its track
    const float e = std::clamp(lead, -c.maxLead, c.maxLead);
    float aTrack = (p.at(clipTime + c.accelWindow).speed - p.at(clipTime - c.accelWindow).speed) / (2 * c.accelWindow);
    if (std::abs(lead) > c.maxLead) aTrack = 0;  // far off: just close the distance
    const float vTarget = std::max(0.0f, p.at(clipTime).speed + e / c.gapTime);
    VehicleCommand cmd;
    cmd.accel = aTrack + (vTarget - v.speed) / c.speedTau;
    const float look = std::max(c.minLook, v.speed * c.lookTime);
    const tr::Vec2 d = g.pointAt(sv + look) - v.pos;
    const float alpha = wrapAngle(d.angle() - v.heading);
    cmd.steer = std::atan(2.0f * v.params.wheelbase * std::sin(alpha) / std::max(d.length(), 0.5f));
    cmd.nextLane = -1;
    return cmd;
}

// ---------------------------------------------------------------------------
// One pass over clips: the teacher (or the clone, or both) drives every driven vehicle
// ---------------------------------------------------------------------------

struct TypeStats {
    int entered = 0, exits = 0, crashes = 0, atFault = 0, offRoads = 0, timeouts = 0;
    double distSum = 0;
    long long distN = 0;
};
struct PassStats {
    std::array<TypeStats, kVehicleTypeCount> types{};
    int gaveUp = 0;
    double distance() const {
        double s = 0;
        long long n = 0;
        for (const auto& t : types) s += t.distSum, n += t.distN;
        return n ? s / static_cast<double>(n) : 0.0;
    }
    double failShare() const {
        int f = 0, n = 0;
        for (const auto& t : types) f += t.atFault + t.offRoads + t.timeouts, n += t.entered;
        return n ? static_cast<double>(f) / n : 0.0;
    }
    double selection() const { return distance() + 10.0 * failShare(); }
};

struct Pass {
    const Policy* student = nullptr;  // null: the teacher drives
    float beta = 1;                   // with a student: share of steps the teacher drives
    bool record = true;
    long long samplesPerType = 0;
    uint64_t seed = 1;
};

void printStats(const std::string& who, const PassStats& s, const Print& print) {
    char line[280];
    for (VehicleType t : kVehicleTypes) {
        const TypeStats& x = s.types[static_cast<size_t>(index(t))];
        if (!x.entered) continue;
        const float n = static_cast<float>(x.entered);
        std::snprintf(line, sizeof line,
                      "  %-10s %-10s %4d driven | exit %3.0f%% crash %4.1f%% (at fault %4.1f%%) off %4.1f%% timeout %4.1f%% | "
                      "distance to the real vehicle %.2f m",
                      who.c_str(), toString(t), x.entered, 100 * x.exits / n, 100 * x.crashes / n, 100 * x.atFault / n,
                      100 * x.offRoads / n, 100 * x.timeouts / n, x.distN ? x.distSum / static_cast<double>(x.distN) : 0.0);
        print(line);
    }
    std::snprintf(line, sizeof line,
                  "  %-10s all        distance %.2f m, failures %.1f%% (at fault, off road, timed out), %d never got in -> %.3f",
                  who.c_str(), s.distance(), 100 * s.failShare(), s.gaveUp, s.selection());
    print(line);
}

DemoSet runPass(const VideoCloneSpec& spec, const RoadNetwork& road, const VehicleSpecs& specs,
                const std::vector<std::shared_ptr<const Demand>>& clips, const Pass& pass, PassStats& stats) {
    std::mt19937_64 rng(pass.seed ^ 0xA5A5A5A5ull);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    const PerceptionConfig perception;  // the headless replay's (traffic_ppo without --run)
    DemoSet set;
    std::array<long long, kVehicleTypeCount> recorded{};
    std::unordered_map<const DemandVehicle*, std::unique_ptr<TrackGeometry>> geometry;
    const size_t dropFail = pass.student ? 0 : static_cast<size_t>(std::lround(spec.dropBeforeFailure / spec.dt));

    struct Live {
        const DemandVehicle* src = nullptr;
        const TrackGeometry* geo = nullptr;
        VehicleType type = VehicleType::Car;
        float clipStart = 0;
        size_t idx = 0;
        bool record = false;
        DemoTrack track;
        LstmState memory;
        bool started = false;
    };
    auto finish = [&](Live& l, size_t drop) {
        if (!l.record) return;
        const size_t n = l.track.obs.size() - std::min(drop, l.track.obs.size());
        if (n < 2) return;
        l.track.obs.resize(n);
        l.track.actions.resize(n);
        recorded[static_cast<size_t>(index(l.type))] += static_cast<long long>(n);
        set.tracks[static_cast<size_t>(index(l.type))].push_back(std::move(l.track));
    };

    for (size_t c = 0; c < clips.size(); ++c) {
        World world(road);
        DemandPlayer player(road, {clips[c]}, specs, DemandPlayer::Options{false, false, pass.seed + c, true});
        std::unordered_map<int, Live> live;
        std::vector<int> ids;
        const float limit = clips[c]->duration + spec.overtime + 30.0f;
        while ((!player.finished() || !live.empty()) && world.time() < limit) {
            for (const auto& e : player.update(world, spec.dt)) {
                if (e.source->scripted) continue;
                auto& geo = geometry[e.source];
                if (!geo) geo = std::make_unique<TrackGeometry>(*e.source->path);
                Live l;
                l.src = e.source;
                l.geo = geo.get();
                l.type = world.find(e.vehicle)->params.type;
                l.clipStart = player.clipStart();
                l.idx = geo->indexAt(world.time() - l.clipStart);
                l.record = pass.record && recorded[static_cast<size_t>(index(l.type))] < pass.samplesPerType;
                ++stats.types[static_cast<size_t>(index(l.type))].entered;
                live.emplace(e.vehicle, std::move(l));
            }
            ids.clear();
            for (const auto& kv : live) ids.push_back(kv.first);
            std::sort(ids.begin(), ids.end());  // deterministic order of the random draws
            for (int id : ids) {
                const Vehicle* v = world.find(id);
                if (!v || v->crashed) continue;
                Live& l = live.at(id);
                const float clipTime = world.time() - l.clipStart;
                const VehicleCommand label = videoTeacher(*v, *l.geo, l.idx, clipTime, spec.teacher);
                VehicleCommand cmd = label;
                Vec obs;
                if (l.record || pass.student) obs = ObservationEncoder::encode(world.perceive(id, perception));
                if (pass.student) {
                    const ActorCritic& net = (*pass.student)[static_cast<size_t>(index(l.type))];
                    if (!l.started) { l.memory = net.initialState(); l.started = true; }
                    Vec mean = net.actionMean(net.features(obs, l.memory));
                    if (uniform(rng) >= pass.beta) cmd = decodeAction(mean, v->params);
                }
                if (l.record) {
                    l.track.obs.push_back(std::move(obs));
                    l.track.actions.push_back(encodeAction(label, v->params));
                }
                if (clipTime <= l.src->path->end()) {
                    TypeStats& ts = stats.types[static_cast<size_t>(index(l.type))];
                    ts.distSum += tr::distance(v->pos, l.src->path->at(clipTime).pos);
                    ++ts.distN;
                }
                world.setCommand(id, cmd);
            }
            for (const WorldEvent& e : world.step(spec.dt)) {
                auto it = live.find(e.vehicle);
                if (it == live.end()) continue;
                TypeStats& ts = stats.types[static_cast<size_t>(index(it->second.type))];
                size_t drop = 0;
                if (e.type == EventType::Exited) ++ts.exits;
                else if (e.type == EventType::Crashed) {
                    ++ts.crashes;
                    if (e.atFault) { ++ts.atFault; drop = dropFail; }
                } else { ++ts.offRoads; drop = dropFail; }
                finish(it->second, drop);
                live.erase(it);
            }
            for (auto it = live.begin(); it != live.end();) {
                if (!world.find(it->first)) { finish(it->second, 0); it = live.erase(it); continue; }
                if (world.time() - it->second.clipStart > it->second.src->path->end() + spec.overtime) {
                    ++stats.types[static_cast<size_t>(index(it->second.type))].timeouts;
                    finish(it->second, dropFail);
                    world.remove(it->first);
                    it = live.erase(it);
                    continue;
                }
                ++it;
            }
        }
        for (auto& [id, l] : live) finish(l, 0);
        stats.gaveUp += player.gaveUp();
    }
    return set;
}

std::vector<std::shared_ptr<const Demand>> loadClips(const std::vector<fs::path>& paths, const RoadNetwork& road) {
    std::vector<std::shared_ptr<const Demand>> out;
    for (const auto& p : paths) out.push_back(std::make_shared<const Demand>(Demand::load(p, road)));
    return out;
}

// config.json in the output folder: traffic_ppo --run OUT, or "init" of a PPO training.
void writeRunConfig(const VideoCloneSpec& spec, const VehicleSpecs& specs) {
    TrainingSpec s;
    s.name = spec.output.filename().string();
    s.street = spec.street;
    s.outputDir = spec.output;
    s.trainer.demand = spec.demand;
    s.trainer.eval.demand = spec.evalDemand;
    s.trainer.vehicles = specs;
    s.trainer.hidden = spec.hidden;
    s.trainer.lstm = spec.lstm;
    s.trainer.dt = spec.dt;
    s.trainer.maxEpisodeSeconds = 600;
    std::ofstream f(s.configPath());
    if (!f) throw std::runtime_error("cannot write " + s.configPath().string());
    f << s.toJson().dump(4) << "\n";
}

}  // namespace

void runVideoClone(const VideoCloneSpec& spec, bool reuseDemos, const Print& print) {
    Graph graph = JSONLoader::load(spec.street);
    RoadNetwork road(graph);
    VehicleSpecs specs = spec.vehicles.empty() || !fs::exists(spec.vehicles) ? VehicleSpecs{} : VehicleSpecs::load(spec.vehicles);
    const auto clips = loadClips(spec.demand, road);
    const auto evalClips = spec.evalDemand.empty() ? clips : loadClips(spec.evalDemand, road);
    fs::create_directories(spec.output);
    writeRunConfig(spec, specs);
    print("street " + spec.street.string() + " (" + std::to_string(road.laneCount()) + " lanes); " +
          std::to_string(clips.size()) + " training clips, " + std::to_string(evalClips.size()) +
          (spec.evalDemand.empty() ? " evaluation clips (the training clips)" : " evaluation clips") + "; output " +
          spec.output.string());

    // ---- 1. the teacher drives: demonstrations, and how closely the teacher itself follows the video
    const fs::path demosPath = spec.output / "demos.bin";
    DemoSet demos;
    if (reuseDemos && fs::exists(demosPath)) {
        demos = DemoSet::load(demosPath);
        print("demos: " + demosPath.string() + " (reused)");
    } else {
        print("recording the video teacher ...");
        const auto t0 = Clock::now();
        PassStats st;
        demos = runPass(spec, road, specs, clips, Pass{nullptr, 1, true, spec.samplesPerType, spec.seed}, st);
        printStats("teacher", st, print);
        demos.save(demosPath);
        print("saved " + demosPath.string() + " (" + std::to_string(static_cast<int>(secondsSince(t0))) + " s)");
    }
    for (VehicleType t : kVehicleTypes)
        print(std::string("  ") + toString(t) + ": " + std::to_string(demos.samples(t)) + " samples in " +
              std::to_string(demos.tracks[static_cast<size_t>(index(t))].size()) + " trajectories");

    // ---- 2. networks
    Policy policy;
    if (!spec.init.empty()) {
        policy = loadPolicy(spec.init);
        print("starting from " + spec.init.string());
    } else {
        for (size_t i = 0; i < kVehicleTypeCount; ++i)
            policy[i] = ActorCritic(ObservationEncoder::kSize, kActionSize, spec.hidden, spec.seed * 1000003ull + i + 1, -0.5f,
                                    spec.lstm);
    }
    for (const auto& net : policy) checkNetworkShape(net.obsSize(), net.actionSize());

    std::ofstream log(spec.output / "clone_log.csv");
    log << "round,type,epoch,train_loss,heldout_loss,heldout_mse_accel,heldout_mse_steering,heldout_r2_accel,"
           "heldout_r2_steering,seconds\n";
    std::ofstream evalLog(spec.output / "eval_log.csv");
    evalLog << "round,type,driven,exits,crashes,at_fault,off_road,timeouts,distance_m\n";

    Policy best;
    double bestScore = std::numeric_limits<double>::infinity();
    int bestRound = 0;
    for (int round = 0; round <= spec.dagger.rounds; ++round) {
        if (round > 0) {
            const auto& betas = spec.dagger.beta;
            const float beta = betas[std::min(static_cast<size_t>(round - 1), betas.size() - 1)];
            char line[160];
            std::snprintf(line, sizeof line, "DAgger round %d: the clone drives (teacher on %.0f%% of the steps), the video teacher labels ...",
                          round, 100.0f * beta);
            print(line);
            const Policy student = policy;
            PassStats st;
            DemoSet more = runPass(spec, road, specs, clips,
                                   Pass{&student, beta, true, spec.dagger.samplesPerType, spec.seed + 1000003ull * round}, st);
            printStats("mixed", st, print);
            for (size_t i = 0; i < kVehicleTypeCount; ++i)
                for (DemoTrack& tr : more.tracks[i]) demos.tracks[i].push_back(std::move(tr));
        }
        size_t richest = 0;
        for (size_t i = 0; i < kVehicleTypeCount; ++i)
            if (demos.samples(kVehicleTypes[i]) > demos.samples(kVehicleTypes[richest])) richest = i;
        std::array<bool, kVehicleTypeCount> trained{};
        for (VehicleType t : kVehicleTypes) {
            const size_t i = static_cast<size_t>(index(t));
            if (demos.tracks[i].size() < 10) continue;
            if (round == 0) print(std::string(toString(t)) + ": network " + policy[i].describeLayers());
            cloneActor(t, policy[i], demos.tracks[i], spec.clone, spec.seed * 31ull + i + 7919ull * round, round, log, print);
            trained[i] = true;
        }
        for (VehicleType t : kVehicleTypes) {
            const size_t i = static_cast<size_t>(index(t));
            if (!trained[i] && trained[richest]) {
                policy[i] = policy[richest];
                if (round == 0)
                    print(std::string(toString(t)) + ": too few video trajectories (" + std::to_string(demos.tracks[i].size()) +
                          "), uses the " + toString(kVehicleTypes[richest]) + " network");
            }
            const auto& ls = spec.clone.logStd;
            for (int a = 0; a < kActionSize; ++a) policy[i].logStd()(a) = ls.size() == 1 ? ls[0] : ls[static_cast<size_t>(a)];
        }
        savePolicy(spec.output / ("policy_round" + std::to_string(round) + ".bin"), policy);

        PassStats st;  // the clone alone on the evaluation clips
        runPass(spec, road, specs, evalClips, Pass{&policy, 0, false, 0, spec.seed + 77}, st);
        printStats("clone r" + std::to_string(round), st, print);
        for (VehicleType t : kVehicleTypes) {
            const TypeStats& x = st.types[static_cast<size_t>(index(t))];
            if (!x.entered) continue;
            evalLog << round << "," << toString(t) << "," << x.entered << "," << x.exits << "," << x.crashes << "," << x.atFault
                    << "," << x.offRoads << "," << x.timeouts << "," << (x.distN ? x.distSum / static_cast<double>(x.distN) : 0.0)
                    << "\n";
        }
        evalLog.flush();
        if (st.selection() < bestScore) {
            bestScore = st.selection();
            best = policy;
            bestRound = round;
        }
    }
    savePolicy(spec.output / "policy.bin", best);
    char line[240];
    std::snprintf(line, sizeof line, "saved %s (round %d, distance + 10 x failures %.3f)", (spec.output / "policy.bin").string().c_str(),
                  bestRound, bestScore);
    print(line);
    print("watch it:  buildnrun.bat --run " + spec.output.string());
}

}  // namespace ppo
