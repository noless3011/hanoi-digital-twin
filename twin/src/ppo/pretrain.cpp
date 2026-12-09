#include "ppo/pretrain.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "env/json_loader.hpp"
#include "env/road.hpp"
#include "env/demand.hpp"
#include "env/world.hpp"
#include "json_util.hpp"
#include "ppo/observation.hpp"
#include "ppo/optim.hpp"
#include "ppo/trainer.hpp"

namespace ppo {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

float secondsSince(Clock::time_point t) { return std::chrono::duration<float>(Clock::now() - t).count(); }

fs::path resolveAgainst(const std::string& p, const fs::path& base) {
    fs::path path(p);
    return (path.is_relative() ? base / path : path).lexically_normal();
}

// ---------------------------------------------------------------------------
// demos.bin: "DEMO" | u32 version | u32 obsSize | u32 actionSize | u32 typeCount |
//            per type: u32 tracks | per track: u32 steps, steps*obsSize floats, steps*actionSize floats
// ---------------------------------------------------------------------------
constexpr char kDemoMagic[4] = {'D', 'E', 'M', 'O'};
constexpr uint32_t kDemoVersion = 1;

void writeU32(std::ofstream& f, uint32_t x) { f.write(reinterpret_cast<const char*>(&x), sizeof x); }
uint32_t readU32(std::ifstream& f) {
    uint32_t x = 0;
    if (!f.read(reinterpret_cast<char*>(&x), sizeof x)) throw std::runtime_error("demos file truncated");
    return x;
}

}  // namespace

long long DemoSet::samples(VehicleType t) const {
    long long n = 0;
    for (const DemoTrack& tr : tracks[static_cast<size_t>(index(t))]) n += static_cast<long long>(tr.obs.size());
    return n;
}

void DemoSet::save(const fs::path& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path.string());
    f.write(kDemoMagic, 4);
    writeU32(f, kDemoVersion);
    writeU32(f, ObservationEncoder::kSize);
    writeU32(f, kActionSize);
    writeU32(f, kVehicleTypeCount);
    for (const auto& list : tracks) {
        writeU32(f, static_cast<uint32_t>(list.size()));
        for (const DemoTrack& tr : list) {
            writeU32(f, static_cast<uint32_t>(tr.obs.size()));
            for (const Vec& o : tr.obs) f.write(reinterpret_cast<const char*>(o.data()), o.size() * sizeof(float));
            for (const Vec& a : tr.actions) f.write(reinterpret_cast<const char*>(a.data()), a.size() * sizeof(float));
        }
    }
    if (!f) throw std::runtime_error("error writing " + path.string());
}

DemoSet DemoSet::load(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path.string());
    char magic[4];
    if (!f.read(magic, 4) || std::memcmp(magic, kDemoMagic, 4) != 0)
        throw std::runtime_error(path.string() + " is not a demos file");
    if (readU32(f) != kDemoVersion) throw std::runtime_error(path.string() + ": unsupported demos version");
    const uint32_t obsSize = readU32(f), actSize = readU32(f);
    if (obsSize != static_cast<uint32_t>(ObservationEncoder::kSize) || actSize != static_cast<uint32_t>(kActionSize))
        throw std::runtime_error(path.string() + ": recorded with " + std::to_string(obsSize) +
                                 " inputs, this build has " + std::to_string(ObservationEncoder::kSize) +
                                 ": record again");
    if (readU32(f) != kVehicleTypeCount) throw std::runtime_error(path.string() + ": wrong number of vehicle types");
    DemoSet set;
    for (auto& list : set.tracks) {
        list.resize(readU32(f));
        for (DemoTrack& tr : list) {
            const uint32_t n = readU32(f);
            tr.obs.assign(n, Vec(obsSize));
            tr.actions.assign(n, Vec(actSize));
            for (Vec& o : tr.obs)
                if (!f.read(reinterpret_cast<char*>(o.data()), o.size() * sizeof(float)))
                    throw std::runtime_error("demos file truncated");
            for (Vec& a : tr.actions)
                if (!f.read(reinterpret_cast<char*>(a.data()), a.size() * sizeof(float)))
                    throw std::runtime_error("demos file truncated");
        }
    }
    return set;
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

PretrainSpec PretrainSpec::load(const fs::path& path, const fs::path& defaultStreet, const fs::path& defaultVehicles,
                                const fs::path& defaultChoiceParams) {
    nlohmann::json j = jsonutil::parseFile(path);
    if (!j.is_object()) throw std::runtime_error(path.string() + ": expected an object");
    if (!j.contains("name")) j["name"] = path.stem().string();
    nlohmann::json pre = j.contains("pretrain") ? j["pretrain"] : nlohmann::json::object();
    j.erase("pretrain");
    const fs::path baseDir = fs::absolute(path).parent_path();
    const std::string where = path.string() + ":";

    PretrainSpec s;
    s.base = TrainingSpec::fromJson(j, baseDir, where, defaultStreet, defaultVehicles);
    s.choiceParams = defaultChoiceParams;

    jsonutil::Reader r(pre, where + " pretrain");
    std::string str;
    if (r.get("choiceParams", str)) s.choiceParams = resolveAgainst(str, baseDir);
    if (const auto* t = r.sub("teacher")) {
        jsonutil::Reader rt(*t, r.path("teacher"));
        rt.get("randomDrivers", s.teacher.randomDrivers);
        rt.get("observedOnly", s.teacher.observedOnly);
        rt.get("drivableEdges", s.teacher.drivableEdges);
        rt.finish();
    }
    if (const auto* rec = r.sub("record")) {
        jsonutil::Reader rr(*rec, r.path("record"));
        rr.get("worlds", s.record.worlds);
        rr.get("seconds", s.record.seconds);
        rr.get("samplesPerType", s.record.samplesPerType);
        rr.get("seed", s.record.seed);
        rr.sub("trafficRate");  // older configs: no longer used
        rr.get("dropBeforeFailure", s.record.dropBeforeFailure);
        rr.finish();
    }
    if (const auto* c = r.sub("clone")) {
        jsonutil::Reader rc(*c, r.path("clone"));
        CloneConfig& k = s.clone;
        rc.get("epochs", k.epochs);
        rc.get("learningRate", k.learningRate);
        rc.get("minibatchSize", k.minibatchSize);
        rc.get("sequenceLength", k.sequenceLength);
        rc.get("validation", k.validation);
        rc.get("maxGradNorm", k.maxGradNorm);
        rc.get("patience", k.patience);
        if (const auto* ls = rc.sub("logStd")) {
            if (ls->is_number()) k.logStd = {ls->get<float>()};
            else k.logStd = ls->get<std::vector<float>>();
        }
        rc.finish();
    }
    if (const auto* d = r.sub("dagger")) {
        jsonutil::Reader rd(*d, r.path("dagger"));
        rd.get("rounds", s.dagger.rounds);
        rd.get("samplesPerType", s.dagger.samplesPerType);
        rd.get("seconds", s.dagger.seconds);
        if (const auto* b = rd.sub("beta")) {
            if (b->is_number()) s.dagger.beta = {b->get<float>()};
            else s.dagger.beta = b->get<std::vector<float>>();
        }
        rd.finish();
    }
    r.finish();

    auto check = [&](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error(where + " pretrain." + what);
    };
    check(s.record.worlds >= 1, "record.worlds must be >= 1");
    check(s.record.seconds > 0, "record.seconds must be > 0");
    check(s.record.samplesPerType > 0, "record.samplesPerType must be > 0");
    check(s.record.dropBeforeFailure >= 0, "record.dropBeforeFailure must be >= 0");
    check(s.clone.epochs >= 1, "clone.epochs must be >= 1");
    check(s.clone.learningRate > 0, "clone.learningRate must be > 0");
    check(s.clone.minibatchSize >= 2, "clone.minibatchSize must be >= 2");
    check(s.clone.sequenceLength >= 1, "clone.sequenceLength must be >= 1");
    check(s.clone.validation > 0 && s.clone.validation < 1, "clone.validation must be in (0, 1)");
    check(s.clone.patience >= 1, "clone.patience must be >= 1");
    check(s.dagger.rounds >= 0, "dagger.rounds must be >= 0");
    check(s.dagger.samplesPerType > 0 && s.dagger.seconds > 0, "dagger.samplesPerType and seconds must be > 0");
    check(!s.dagger.beta.empty(), "dagger.beta needs at least one value");
    for (float b : s.dagger.beta) check(b >= 0 && b <= 1, "dagger.beta values must be in [0, 1]");
    check(s.clone.logStd.size() == 1 || s.clone.logStd.size() == static_cast<size_t>(kActionSize),
          "clone.logStd: one number, or one per action [longitudinal, steering]");
    return s;
}

namespace {

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

// One recording pass. Without a student the teacher drives (plain demonstrations; the end of
// failed trajectories is cut). With a student (DAgger), the student drives with its mean action,
// except for a share `beta` of the steps where the teacher does; the teacher labels every step.
struct Pass {
    long long samplesPerType = 0;
    float seconds = 0;
    uint64_t seed = 0;
    const Policy* student = nullptr;
    float beta = 1;
    std::string driver;  // for the report
};

DemoSet record(const PretrainSpec& spec, const RoadNetwork& road, const ChoiceModelConfig& teacherCfg, const Pass& pass,
               const std::function<void(const std::string&)>& print) {
    const TrainerConfig& tc = spec.base.trainer;
    const RecordConfig& rc = spec.record;
    std::mt19937_64 mixRng(pass.seed ^ 0xA5A5A5A5ull);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    if (tc.demand.empty())
        throw std::runtime_error("recording needs traffic: \"demand\" (video clips, python -m twin.measure.demand)");
    std::vector<std::shared_ptr<const Demand>> clips;
    for (const auto& path : tc.demand) clips.push_back(std::make_shared<const Demand>(Demand::load(path, road)));

    struct Live {
        VehicleType type = VehicleType::Car;
        bool record = false;
        DemoTrack track;
        float stuckFor = 0;
        LstmState memory;  // the student's
        bool started = false;
    };
    struct RecWorld {
        World world;
        DemandPlayer player;
        ChoiceController teacher;
        std::unordered_map<int, Live> live;
        RecWorld(const RoadNetwork& road, const std::vector<std::shared_ptr<const Demand>>& clips,
                 const VehicleSpecs& vehicles, uint64_t seed, const ChoiceModelConfig& cfg,
                 ChoiceOptions opt, float crashHold, bool offRoadOnSurface)
            : world(road), player(road, clips, vehicles, DemandPlayer::Options{true, true, seed, false}),
              teacher(cfg, seed ^ 0x5DEECE66Dull, opt) {
            world.setCrashHoldSeconds(crashHold);
            world.setOffRoadOnSurface(offRoadOnSurface);
        }
    };
    std::vector<std::unique_ptr<RecWorld>> worlds;
    for (int w = 0; w < rc.worlds; ++w)
        worlds.push_back(std::make_unique<RecWorld>(road, clips, tc.vehicles, pass.seed * 7919ull + static_cast<uint64_t>(w),
                                                    teacherCfg, spec.teacher, tc.crashHoldSeconds, tc.offRoadOnSurface));

    DemoSet set;
    std::array<long long, kVehicleTypeCount> recorded{};
    std::array<bool, kVehicleTypeCount> spawns{};
    for (VehicleType t : kVehicleTypes) spawns[static_cast<size_t>(index(t))] = worlds.front()->player.drives(t);
    std::array<TypeEvalStats, kVehicleTypeCount> outcomes{};
    auto full = [&] {
        for (size_t i = 0; i < kVehicleTypeCount; ++i)
            if (spawns[i] && recorded[i] < pass.samplesPerType) return false;
        return true;
    };
    auto finish = [&](Live& l, size_t dropSteps) {
        if (!l.record) return;
        const size_t n = l.track.obs.size() - std::min(dropSteps, l.track.obs.size());
        if (n < 2) return;
        l.track.obs.resize(n);
        l.track.actions.resize(n);
        recorded[static_cast<size_t>(index(l.type))] += static_cast<long long>(n);
        set.tracks[static_cast<size_t>(index(l.type))].push_back(std::move(l.track));
    };
    const auto steps = [&](float seconds) { return static_cast<size_t>(std::lround(seconds / tc.dt)); };
    const size_t dropFail = pass.student ? 0 : steps(rc.dropBeforeFailure);  // DAgger: keep the corrections
    const float stallSpeed = tc.reward.stallSpeed;

    const auto start = Clock::now();
    const int total = static_cast<int>(std::lround(pass.seconds / tc.dt));
    const int reportEvery = static_cast<int>(std::lround(300.0f / tc.dt));
    std::vector<int> ids;
    int step = 0;
    for (; step < total && !full(); ++step) {
        for (auto& rwp : worlds) {
            RecWorld& rw = *rwp;
            World& world = rw.world;
            rw.player.update(world, tc.dt);
            ids.clear();
            for (const Vehicle& v : world.vehicles())
                if (!v.crashed && !v.scripted()) ids.push_back(v.id);
            for (int id : ids) {
                const Vehicle& v = *world.find(id);
                Perception per = world.perceive(id, tc.perception);
                auto [it, isNew] = rw.live.try_emplace(id);
                Live& l = it->second;
                if (isNew) {
                    l.type = v.params.type;
                    l.record = recorded[static_cast<size_t>(index(l.type))] < pass.samplesPerType;
                }
                const VehicleCommand label = rw.teacher.act(per);
                Vec obs = ObservationEncoder::encode(per);
                VehicleCommand cmd = label;
                if (pass.student) {
                    const ActorCritic& net = (*pass.student)[static_cast<size_t>(index(l.type))];
                    if (!l.started) { l.memory = net.initialState(); l.started = true; }
                    Vec mean = net.actionMean(net.features(obs, l.memory));  // memory steps every step
                    if (uniform(mixRng) >= pass.beta) cmd = decodeAction(mean, v.params);
                }
                if (l.record) {
                    l.track.obs.push_back(std::move(obs));
                    l.track.actions.push_back(encodeAction(label, v.params));
                }
                world.setCommand(id, cmd);
            }
            for (const WorldEvent& e : world.step(tc.dt)) {
                auto it = rw.live.find(e.vehicle);
                if (it == rw.live.end()) continue;
                TypeEvalStats& s = outcomes[static_cast<size_t>(index(it->second.type))];
                ++s.episodes;
                size_t drop = 0;
                if (e.type == EventType::Exited) ++s.exits;
                else if (e.type == EventType::Crashed) {
                    ++s.crashes;
                    if (e.atFault) { ++s.crashesAtFault; drop = dropFail; }
                } else { ++s.offRoads; drop = dropFail; }
                finish(it->second, drop);
                rw.live.erase(it);
            }
            // the training's removal rules
            ids.clear();
            for (const Vehicle& v : world.vehicles())
                if (!v.crashed && !v.scripted()) ids.push_back(v.id);
            for (int id : ids) {
                const Vehicle& v = *world.find(id);
                auto it = rw.live.find(id);
                if (it == rw.live.end()) continue;
                Live& l = it->second;
                l.stuckFor = v.speed < stallSpeed ? l.stuckFor + tc.dt : 0.0f;
                bool stuck = tc.stuckSeconds > 0 && l.stuckFor >= tc.stuckSeconds - 1e-4f;
                bool timedOut = !stuck && world.time() - v.spawnTime > tc.maxEpisodeSeconds;
                if (!stuck && !timedOut) continue;
                TypeEvalStats& s = outcomes[static_cast<size_t>(index(l.type))];
                ++s.episodes;
                if (stuck) ++s.stucks;
                else ++s.timeouts;
                finish(l, stuck ? steps(tc.stuckSeconds) : dropFail);
                rw.live.erase(it);
                world.remove(id);
            }
            // removed some other way (e.g. a wreck cleared): keep what was recorded
            std::erase_if(rw.live, [&](auto& kv) {
                if (world.find(kv.first)) return false;
                finish(kv.second, 0);
                return true;
            });
        }
        if ((step + 1) % reportEvery == 0) {
            char line[200];
            std::snprintf(line, sizeof line, "  recorded %4.0f s x %d worlds: car %lld, motorcycle %lld, bus %lld samples (%.0f s)",
                          (step + 1) * tc.dt, rc.worlds, recorded[0], recorded[1], recorded[2], secondsSince(start));
            print(line);
        }
    }
    for (auto& rw : worlds)  // still driving: keep what they have
        for (auto& [id, l] : rw->live) finish(l, 0);

    print("recording done after " + std::to_string(static_cast<int>(step * tc.dt)) + " s per world (" +
          std::to_string(static_cast<int>(secondsSince(start))) + " s)");
    for (VehicleType t : kVehicleTypes) {
        const size_t i = static_cast<size_t>(index(t));
        if (!spawns[i]) continue;
        const TypeEvalStats& s = outcomes[i];
        const float n = static_cast<float>(std::max(s.episodes, 1));
        char line[240];
        std::snprintf(line, sizeof line,
                      "  %-10s %7lld samples in %5zu trajectories | %s: %d ended, exit %3.0f%% crash %3.0f%% (at fault %3.0f%%) off %2.0f%% stuck %2.0f%% timeout %2.0f%%",
                      toString(t), set.samples(t), set.tracks[i].size(), pass.driver.c_str(), s.episodes, 100 * s.exits / n,
                      100 * s.crashes / n, 100 * s.crashesAtFault / n, 100 * s.offRoads / n, 100 * s.stucks / n,
                      100 * s.timeouts / n);
        print(line);
    }
    return set;
}

// ---------------------------------------------------------------------------
// Cloning
// ---------------------------------------------------------------------------

struct HeldOut {
    float loss = 0;                    // mean squared error per sample (summed over actions)
    std::array<float, kActionSize> mse{}, r2{};
};

HeldOut evaluateClone(const ActorCritic& net, const std::vector<const DemoTrack*>& tracks) {
    HeldOut h;
    std::array<double, kActionSize> se{}, sum{}, sumSq{};
    double n = 0;
    for (const DemoTrack* tr : tracks) {
        LstmState state = net.initialState();
        for (size_t t = 0; t < tr->obs.size(); ++t) {
            Vec mean = net.actionMean(net.features(tr->obs[t], state));
            for (int a = 0; a < kActionSize; ++a) {
                const double y = tr->actions[t](a), e = mean(a) - y;
                se[a] += e * e;
                sum[a] += y;
                sumSq[a] += y * y;
            }
            n += 1;
        }
    }
    if (n == 0) return h;
    for (int a = 0; a < kActionSize; ++a) {
        const double mse = se[a] / n, var = sumSq[a] / n - (sum[a] / n) * (sum[a] / n);
        h.mse[a] = static_cast<float>(mse);
        h.r2[a] = var > 1e-12 ? static_cast<float>(1.0 - mse / var) : 0.0f;
        h.loss += static_cast<float>(mse);
    }
    return h;
}

// One gradient step on `chunks` (track, begin, end). Returns the minibatch loss.
float cloneStep(ActorCritic& net, Adam& adam, float maxGradNorm, const std::vector<const DemoTrack*>& tracks,
                const std::vector<std::vector<LstmState>>& states,
                const std::vector<std::array<size_t, 3>>& chunks) {
    const int obsDim = net.obsSize(), actDim = net.actionSize();
    size_t m = 0, T = 0;
    for (const auto& c : chunks) {
        m += c[2] - c[1];
        T = std::max(T, c[2] - c[1]);
    }
    const auto M = static_cast<Eigen::Index>(m), B = static_cast<Eigen::Index>(chunks.size());
    ActorCriticGrad grad = net.zeroGrad();
    Mat target(actDim, M);
    Mat feat;
    LstmCache lstmCache;
    if (net.recurrent()) {
        const int H = net.memorySize();
        std::vector<Mat> X(T, Mat::Zero(obsDim, B));
        Mat h0(H, B), c0(H, B);
        for (Eigen::Index k = 0; k < B; ++k) {
            const auto& c = chunks[static_cast<size_t>(k)];
            const LstmState& s = states[c[0]][c[1]];
            h0.col(k) = s.h;
            c0.col(k) = s.c;
            for (size_t t = 0; t < c[2] - c[1]; ++t) X[t].col(k) = tracks[c[0]]->obs[c[1] + t];
        }
        std::vector<Mat> Hs = net.lstm().forward(X, h0, c0, &lstmCache);
        feat.resize(obsDim + H, M);
        Eigen::Index j = 0;
        for (Eigen::Index k = 0; k < B; ++k) {
            const auto& c = chunks[static_cast<size_t>(k)];
            for (size_t t = 0; t < c[2] - c[1]; ++t, ++j) {
                feat.col(j).head(obsDim) = X[t].col(k);
                feat.col(j).tail(H) = Hs[t].col(k);
                target.col(j) = tracks[c[0]]->actions[c[1] + t];
            }
        }
    } else {
        feat.resize(obsDim, M);
        Eigen::Index j = 0;
        for (const auto& c : chunks)
            for (size_t t = c[1]; t < c[2]; ++t, ++j) {
                feat.col(j) = tracks[c[0]]->obs[t];
                target.col(j) = tracks[c[0]]->actions[t];
            }
    }

    MlpCache actorCache;
    Mat mean = net.actor().forward(feat, &actorCache);
    Mat diff = mean - target;
    const float loss = diff.squaredNorm() / static_cast<float>(m);
    Mat dMean = diff * (2.0f / static_cast<float>(m));
    Mat dFeat;
    net.actor().backward(actorCache, dMean, grad.actor, net.recurrent() ? &dFeat : nullptr);
    if (net.recurrent()) {
        const int H = net.memorySize();
        std::vector<Mat> dH(T, Mat::Zero(H, B));
        Eigen::Index j = 0;
        for (Eigen::Index k = 0; k < B; ++k) {
            const auto& c = chunks[static_cast<size_t>(k)];
            for (size_t t = 0; t < c[2] - c[1]; ++t, ++j) dH[t].col(k) = dFeat.col(j).tail(H);
        }
        net.lstm().backward(lstmCache, dH, grad.lstm);
    }
    adam.step(parameters(net, grad), maxGradNorm);
    return loss;
}

// The memory the network has before each step of each track (recurrent networks).
std::vector<std::vector<LstmState>> memories(const ActorCritic& net, const std::vector<const DemoTrack*>& tracks) {
    std::vector<std::vector<LstmState>> out(tracks.size());
    if (!net.recurrent()) return out;
    for (size_t k = 0; k < tracks.size(); ++k) {
        LstmState state = net.initialState();
        out[k].reserve(tracks[k]->obs.size());
        for (const Vec& o : tracks[k]->obs) {
            out[k].push_back(state);
            net.lstm().step(o, state);
        }
    }
    return out;
}

}  // namespace

void cloneActor(VehicleType type, ActorCritic& net, const std::vector<DemoTrack>& all, const CloneConfig& cc,
               uint64_t seed, int round, std::ofstream& log, const std::function<void(const std::string&)>& print) {
    std::mt19937_64 rng(seed);
    // Held out: evenly spaced in recording order (stays the same when DAgger appends trajectories).
    std::vector<const DemoTrack*> val, train;
    for (size_t k = 0; k < all.size(); ++k) {
        const bool held = std::floor(static_cast<double>(k + 1) * cc.validation) > std::floor(static_cast<double>(k) * cc.validation);
        (held ? val : train).push_back(&all[k]);
    }
    if (val.empty()) val.push_back(&all.front());
    if (train.empty()) train = val;

    // chunks of sequenceLength (recurrent) or single samples grouped the same way (feed-forward)
    const size_t L = net.recurrent() ? static_cast<size_t>(cc.sequenceLength) : 1;
    std::vector<std::array<size_t, 3>> chunks;
    for (size_t k = 0; k < train.size(); ++k)
        for (size_t a = 0; a < train[k]->obs.size(); a += L) chunks.push_back({k, a, std::min(a + L, train[k]->obs.size())});

    Adam adam(cc.learningRate);
    HeldOut first = evaluateClone(net, val);
    HeldOut best = first;
    ActorCritic bestNet = net;
    int bestEpoch = 0, sinceBest = 0;
    {
        char line[200];
        std::snprintf(line, sizeof line, "%s: %zu trajectories to learn from, %zu held out; held-out error at the start %.4f",
                      toString(type), train.size(), val.size(), first.loss);
        print(line);
    }
    std::vector<std::array<size_t, 3>> mb;
    for (int epoch = 1; epoch <= cc.epochs; ++epoch) {
        const auto start = Clock::now();
        std::vector<std::vector<LstmState>> states = memories(net, train);
        std::shuffle(chunks.begin(), chunks.end(), rng);
        double lossSum = 0;
        long long lossN = 0;
        for (size_t i = 0; i < chunks.size();) {
            mb.clear();
            size_t m = 0;
            while (i < chunks.size() && m < static_cast<size_t>(cc.minibatchSize)) {
                mb.push_back(chunks[i]);
                m += chunks[i][2] - chunks[i][1];
                ++i;
            }
            if (m < 2) continue;
            lossSum += cloneStep(net, adam, cc.maxGradNorm, train, states, mb) * static_cast<double>(m);
            lossN += static_cast<long long>(m);
        }
        HeldOut h = evaluateClone(net, val);
        const float trainLoss = lossN > 0 ? static_cast<float>(lossSum / static_cast<double>(lossN)) : 0.0f;
        const bool better = h.loss < best.loss;
        if (better) {
            best = h;
            bestNet = net;
            bestEpoch = epoch;
            sinceBest = 0;
        } else {
            ++sinceBest;
        }
        log << round << "," << toString(type) << "," << epoch << "," << trainLoss << "," << h.loss << "," << h.mse[0] << "," << h.mse[1]
            << "," << h.r2[0] << "," << h.r2[1] << "," << secondsSince(start) << "\n"
            << std::flush;
        char line[220];
        std::snprintf(line, sizeof line,
                      "%s epoch %2d: train %.4f  held-out %.4f (R2 accel %.3f, steering %.3f)%s  %.1fs", toString(type),
                      epoch, trainLoss, h.loss, h.r2[0], h.r2[1], better ? " *" : "", secondsSince(start));
        print(line);
        if (sinceBest >= cc.patience) {
            print(std::string(toString(type)) + ": no better held-out error for " + std::to_string(cc.patience) +
                  " epochs, stopping");
            break;
        }
    }
    net = bestNet;
    char line[200];
    std::snprintf(line, sizeof line, "%s: kept epoch %d, held-out error %.4f (R2 accel %.3f, steering %.3f)",
                  toString(type), bestEpoch, best.loss, best.r2[0], best.r2[1]);
    print(line);
}

namespace {

std::string evalLine(const std::string& who, const EvalStats& e, const std::array<bool, kVehicleTypeCount>& spawns) {
    std::string out = who;
    char line[200];
    for (VehicleType t : kVehicleTypes) {
        if (!spawns[static_cast<size_t>(index(t))]) continue;
        const TypeEvalStats& s = e.types[static_cast<size_t>(index(t))];
        const float n = static_cast<float>(std::max(s.episodes, 1));
        std::snprintf(line, sizeof line, " | %.4s n %3d exit %3.0f%% crash %3.0f%% (at fault %3.0f%%) off %2.0f%% stuck/timeout %2.0f%%",
                      toString(t), s.episodes, 100 * s.exits / n, 100 * s.crashes / n, 100 * s.crashesAtFault / n,
                      100 * s.offRoads / n, 100 * (s.stucks + s.timeouts) / n);
        out += line;
    }
    return out;
}

}  // namespace

void runPretrain(const PretrainSpec& spec, bool reuseDemos, const std::function<void(const std::string&)>& print) {
    const TrainingSpec& base = spec.base;
    Graph graph = JSONLoader::load(base.street);
    RoadNetwork road(graph);
    print("street: " + base.street.string() + " (" + std::to_string(road.laneCount()) + " lanes)");
    ChoiceModelConfig teacherCfg = ChoiceModelConfig::load(spec.choiceParams);
    print("teacher: choice model \"" + teacherCfg.model + "\" from " + spec.choiceParams.string() +
          (spec.teacher.randomDrivers ? ", drawn drivers" : ", identical drivers") +
          (spec.teacher.observedOnly ? ", sees only what the networks see" : ", sees every route neighbour") +
          (spec.teacher.drivableEdges ? ", whole paved road" : ", lane edges"));
    fs::create_directories(base.outputDir);
    print("output: " + base.outputDir.string());

    // config.json: loads like a training's (viewer --run, "init" of the next episode)
    {
        std::ofstream f(base.configPath());
        if (!f) throw std::runtime_error("cannot write " + base.configPath().string());
        f << base.toJson().dump(4) << "\n";
    }

    // ---- 1. record the teacher
    DemoSet demos;
    if (reuseDemos && fs::exists(spec.demosPath())) {
        demos = DemoSet::load(spec.demosPath());
        print("demos: " + spec.demosPath().string() + " (reused)");
    } else {
        print("recording the teacher ...");
        Pass pass{spec.record.samplesPerType, spec.record.seconds, spec.record.seed, nullptr, 1.0f, "teacher"};
        demos = record(spec, road, teacherCfg, pass, print);
        demos.save(spec.demosPath());
        print("saved " + spec.demosPath().string());
    }

    Trainer fresh(road, base.trainer);  // networks initialised exactly as a training from scratch would
    Policy policy = fresh.policy();
    if (!base.init.empty()) {  // fine-tune an existing driver on the teacher instead of starting fresh
        policy = loadPolicy(base.init);
        print("starting from " + base.init.string());
        for (const std::string& line : base.prepareInitial(policy)) print("  " + line);
    }
    std::array<bool, kVehicleTypeCount> spawns{};
    for (VehicleType t : kVehicleTypes) spawns[static_cast<size_t>(index(t))] = fresh.spawns(t);
    std::ofstream log(base.outputDir / "pretrain_log.csv");
    log << "round,type,epoch,train_loss,heldout_loss,heldout_mse_accel,heldout_mse_steering,heldout_r2_accel,"
           "heldout_r2_steering,seconds\n";
    std::ofstream evalLog(base.evalLogPath());
    evalLog << Trainer::evalCsvHeader() << "\n";

    // ---- 2. clone (round 0), then DAgger rounds; each round evaluated and saved
    Policy best;
    float bestScore = -1;
    int bestRound = 0;
    for (int round = 0; round <= spec.dagger.rounds; ++round) {
        if (round > 0) {
            const auto& betas = spec.dagger.beta;
            const float beta = betas[std::min(static_cast<size_t>(round - 1), betas.size() - 1)];
            char line[160];
            std::snprintf(line, sizeof line, "DAgger round %d: the clone drives (teacher on %.0f%% of the steps), the teacher labels ...",
                          round, 100.0f * beta);
            print(line);
            const Policy student = policy;
            Pass pass{spec.dagger.samplesPerType, spec.dagger.seconds, spec.record.seed + 1000003ull * static_cast<uint64_t>(round),
                      &student, beta, "driven"};
            DemoSet more = record(spec, road, teacherCfg, pass, print);
            for (size_t i = 0; i < kVehicleTypeCount; ++i)
                for (DemoTrack& tr : more.tracks[i]) demos.tracks[i].push_back(std::move(tr));
        }
        for (VehicleType t : kVehicleTypes) {
            const size_t i = static_cast<size_t>(index(t));
            if (demos.tracks[i].size() < 2) {
                if (round == 0) print(std::string(toString(t)) + ": not enough recorded trajectories, left untrained");
                continue;
            }
            ActorCritic& net = policy[i];
            if (round == 0) print(std::string(toString(t)) + ": network " + net.describeLayers());
            print(std::string(toString(t)) + ": " + std::to_string(demos.samples(t)) + " samples");
            cloneActor(t, net, demos.tracks[i], spec.clone, spec.record.seed * 31ull + i + 7919ull * round, round, log, print);
            const auto& ls = spec.clone.logStd;
            for (int a = 0; a < kActionSize; ++a) net.logStd()(a) = ls.size() == 1 ? ls[0] : ls[static_cast<size_t>(a)];
        }
        savePolicy(base.outputDir / ("policy_round" + std::to_string(round) + ".bin"), policy);

        Trainer cloned(road, base.trainer, policy);
        EvalStats e = cloned.evaluate();
        evalLog << cloned.evalCsvRow(round, e) << "\n" << std::flush;  // "iteration" = round
        print(evalLine("eval round " + std::to_string(round) + " (mean action)", e, spawns));
        float score = 0;
        int types = 0;
        for (VehicleType t : kVehicleTypes) {
            const size_t i = static_cast<size_t>(index(t));
            if (!spawns[i]) continue;
            score += static_cast<float>(e.types[i].exits) / static_cast<float>(std::max(e.types[i].episodes, 1));
            ++types;
        }
        score /= static_cast<float>(std::max(types, 1));
        if (score > bestScore) {
            bestScore = score;
            best = policy;
            bestRound = round;
        }
    }
    savePolicy(base.policyPath(), best);
    char line[160];
    std::snprintf(line, sizeof line, "saved %s (round %d, mean exit share %.0f%%)", base.policyPath().string().c_str(),
                  bestRound, 100.0f * bestScore);
    print(line);

    // ---- 3. the teacher in the same evaluation world, for comparison
    Trainer evaluator(road, base.trainer, best);
    ChoiceController teacher(teacherCfg, spec.base.trainer.eval.seed, spec.teacher);
    print(evalLine("eval teacher                   ", evaluator.evaluate(&teacher), spawns));
    print("watch it:  buildnrun.bat --run " + base.outputDir.string());
}

}  // namespace ppo
