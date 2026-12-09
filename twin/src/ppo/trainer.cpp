#include "ppo/trainer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "control/controller.hpp"
#include "ppo/observation.hpp"

namespace ppo {

struct Trainer::Track {
    VehicleType type = VehicleType::Car;
    bool frozen = false;  // its type is not being trained: keep only what the statistics need
    std::vector<Vec> obs, actions;
    std::vector<float> logProbs, values, rewards;
    std::vector<LstmState> states;  // recurrent networks: the memory before each step
    float routeLeft = 0;  // remaining route length when the last action was taken
    float borderClear = 0; // body clearance to the paved border when the last action was taken [m]
    bool stalled = false; // when the last action was taken: slow, with a free path ahead
    float danger = 0;     // (1 - ttc / horizon)^2 x speed factor when the last action was taken
};

struct Trainer::Env {
    World world;
    DemandPlayer player;
    std::unordered_map<int, Track> tracks;
    struct Episode { float ret = 0; int steps = 0; float stuckFor = 0; };  // stuckFor: [s] slower than stallSpeed in a row
    std::unordered_map<int, Episode> episodes;  // per vehicle, across rollouts
    std::unordered_map<int, LstmState> memory;  // per vehicle, across rollouts (recurrent networks)
    Env(const RoadNetwork& road, const std::vector<std::shared_ptr<const Demand>>& clips, const VehicleSpecs& vehicles,
        DemandPlayer::Options play, float crashHold, bool offRoadOnSurface)
        : world(road), player(road, clips, vehicles, play) {
        world.setCrashHoldSeconds(crashHold);
        world.setOffRoadOnSurface(offRoadOnSurface);
    }
};

Trainer::Trainer(const RoadNetwork& road, TrainerConfig cfg, std::optional<Policy> initial)
    : road_(road), cfg_(std::move(cfg)), rng_(cfg_.seed) {
    for (VehicleType t : kVehicleTypes) {
        size_t i = static_cast<size_t>(index(t));
        if (initial) {
            policy_[i] = (*initial)[i];
        } else {
            policy_[i] = ActorCritic(ObservationEncoder::kSize, kActionSize, cfg_.hidden, cfg_.seed * 1000003ull + i + 1,
                                     cfg_.initialLogStd.empty() ? 0.0f : cfg_.initialLogStd.front(), cfg_.lstm);
            if (cfg_.initialLogStd.size() == static_cast<size_t>(kActionSize))
                for (int a = 0; a < kActionSize; ++a) policy_[i].logStd()(a) = cfg_.initialLogStd[static_cast<size_t>(a)];
        }
        checkNetworkShape(policy_[i].obsSize(), policy_[i].actionSize());
    }
    for (ActorCritic& net : policy_) updaters_.push_back(std::make_unique<PpoUpdater>(net, cfg_.ppo));
    if (cfg_.demand.empty())
        throw std::runtime_error("training needs traffic: \"demand\" (video clips, python -m twin.measure.demand)");
    for (const auto& path : cfg_.demand) clips_.push_back(std::make_shared<const Demand>(Demand::load(path, road_)));
    if (cfg_.eval.demand.empty()) evalClips_.push_back(clips_.front());
    for (const auto& path : cfg_.eval.demand) evalClips_.push_back(std::make_shared<const Demand>(Demand::load(path, road_)));
    for (int w = 0; w < cfg_.worlds; ++w)
        envs_.push_back(std::make_unique<Env>(road_, clips_, cfg_.vehicles,
                                              DemandPlayer::Options{true, true, cfg_.seed * 7919ull + static_cast<uint64_t>(w), false},
                                              cfg_.crashHoldSeconds, cfg_.offRoadOnSurface));
    if (cfg_.balance && cfg_.samplesPerType <= 0) throw std::runtime_error("balanced training needs samplesPerType > 0");
    for (VehicleType t : kVehicleTypes) {
        size_t i = static_cast<size_t>(index(t));
        spawns_[i] = envs_.front()->player.drives(t);
        frozen_[i] = cfg_.balance && !spawns_[i];  // nothing to train on
    }
}

bool Trainer::done() const {
    if (!cfg_.balance) return false;
    for (bool f : frozen_)
        if (!f) return false;
    return true;
}

Trainer::~Trainer() = default;

void Trainer::finish(Track& t, float nextValue, Batch& batch) const {
    if (t.frozen || t.rewards.empty()) return;
    batch.trackStarts.push_back(batch.obs.size());
    computeGae(t.rewards, t.values, nextValue, cfg_.ppo.gamma, cfg_.ppo.lambda, batch.advantages, batch.returns);
    batch.states.insert(batch.states.end(), t.states.begin(), t.states.end());
    batch.obs.insert(batch.obs.end(), t.obs.begin(), t.obs.end());
    batch.actions.insert(batch.actions.end(), t.actions.begin(), t.actions.end());
    batch.logProbs.insert(batch.logProbs.end(), t.logProbs.begin(), t.logProbs.end());
    batch.values.insert(batch.values.end(), t.values.begin(), t.values.end());
}

void Trainer::resetEnv(Env& env) {
    ++resets_;
    env.world.reset();
    env.player.reset(cfg_.seed * 104729ull + resets_);
    env.tracks.clear();
    env.episodes.clear();
    env.memory.clear();
}

void Trainer::collect(Env& env, std::array<Batch, kVehicleTypeCount>& batches,
                      std::array<TypeIterationStats, kVehicleTypeCount>& stats) {
    World& world = env.world;
    const RewardConfig& R = cfg_.reward;
    std::normal_distribution<float> normal(0.0f, 1.0f);
    auto typeIdx = [](VehicleType t) { return static_cast<size_t>(index(t)); };
    auto endEpisode = [&](int id, VehicleType type) {
        auto it = env.episodes.find(id);
        if (it == env.episodes.end()) return;
        TypeIterationStats& s = stats[typeIdx(type)];
        ++s.episodes;
        s.meanReturn += it->second.ret;   // summed here, divided at the end of iterate()
        s.meanLength += static_cast<float>(it->second.steps);
        env.episodes.erase(it);
    };
    auto valueNow = [&](int id, VehicleType type) {  // of the next step, without committing the memory
        const ActorCritic& net = policy_[typeIdx(type)];
        auto m = env.memory.find(id);
        LstmState state = m != env.memory.end() ? m->second : net.initialState();
        return net.value(net.features(ObservationEncoder::encode(world.perceive(id, cfg_.perception)), state));
    };

    std::vector<int> ids;
    for (int step = 0; step < cfg_.rolloutSteps; ++step) {
        env.player.update(world, cfg_.dt);

        // ---- act
        ids.clear();
        for (const Vehicle& v : world.vehicles())
            if (!v.crashed && !v.scripted()) ids.push_back(v.id);  // wrecks and recordings are not agents
        for (int id : ids) {
            const Vehicle& v = *world.find(id);
            const ActorCritic& net = policy_[typeIdx(v.params.type)];
            Perception per = world.perceive(id, cfg_.perception);
            Vec obs = ObservationEncoder::encode(per);
            auto [mem, isNew] = env.memory.try_emplace(id);
            if (isNew) mem->second = net.initialState();
            LstmState before = net.recurrent() ? mem->second : LstmState{};
            Vec feat = net.features(obs, mem->second);
            Vec mean = net.actionMean(feat);
            Track& t = env.tracks[id];
            t.type = v.params.type;
            t.frozen = frozen_[typeIdx(v.params.type)];
            t.routeLeft = world.remainingRoute(v);
            t.borderClear = std::min(per.roadLeft, per.roadRight) - 0.5f * v.params.width;
            bool yielding = false;  // someone to give way to at a crossing / merge just ahead
            if (R.stallYield > 0)
                for (const ConflictInfo& c : per.conflicts)
                    if (c.distance > -c.clearance && c.distance < R.stallYield && c.otherDistance > -c.otherClearance &&
                        c.otherDistance < R.stallYield) {
                        yielding = true;
                        break;
                    }
            // the free-space rays ahead: nearest body (bumper gap) and soonest predicted collision
            float rayGap = kNoObstacle, rayTtc = per.rayHorizon;
            const float maxAngle = R.dangerAngle * tr::kPi / 180.0f + 1e-4f;
            for (const RayInfo& ray : per.rays)
                if (std::abs(ray.angle) <= maxAngle) {
                    rayGap = std::min(rayGap, ray.body - 0.5f * v.params.length);
                    rayTtc = std::min(rayTtc, ray.ttc);
                }
            if (R.stallRays != 0.0f && (rayGap < R.stallGap || rayTtc < per.rayHorizon)) yielding = true;
            t.stalled = v.speed < R.stallSpeed && per.leader.gap > R.stallGap && !yielding;
            t.danger = 0;
            if (R.danger != 0.0f && per.rayHorizon > 0) {
                const float x = std::clamp(1.0f - rayTtc / per.rayHorizon, 0.0f, 1.0f);
                const float moving = cfg_.perception.rayMinSpeed > 0
                                         ? std::min(v.speed / cfg_.perception.rayMinSpeed, 1.0f) : 1.0f;
                t.danger = x * x * moving;
            }
            if (t.frozen) {  // finished training: drive with the mean action, record nothing
                world.setCommand(id, decodeAction(mean, v.params));
                continue;
            }
            Vec action = mean;
            Vec std = net.actionStd();
            for (Eigen::Index i = 0; i < action.size(); ++i) action(i) += std(i) * normal(rng_);
            t.logProbs.push_back(gaussianLogProb(action, mean, net.logStd()));
            t.values.push_back(net.value(feat));
            if (net.recurrent()) t.states.push_back(std::move(before));
            t.obs.push_back(std::move(obs));
            t.actions.push_back(action);
            world.setCommand(id, decodeAction(action, v.params));
        }

        // ---- step; vehicles that left get their final reward
        for (const WorldEvent& e : world.step(cfg_.dt)) {
            env.memory.erase(e.vehicle);
            auto it = env.tracks.find(e.vehicle);
            if (it == env.tracks.end()) continue;
            Track& t = it->second;
            TypeIterationStats& s = stats[typeIdx(t.type)];
            float r = 0;
            if (e.type == EventType::Exited) { r = e.reachedDestination ? R.reachedExit : 0.0f; ++s.exits; }
            // (terminal step: no time penalty, so ending early is never a way to save time cost)
            else if (e.type == EventType::Crashed) {
                r = e.atFault ? R.crash : R.crashVictim;
                ++s.crashes;
                if (e.atFault) ++s.crashesAtFault;
            }
            else { r = R.offRoad; ++s.offRoads; }
            t.rewards.push_back(r);
            auto& ep = env.episodes[e.vehicle];
            ep.ret += r;
            ++ep.steps;
            finish(t, 0.0f, batches[typeIdx(t.type)]);  // terminal
            endEpisode(e.vehicle, t.type);
            env.tracks.erase(it);
        }

        // ---- everyone still driving
        for (auto it = env.tracks.begin(); it != env.tracks.end();) {
            Track& t = it->second;
            const Vehicle* v = world.find(it->first);
            if (!v) { env.memory.erase(it->first); it = env.tracks.erase(it); continue; }  // removed by someone else
            const RoadLane& lane = road_.lane(v->lane);
            float progress = t.routeLeft - world.remainingRoute(*v);
            float off = v->lateralOffset / std::max(lane.width * 0.5f, 0.1f);
            float steer = v->steer / std::max(v->params.maxSteer, 0.01f);
            float r = R.progress * progress - R.lateral * off * off - R.steering * steer * steer - R.time -
                      (t.stalled ? R.stall : 0.0f) - R.danger * t.danger;
            if (R.border != 0.0f && R.borderMargin > 0.0f && t.borderClear < R.borderMargin) {
                const float x = 1.0f - t.borderClear / R.borderMargin;
                r -= R.border * x * x;
            }
            auto& ep = env.episodes[it->first];
            ep.stuckFor = v->speed < R.stallSpeed ? ep.stuckFor + cfg_.dt : 0.0f;
            bool stuck = cfg_.stuckSeconds > 0 && ep.stuckFor >= cfg_.stuckSeconds - 1e-4f;
            bool timedOut = !stuck && world.time() - v->spawnTime > cfg_.maxEpisodeSeconds;
            if (stuck) r += R.stuck;
            else if (timedOut) r += R.timeout;
            t.rewards.push_back(r);
            ep.ret += r;
            ++ep.steps;

            // stuck: removed, a failure (terminal). timeout: a failure (terminal) when reward.timeout != 0,
            // else a bootstrapped cut-off.
            if (stuck || timedOut) {
                if (stuck) ++stats[typeIdx(t.type)].stucks;
                else ++stats[typeIdx(t.type)].timeouts;
                bool terminal = stuck || R.timeout != 0.0f;
                if (!t.frozen) finish(t, terminal ? 0.0f : valueNow(it->first, t.type), batches[typeIdx(t.type)]);
                endEpisode(it->first, t.type);
                env.memory.erase(it->first);
                world.remove(it->first);
                it = env.tracks.erase(it);
                continue;
            }
            ++it;
        }
    }

    // ---- end of the rollout: cut every trajectory off, bootstrapped; the vehicles keep driving
    for (auto& [id, t] : env.tracks)
        if (!t.frozen) finish(t, valueNow(id, t.type), batches[typeIdx(t.type)]);
    env.tracks.clear();
    std::erase_if(env.memory, [&](const auto& kv) { return world.find(kv.first) == nullptr; });
}

IterationStats Trainer::iterate(int iteration, int total) {
    auto start = std::chrono::steady_clock::now();
    IterationStats out;
    out.iteration = iteration;
    if (cfg_.resetEvery > 0 && iteration > 0 && iteration % cfg_.resetEvery == 0)
        for (auto& env : envs_) resetEnv(*env);

    std::array<Batch, kVehicleTypeCount> batches;
    for (auto& env : envs_) collect(*env, batches, out.types);

    for (VehicleType t : kVehicleTypes) {
        size_t i = static_cast<size_t>(index(t));
        TypeIterationStats& s = out.types[i];
        if (s.episodes > 0) {
            s.meanReturn /= static_cast<float>(s.episodes);
            s.meanLength /= static_cast<float>(s.episodes);
        }
        Batch& batch = batches[i];
        if (!frozen_[i]) {
            float frac = 0;
            if (cfg_.balance) {
                // Trim to the budget left, so every type ends on exactly samplesPerType.
                long long left = cfg_.samplesPerType - trained_[i];
                if (static_cast<long long>(batch.size()) > left)
                    batch.truncate(static_cast<size_t>(std::max(left, 0LL)));
                frac = static_cast<float>(trained_[i]) / static_cast<float>(cfg_.samplesPerType);
            } else if (total > 0) {
                frac = static_cast<float>(iteration) / static_cast<float>(total);
            }
            s.learningRate = cfg_.ppo.learningRate * (cfg_.annealLearningRate ? std::max(1.0f - frac, 0.0f) : 1.0f);
            if (!std::isnan(cfg_.entropyCoefEnd))
                updaters_[i]->setEntropyCoef(cfg_.ppo.entropyCoef +
                                             (cfg_.entropyCoefEnd - cfg_.ppo.entropyCoef) * std::clamp(frac, 0.0f, 1.0f));
            s.samples = static_cast<int>(batch.size());
            s.criticOnly = iteration < cfg_.criticWarmupIterations;
            updaters_[i]->setCriticOnly(s.criticOnly);
            s.update = updaters_[i]->update(batch, rng_, s.learningRate);
            if (!s.criticOnly) trained_[i] += static_cast<long long>(batch.size());
            if (cfg_.balance && trained_[i] >= cfg_.samplesPerType) frozen_[i] = true;
            out.learningRate = std::max(out.learningRate, s.learningRate);
        }
        s.update.entropy = gaussianEntropy(policy_[i].logStd());  // also meaningful when frozen
        s.trainedSamples = trained_[i];
        s.frozen = frozen_[i];
    }
    out.seconds = std::chrono::duration<float>(std::chrono::steady_clock::now() - start).count();
    return out;
}

std::string Trainer::csvHeader() {
    std::string h = "iteration,seconds,learning_rate";
    for (VehicleType t : kVehicleTypes) {
        std::string p = std::string(",") + toString(t) + "_";
        for (const char* c : {"samples", "episodes", "mean_return", "mean_length", "exits", "crashes", "crashes_at_fault", "off_road",
                              "timeouts", "stuck", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
                              "explained_variance", "action_std", "trained_samples", "frozen", "learning_rate",
                              "entropy_coef", "value_mean", "value_std"})
            h += p + c;
    }
    return h;
}

std::string Trainer::csvRow(const IterationStats& s) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%d,%.3f,%.6g", s.iteration, s.seconds, s.learningRate);
    std::string row = buf;
    for (const TypeIterationStats& t : s.types) {
        const UpdateStats& u = t.update;
        char b[512];
        // action std from the entropy of a 2-D Gaussian: H = sum(logstd) + (1 + log 2pi)
        float meanLogStd = (u.entropy - (1.0f + 1.8378770664f)) / 2.0f;
        std::snprintf(b, sizeof b, ",%d,%d,%.4f,%.1f,%d,%d,%d,%d,%d,%d,%.5f,%.5f,%.4f,%.5f,%.4f,%.4f,%.4f,%lld,%d,%.6g,%.6g,%.4f,%.4f",
                      t.samples, t.episodes, t.meanReturn, t.meanLength, t.exits, t.crashes, t.crashesAtFault, t.offRoads, t.timeouts, t.stucks,
                      u.policyLoss, u.valueLoss, u.entropy, u.approxKl, u.clipFraction, u.explainedVariance,
                      std::exp(meanLogStd), t.trainedSamples, t.frozen ? 1 : 0, t.learningRate, u.entropyCoef,
                      u.valueMean, u.valueStd);
        row += b;
    }
    return row;
}

}  // namespace ppo

namespace ppo {

EvalStats Trainer::evaluate(Controller* driver) const {
    auto start = std::chrono::steady_clock::now();
    const EvalConfig& ec = cfg_.eval;
    Env env(road_, evalClips_, cfg_.vehicles, DemandPlayer::Options{true, false, ec.seed, false}, cfg_.crashHoldSeconds,
            cfg_.offRoadOnSurface);
    World& world = env.world;
    const RewardConfig& R = cfg_.reward;
    EvalStats out;
    auto counted = [&](const Vehicle& v) { return !v.scripted() && v.spawnTime >= ec.warmup - 1e-4f; };
    auto end = [&](VehicleType type, float spawnTime) -> TypeEvalStats& {
        TypeEvalStats& s = out.types[static_cast<size_t>(index(type))];
        ++s.episodes;
        s.seconds += world.time() - spawnTime;
        return s;
    };
    std::unordered_map<int, std::pair<VehicleType, float>> before;  // counted vehicles: type, spawn time

    const int steps = static_cast<int>(std::lround((ec.warmup + ec.seconds) / cfg_.dt));
    std::vector<int> ids;
    for (int step = 0; step < steps; ++step) {
        env.player.update(world, cfg_.dt);
        ids.clear();
        for (const Vehicle& v : world.vehicles())
            if (!v.crashed && !v.scripted()) ids.push_back(v.id);
        for (int id : ids) {
            const Vehicle& v = *world.find(id);
            if (driver) {
                world.setCommand(id, driver->act(world.perceive(id, cfg_.perception)));
                continue;
            }
            const ActorCritic& net = policy_[static_cast<size_t>(index(v.params.type))];
            auto [mem, isNew] = env.memory.try_emplace(id);
            if (isNew) mem->second = net.initialState();
            Vec feat = net.features(ObservationEncoder::encode(world.perceive(id, cfg_.perception)), mem->second);
            world.setCommand(id, decodeAction(net.actionMean(feat), v.params));
        }
        // Who leaves the road this step (the world forgets them during step()).
        before.clear();
        for (const Vehicle& v : world.vehicles())
            if (!v.crashed && counted(v)) before.emplace(v.id, std::pair{v.params.type, v.spawnTime});
        for (const WorldEvent& e : world.step(cfg_.dt)) {
            env.memory.erase(e.vehicle);
            auto it = before.find(e.vehicle);
            if (it == before.end()) continue;
            TypeEvalStats& s = end(it->second.first, it->second.second);
            if (e.type == EventType::Exited) ++s.exits;  // reached its destination or not: it left the road
            else if (e.type == EventType::Crashed) { ++s.crashes; if (e.atFault) ++s.crashesAtFault; }
            else ++s.offRoads;
        }
        // The training's removal rules.
        ids.clear();
        for (const Vehicle& v : world.vehicles())
            if (!v.crashed && !v.scripted()) ids.push_back(v.id);
        for (int id : ids) {
            const Vehicle& v = *world.find(id);
            float& stuckFor = env.episodes[id].stuckFor;
            stuckFor = v.speed < R.stallSpeed ? stuckFor + cfg_.dt : 0.0f;
            bool stuck = cfg_.stuckSeconds > 0 && stuckFor >= cfg_.stuckSeconds - 1e-4f;
            bool timedOut = !stuck && world.time() - v.spawnTime > cfg_.maxEpisodeSeconds;
            if (!stuck && !timedOut) continue;
            if (counted(v)) {
                TypeEvalStats& s = end(v.params.type, v.spawnTime);
                if (stuck) ++s.stucks;
                else ++s.timeouts;
            }
            env.memory.erase(id);
            env.episodes.erase(id);
            world.remove(id);
        }
    }
    out.wallSeconds = std::chrono::duration<float>(std::chrono::steady_clock::now() - start).count();
    return out;
}

std::string Trainer::evalCsvHeader() {
    std::string h = "iteration";
    for (VehicleType t : kVehicleTypes) {
        std::string p = std::string(",") + toString(t) + "_";
        for (const char* c : {"trained_samples", "episodes", "exit", "crash", "crash_at_fault", "off_road", "stuck",
                              "timeout", "mean_seconds"})
            h += p + c;
    }
    return h;
}

std::string Trainer::evalCsvRow(int iteration, const EvalStats& e) const {
    std::string row = std::to_string(iteration);
    for (VehicleType t : kVehicleTypes) {
        const size_t i = static_cast<size_t>(index(t));
        const TypeEvalStats& s = e.types[i];
        const float n = static_cast<float>(std::max(s.episodes, 1));
        char b[256];
        std::snprintf(b, sizeof b, ",%lld,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f", trained_[i], s.episodes,
                      s.exits / n, s.crashes / n, s.crashesAtFault / n, s.offRoads / n, s.stucks / n, s.timeouts / n,
                      s.seconds / n);
        row += b;
    }
    return row;
}

}  // namespace ppo
