#include "ppo/train_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "json_util.hpp"
#include "ppo/observation.hpp"

namespace ppo {

namespace fs = std::filesystem;

namespace {

void check(bool ok, const std::string& where, const std::string& what) {
    if (!ok) throw std::runtime_error(where + ": " + what);
}

void validate(const TrainingSpec& s, const std::string& where) {
    const TrainerConfig& t = s.trainer;
    const PpoConfig& p = t.ppo;
    check(s.iterations >= 1, where, "iterations must be >= 1");
    check(s.maxIterations >= 0, where, "maxIterations must be >= 0");
    if (t.balance)
        check(t.samplesPerType > 0, where, "balance: true needs \"samplesPerType\" (training samples per vehicle type)");
    else
        check(t.samplesPerType == 0, where, "samplesPerType only applies with \"balance\": true");
    check(s.saveEvery >= 1, where, "output.saveEvery must be >= 1");
    check(t.worlds >= 1, where, "env.worlds must be >= 1");
    check(t.rolloutSteps >= 1, where, "env.rolloutSteps must be >= 1");
    check(t.dt > 0 && t.dt <= 1, where, "env.dt must be in (0, 1]");
    check(t.resetEvery >= 0, where, "env.resetEvery must be >= 0");
    check(t.maxEpisodeSeconds > 0, where, "env.maxEpisodeSeconds must be > 0");
    check(t.crashHoldSeconds >= 0, where, "env.crashHoldSeconds must be >= 0");
    check(t.stuckSeconds >= 0, where, "env.stuckSeconds must be >= 0");
    check(t.perception.coneRange > 0, where, "env.perception.coneRange must be > 0");
    check(t.perception.coneHalfAngleDeg > 0 && t.perception.coneHalfAngleDeg <= 180, where,
          "env.perception.coneHalfAngleDeg must be in (0, 180]");
    check(t.perception.sideReach >= 0 && t.perception.rearReach >= 0, where,
          "env.perception.sideReach and rearReach must be >= 0");
    check(t.perception.sideReach == 0 || t.perception.coneHalfAngleDeg < 90, where,
          "env.perception.coneHalfAngleDeg must be < 90 with sideReach > 0 (the fan ahead of the box)");
    check(t.perception.roadBorderRange > 0, where, "env.perception.roadBorderRange must be > 0");
    check(t.perception.rayRange > 0 && t.perception.rayHorizon > 0 && t.perception.rayMinSpeed >= 0, where,
          "env.perception.rayRange and rayHorizon must be > 0, rayMinSpeed >= 0");
    check(!t.hidden.empty(), where, "network.hidden needs at least one layer");
    for (int h : t.hidden) check(h >= 1, where, "network.hidden sizes must be >= 1");
    check(t.lstm >= 0, where, "network.lstm must be >= 0 (0 = feed-forward)");
    check(p.sequenceLength >= 1, where, "ppo.sequenceLength must be >= 1");
    check(t.initialLogStd.size() == 1 || t.initialLogStd.size() == static_cast<size_t>(kActionSize), where,
          "network.initialLogStd: one number, or one per action [longitudinal, steering]");
    check(std::isnan(t.entropyCoefEnd) || t.entropyCoefEnd >= 0, where, "ppo.entropyCoefEnd must be >= 0");
    check(t.criticWarmupIterations >= 0, where, "ppo.criticWarmupIterations must be >= 0");
    check(t.eval.every >= 0, where, "eval.every must be >= 0 (0 = no evaluation)");
    check(t.eval.seconds > 0 && t.eval.warmup >= 0, where, "eval.seconds must be > 0 and eval.warmup >= 0");
    check(p.learningRate > 0, where, "ppo.learningRate must be > 0");
    check(p.gamma > 0 && p.gamma <= 1, where, "ppo.gamma must be in (0, 1]");
    check(p.lambda >= 0 && p.lambda <= 1, where, "ppo.lambda must be in [0, 1]");
    check(p.clip > 0, where, "ppo.clip must be > 0");
    check(p.epochs >= 1, where, "ppo.epochs must be >= 1");
    check(p.minibatchSize >= 2, where, "ppo.minibatchSize must be >= 2");
    check(p.maxGradNorm >= 0 && p.targetKl >= 0, where, "ppo.maxGradNorm and ppo.targetKl must be >= 0");
}

// Floats as the short decimal they were written as (0.1f -> 0.1, not 0.10000000149011612).
double num(float x) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.6g", static_cast<double>(x));
    return std::strtod(buf, nullptr);
}

VehicleType typeNamed(const std::string& name, const std::string& where) {
    for (VehicleType t : kVehicleTypes)
        if (name == toString(t)) return t;
    throw std::runtime_error(where + ": unknown vehicle type \"" + name + "\" (car, motorcycle, bus)");
}

fs::path resolvePath(const std::string& s, const fs::path& baseDir) {
    fs::path p(s);
    return (p.is_absolute() ? p : baseDir / p).lexically_normal();
}

// "demand": a file, a folder or a pattern (Demand::expand), or a list of them; relative to the config.
std::vector<fs::path> demandList(const nlohmann::json* j, const fs::path& baseDir, const std::string& where) {
    std::vector<fs::path> out;
    if (!j) return out;
    std::vector<std::string> items;
    if (j->is_string()) {
        items.push_back(j->get<std::string>());
    } else if (j->is_array()) {
        for (const auto& e : *j) {
            if (!e.is_string()) throw std::runtime_error(where + ": expected file names");
            items.push_back(e.get<std::string>());
        }
    } else {
        throw std::runtime_error(where + ": expected a file name, folder or pattern, or a list of them");
    }
    for (const std::string& item : items)
        for (const fs::path& p : Demand::expand(resolvePath(item, baseDir).string())) out.push_back(p);
    return out;
}

}  // namespace

TrainingSpec TrainingSpec::fromJson(const nlohmann::json& j, const fs::path& baseDir, const std::string& where,
                                    const fs::path& defaultStreet, const fs::path& defaultVehicles) {
    TrainingSpec s;
    TrainerConfig& t = s.trainer;
    jsonutil::Reader r(j, where + ":");

    r.get("name", s.name);
    r.get("iterations", s.iterations);
    r.get("seed", t.seed);
    r.get("balance", t.balance);
    r.get("samplesPerType", t.samplesPerType);
    r.get("maxIterations", s.maxIterations);

    std::string str;
    s.street = r.get("street", str) ? resolvePath(str, baseDir) : defaultStreet;
    if (r.get("init", str)) s.init = resolvePath(str, baseDir);
    if (const auto* copy = r.sub("initCopy")) {
        check(copy->is_object(), where, "initCopy must be an object like {\"bus\": \"car\"}");
        for (const auto& [to, from] : copy->items()) {
            check(from.is_string(), where, "initCopy." + to + ": expected a vehicle type name");
            s.initCopy[typeNamed(to, where + ": initCopy")] = typeNamed(from.get<std::string>(), where + ": initCopy." + to);
        }
    }
    if (const auto* ls = r.sub("initLogStd")) {
        check(ls->is_object(), where, "initLogStd must be an object like {\"bus\": -1.2}");
        for (const auto& [type, v] : ls->items()) {
            check(v.is_number(), where, "initLogStd." + type + ": expected a number");
            s.initLogStd[typeNamed(type, where + ": initLogStd")] = v.get<float>();
        }
    }
    check(s.init.empty() ? s.initCopy.empty() && s.initLogStd.empty() : true, where,
          "initCopy / initLogStd need \"init\" (a starting policy)");

    // vehicles: a file name or the content inline ("traffic": the same, from configs written before random
    // traffic was removed; only its vehicle parameters are used)
    const auto* vehicles = r.sub("vehicles");
    const char* vehiclesKey = "vehicles";
    if (const auto* traffic = r.sub("traffic"); traffic && !vehicles) {
        vehicles = traffic;
        vehiclesKey = "traffic";
    }
    if (vehicles) {
        if (vehicles->is_string()) {
            t.vehicles = VehicleSpecs::load(resolvePath(vehicles->get<std::string>(), baseDir));
        } else if (std::string(vehiclesKey) == "traffic" || vehicles->contains("vehicles")) {
            t.vehicles = VehicleSpecs::fromJson(*vehicles, r.path(vehiclesKey));  // a whole file's content
        } else {  // inline per type, as toJson() writes it: {"car": {...}, ...}
            t.vehicles = VehicleSpecs::fromJson(nlohmann::json{{"vehicles", *vehicles}}, r.path(vehiclesKey));
        }
    } else if (!defaultVehicles.empty() && fs::exists(defaultVehicles)) {
        t.vehicles = VehicleSpecs::load(defaultVehicles);
    }
    r.sub("trafficRate");  // the random traffic rate of older configs: no longer used
    // demand: the video clips (twin-demand files) the training replays: a file, a folder or a pattern with
    // *, or a list of them
    t.demand = demandList(r.sub("demand"), baseDir, where + ": demand");

    s.outputDir = (baseDir / "runs" / s.name).lexically_normal();
    if (const auto* out = r.sub("output")) {
        jsonutil::Reader ro(*out, r.path("output"));
        if (ro.get("dir", str)) s.outputDir = resolvePath(str, baseDir);
        ro.get("saveEvery", s.saveEvery);
        ro.finish();
    }

    if (const auto* env = r.sub("env")) {
        jsonutil::Reader re(*env, r.path("env"));
        re.get("worlds", t.worlds);
        re.get("rolloutSteps", t.rolloutSteps);
        re.get("dt", t.dt);
        re.get("resetEvery", t.resetEvery);
        re.get("maxEpisodeSeconds", t.maxEpisodeSeconds);
        re.get("crashHoldSeconds", t.crashHoldSeconds);
        re.get("stuckSeconds", t.stuckSeconds);
        std::string offRoad;
        if (re.get("offRoad", offRoad)) {
            check(offRoad == "lane" || offRoad == "surface", where, "env.offRoad must be \"lane\" or \"surface\"");
            t.offRoadOnSurface = offRoad == "surface";
        }
        if (const auto* per = re.sub("perception")) {
            jsonutil::Reader rp(*per, re.path("perception"));
            rp.get("lookahead", t.perception.lookahead);
            rp.get("coneRange", t.perception.coneRange);
            rp.get("coneHalfAngleDeg", t.perception.coneHalfAngleDeg);
            rp.get("sideReach", t.perception.sideReach);
            rp.get("rearReach", t.perception.rearReach);
            rp.get("roadBorderRange", t.perception.roadBorderRange);
            float legacy = 0;
            rp.get("neighborRadius", legacy);  // older configs: no longer used
            rp.get("routeNeighborRadius", t.perception.routeNeighborRadius);
            rp.get("routeCorridor", t.perception.routeCorridor);
            rp.get("rayRange", t.perception.rayRange);
            rp.get("rayHorizon", t.perception.rayHorizon);
            rp.get("rayMinSpeed", t.perception.rayMinSpeed);
            rp.finish();
        }
        re.finish();
    }

    if (const auto* net = r.sub("network")) {
        jsonutil::Reader rn(*net, r.path("network"));
        rn.get("hidden", t.hidden);
        rn.get("lstm", t.lstm);
        if (const auto* ls = rn.sub("initialLogStd")) {
            if (ls->is_number()) {
                t.initialLogStd = {ls->get<float>()};
            } else {
                check(ls->is_array() && std::all_of(ls->begin(), ls->end(), [](const auto& x) { return x.is_number(); }),
                      where, "network.initialLogStd: a number or an array of numbers");
                t.initialLogStd = ls->get<std::vector<float>>();
            }
        }
        rn.finish();
    }

    if (const auto* ppo = r.sub("ppo")) {
        jsonutil::Reader rp(*ppo, r.path("ppo"));
        PpoConfig& p = t.ppo;
        rp.get("learningRate", p.learningRate);
        rp.get("annealLearningRate", t.annealLearningRate);
        rp.get("gamma", p.gamma);
        rp.get("lambda", p.lambda);
        rp.get("clip", p.clip);
        rp.get("entropyCoef", p.entropyCoef);
        rp.get("valueCoef", p.valueCoef);
        rp.get("maxGradNorm", p.maxGradNorm);
        rp.get("epochs", p.epochs);
        rp.get("minibatchSize", p.minibatchSize);
        rp.get("targetKl", p.targetKl);
        rp.get("normalizeAdvantages", p.normalizeAdvantages);
        rp.get("sequenceLength", p.sequenceLength);
        rp.get("normalizeValues", p.normalizeValues);
        rp.get("criticTrainsLstm", p.criticTrainsLstm);
        rp.get("entropyCoefEnd", t.entropyCoefEnd);
        rp.get("criticWarmupIterations", t.criticWarmupIterations);
        rp.finish();
    }

    if (const auto* ev = r.sub("eval")) {
        jsonutil::Reader re(*ev, r.path("eval"));
        re.get("every", t.eval.every);
        re.get("seconds", t.eval.seconds);
        re.get("warmup", t.eval.warmup);
        re.get("seed", t.eval.seed);
        re.sub("trafficRate");  // older configs: no longer used
        t.eval.demand = demandList(re.sub("demand"), baseDir, where + ": eval.demand");
        re.finish();
    }

    if (const auto* rew = r.sub("reward")) {
        jsonutil::Reader rr(*rew, r.path("reward"));
        RewardConfig& w = t.reward;
        rr.get("progress", w.progress);
        rr.get("reachedExit", w.reachedExit);
        rr.get("crash", w.crash);
        w.crashVictim = w.crash;  // configs from before crashVictim: every crash costs the same
        rr.get("crashVictim", w.crashVictim);
        rr.get("offRoad", w.offRoad);
        rr.get("lateral", w.lateral);
        rr.get("steering", w.steering);
        rr.get("time", w.time);
        rr.get("stall", w.stall);
        rr.get("stallSpeed", w.stallSpeed);
        rr.get("stallGap", w.stallGap);
        rr.get("stallYield", w.stallYield);
        rr.get("timeout", w.timeout);
        rr.get("stuck", w.stuck);
        rr.get("border", w.border);
        rr.get("borderMargin", w.borderMargin);
        rr.get("danger", w.danger);
        rr.get("dangerAngle", w.dangerAngle);
        rr.get("stallRays", w.stallRays);
        rr.finish();
    }

    r.finish();
    validate(s, where);
    return s;
}

std::vector<std::string> TrainingSpec::prepareInitial(Policy& policy) const {
    std::vector<std::string> done;
    for (const auto& [to, from] : initCopy) {
        policy[static_cast<size_t>(index(to))] = policy[static_cast<size_t>(index(from))];
        done.push_back(std::string(toString(to)) + ": starts from the " + toString(from) + " networks");
    }
    for (VehicleType t : kVehicleTypes) {  // a bigger network than the starting policy: grow it
        ActorCritic& net = policy[static_cast<size_t>(index(t))];
        std::vector<int> want{net.actor().inputSize() - net.memorySize() + std::max(trainer.lstm, 0)};
        want.insert(want.end(), trainer.hidden.begin(), trainer.hidden.end());
        want.push_back(net.actionSize());
        if (want == net.actor().sizes() && std::max(trainer.lstm, 0) == net.memorySize()) continue;
        const std::string before = net.describeLayers();
        net = net.widened(trainer.hidden, trainer.lstm, trainer.seed * 1000003ull + static_cast<uint64_t>(index(t)) + 17);
        done.push_back(std::string(toString(t)) + ": grown " + before + " -> " + net.describeLayers() +
                       " (same outputs; new units start with zero outgoing weights)");
    }
    for (const auto& [type, v] : initLogStd) {
        policy[static_cast<size_t>(index(type))].logStd().setConstant(v);
        char buf[96];
        std::snprintf(buf, sizeof buf, "%s: log std reset to %g (std %.3f)", toString(type), static_cast<double>(v),
                      std::exp(static_cast<double>(v)));
        done.push_back(buf);
    }
    return done;
}

TrainingSpec TrainingSpec::load(const fs::path& path, const fs::path& defaultStreet, const fs::path& defaultVehicles) {
    nlohmann::json j = jsonutil::parseFile(path);
    // Unnamed configs are named after their file (runs go to runs/<name>).
    if (j.is_object() && !j.contains("name")) j["name"] = path.stem().string();
    fs::path base = fs::absolute(path).parent_path();
    return fromJson(j, base, path.string(), defaultStreet, defaultVehicles);
}

nlohmann::ordered_json TrainingSpec::toJson() const {
    using Json = nlohmann::ordered_json;
    const TrainerConfig& t = trainer;
    const PpoConfig& p = t.ppo;
    const RewardConfig& w = t.reward;
    Json j;
    j["name"] = name;
    j["iterations"] = iterations;
    j["seed"] = t.seed;
    j["balance"] = t.balance;
    j["samplesPerType"] = t.balance ? Json(t.samplesPerType) : Json(nullptr);
    j["maxIterations"] = maxIterations;
    j["street"] = fs::absolute(street).lexically_normal().string();
    j["init"] = init.empty() ? Json(nullptr) : Json(fs::absolute(init).lexically_normal().string());
    if (!initCopy.empty()) {
        Json c = Json::object();
        for (const auto& [to, from] : initCopy) c[toString(to)] = toString(from);
        j["initCopy"] = c;
    }
    if (!initLogStd.empty()) {
        Json c = Json::object();
        for (const auto& [type, v] : initLogStd) c[toString(type)] = num(v);
        j["initLogStd"] = c;
    }
    j["output"] = {{"dir", fs::absolute(outputDir).lexically_normal().string()}, {"saveEvery", saveEvery}};
    j["env"] = {{"worlds", t.worlds},
                {"rolloutSteps", t.rolloutSteps},
                {"dt", num(t.dt)},
                {"resetEvery", t.resetEvery},
                {"maxEpisodeSeconds", num(t.maxEpisodeSeconds)},
                {"crashHoldSeconds", num(t.crashHoldSeconds)},
                {"stuckSeconds", num(t.stuckSeconds)},
                {"offRoad", t.offRoadOnSurface ? "surface" : "lane"},
                {"perception",
                 {{"lookahead", num(t.perception.lookahead)},
                  {"coneRange", num(t.perception.coneRange)},
                  {"coneHalfAngleDeg", num(t.perception.coneHalfAngleDeg)},
                  {"sideReach", num(t.perception.sideReach)},
                  {"rearReach", num(t.perception.rearReach)},
                  {"roadBorderRange", num(t.perception.roadBorderRange)},
                  {"routeNeighborRadius", num(t.perception.routeNeighborRadius)},
                  {"routeCorridor", num(t.perception.routeCorridor)},
                  {"rayRange", num(t.perception.rayRange)},
                  {"rayHorizon", num(t.perception.rayHorizon)},
                  {"rayMinSpeed", num(t.perception.rayMinSpeed)}}}};
    Json logStd = Json::array();
    for (float v : t.initialLogStd) logStd.push_back(num(v));
    j["network"] = {{"hidden", t.hidden}, {"lstm", t.lstm},
                    {"initialLogStd", logStd.size() == 1 ? logStd[0] : logStd}};
    j["ppo"] = {{"learningRate", num(p.learningRate)}, {"annealLearningRate", t.annealLearningRate},
                {"gamma", num(p.gamma)},               {"lambda", num(p.lambda)},
                {"clip", num(p.clip)},                 {"entropyCoef", num(p.entropyCoef)},
                {"valueCoef", num(p.valueCoef)},       {"maxGradNorm", num(p.maxGradNorm)},
                {"epochs", p.epochs},             {"minibatchSize", p.minibatchSize},
                {"targetKl", num(p.targetKl)},         {"normalizeAdvantages", p.normalizeAdvantages},
                {"sequenceLength", p.sequenceLength},  {"normalizeValues", p.normalizeValues},
                {"criticTrainsLstm", p.criticTrainsLstm},  {"criticWarmupIterations", t.criticWarmupIterations},
                {"entropyCoefEnd", std::isnan(t.entropyCoefEnd) ? Json(nullptr) : Json(num(t.entropyCoefEnd))}};
    auto paths = [](const std::vector<fs::path>& list) {
        Json a = Json::array();
        for (const fs::path& p : list) a.push_back(fs::absolute(p).lexically_normal().string());
        return a;
    };
    j["demand"] = paths(t.demand);
    j["eval"] = {{"every", t.eval.every},
                 {"seconds", num(t.eval.seconds)},
                 {"warmup", num(t.eval.warmup)},
                 {"seed", t.eval.seed},
                 {"demand", paths(t.eval.demand)}};
    j["reward"] = {{"progress", num(w.progress)}, {"reachedExit", num(w.reachedExit)}, {"crash", num(w.crash)},
                   {"crashVictim", num(w.crashVictim)},
                   {"offRoad", num(w.offRoad)},   {"lateral", num(w.lateral)},         {"steering", num(w.steering)},
                   {"time", num(w.time)},         {"stall", num(w.stall)},             {"stallSpeed", num(w.stallSpeed)},
                   {"stallGap", num(w.stallGap)}, {"stallYield", num(w.stallYield)}, {"timeout", num(w.timeout)},
                   {"stuck", num(w.stuck)},       {"border", num(w.border)},
                   {"borderMargin", num(w.borderMargin)}, {"danger", num(w.danger)},
                   {"dangerAngle", num(w.dangerAngle)},   {"stallRays", num(w.stallRays)}};
    j["vehicles"] = t.vehicles.toJson(/*all=*/true)["vehicles"];
    return j;
}

}  // namespace ppo
