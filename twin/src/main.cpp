// traffic_ppo launcher.
//
// Viewer / headless simulation:
//   traffic_ppo [street.json] [options]
//     --seed N            seed of the drivers' random draws (default 1)
//     --driver NAME       who drives the traffic: "choice" (default), "idm", "neural" or "twolane" (the TwoLaneSim
//                         Unity project's car / motorcycle networks, control/twolane_controller.hpp)
//     --twolane-dir DIR   twolane driver: folder of its weights (default twin/models/twolane)
//     --twolane-speed V   twolane driver: target speed before the per-driver hurry factor (default 15 m/s, as there)
//     --params FILE       parameters for the choice driver (default fitcore.json)
//     --choice-identical  choice driver: every driver of a type the same (no drawn desired speed, caution, lane position)
//     --choice-observed   choice driver: reacts only to the vehicles the neural networks observe
//     --choice-drivable   choice driver: road edges = the paved surface's border, not the lane's
//                         (these make it the behaviour-cloning teacher, see --pretrain)
//     --demand PATH       the traffic: video clips (twin-demand files from python -m twin.measure.demand, see
//                         env/demand.hpp), played one after another: a file, a folder of *.demand.json, or a
//                         pattern with *; repeat it for more (default: the run's clips with --run, else demand.json).
//                         Every tracked vehicle enters where and when it was seen; there is no random traffic
//     --vehicles FILE     vehicle types' sizes and limits (default vehicles.json; an old traffic.json also works)
//     --random-traffic    viewer: start with the random spawner (the earlier traffic system) instead of the video
//                         demand; the Demand / Spawner panels switch between the two at any time
//     --spawner-file FILE the random spawner's settings (rate, spawn speed, type mix, per spawn point; default
//                         traffic.json), saved / reloaded by the Spawner panel
//     --headless [S]      no window: simulate S seconds (default: every clip once) and print stats
//     --nn-load FILE      neural driver: trained networks (a policy.bin written by training)
//     --nn-seed N         neural driver without --nn-load: seed of the random networks (default: --seed)
//     --nn-hidden A,B,..  neural driver without --nn-load: hidden layer sizes (default 64,64)
//     --nn-sample         neural driver: sample actions from the policy instead of the mean
//     --run DIR           a training run: neural driver with DIR/policy.bin, and the street, demand (its
//                         eval clips, else its training clips), vehicles and perception of DIR/config.json (each
//                         can still be overridden)
//     --record FILE.mp4   record a video instead of opening the interactive viewer (needs ffmpeg)
//     --record-seconds S  length in simulation seconds (default: every clip once); --record-fps N (default 30)
//     --events FILE.csv   with --headless: every exit / crash / off-road with its time, place and lane
//     --trajectories FILE with --headless: every vehicle's path as a vehicle-trajectories JSON, for Unity's
//                         TrajectoryPlayer and the Python measurement code (env/trajectory_recorder.hpp)
//     --feed NAME         name written as "feed" in --trajectories (default: the street file's scene)
//     --crash-hold S      crashed vehicles stay on the road S seconds (default 0, or the run's setting)
//     --vehicle-timeout S remove a vehicle still on the road after S seconds and count it as timed out
//                         (default: the run's env.maxEpisodeSeconds with --run, else never)
//     --stuck-seconds S   remove a vehicle slower than 1 m/s (the run's reward.stallSpeed) for S seconds in a
//                         row and count it as stuck (default: the run's env.stuckSeconds with --run, else never)
//                         These two apply to headless runs, the viewer and recordings alike (as in training).
//
// Training (PPO):
//   traffic_ppo --train CONFIG.json [overrides]   everything from the config (see train.json)
//   traffic_ppo --train [N] [overrides]           built-in defaults, N iterations (default 300)
//     overrides: --iterations N, --seed N, --out DIR, --nn-load FILE (start from a policy),
//                --train-worlds N, --train-steps N, --lr X, --demand PATH (the clips to train on),
//                --balance N (balanced: train every vehicle type on N samples), --max-iterations N,
//                --rewards-from FILE (use the "reward" block of FILE, e.g. a previous run's config.json)
//
// Behaviour cloning (start the networks from the choice model, see ppo/pretrain.hpp):
//   traffic_ppo --pretrain CONFIG.json [--reuse-demos]   a train.json with a "pretrain" block: records the
//     choice model, trains the actors to copy it, evaluates; writes policy.bin + config.json to output.dir
//     (use it as "init" of the first PPO episode). --reuse-demos: use output.dir/demos.bin if it exists.
//
// Behaviour cloning from video (networks that drive like the vehicles on video, see ppo/video_clone.hpp):
//   traffic_ppo --video-clone CONFIG.json [--reuse-demos]   a clone.json: replays the clips with a teacher that
//     follows each vehicle's own video track, trains the actors to copy it, DAgger rounds, checks each round
//     on held-out clips; writes policy.bin + config.json to its output (use with --run, --nn-load or "init").
//
// Run app (one window for a whole run of episodes, see viz/run_app.hpp):
//   traffic_ppo --run-ui RUNDIR [--auto]    RUNDIR/eps/ep0, ep1, ... each with a train.json:
//     train them in order, edit rewards / penalties while training, live charts, auto mode,
//     record / view / compare episodes. --auto: start auto mode at once.
//   A run writes DIR/policy.bin (every output.saveEvery iterations), DIR/train_log.csv and
//   DIR/config.json (the resolved config).

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "control/choice_controller.hpp"
#include "control/control_hub.hpp"
#include "control/idm_controller.hpp"
#include "control/neural_controller.hpp"
#include "control/twolane_controller.hpp"
#include "env/spawner.hpp"
#include "ppo/pretrain.hpp"
#include "ppo/video_clone.hpp"
#include "env/demand.hpp"
#include "env/json_loader.hpp"
#include "env/road.hpp"
#include "env/vehicle_specs.hpp"
#include "env/trajectory_recorder.hpp"
#include "env/vehicle_limits.hpp"
#include "env/world.hpp"
#include "ppo/checkpoint.hpp"
#include "ppo/train_config.hpp"
#include "ppo/trainer.hpp"
#include "json_util.hpp"
#include "ppo/training_run.hpp"
#include "viz/process.hpp"
#include "viz/run_app.hpp"
#include "viz/viewer.hpp"

namespace fs = std::filesystem;

namespace {

struct Driver {
    std::string name;
    ControlHub::Factory factory;
    std::shared_ptr<ChoiceController> choice;  // the choice driver, to preset replayed vehicles (else null)
};

struct Options {
    // simulation / viewer
    std::string street, vehiclesPath, runDir;
    std::string driver;  // empty: choice (or neural with --run)
    std::string paramsPath;
    uint64_t seed = 1;
    bool seedGiven = false;
    bool headless = false;
    float seconds = 600;
    bool secondsGiven = false;
    std::vector<std::string> demandPaths;  // --demand: the video clips to play
    NeuralConfig neural;
    bool nnSeedGiven = false;
    std::string nnLoad;
    std::string twolaneDir;
    bool randomTraffic = false;
    std::string spawnerFile;
    float twolaneSpeed = 15.0f;
    std::string recordPath;
    std::string eventsPath;  // --events: headless event log (CSV)
    std::string trajectoriesPath;  // --trajectories: headless vehicle paths (vehicle-trajectories JSON)
    std::string feed;              // --feed: its "feed" name
    float recordSeconds = 120;
    bool recordSecondsGiven = false;
    int recordFps = 30;
    std::optional<float> crashHold;
    std::optional<float> vehicleTimeout;
    std::optional<float> stuckSeconds;
    float stuckSpeed = 1.0f;

    // training
    bool train = false;
    std::string trainConfig;
    std::optional<int> iterations, worlds, steps;
    std::optional<float> lr;
    std::optional<long long> balanceSamples;
    std::optional<int> maxIterations;
    std::string outDir;
    std::string runUi;         // --run-ui DIR: the run app for DIR (eps/ep0, ep1, ...)
    bool autoRun = false;      // --auto: with --run-ui, start auto mode at once
    std::string rewardsFrom;   // --rewards-from FILE: the "reward" block of FILE overrides the config's

    // behaviour cloning
    std::string pretrainConfig;  // --pretrain CONFIG.json
    std::string videoCloneConfig;  // --video-clone CONFIG.json
    bool reuseDemos = false;
    ChoiceOptions choice;        // --choice-identical, --choice-observed
};

std::vector<int> parseSizes(const std::string& s) {
    std::vector<int> out;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        out.push_back(std::stoi(s.substr(pos, comma - pos)));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (out.empty()) throw std::runtime_error("--nn-hidden: expected sizes like 64,64");
    return out;
}

// A file in the working directory, else the copy baked in at build time.
std::string resolve(const std::string& given, const std::string& fallback) {
    return fs::exists(given) ? given : fallback;
}

bool endsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// --demand arguments, each a file, folder or pattern, expanded.
std::vector<fs::path> demandFiles(const std::vector<std::string>& args) {
    std::vector<fs::path> out;
    for (const std::string& a : args)
        for (const fs::path& p : Demand::expand(a)) out.push_back(p);
    return out;
}

// Loads the clips and says what is in them.
std::vector<std::shared_ptr<const Demand>> loadClips(const std::vector<fs::path>& files, const RoadNetwork& road,
                                                     const std::string& scene) {
    std::vector<std::shared_ptr<const Demand>> clips;
    std::map<std::string, int> scripted, mapped, dropped;
    int driven = 0, scriptedTotal = 0;
    float seconds = 0;
    for (const fs::path& f : files) {
        auto d = std::make_shared<const Demand>(Demand::load(f, road));
        driven += d->drivenCount();
        scriptedTotal += d->scriptedCount();
        seconds += d->duration;
        for (const auto& [k, n] : d->scriptedWhy) scripted[k] += n;
        for (const auto& [k, n] : d->mapped) mapped[k] += n;
        for (const auto& [k, n] : d->dropped) dropped[k] += n;
        if (!d->feed.empty() && !scene.empty() && d->feed != scene)
            std::cout << "  warning: " << f.string() << " is from feed \"" << d->feed << "\", the street from scene \""
                      << scene << "\"\n";
        clips.push_back(std::move(d));
    }
    std::cout << "demand: " << clips.size() << " clip(s), " << seconds << " s, from " << files.front().string()
              << (files.size() > 1 ? " ..." : "") << "\n";
    std::cout << "  " << driven << " vehicles driven, " << scriptedTotal << " played as recorded";
    std::string why;
    for (const auto& [k, n] : scripted) why += (why.empty() ? "" : ", ") + std::to_string(n) + " " + k;
    std::cout << (why.empty() ? "" : " (" + why + ")") << "\n";
    for (const auto& [k, n] : mapped) std::cout << "  " << n << " x " << k << "\n";
    for (const auto& [k, n] : dropped) std::cout << "  dropped " << n << ": " << k << "\n";
    return clips;
}

Driver makeDriver(const Options& opt, const std::string& name) {
    if (name == "idm") return {"IDM", makeIdmFactory(), nullptr};
    if (name == "choice") {
        auto cfg = ChoiceModelConfig::load(opt.paramsPath);
        auto choice = std::make_shared<ChoiceController>(cfg, opt.seed, opt.choice);
        std::cout << "driver: " << cfg.model << " from " << opt.paramsPath << "\n";
        return {choice->name(), makeChoiceFactory(choice), choice};
    }
    if (name == "neural") {
        NeuralConfig nc = opt.neural;
        if (!opt.nnSeedGiven) nc.seed = opt.seed;
        std::shared_ptr<NeuralController> neural;
        if (!opt.nnLoad.empty()) {
            neural = std::make_shared<NeuralController>(nc, ppo::loadPolicy(opt.nnLoad));
            std::cout << "driver: neural networks from " << opt.nnLoad << (nc.sample ? " (sampled actions)" : "")
                      << "\n";
        } else {
            neural = std::make_shared<NeuralController>(nc);
            std::cout << "driver: random neural networks (seed " << nc.seed << (nc.sample ? ", sampled actions" : "")
                      << ")\n";
        }
        for (VehicleType t : kVehicleTypes) {
            const auto& net = neural->network(t);
            std::string layers = net.describeLayers();
            std::cout << "  " << toString(t) << ": actor " << layers << ", " << net.parameterCount()
                      << " parameters (actor + critic)\n";
        }
        return {"neural", makeNeuralFactory(neural), nullptr};
    }
    if (name == "twolane") {
        const fs::path dir = opt.twolaneDir.empty() ? fs::path(resolve("models/twolane", TWOLANE_MODELS_PATH)) : fs::path(opt.twolaneDir);
        auto c = std::make_shared<TwoLaneController>(dir, opt.seed, opt.twolaneSpeed);
        std::cout << "driver: TwoLaneSim networks from " << dir.string() << " (car / bus: traffic_aif_agent, motorcycle: "
                  << "traffic_motorcycle_agent), target speed " << opt.twolaneSpeed << " m/s\n";
        return {"TwoLane", makeTwoLaneFactory(c), nullptr};
    }
    throw std::runtime_error("unknown --driver \"" + name + "\" (use choice, idm, neural or twolane)");
}

// `limits`: the training run's stuck / timeout removal (see env/vehicle_limits.hpp).
int runHeadless(const RoadNetwork& road, const Driver& driver, const VehicleSpecs& vehicles,
                const std::vector<std::shared_ptr<const Demand>>& clips, uint64_t seed, float seconds, float dt,
                const PerceptionConfig& perception, float crashHold, const VehicleLimits& limits, bool offRoadOnSurface,
                const std::string& eventsPath, const std::string& trajectoriesPath, const std::string& feed,
                float groundY) {
    World world(road);
    world.setCrashHoldSeconds(crashHold);
    world.setOffRoadOnSurface(offRoadOnSurface);
    DemandPlayer player(road, clips, vehicles, DemandPlayer::Options{false, false, seed});
    ControlHub hub(driver.factory);
    LimitEnforcer enforcer(limits);

    struct Stats { int spawned = 0, exited = 0, crashed = 0, offRoad = 0, timedOut = 0, stuck = 0; };
    std::array<Stats, kVehicleTypeCount> stats{};
    std::unordered_map<int, VehicleType> typeOf;  // driven vehicles; gone by the time we see their event
    auto statsOf = [&](int id) -> Stats& { return stats[static_cast<size_t>(index(typeOf[id]))]; };
    std::ofstream events;
    if (!eventsPath.empty()) {
        events.open(eventsPath);
        if (!events) throw std::runtime_error("cannot write " + eventsPath);
        events << "time,event,type,vehicle,x,z,lane,lane_name,other,at_fault\n";
    }
    std::unordered_map<int, int> laneOf;  // last lane of each vehicle (gone when its event comes)
    std::optional<TrajectoryRecorder> recorder;
    if (!trajectoriesPath.empty()) recorder.emplace(road, groundY, dt);

    for (int k = 0; static_cast<float>(k) * dt < seconds; ++k) {
        for (const DemandPlayer::Entered& e : player.update(world, dt)) {
            if (e.source->scripted) continue;  // a recording: not counted with the driven vehicles
            typeOf[e.vehicle] = e.source->type;
            ++statsOf(e.vehicle).spawned;
            if (driver.choice) driver.choice->preset(e.vehicle, e.source->seenSpeed, e.offset);
        }
        hub.update(world, perception);
        if (events.is_open())
            for (const Vehicle& v : world.vehicles()) laneOf[v.id] = v.lane;
        for (const WorldEvent& e : world.step(dt)) {
            if (recorder)
                recorder->ended(e.vehicle, e.type == EventType::Exited ? "exited"
                                           : e.type == EventType::Crashed ? "crashed" : "off_road");
            if (!typeOf.count(e.vehicle)) continue;  // a recording that ended
            Stats& s = statsOf(e.vehicle);
            if (events.is_open()) {
                const int lane = laneOf.count(e.vehicle) ? laneOf[e.vehicle] : -1;
                events << world.time() << ","
                       << (e.type == EventType::Exited ? "exit" : e.type == EventType::Crashed ? "crash" : "offroad") << ","
                       << toString(typeOf[e.vehicle]) << "," << e.vehicle << "," << e.pos.x << "," << e.pos.y << "," << lane
                       << ",\"" << (lane >= 0 ? road.lane(lane).name : std::string()) << "\"," << e.other << ","
                       << (e.type == EventType::Crashed ? (e.atFault ? 1 : 0) : -1) << "\n";
            }
            if (e.type == EventType::Exited) ++s.exited;
            else if (e.type == EventType::Crashed) ++s.crashed;
            else ++s.offRoad;
        }
        for (const LimitRemoval& r : enforcer.apply(world, dt)) {
            Stats& s = statsOf(r.vehicle);
            if (r.reason == LimitReason::Stuck) ++s.stuck;
            else ++s.timedOut;
            if (recorder) recorder->ended(r.vehicle, r.reason == LimitReason::Stuck ? "stuck" : "timed_out");
        }
        if (recorder) recorder->record(world);
    }
    if (recorder) {
        recorder->save(trajectoriesPath, feed, world.time());
        std::cout << "trajectories: " << recorder->vehicleCount() << " vehicles -> " << trajectoriesPath << "\n";
    }
    int wrecks = 0, recordings = 0;
    for (const Vehicle& v : world.vehicles()) {
        wrecks += v.crashed ? 1 : 0;
        recordings += v.scripted() ? 1 : 0;
    }
    std::cout << "t=" << world.time() << "s, driver " << driver.name << ", seed " << seed << ", demand from video"
              << ", crash hold " << crashHold << " s, vehicle timeout ";
    if (limits.timeoutSeconds > 0) std::cout << limits.timeoutSeconds << " s";
    else std::cout << "none";
    std::cout << ", stuck after ";
    if (limits.stuckSeconds > 0) std::cout << limits.stuckSeconds << " s";
    else std::cout << "never";
    std::cout << ", still on the road " << world.vehicles().size() - wrecks - recordings << " (+" << wrecks
              << " wrecks, " << recordings << " recordings)\n";
    for (VehicleType t : kVehicleTypes) {
        const Stats& s = stats[static_cast<size_t>(index(t))];
        std::cout << "  " << toString(t) << ": spawned " << s.spawned << ", exited " << s.exited << ", crashed "
                  << s.crashed << ", off-road " << s.offRoad << ", timed out " << s.timedOut << ", stuck " << s.stuck
                  << "\n";
    }
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "replay: %d driven entered (late by %.1f s on average, at most %.1f s), %d gave up (no room before "
                  "their track ended), %d waiting for room, %d not due yet; %d played as recorded (%d never had room)\n",
                  player.enteredDriven(), player.totalDelay() / static_cast<float>(std::max(player.enteredDriven(), 1)),
                  player.maxDelay(), player.gaveUp(), player.waiting(), player.notDue(), player.enteredScripted(),
                  player.missedRecordings());
    std::cout << buf;
    return 0;
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

int runTraining(const Options& opt) {
    const fs::path defaultStreet = resolve("street.json", STREET_JSON_PATH);
    const fs::path defaultVehicles = resolve("vehicles.json", VEHICLES_JSON_PATH);

    ppo::TrainingSpec spec;
    if (!opt.trainConfig.empty()) {
        spec = ppo::TrainingSpec::load(opt.trainConfig, defaultStreet, defaultVehicles);
        std::cout << "config: " << opt.trainConfig << "\n";
    } else {
        spec = ppo::TrainingSpec::fromJson(nlohmann::json::object(), fs::current_path(), "defaults", defaultStreet,
                                           defaultVehicles);
        std::cout << "config: built-in defaults (pass a config file to --train to change them)\n";
    }

    // Command-line overrides
    if (!opt.street.empty()) spec.street = opt.street;
    if (!opt.vehiclesPath.empty()) spec.trainer.vehicles = VehicleSpecs::load(opt.vehiclesPath);
    if (!opt.demandPaths.empty()) spec.trainer.demand = demandFiles(opt.demandPaths);
    if (opt.iterations) spec.iterations = *opt.iterations;
    if (opt.seedGiven) spec.trainer.seed = opt.seed;
    if (!opt.outDir.empty()) spec.outputDir = fs::path(opt.outDir).lexically_normal();
    if (!opt.nnLoad.empty()) spec.init = opt.nnLoad;
    if (opt.worlds) spec.trainer.worlds = *opt.worlds;
    if (opt.steps) spec.trainer.rolloutSteps = *opt.steps;
    if (opt.lr) spec.trainer.ppo.learningRate = *opt.lr;
    if (opt.balanceSamples) {
        spec.trainer.balance = true;
        spec.trainer.samplesPerType = *opt.balanceSamples;
    }
    if (opt.maxIterations) spec.maxIterations = *opt.maxIterations;
    if (spec.trainer.balance && spec.trainer.samplesPerType <= 0)
        throw std::runtime_error("balanced training needs samplesPerType > 0");
    if (!opt.rewardsFrom.empty()) {  // e.g. the previous episode's config.json, with the rewards it ended on
        spec.trainer.reward = ppo::rewardsFromFile(opt.rewardsFrom);
        std::cout << "rewards from " << opt.rewardsFrom << "\n";
    }

    ppo::runTraining(spec, nullptr, [](const std::string& line) { std::cout << line << "\n" << std::flush; });
    std::cout << "watch it:  buildnrun.bat --run " << spec.outputDir.string() << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    try {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
                return argv[++i];
            };
            bool nextIsValue = i + 1 < argc && argv[i + 1][0] != '-';
            if (a == "--seed") { opt.seed = std::stoull(next()); opt.seedGiven = true; }
            else if (a == "--driver") opt.driver = next();
            else if (a == "--params") opt.paramsPath = next();
            else if (a == "--vehicles" || a == "--traffic") opt.vehiclesPath = next();
            else if (a == "--headless") {
                opt.headless = true;
                if (nextIsValue) { opt.seconds = std::stof(next()); opt.secondsGiven = true; }
            }
            else if (a == "--demand") opt.demandPaths.push_back(next());
            else if (a == "--nn-load") opt.nnLoad = next();
            else if (a == "--twolane-dir") opt.twolaneDir = next();
            else if (a == "--random-traffic") opt.randomTraffic = true;
            else if (a == "--spawner-file") opt.spawnerFile = next();
            else if (a == "--twolane-speed") opt.twolaneSpeed = std::stof(next());
            else if (a == "--nn-seed") { opt.neural.seed = std::stoull(next()); opt.nnSeedGiven = true; }
            else if (a == "--nn-hidden") opt.neural.hidden = parseSizes(next());
            else if (a == "--nn-sample") opt.neural.sample = true;
            else if (a == "--run") opt.runDir = next();
            else if (a == "--record") opt.recordPath = next();
            else if (a == "--events") opt.eventsPath = next();
            else if (a == "--trajectories") opt.trajectoriesPath = next();
            else if (a == "--feed") opt.feed = next();
            else if (a == "--record-seconds") { opt.recordSeconds = std::stof(next()); opt.recordSecondsGiven = true; }
            else if (a == "--record-fps") opt.recordFps = std::stoi(next());
            else if (a == "--crash-hold") opt.crashHold = std::stof(next());
            else if (a == "--vehicle-timeout") opt.vehicleTimeout = std::stof(next());
            else if (a == "--stuck-seconds") opt.stuckSeconds = std::stof(next());
            else if (a == "--train") {
                opt.train = true;
                if (nextIsValue) {
                    std::string v = next();
                    if (endsWith(v, ".json")) opt.trainConfig = v;
                    else opt.iterations = std::stoi(v);
                }
            }
            else if (a == "--iterations") opt.iterations = std::stoi(next());
            else if (a == "--out") opt.outDir = next();
            else if (a == "--train-worlds") opt.worlds = std::stoi(next());
            else if (a == "--train-steps") opt.steps = std::stoi(next());
            else if (a == "--train-rate")
                throw std::runtime_error("--train-rate: random traffic was removed; the traffic is video clips (--demand)");
            else if (a == "--lr") opt.lr = std::stof(next());
            else if (a == "--balance") opt.balanceSamples = std::stoll(next());
            else if (a == "--max-iterations") opt.maxIterations = std::stoi(next());
            else if (a == "--run-ui") opt.runUi = next();
            else if (a == "--auto") opt.autoRun = true;
            else if (a == "--rewards-from") opt.rewardsFrom = next();
            else if (a == "--pretrain") opt.pretrainConfig = next();
            else if (a == "--video-clone") opt.videoCloneConfig = next();
            else if (a == "--reuse-demos") opt.reuseDemos = true;
            else if (a == "--choice-identical") opt.choice.randomDrivers = false;
            else if (a == "--choice-observed") opt.choice.observedOnly = true;
            else if (a == "--choice-drivable") opt.choice.drivableEdges = true;
            else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else opt.street = a;
        }
        if (opt.paramsPath.empty()) opt.paramsPath = resolve("fitcore.json", FITCORE_JSON_PATH);

        if (opt.train) return runTraining(opt);
        if (!opt.pretrainConfig.empty()) {
            auto spec = ppo::PretrainSpec::load(opt.pretrainConfig, resolve("street.json", STREET_JSON_PATH),
                                                resolve("vehicles.json", VEHICLES_JSON_PATH), opt.paramsPath);
            if (!opt.demandPaths.empty()) spec.base.trainer.demand = demandFiles(opt.demandPaths);
            ppo::runPretrain(spec, opt.reuseDemos,
                             [](const std::string& line) { std::cout << line << "\n" << std::flush; });
            return 0;
        }
        if (!opt.videoCloneConfig.empty()) {
            auto spec = ppo::VideoCloneSpec::load(opt.videoCloneConfig, resolve("street.json", STREET_JSON_PATH),
                                                  resolve("vehicles.json", VEHICLES_JSON_PATH));
            ppo::runVideoClone(spec, opt.reuseDemos,
                               [](const std::string& line) { std::cout << line << "\n" << std::flush; });
            return 0;
        }
        if (!opt.runUi.empty()) {
            viz::RunAppConfig app;
            app.runDir = fs::absolute(opt.runUi).lexically_normal();
            if (app.runDir.filename().empty()) app.runDir = app.runDir.parent_path();  // "run10\." -> "run10"
            app.exe = viz::currentExecutable(argv[0]);
            app.defaultStreet = resolve("street.json", STREET_JSON_PATH);
            app.defaultVehicles = resolve("vehicles.json", VEHICLES_JSON_PATH);
            app.autoStart = opt.autoRun;
            return viz::runApp(app);
        }

        // ---- viewer / headless
        float dt = 0.1f;
        float crashHold = 0;
        bool offRoadOnSurface = false;
        PerceptionConfig perception;
        std::optional<VehicleSpecs> runVehicles;
        std::vector<fs::path> runDemand;
        std::string street = opt.street;
        std::string caption;
        if (!opt.runDir.empty()) {
            fs::path dir = fs::path(opt.runDir).lexically_normal();
            auto spec = ppo::TrainingSpec::load(dir / "config.json", "", "");
            std::cout << "run: " << dir.string() << " (\"" << spec.name << "\")\n";
            caption = spec.name;
            if (street.empty()) street = spec.street.string();
            runVehicles = spec.trainer.vehicles;
            runDemand = !spec.trainer.eval.demand.empty() ? spec.trainer.eval.demand : spec.trainer.demand;
            dt = spec.trainer.dt;
            perception = spec.trainer.perception;
            crashHold = spec.trainer.crashHoldSeconds;
            offRoadOnSurface = spec.trainer.offRoadOnSurface;
            if (!opt.vehicleTimeout) opt.vehicleTimeout = spec.trainer.maxEpisodeSeconds;
            if (!opt.stuckSeconds) opt.stuckSeconds = spec.trainer.stuckSeconds;
            opt.stuckSpeed = spec.trainer.reward.stallSpeed;
            if (opt.nnLoad.empty()) opt.nnLoad = (dir / "policy.bin").string();
            if (opt.driver.empty()) opt.driver = "neural";
        }
        if (street.empty()) street = resolve("street.json", STREET_JSON_PATH);

        Graph graph = JSONLoader::load(street);
        RoadNetwork road(graph);
        std::cout << "loaded " << street << ": " << road.laneCount() << " lanes, " << road.nodes().size() << " nodes\n";

        VehicleSpecs vehicles;
        if (!opt.vehiclesPath.empty()) {
            vehicles = VehicleSpecs::load(opt.vehiclesPath);
            std::cout << "vehicles: " << opt.vehiclesPath << "\n";
        } else if (runVehicles) {
            vehicles = *runVehicles;
        } else if (const std::string v = resolve("vehicles.json", VEHICLES_JSON_PATH); fs::exists(v)) {
            vehicles = VehicleSpecs::load(v);
        }

        std::vector<fs::path> demandPaths = demandFiles(opt.demandPaths);
        if (demandPaths.empty()) demandPaths = runDemand;
        if (demandPaths.empty()) {
            const std::string d = resolve("demand.json", DEMAND_JSON_PATH);
            if (!fs::exists(d))
                throw std::runtime_error("no traffic: pass --demand (video clips from python -m twin.measure.demand)");
            demandPaths.push_back(d);
        }
        const auto clips = loadClips(demandPaths, road, graph.scene);
        float clipsLength = 0;
        for (const auto& c : clips) clipsLength += c->duration;
        if (!opt.secondsGiven) opt.seconds = clipsLength;
        if (!opt.recordSecondsGiven) opt.recordSeconds = clipsLength;

        if (opt.crashHold) crashHold = *opt.crashHold;
        Driver driver = makeDriver(opt, opt.driver.empty() ? "choice" : opt.driver);
        VehicleLimits limits;
        limits.timeoutSeconds = opt.vehicleTimeout.value_or(0.0f);
        limits.stuckSeconds = opt.stuckSeconds.value_or(0.0f);
        limits.stuckSpeed = opt.stuckSpeed;
        if (opt.headless)
            return runHeadless(road, driver, vehicles, clips, opt.seed, opt.seconds, dt, perception, crashHold, limits,
                               offRoadOnSurface, opt.eventsPath, opt.trajectoriesPath,
                               opt.feed.empty() ? graph.scene : opt.feed, graph.groundY);
        if (!opt.trajectoriesPath.empty())
            throw std::runtime_error("--trajectories needs --headless");

        viz::ViewerConfig cfg;
        cfg.seed = opt.seed;
        cfg.vehicles = vehicles;
        cfg.demand = clips;
        cfg.trafficPath = opt.spawnerFile.empty() ? resolve("traffic.json", TRAFFIC_JSON_PATH) : opt.spawnerFile;
        if (fs::exists(cfg.trafficPath)) cfg.spawner = SpawnerConfig::load(cfg.trafficPath);
        else if (!opt.spawnerFile.empty()) throw std::runtime_error("--spawner-file: cannot open " + opt.spawnerFile);
        cfg.spawner.params = vehicles.params;  // the same vehicle types as the video traffic
        cfg.randomTraffic = opt.randomTraffic;
        cfg.projectRoot = TWIN_ROOT_PATH;
        cfg.scene = graph.scene;
        if (driver.choice)
            cfg.onArrival = [choice = driver.choice](const DemandPlayer::Entered& e) {
                if (!e.source->scripted) choice->preset(e.vehicle, e.source->seenSpeed, e.offset);
            };
        cfg.driverFactory = driver.factory;
        cfg.dt = dt;
        cfg.perception = perception;
        cfg.crashHoldSeconds = crashHold;
        cfg.offRoadOnSurface = offRoadOnSurface;
        cfg.limits = limits;
        cfg.recordPath = opt.recordPath;
        cfg.recordSeconds = opt.recordSeconds;
        cfg.recordFps = opt.recordFps;
        cfg.caption = caption.empty() ? std::string("traffic_ppo - ") + driver.name : caption + " (" + driver.name + ")";
        viz::Viewer viewer(road, cfg);
        viewer.run();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
