#pragma once
// A training run described by one JSON file (see train.json for every option).
//
//   {
//     "name": "baseline", "iterations": 300, "seed": 1,
//     "balance": false,                   // true: train each vehicle type on "samplesPerType" samples
//     "samplesPerType": null,             //   (then the run length is set by this, not "iterations")
//     "maxIterations": 0,                 //   safety stop for balanced runs (0 = none)
//     "street": "street.json",            // paths are relative to this config file
//     "vehicles": "vehicles.json",        // vehicle types' sizes and limits, or the same content inline
//     "demand": "../runs/ngoclam",        // the traffic: video clips (twin-demand files) - a file, a folder,
//                                         // a pattern like "clips/*-seg-00*.demand.json", or a list of them
//     "init": "runs/old/policy.bin",      // optional: start from a saved policy
//     "initCopy": { "bus": "car" },       // optional, with init: start a type from another type's networks
//     "initLogStd": { "bus": -1.2 },      // optional, with init: reset a type's exploration (log std)
//     "output": { "dir": "runs/baseline", "saveEvery": 10 },
//     "env":     { "worlds", "rolloutSteps", "dt", "resetEvery", "maxEpisodeSeconds", "crashHoldSeconds",
//                  "stuckSeconds", "perception": {...} },
//     "network": { "hidden": [64, 64], "lstm": 0, "initialLogStd": -0.5 },   // lstm > 0: recurrent;
//                                                    // initialLogStd: or per action [-0.5, -1.5]
//     "ppo":     { "learningRate", "annealLearningRate", "gamma", "lambda", "clip", "entropyCoef",
//                  "valueCoef", "maxGradNorm", "epochs", "minibatchSize", "targetKl", "normalizeAdvantages",
//                  "sequenceLength",                                        // recurrent: BPTT chunk steps
//                  "normalizeValues", "criticTrainsLstm", "entropyCoefEnd",    // see PpoConfig, TrainerConfig
//                  "criticWarmupIterations" },
//     "eval":    { "every": 10, "seconds": 300, "warmup": 30, "seed": 12345, "demand": null },
//                                                    // mean-action evaluation -> eval_log.csv (EvalConfig)
//     "reward":  { "progress", "reachedExit", "crash", "offRoad", "lateral", "steering", "time",
//                  "stall", "stallSpeed", "stallGap", "stallYield", "timeout", "stuck", "crashVictim" }
//   }
// Everything is optional (defaults: TrainerConfig, PpoConfig, RewardConfig) except "demand", which training
// needs. Unknown keys are errors. Configs from before random traffic was removed still load: "traffic" is
// read as "vehicles" and "trafficRate" is ignored.
// A run writes its fully resolved config to <output dir>/config.json, which loads like any other.

#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json_fwd.hpp>

#include "ppo/trainer.hpp"

namespace ppo {

struct TrainingSpec {
    std::string name = "default";
    int iterations = 300;              // run length when not balanced
    int maxIterations = 0;             // balanced runs: stop after this many iterations anyway (0 = none)
    // Balanced training (trainer.balance / trainer.samplesPerType): run until every vehicle type
    // has trained on samplesPerType samples; types that reach it are frozen.
    std::filesystem::path street;      // street file
    std::filesystem::path init;        // starting policy (empty: random networks)
    // Applied to the starting policy, in this order: a type takes over another type's networks
    // (initCopy[to] = from), then a type's log std is set (initLogStd). Need `init`.
    std::map<VehicleType, VehicleType> initCopy;
    std::map<VehicleType, float> initLogStd;
    std::filesystem::path outputDir;   // policy.bin, train_log.csv, config.json go here
    int saveEvery = 10;                // iterations between checkpoints
    TrainerConfig trainer;             // seed, environment, network, PPO, reward, vehicles, demand

    std::filesystem::path policyPath() const { return outputDir / "policy.bin"; }
    std::filesystem::path logPath() const { return outputDir / "train_log.csv"; }
    std::filesystem::path evalLogPath() const { return outputDir / "eval_log.csv"; }
    std::filesystem::path configPath() const { return outputDir / "config.json"; }

    // Reads a config file. Relative paths in it are relative to its folder. Missing "street" /
    // "vehicles" use the given defaults; missing output dir: a folder next to the config named after it.
    static TrainingSpec load(const std::filesystem::path& path, const std::filesystem::path& defaultStreet,
                             const std::filesystem::path& defaultVehicles);
    // The same from parsed JSON; `baseDir` resolves relative paths, `where` names it in errors.
    static TrainingSpec fromJson(const nlohmann::json& j, const std::filesystem::path& baseDir,
                                 const std::string& where, const std::filesystem::path& defaultStreet,
                                 const std::filesystem::path& defaultVehicles);

    // initCopy / initLogStd applied to a loaded starting policy; returns what it did, one line each.
    std::vector<std::string> prepareInitial(Policy& policy) const;

    // Everything resolved: absolute paths, vehicle parameters inline, every value.
    nlohmann::ordered_json toJson() const;
};

}  // namespace ppo
