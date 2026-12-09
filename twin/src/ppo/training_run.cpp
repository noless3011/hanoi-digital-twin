#include "ppo/training_run.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "env/json_loader.hpp"
#include "env/road.hpp"
#include "json_util.hpp"
#include "ppo/checkpoint.hpp"

namespace ppo {

namespace fs = std::filesystem;

RewardConfig rewardsFromFile(const fs::path& path) {
    nlohmann::json j = jsonutil::parseFile(path);
    if (!j.is_object() || !j.contains("reward")) throw std::runtime_error(path.string() + ": no \"reward\" in it");
    nlohmann::json only = {{"reward", j["reward"]}};
    return TrainingSpec::fromJson(only, fs::current_path(), path.string(), "", "").trainer.reward;
}

RewardConfig episodeRewards(const fs::path& epDir, const fs::path& prevEpDir, std::vector<std::string>* changed) {
    const RewardConfig mine = rewardsFromFile(epDir / "train.json");
    if (prevEpDir.empty() || !fs::exists(prevEpDir / "config.json")) return mine;
    RewardConfig r = rewardsFromFile(prevEpDir / "config.json");
    if (!fs::exists(prevEpDir / "train.json")) return r;
    const RewardConfig planned = rewardsFromFile(prevEpDir / "train.json");
    for (const RewardField& f : kRewardFields)
        if (mine.*f.member != planned.*f.member) {
            r.*f.member = mine.*f.member;
            if (changed) changed->push_back(f.key);
        }
    return r;
}

TrainOutcome runTraining(TrainingSpec& spec, TrainingControl* control,
                         const std::function<void(const std::string&)>& print) {
    Graph graph = JSONLoader::load(spec.street);
    RoadNetwork road(graph);
    print("street: " + spec.street.string() + " (" + std::to_string(road.laneCount()) + " lanes)");
    print("demand: " + std::to_string(spec.trainer.demand.size()) + " video clip(s)" +
          (spec.trainer.demand.empty() ? "" : ", from " + spec.trainer.demand.front().string()));

    std::optional<Policy> initial;
    if (!spec.init.empty()) {
        initial = loadPolicy(spec.init);
        print("starting from " + spec.init.string());
        for (const std::string& line : spec.prepareInitial(*initial)) print("  " + line);
    }

    fs::create_directories(spec.outputDir);
    auto writeConfig = [&] {
        std::ofstream f(spec.configPath());
        if (!f) throw std::runtime_error("cannot write " + spec.configPath().string());
        f << spec.toJson().dump(4) << "\n";
    };
    writeConfig();

    Trainer trainer(road, spec.trainer, initial);
    const TrainerConfig& tc = spec.trainer;
    const bool balanced = tc.balance;
    {
        std::string s = "run \"" + spec.name + "\": ";
        if (balanced) {
            s += "balanced, " + std::to_string(tc.samplesPerType) + " samples per vehicle type";
            if (spec.maxIterations > 0) s += " (at most " + std::to_string(spec.maxIterations) + " iterations)";
        } else {
            s += std::to_string(spec.iterations) + " iterations";
        }
        print(s + ", " + std::to_string(tc.worlds) + " worlds x " + std::to_string(tc.rolloutSteps) + " steps, seed " +
              std::to_string(tc.seed));
    }
    for (VehicleType t : kVehicleTypes)
        if (!trainer.spawns(t))
            print(std::string("  note: no ") + toString(t) + " is driven in these clips" +
                  (balanced ? " - left out of the balance" : " - its network will not be trained"));
    print("output: " + spec.outputDir.string() + " (policy.bin, train_log.csv, config.json)");

    std::ofstream log(spec.logPath());
    if (!log) throw std::runtime_error("cannot write " + spec.logPath().string());
    log << Trainer::csvHeader() << "\n" << std::flush;

    // Mean-action evaluation (EvalConfig): every eval.every iterations and at the end.
    std::ofstream evalLog;
    if (tc.eval.every > 0) {
        evalLog.open(spec.evalLogPath());
        if (!evalLog) throw std::runtime_error("cannot write " + spec.evalLogPath().string());
        evalLog << Trainer::evalCsvHeader() << "\n" << std::flush;
    }
    int lastEval = -1;
    auto runEval = [&](int done) {  // after `done` iterations
        if (tc.eval.every <= 0 || done == lastEval) return;
        lastEval = done;
        EvalStats e = trainer.evaluate();
        evalLog << trainer.evalCsvRow(done, e) << "\n" << std::flush;
        std::string out = "eval after " + std::to_string(done) + " it (mean action)";
        char line[200];
        for (VehicleType t : kVehicleTypes) {
            if (!trainer.spawns(t)) continue;
            const TypeEvalStats& ts = e.types[static_cast<size_t>(index(t))];
            const float n = static_cast<float>(std::max(ts.episodes, 1));
            std::snprintf(line, sizeof line,
                          " | %.4s n %3d exit %3.0f%% crash %3.0f%% (at fault %3.0f%%) off %2.0f%% stuck/timeout %2.0f%%",
                          toString(t), ts.episodes, 100.0f * ts.exits / n, 100.0f * ts.crashes / n,
                          100.0f * ts.crashesAtFault / n, 100.0f * ts.offRoads / n,
                          100.0f * (ts.stucks + ts.timeouts) / n);
            out += line;
        }
        std::snprintf(line, sizeof line, " | %.1fs", e.wallSeconds);
        print(out + line);
    };

    // One line per iteration: per type, mean return of episodes that ended and how they ended
    // (and, balanced, how much of its budget it has used).
    auto consoleLine = [&](int it, const IterationStats& s) {
        std::string out;
        char line[200];
        std::snprintf(line, sizeof line, "it %4d  %5.1fs  lr %.1e", it + 1, s.seconds, s.learningRate);
        out += line;
        for (VehicleType t : kVehicleTypes) {
            const TypeIterationStats& ts = s.types[static_cast<size_t>(index(t))];
            if (!trainer.spawns(t)) {
                std::snprintf(line, sizeof line, " | %.4s -", toString(t));
                out += line;
                continue;
            }
            int ended = std::max(ts.episodes, 1);
            std::snprintf(line, sizeof line, " | %.4s ret %6.2f exit %3.0f%% crash %3.0f%% off %3.0f%% n %5d",
                          toString(t), ts.meanReturn, 100.0f * ts.exits / ended, 100.0f * ts.crashes / ended,
                          100.0f * ts.offRoads / ended, ts.samples);
            out += line;
            if (balanced) {
                if (ts.frozen) std::snprintf(line, sizeof line, " done");
                else std::snprintf(line, sizeof line, " %3.0f%%", 100.0 * static_cast<double>(ts.trainedSamples) /
                                                                     static_cast<double>(tc.samplesPerType));
                out += line;
            }
        }
        const UpdateStats& u = s.types[0].update;
        std::snprintf(line, sizeof line, " | car kl %.4f clip %.2f ev %.2f", u.approxKl, u.clipFraction,
                      u.explainedVariance);
        return out + line;
    };

    const fs::path changesPath = spec.outputDir / "reward_changes.csv";
    if (control) {
        fs::remove(changesPath);  // a fresh training of this episode
        std::lock_guard<std::mutex> lock(control->mutex);
        control->reward = spec.trainer.reward;
        control->running = true;
        control->lastChange.clear();
        control->status.clear();
    }
    auto applyRewards = [&](int it, const RewardConfig& r) {  // under control->mutex
        const RewardConfig old = spec.trainer.reward;
        bool newFile = !fs::exists(changesPath);
        std::ofstream changes(changesPath, std::ios::app);
        if (newFile) changes << "first_iteration,parameter,old,new\n";
        std::string summary;
        for (const RewardField& f : kRewardFields) {
            if (old.*f.member == r.*f.member) continue;
            char buf[128];
            std::snprintf(buf, sizeof buf, "%s %g -> %g", f.key, static_cast<double>(old.*f.member),
                          static_cast<double>(r.*f.member));
            summary += (summary.empty() ? "" : ", ") + std::string(buf);
            changes << it << "," << f.key << "," << old.*f.member << "," << r.*f.member << "\n";
        }
        if (summary.empty()) return;
        trainer.setReward(r);
        spec.trainer.reward = r;
        writeConfig();  // config.json always holds the rewards in use (the next episode can start from them)
        control->reward = r;
        control->lastChange = "from iteration " + std::to_string(it + 1) + ": " + summary;
        print("rewards changed " + control->lastChange);
    };

    TrainOutcome outcome = TrainOutcome::Finished;
    int it = 0;
    try {
        for (;; ++it) {
            if (balanced) {
                if (trainer.done()) break;
                if (spec.maxIterations > 0 && it >= spec.maxIterations) {
                    print("stopped at maxIterations (" + std::to_string(spec.maxIterations) +
                          ") before every type used its budget");
                    break;
                }
            } else if (it >= spec.iterations) {
                break;
            }
            if (control) {
                std::unique_lock<std::mutex> lock(control->mutex);
                control->wake.wait(lock, [&] { return !control->paused || control->stop || control->endEpisode; });
                if (control->stop) { outcome = TrainOutcome::Stopped; break; }
                if (control->endEpisode) { outcome = TrainOutcome::Ended; break; }
                if (control->saveNow) {
                    control->saveNow = false;
                    savePolicy(spec.policyPath(), trainer.policy());
                    print("saved " + spec.policyPath().string());
                }
                if (control->pendingReward) {
                    applyRewards(it, *control->pendingReward);
                    control->pendingReward.reset();
                }
            }
            IterationStats s = trainer.iterate(it, balanced ? 0 : spec.iterations);
            log << Trainer::csvRow(s) << "\n" << std::flush;
            std::string line = consoleLine(it, s);
            print(line);
            if (control) {
                std::lock_guard<std::mutex> lock(control->mutex);
                control->status = line;
            }
            if ((it + 1) % spec.saveEvery == 0) savePolicy(spec.policyPath(), trainer.policy());
            if (tc.eval.every > 0 && (it + 1) % tc.eval.every == 0) runEval(it + 1);
        }
    } catch (...) {
        if (control) {
            std::lock_guard<std::mutex> lock(control->mutex);
            control->running = false;
        }
        throw;
    }
    savePolicy(spec.policyPath(), trainer.policy());
    if (control) {
        std::lock_guard<std::mutex> lock(control->mutex);
        control->running = false;
    }

    if (outcome != TrainOutcome::Stopped) runEval(it);
    if (outcome == TrainOutcome::Stopped) {
        print("stopped after " + std::to_string(it) + " iterations; policy saved");
        return outcome;
    }
    if (outcome == TrainOutcome::Ended) print("episode ended early");
    std::string s = "finished after " + std::to_string(it) + " iterations; samples trained on:";
    for (VehicleType t : kVehicleTypes) s += std::string(" ") + toString(t) + " " + std::to_string(trainer.trainedSamples(t));
    print(s);
    print("saved " + spec.policyPath().string());
    return outcome;
}

}  // namespace ppo
