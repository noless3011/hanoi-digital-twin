#pragma once
// One training run from a resolved TrainingSpec: loads the street and the starting policy, writes
// config.json, trains until done (balanced budget / iterations), logs train_log.csv, checkpoints
// policy.bin. Used by `traffic_ppo --train` (console) and by the run app (traffic_ppo --run-ui),
// which runs it on a worker thread and steers it through a TrainingControl.

#include <condition_variable>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "ppo/train_config.hpp"
#include "ppo/trainer.hpp"

namespace ppo {

// Shared between a training on a worker thread and whoever watches it (all under `mutex`).
struct TrainingControl {
    std::mutex mutex;
    std::condition_variable wake;  // the training waits on it while paused

    // training -> watcher
    std::string status;             // the last iteration's console line
    RewardConfig reward;            // the rewards in use
    std::string lastChange;         // the last reward change, in words
    bool running = false;

    // watcher -> training (checked between iterations)
    std::optional<RewardConfig> pendingReward;  // use these rewards from the next iteration on
    bool paused = false;
    bool saveNow = false;
    bool endEpisode = false;  // finish now, as if the budget was reached (counts as trained)
    bool stop = false;        // stop now (does not count as trained)
};

enum class TrainOutcome { Finished, Ended, Stopped };

// Trains `spec` to the end on the calling thread. `print` gets every console line (no newline).
// With `control`, reward edits are applied between iterations (each logged to
// <output>/reward_changes.csv and kept in <output>/config.json). Throws on errors.
TrainOutcome runTraining(TrainingSpec& spec, TrainingControl* control,
                         const std::function<void(const std::string&)>& print);

// The "reward" block of a config file (e.g. a previous episode's config.json).
RewardConfig rewardsFromFile(const std::filesystem::path& path);

// The rewards an episode of a run starts with: those the previous episode ended with (its
// config.json, live edits included), except for every value this episode's train.json sets
// differently from the previous episode's train.json (a change planned for this episode).
// Without a trained previous episode: this episode's train.json. `changed` gets the keys overridden.
RewardConfig episodeRewards(const std::filesystem::path& epDir, const std::filesystem::path& prevEpDir,
                            std::vector<std::string>* changed = nullptr);

}  // namespace ppo
