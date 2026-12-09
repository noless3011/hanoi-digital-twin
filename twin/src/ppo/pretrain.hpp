#pragma once
// Behaviour cloning: networks that start out driving like the choice model instead of at random,
// so PPO fine-tunes a driver instead of discovering driving from scratch.
//
//   1. record   Every vehicle is driven by a ChoiceController (the teacher) in `worlds` worlds of
//               the training's street, demand (video clips), perception and removal rules (stuck / timeout).
//               Per vehicle, each step: the networks' observation (ObservationEncoder::encode) and
//               the teacher's command as a network action (encodeAction). By default the teacher
//               sees only what the networks see and every driver of a type is the same
//               (ChoiceOptions), so the networks can in principle copy it exactly.
//               The end of a failed trajectory is dropped (the last dropBeforeFailure seconds before
//               an at-fault crash or leaving the road; the standing part before a stuck removal; the
//               last dropBeforeFailure seconds before a timeout): those are the actions not to copy.
//               A type stops being recorded once it has samplesPerType samples.
//   2. clone    Per vehicle type, the actor (and the LSTM in front of it) learns to output the
//               teacher's actions: mean squared error, Adam, sequences of sequenceLength steps that
//               start from the memory the network itself has at that step (recomputed each epoch).
//               `validation` of the trajectories are held out; the epoch with the lowest held-out
//               error is kept (early stop after `patience` epochs without improvement). The critic
//               is not trained here: use ppo.criticWarmupIterations in the first PPO episode.
//   2b. DAgger  (dagger.rounds > 0) The clone alone never sees how to recover from its own mistakes
//               (the teacher never makes them), so small errors add up (it drifts off the road).
//               Each round: record again, but now the current clone drives (each step, with
//               probability beta[round] the teacher drives instead), while the teacher labels every
//               step with what it would do there; nothing is cut before failures (the labels there
//               are the corrections). The new trajectories join the others and the clone trains on
//               all of them, continuing from where it is. Every round is evaluated and saved
//               (policy_round<k>.bin, round 0 = plain cloning); policy.bin is the round whose
//               evaluation has the highest mean exit share over the vehicle types.
//   3. result   <output>/policy.bin (log std set to clone.logStd), config.json (so the viewer and
//               "init" can use it), pretrain_log.csv (per type and epoch), eval_log.csv (the
//               mean-action evaluation of the clone, as in training, iteration 0) and demos.bin.
//               The teacher is evaluated in the same evaluation world, for comparison.
//
// Config: a train.json (street, vehicles, demand, env, network, eval, reward.stallSpeed for the stuck
// rule; output.dir; optional "init": a policy to fine-tune instead of fresh networks, e.g. to teach
// a trained driver a new situation) with a "pretrain" block, every key optional:
//   "pretrain": {
//     "choiceParams": "../../fitcore.json",            // the teacher (twin parameter file)
//     "teacher": { "randomDrivers": false, "observedOnly": true, "drivableEdges": false },
//     "record":  { "worlds": 8, "seconds": 3600, "samplesPerType": 300000, "seed": 7,
//                  "dropBeforeFailure": 2.0 },
//     "clone":   { "epochs": 40, "learningRate": 0.001, "minibatchSize": 512, "sequenceLength": 16,
//                  "validation": 0.1, "maxGradNorm": 1.0, "patience": 6, "logStd": [-1.6, -2.3] },
//     "dagger":  { "rounds": 3, "samplesPerType": 100000, "seconds": 3600, "beta": [0.5, 0.2, 0.0] }
//   }
// Held out: every 1/validation-th trajectory in recording order, so the split stays the same
// as DAgger rounds add trajectories.

#include <array>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <string>
#include <vector>

#include "control/choice_controller.hpp"
#include "ppo/checkpoint.hpp"
#include "ppo/train_config.hpp"

namespace ppo {

struct DemoTrack {
    std::vector<Vec> obs, actions;
};

// Recorded teacher trajectories, per vehicle type.
struct DemoSet {
    std::array<std::vector<DemoTrack>, kVehicleTypeCount> tracks;
    long long samples(VehicleType t) const;
    void save(const std::filesystem::path& path) const;
    static DemoSet load(const std::filesystem::path& path);  // throws if the observation size differs
};

struct RecordConfig {
    int worlds = 8;
    float seconds = 3600;              // simulated time per world (at most)
    long long samplesPerType = 300000; // stop recording a type at this many samples
    uint64_t seed = 7;
    float dropBeforeFailure = 2.0f;    // [s] cut from the end of failed trajectories
};

struct CloneConfig {
    int epochs = 40;
    float learningRate = 1e-3f;
    int minibatchSize = 512;           // samples per gradient step
    int sequenceLength = 16;           // recurrent networks: steps per training sequence
    float validation = 0.1f;           // share of trajectories held out
    float maxGradNorm = 1.0f;
    int patience = 6;                  // epochs without a better held-out error before stopping
    std::vector<float> logStd{-1.6f, -2.3f};  // exploration noise of the result (one, or per action)
};

struct DaggerConfig {
    int rounds = 0;                    // 0: plain behaviour cloning
    long long samplesPerType = 100000; // new samples per type and round
    float seconds = 3600;              // simulated time per world and round (at most)
    std::vector<float> beta{0.5f, 0.2f, 0.0f};  // per round: share of steps the teacher drives
                                                // (one value: every round; fewer than rounds: the last repeats)
};

struct PretrainSpec {
    TrainingSpec base;                 // street, vehicles, demand, env, network, eval, output
    std::filesystem::path choiceParams;
    ChoiceOptions teacher{/*randomDrivers=*/false, /*observedOnly=*/true};
    RecordConfig record;
    CloneConfig clone;
    DaggerConfig dagger;

    std::filesystem::path demosPath() const { return base.outputDir / "demos.bin"; }

    static PretrainSpec load(const std::filesystem::path& path, const std::filesystem::path& defaultStreet,
                             const std::filesystem::path& defaultVehicles,
                             const std::filesystem::path& defaultChoiceParams);
};

// Records, clones, evaluates and saves (see above). With reuseDemos and an existing demos.bin,
// skips recording. `print` gets every console line.
void runPretrain(const PretrainSpec& spec, bool reuseDemos, const std::function<void(const std::string&)>& print);

// Step 2 on its own: trains `net`'s actor (and LSTM) to output the actions of `tracks` (mean squared error,
// Adam, held-out split and early stop as described above) and keeps the epoch with the lowest held-out
// error. One CSV row per epoch to `log` (round,type,epoch,...). Also used by ppo/video_clone.
void cloneActor(VehicleType type, ActorCritic& net, const std::vector<DemoTrack>& tracks, const CloneConfig& cc,
                uint64_t seed, int round, std::ofstream& log, const std::function<void(const std::string&)>& print);

}  // namespace ppo
