#pragma once
// Behaviour cloning from video: networks that drive like the vehicles on video (traffic_ppo --video-clone).
// ppo/pretrain copies the choice model; here the teacher is the video itself.
//
//   1. record   Each training clip is replayed in the World as traffic_ppo --headless replays it (every
//               tracked vehicle enters where and when it was seen; off-road / standing ones play back as
//               recorded; default perception, off the road only off the paved surface). Every driven
//               vehicle is steered by a tracking controller (videoTeacher) that follows that vehicle's own
//               video track: pure pursuit on the track for steering; for speed, the track's speed at the
//               present clip time plus a catch-up term bounded to +-maxLead metres (a vehicle that fell
//               behind is not told to race). Each step: the observation (ObservationEncoder) and the
//               teacher's command as a network action. The last dropBeforeFailure seconds before an
//               at-fault crash or leaving the road are cut.
//   2. clone    Per vehicle type, the actor learns those actions (cloneActor, as in ppo/pretrain). A type
//               with fewer than 10 trajectories (buses, usually) gets the network of the type with the most.
//   3. DAgger   Each round the clone drives (the teacher on a share beta of the steps) and the teacher labels
//               every step with the command that brings the vehicle back onto its video track: the
//               recoveries plain cloning never sees. The data grows; the clone retrains on all of it.
//   4. check    After each round the clone alone drives the evalDemand clips: share of driven vehicles that
//               crash at fault, leave the road or time out (overtime seconds after their track ended), and
//               the mean distance to the real vehicle at the same clip time. policy.bin is the round with
//               the lowest distance [m] + 10 x failure share; every round is policy_round<k>.bin.
//
// Output (`output`): policy.bin, policy_round<k>.bin, config.json (traffic_ppo --run OUT; "init" of a PPO
// training), clone_log.csv (per round, type, epoch), eval_log.csv (per round and type), demos.bin.
//
// Config (twin/clone.json; paths relative to the file; every key but street, demand and output optional):
//   { "street": "street.json", "vehicles": "vehicles.json",
//     "demand": [patterns of *.demand.json], "evalDemand": [...] (default: demand), "output": "dir",
//     "init": null (a policy.bin to start from), "seed": 1,
//     "network": { "hidden": [64, 64], "lstm": 0 },
//     "teacher": { "maxLead": 3, "gapTime": 1.5, "speedTau": 0.6, "lookTime": 0.8, "minLook": 2.5, "accelWindow": 0.4 },
//     "dropBeforeFailure": 2, "overtime": 15, "samplesPerType": 400000,
//     "clone": { as pretrain.clone }, "dagger": { "rounds": 6, "samplesPerType": 300000, "beta": [0.5, 0.2, 0] } }

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "ppo/pretrain.hpp"

namespace ppo {

struct VideoTeacherConfig {
    float maxLead = 3.0f;      // [m] the catch-up term sees at most this far ahead of / behind the real vehicle
    float gapTime = 1.5f;      // [s] closes a distance to the real vehicle in about this long
    float speedTau = 0.6f;     // [s] speed error -> acceleration
    float lookTime = 0.8f;     // [s] pure pursuit looks this far ahead at the present speed ...
    float minLook = 2.5f;      // [m] ... but at least this far
    float accelWindow = 0.4f;  // [s] the track's acceleration: its speed difference over +- this
};

struct VideoCloneSpec {
    std::filesystem::path street, vehicles, output, init;
    std::vector<std::filesystem::path> demand, evalDemand;
    std::vector<int> hidden{64, 64};
    int lstm = 0;
    uint64_t seed = 1;
    float dt = 0.1f;
    VideoTeacherConfig teacher;
    float dropBeforeFailure = 2.0f;
    float overtime = 15.0f;
    long long samplesPerType = 400000;
    CloneConfig clone;
    DaggerConfig dagger{6, 300000, 3600, {0.5f, 0.2f, 0.0f}};

    static VideoCloneSpec load(const std::filesystem::path& path, const std::filesystem::path& defaultStreet,
                               const std::filesystem::path& defaultVehicles);
};

void runVideoClone(const VideoCloneSpec& spec, bool reuseDemos, const std::function<void(const std::string&)>& print);

}  // namespace ppo
