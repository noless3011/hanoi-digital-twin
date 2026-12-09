#pragma once
// The run app (traffic_ppo --run-ui RUNDIR): one window for a whole run of episodes,
// RUNDIR/eps/ep0, ep1, ... (each with a train.json), replacing a run's console menu.
//
//   Episodes   which are trained, have a video, have a comparison. Train the next one, or Auto:
//              train + record + compare each remaining episode in turn (Stop auto: after the current
//              step). For a selected episode: View (viewer window), Record (2 min video -> epN.mp4),
//              Compare (with the choice model, same conditions -> compare.txt), play its video, open
//              its folder. Tasks run one after another in the background (a queue); View runs alongside.
//   Training   the episode being trained: status, Pause / Resume, Save policy now, End episode (finish
//              now, counts as trained), Stop (does not count; trained again next time).
//   Rewards    every reward / penalty. While training, Apply uses them from the next iteration (logged
//              in epN/reward_changes.csv, kept in epN/config.json). Idle, Apply sets what the next
//              training starts with. Otherwise an episode starts from the rewards the previous one
//              ended with (its config.json); ep0 from its train.json.
//   Charts     the run's plot.py charts, live, every episode end to end. Below: the output log.
// Before each training, uncommitted changes in the project are committed to git ("<run> epN: snapshot
// before training") and the commit goes into epN/trained.txt, as the console menus did.

#include <cstdint>
#include <filesystem>

namespace viz {

struct RunAppConfig {
    std::filesystem::path runDir;        // has eps/ep0, ep1, ...
    std::filesystem::path exe;           // this program (for record / compare / view processes)
    std::filesystem::path defaultStreet, defaultVehicles;
    bool autoStart = false;              // start auto mode at once
    float recordSeconds = 120;
    float compareSeconds = 600;
    uint64_t compareSeed = 1000;         // the same traffic for every comparison, not a training seed
};

int runApp(const RunAppConfig& cfg);

}  // namespace viz
