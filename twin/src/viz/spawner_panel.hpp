#pragma once
// The random spawner's settings, drawn inside the viewer's "Spawner" window (which also switches the traffic
// source): global rate / spawn speed / vehicle type mix, per spawn point overrides
// (rate and type mix), live status of each spawn point, "spawn now", and save / reload of the
// traffic file. Edits come back as a whole new SpawnerConfig in UiActions::spawnerConfig.

#include <string>
#include <vector>

#include "env/spawner.hpp"
#include "viz/settings.hpp"

namespace viz {

// `trafficPath`: the file Save/Reload use. `message`: result of the last save/reload (may be empty).
void drawSpawnerSettings(const SpawnerConfig& cfg, const std::vector<SpawnPointStatus>& status,
                      const std::string& trafficPath, const std::string& message, VizSettings& s, UiActions& act);

}  // namespace viz
