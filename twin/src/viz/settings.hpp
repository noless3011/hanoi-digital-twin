#pragma once
// VizSettings: viewer-only state (layers, colours, playback speed). Panels edit it directly.
// UiActions: requests that affect the simulation. Panels/input only *record* them; the Viewer
// applies them between simulation steps, so the UI never mutates the World directly.

#include <array>
#include <cstdint>
#include <optional>
#include <utility>

#include "env/spawner.hpp"
#include "env/world.hpp"

namespace viz {

enum class ColorMode { Type, Speed, Controller };

struct VizSettings {
    // Playback
    bool paused = false;
    float speed = 1.0f;          // sim seconds per real second
    float dt = 0.1f;             // fixed sim step [s]
    bool interpolate = true;     // smooth motion between sim steps

    // Camera
    bool followSelected = false;

    // Road layers
    bool showLaneSurface = true;
    bool showLaneEdges = true;
    bool showCentreLines = true;
    bool showArrows = true;
    bool showNodes = true;
    bool showLaneNames = false;
    bool showConflicts = false;

    // Vehicle layers
    ColorMode colorMode = ColorMode::Type;
    bool showVelocity = false;
    bool showIds = false;

    // Selected-vehicle debug layers
    bool showPathPreview = true;
    bool showLeader = true;
    bool showVehicleConflicts = true;
    bool showCone = true;      // perception cone and the vehicles it tracks

    bool showEffects = true;
    int highlightSpawn = -1;   // spawn node to highlight on the map (set by the Spawner panel)

    PerceptionConfig perception;
};

struct UiActions {
    bool togglePause = false;
    bool step = false;                     // advance one sim step (while paused)
    std::optional<uint64_t> reset;         // reset with this seed
    std::optional<bool> randomTraffic;     // switch the traffic source: true = random spawner, false = video demand
    std::optional<SpawnerConfig> spawnerConfig;  // replace the spawner's settings
    std::optional<int> spawnNow;                 // make the next vehicle at this spawn node due now
    bool saveTraffic = false;                    // write the spawner settings to the traffic file
    bool reloadTraffic = false;                  // read them back from it
    std::optional<int> select;             // -1 = deselect
    std::optional<int> takeControl;        // put this vehicle under keyboard control
    bool releaseControl = false;
    std::optional<int> removeVehicle;
    std::optional<float> crashHold;        // new wreck hold time [s] (0: removed at once, inf: kept)
    bool clearWrecks = false;              // remove every wreck now
    bool fitView = false;
};

}  // namespace viz
