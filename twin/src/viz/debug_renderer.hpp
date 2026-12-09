#pragma once
#include "env/perception.hpp"
#include "viz/camera.hpp"
#include "viz/settings.hpp"
#include "viz/snapshot.hpp"

namespace viz {

// Visualises what the selected vehicle perceives: path preview, leader, conflicts
// (red = it gives way, green = it has priority, per the IDM rule), neighbour radius.
class DebugRenderer {
public:
    void drawWorld(const Perception& p, const WorldSnapshot& snap, const VizSettings& s,
                   const CameraController& cam) const;
    void drawLabels(const Perception& p, const WorldSnapshot& snap, const VizSettings& s,
                    const CameraController& cam) const;
};

}  // namespace viz
