#pragma once
#include "env/road.hpp"
#include "viz/camera.hpp"
#include "viz/settings.hpp"

namespace viz {

// Static road layer: lane surfaces, edges, centre lines, direction arrows, spawn/exit nodes,
// and optionally conflict points and labels.
class RoadRenderer {
public:
    explicit RoadRenderer(const RoadNetwork& road) : road_(road) {}

    void drawWorld(const VizSettings& s, const CameraController& cam) const;   // inside BeginMode2D
    void drawLabels(const VizSettings& s, const CameraController& cam) const;  // after EndMode2D

private:
    const RoadNetwork& road_;
};

}  // namespace viz
