#pragma once
#include "viz/camera.hpp"
#include "viz/settings.hpp"
#include "viz/snapshot.hpp"

namespace viz {

// Vehicles as oriented rectangles with windshield and steered front wheels.
class VehicleRenderer {
public:
    void drawWorld(const WorldSnapshot& snap, const VizSettings& s, const CameraController& cam,
                   int selectedId, int keyboardId) const;
    void drawLabels(const WorldSnapshot& snap, const VizSettings& s, const CameraController& cam) const;
};

}  // namespace viz
