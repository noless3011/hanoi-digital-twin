#pragma once
// CameraController: pan (right/middle mouse drag), zoom towards the cursor (wheel),
// fit to the road, follow a point. Works in sim coordinates on its public interface.

#include <raylib.h>

#include "common.hpp"
#include "env/road.hpp"

namespace viz {

class CameraController {
public:
    // Fit the whole road network into the window.
    void fit(const RoadNetwork& road);
    // Mouse pan / zoom. Pass false when ImGui has the mouse.
    void handleInput(bool mouseAvailable);
    // Keep `p` at the centre of the window.
    void follow(tr::Vec2 p);

    const Camera2D& get() const { return cam_; }
    float zoom() const { return cam_.zoom; }   // pixels per metre
    // Size of `pixels` screen pixels in world metres (for constant-width lines).
    float px(float pixels) const { return pixels / cam_.zoom; }

    tr::Vec2 screenToWorld(Vector2 screen) const;
    Vector2 worldToScreen(tr::Vec2 world) const;

private:
    Camera2D cam_{{0, 0}, {0, 0}, 0, 8.0f};
};

}  // namespace viz
