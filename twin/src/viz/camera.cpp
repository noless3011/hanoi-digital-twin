#include "viz/camera.hpp"

#include <algorithm>
#include <limits>

#include "viz/conv.hpp"

namespace viz {

void CameraController::fit(const RoadNetwork& road) {
    float inf = std::numeric_limits<float>::infinity();
    Vector2 lo{inf, inf}, hi{-inf, -inf};
    auto grow = [&](tr::Vec2 p) {
        Vector2 q = toRl(p);
        lo = {std::min(lo.x, q.x), std::min(lo.y, q.y)};
        hi = {std::max(hi.x, q.x), std::max(hi.y, q.y)};
    };
    for (const RoadLane& l : road.lanes()) {
        for (tr::Vec2 p : l.leftEdge) grow(p);
        for (tr::Vec2 p : l.rightEdge) grow(p);
        for (tr::Vec2 p : l.centre) grow(p);
    }
    if (lo.x > hi.x) return;  // empty road

    float w = static_cast<float>(GetScreenWidth()), h = static_cast<float>(GetScreenHeight());
    float bw = std::max(hi.x - lo.x, 1.0f), bh = std::max(hi.y - lo.y, 1.0f);
    cam_.zoom = 0.9f * std::min(w / bw, h / bh);
    cam_.target = {(lo.x + hi.x) * 0.5f, (lo.y + hi.y) * 0.5f};
    cam_.offset = {w * 0.5f, h * 0.5f};
}

void CameraController::handleInput(bool mouseAvailable) {
    if (!mouseAvailable) return;

    if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT) || IsMouseButtonDown(MOUSE_BUTTON_MIDDLE)) {
        Vector2 d = GetMouseDelta();
        cam_.target.x -= d.x / cam_.zoom;
        cam_.target.y -= d.y / cam_.zoom;
    }

    float wheel = GetMouseWheelMove();
    if (wheel != 0) {
        // Zoom around the cursor: keep the world point under it fixed.
        Vector2 mouse = GetMousePosition();
        Vector2 before = GetScreenToWorld2D(mouse, cam_);
        cam_.offset = mouse;
        cam_.target = before;
        cam_.zoom = std::clamp(cam_.zoom * (1.0f + 0.12f * wheel), 0.5f, 200.0f);
    }
}

void CameraController::follow(tr::Vec2 p) {
    cam_.offset = {GetScreenWidth() * 0.5f, GetScreenHeight() * 0.5f};
    cam_.target = toRl(p);
}

tr::Vec2 CameraController::screenToWorld(Vector2 screen) const { return fromRl(GetScreenToWorld2D(screen, cam_)); }

Vector2 CameraController::worldToScreen(tr::Vec2 world) const { return GetWorldToScreen2D(toRl(world), cam_); }

}  // namespace viz
