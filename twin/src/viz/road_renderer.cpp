#include "viz/road_renderer.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "viz/conv.hpp"

namespace viz {

void RoadRenderer::drawWorld(const VizSettings& s, const CameraController& cam) const {
    const auto& lanes = road_.lanes();

    if (s.showLaneSurface) {
        for (const RoadLane& l : lanes) {
            if (l.leftEdge.size() != l.centre.size() || l.rightEdge.size() != l.centre.size()) continue;
            for (size_t i = 0; i + 1 < l.centre.size(); ++i) {
                drawTriangle(l.leftEdge[i], l.leftEdge[i + 1], l.rightEdge[i + 1], col::road);
                drawTriangle(l.leftEdge[i], l.rightEdge[i + 1], l.rightEdge[i], col::road);
            }
        }
    }

    if (s.showLaneEdges) {
        float t = cam.px(1.5f);
        for (const RoadLane& l : lanes) {
            for (size_t i = 0; i + 1 < l.leftEdge.size(); ++i) drawLine(l.leftEdge[i], l.leftEdge[i + 1], t, col::roadEdge);
            for (size_t i = 0; i + 1 < l.rightEdge.size(); ++i) drawLine(l.rightEdge[i], l.rightEdge[i + 1], t, col::roadEdge);
        }
    }

    if (s.showCentreLines) {
        constexpr float kDash = 1.0f, kPeriod = 2.0f;
        float t = cam.px(1.0f);
        for (int i = 0; i < road_.laneCount(); ++i) {
            float len = road_.lane(i).length;
            for (float a = 0; a < len; a += kPeriod)
                drawLine(road_.poseAt(i, a).pos, road_.poseAt(i, std::min(a + kDash, len)).pos, t, col::centreLine);
        }
    }

    if (s.showArrows) {
        for (int i = 0; i < road_.laneCount(); ++i) {
            Pose p = road_.poseAt(i, road_.lane(i).length * 0.5f);
            tr::Vec2 f = tr::Vec2::fromAngle(p.heading), side = f.perp();
            drawTriangle(p.pos + f * 1.2f, p.pos - f * 0.6f + side * 0.7f, p.pos - f * 0.6f - side * 0.7f, col::arrow);
        }
    }

    if (s.showNodes) {
        for (int n : road_.spawns()) DrawCircleV(toRl(road_.nodes()[static_cast<size_t>(n)]), 0.9f, col::spawn);
        for (int n : road_.exits()) {
            Vector2 c = toRl(road_.nodes()[static_cast<size_t>(n)]);
            DrawCircleV(c, 0.9f, col::exit);
            DrawCircleLinesV(c, road_.exitRadius(), ColorAlpha(col::exit, 0.6f));
        }
    }


    // Spawn point hovered in the Spawner panel: pulsing ring, drawn even with nodes hidden.
    if (s.highlightSpawn >= 0 && s.highlightSpawn < static_cast<int>(road_.nodes().size())) {
        Vector2 c = toRl(road_.nodes()[static_cast<size_t>(s.highlightSpawn)]);
        float pulse = 0.5f + 0.5f * std::sin(static_cast<float>(GetTime()) * 6.0f);
        float r = 2.0f + 1.0f * pulse;
        DrawRing(c, r - cam.px(3.0f), r, 0, 360, 48, Color{255, 230, 90, 255});
        DrawCircleV(c, 0.9f, Color{255, 230, 90, 255});
    }
    if (s.showConflicts) {
        for (const RoadLane& l : lanes)
            for (const Conflict& c : l.conflicts) {
                DrawCircleV(toRl(c.point), 0.45f, col::conflict);
                if (c.kind == ConflictKind::Merge) DrawCircleLinesV(toRl(c.point), 0.9f, col::conflict);
            }
    }
}

void RoadRenderer::drawLabels(const VizSettings& s, const CameraController& cam) const {
    if (!s.showLaneNames) return;
    for (int i = 0; i < road_.laneCount(); ++i) {
        const RoadLane& l = road_.lane(i);
        Vector2 p = cam.worldToScreen(road_.poseAt(i, l.length * 0.5f).pos);
        std::string txt = l.name + " (#" + std::to_string(i) + ")";
        DrawText(txt.c_str(), static_cast<int>(p.x) + 8, static_cast<int>(p.y) - 6, 12, col::label);
    }
    for (size_t n = 0; n < road_.nodes().size(); ++n) {
        Vector2 p = cam.worldToScreen(road_.nodes()[n]);
        bool spawn = std::find(road_.spawns().begin(), road_.spawns().end(), static_cast<int>(n)) != road_.spawns().end();
        bool exit = road_.isExit(static_cast<int>(n));
        std::string txt = (spawn ? "S" : exit ? "E" : "n") + std::to_string(n);
        DrawText(txt.c_str(), static_cast<int>(p.x) + 6, static_cast<int>(p.y) + 6, 10,
                 spawn ? col::spawn : exit ? col::exit : Fade(col::label, 0.6f));
    }
}

}  // namespace viz
