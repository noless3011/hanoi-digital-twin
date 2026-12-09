#include "viz/debug_renderer.hpp"

#include <cstdio>

#include "control/idm_controller.hpp"
#include "viz/conv.hpp"

namespace viz {

namespace {
tr::Vec2 egoToWorld(const Perception& p, tr::Vec2 q) { return p.pos + q.rotated(p.heading); }

tr::Vec2 egoPos(const Perception& p, const WorldSnapshot& snap) {
    const VehicleView* v = snap.find(p.id);
    return v ? v->pos : p.pos;  // the interpolated position matches what's drawn
}
}  // namespace

void DebugRenderer::drawWorld(const Perception& p, const WorldSnapshot& snap, const VizSettings& s,
                              const CameraController& cam) const {
    tr::Vec2 me = egoPos(p, snap);

    if (s.showCone) {
        // The perception area around the vehicle (see PerceptionConfig), a ring on every vehicle it
        // tracks, and the sideways distances to the road border (Perception::roadLeft / roadRight).
        const PerceptionConfig& pc = s.perception;
        const float range = pc.coneRange;
        const float half = pc.coneHalfAngleDeg * tr::kPi / 180.0f;
        const Color c = Fade(col::preview, 0.55f);
        const float w = cam.px(1.5f);
        auto world = [&](tr::Vec2 q) { return me + q.rotated(p.heading); };  // my frame -> world
        auto arc = [&](float a0, float a1) {  // around my centre, radius range, angles in my frame
            const int segments = 48;
            for (int k = 0; k < segments; ++k) {
                float u0 = a0 + (a1 - a0) * static_cast<float>(k) / segments;
                float u1 = a0 + (a1 - a0) * static_cast<float>(k + 1) / segments;
                drawLine(world(tr::Vec2::fromAngle(u0, range)), world(tr::Vec2::fromAngle(u1, range)), w, c);
            }
        };
        if (pc.sideReach > 0) {
            const float front = p.params.length * 0.5f, rear = -(front + pc.rearReach), side = pc.sideReach;
            // box beside me
            drawLine(world({front, side}), world({rear, side}), w, c);
            drawLine(world({rear, side}), world({rear, -side}), w, c);
            drawLine(world({rear, -side}), world({front, -side}), w, c);
            // fan ahead: from the box's front corners, widening by `half`, to the arc at `range`
            tr::Vec2 ends[2];
            for (int k = 0; k < 2; ++k) {
                const float sign = k == 0 ? 1.0f : -1.0f;
                tr::Vec2 corner{front, sign * side}, u = tr::Vec2::fromAngle(sign * std::min(half, 1.55f));
                float b = corner.dot(u), cc = corner.lengthSq() - range * range;
                float t = -b + std::sqrt(std::max(b * b - cc, 0.0f));
                ends[k] = corner + u * t;
                drawLine(world(corner), world(ends[k]), w, c);
            }
            arc(std::atan2(ends[1].y, ends[1].x), std::atan2(ends[0].y, ends[0].x));
        } else {
            if (half < tr::kPi) {
                drawLine(me, world(tr::Vec2::fromAngle(-half, range)), w, c);
                drawLine(me, world(tr::Vec2::fromAngle(half, range)), w, c);
            }
            arc(-half, half);
        }
        for (const TrackedVehicle& t : p.tracked)
            if (const VehicleView* o = snap.find(t.id))
                DrawCircleLinesV(toRl(o->pos), std::max(o->length, 2.0f) * 0.7f, Fade(col::preview, 0.8f));
        // Free-space rays (Perception::rays): each drawn as far as the nearest body or the road border,
        // green when driving that way hits nobody within the horizon, red the sooner it would.
        if (p.rayRange > 0 && p.rayHorizon > 0) {
            for (const RayInfo& r : p.rays) {
                const float urgency = std::clamp(1.0f - r.ttc / p.rayHorizon, 0.0f, 1.0f);
                const Color rc{static_cast<unsigned char>(60 + 195 * urgency),
                               static_cast<unsigned char>(200 - 160 * urgency), 70, 150};
                drawLine(me, world(tr::Vec2::fromAngle(r.angle, std::min(r.road, r.body))), cam.px(1.0f + 1.5f * urgency), rc);
            }
        }
        const Color border = Fade(col::leader, 0.8f);
        for (float d : {p.roadLeft, -p.roadRight}) {
            tr::Vec2 end = world({0, d});
            drawLine(me, end, cam.px(1.5f), border);
            DrawCircleV(toRl(end), cam.px(3.0f), border);
        }
    }

    if (s.showPathPreview)
        for (tr::Vec2 q : p.pathPreview) DrawCircleV(toRl(egoToWorld(p, q)), cam.px(2.5f), col::preview);

    if (s.showLeader && p.leader.id >= 0)
        if (const VehicleView* l = snap.find(p.leader.id)) drawLine(me, l->pos, cam.px(2.0f), col::leader);

    if (s.showVehicleConflicts) {
        for (const ConflictInfo& c : p.conflicts) {
            Color color = IdmController::mustYield(p, c.otherId) ? col::yieldTo : col::priority;
            DrawCircleV(toRl(c.point), 0.6f, color);
            if (const VehicleView* o = snap.find(c.otherId)) drawLine(c.point, o->pos, cam.px(1.5f), Fade(color, 0.7f));
        }
    }
}

void DebugRenderer::drawLabels(const Perception& p, const WorldSnapshot& snap, const VizSettings& s,
                               const CameraController& cam) const {
    if (!s.showLeader || p.leader.id < 0) return;
    const VehicleView* l = snap.find(p.leader.id);
    if (!l) return;
    Vector2 m = cam.worldToScreen(tr::lerp(egoPos(p, snap), l->pos, 0.5f));
    char buf[32];
    std::snprintf(buf, sizeof buf, "gap %.1f m", p.leader.gap);
    DrawText(buf, static_cast<int>(m.x) + 6, static_cast<int>(m.y), 12, col::leader);
}

}  // namespace viz
