#include "control/idm_controller.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <cmath>
#include <vector>

namespace {

// Zones closer than this are treated as one junction box.
constexpr float kBoxMergeSlack = 1.0f;  // [m]
// A leader slower than this is treated as standing (for "don't block the box").
constexpr float kQueueSpeed = 2.0f;     // [m/s]

// Estimated time to reach distance d at speed v (floored so stopped cars still get a turn).
float eta(float d, float v) { return std::max(d, 0.0f) / std::max(v, 1.0f); }

// Overlapping conflict zones along my path, in "my centre" distance coordinates.
struct Box {
    float entry, exit;
    bool yield = false;
};

}  // namespace

float IdmController::idm(const IdmParams& prm, float v, float v0, float gap, float obstacleSpeed) {
    float free = 1.0f - std::pow(v / std::max(v0, 0.1f), prm.delta);
    if (std::isinf(gap)) return prm.accel * free;
    float dv = v - obstacleSpeed;
    float sStar = prm.minGap + std::max(0.0f, v * prm.timeHeadway + v * dv / (2.0f * std::sqrt(prm.accel * prm.comfortDecel)));
    float ratio = sStar / std::max(gap, 0.1f);
    return prm.accel * (free - ratio * ratio);
}

bool IdmController::mustYield(const Perception& p, int otherId) {
    // Priority is decided per vehicle pair over ALL conflict points the two paths share,
    // so it is consistent (paths can conflict at several points). Both vehicles evaluate
    // the same symmetric rule, so exactly one of them yields.
    bool meIn = false, otherIn = false, any = false;
    float myEntry = kNoObstacle, theirEntry = kNoObstacle, theirSpeed = 0;
    for (const ConflictInfo& c : p.conflicts) {
        if (c.otherId != otherId) continue;
        any = true;
        meIn = meIn || std::abs(c.distance) < c.clearance;
        otherIn = otherIn || std::abs(c.otherDistance) < c.otherClearance;
        myEntry = std::min(myEntry, c.distance - c.clearance);
        theirEntry = std::min(theirEntry, c.otherDistance - c.otherClearance);
        theirSpeed = c.otherSpeed;
    }
    if (!any || meIn) return false;
    if (otherIn) return true;
    float mine = eta(myEntry, p.speed), theirs = eta(theirEntry, theirSpeed);
    return theirs < mine || (theirs == mine && otherId < p.id);
}

VehicleCommand IdmController::act(const Perception& p) {
    const float v = p.speed;
    const float v0 = std::min(params_.desiredSpeed, p.params.maxSpeed);

    float a = idm(params_, v, v0, kNoObstacle, 0);
    if (p.leader.id >= 0) a = std::min(a, idm(params_, v, v0, p.leader.gap, p.leader.speed));

    // Route ends in a dead end: stop at its end.
    if (!p.routeEndsAtExit)
        a = std::min(a, idm(params_, v, v0, p.distToRouteEnd - p.params.length * 0.5f, 0));

    // Group conflict zones into junction boxes.
    std::vector<const ConflictInfo*> cs;
    for (const ConflictInfo& c : p.conflicts) cs.push_back(&c);
    std::sort(cs.begin(), cs.end(), [](auto* x, auto* y) { return x->distance - x->clearance < y->distance - y->clearance; });
    std::vector<Box> boxes;
    for (const ConflictInfo* c : cs) {
        float lo = c->distance - c->clearance, hi = c->distance + c->clearance;
        if (boxes.empty() || lo > boxes.back().exit + kBoxMergeSlack) boxes.push_back({lo, hi});
        else boxes.back().exit = std::max(boxes.back().exit, hi);
        boxes.back().yield = boxes.back().yield || mustYield(p, c->otherId);
    }

    for (const Box& b : boxes) {
        if (b.entry <= 0) continue;  // already inside: committed, just drive through
        // Don't block the box: only enter if the queue ahead leaves room to clear it.
        bool blocked = p.leader.id >= 0 && p.leader.speed < kQueueSpeed &&
                       p.leader.gap < b.exit + params_.minGap;
        if (!b.yield && !blocked) continue;
        // Can't stop before the box anyway: commit rather than stop inside it.
        if (v * v / (2.0f * b.entry) > p.params.maxDecel) continue;
        a = std::min(a, idm(params_, v, v0, b.entry, 0));
    }

    return {a, laneKeepingSteer(p), -1};
}

float IdmController::laneKeepingSteer(const Perception& p) const {
    if (p.pathPreview.empty()) return 0;
    float ld = params_.lookaheadBase + params_.lookaheadGain * p.speed;
    tr::Vec2 target = p.pathPreview.back();
    for (tr::Vec2 q : p.pathPreview)
        if (q.length() >= ld) { target = q; break; }
    float d2 = target.lengthSq();
    if (d2 < 1e-4f) return 0;
    float curvature = 2.0f * target.y / d2;  // arc through the car and the target point
    return std::atan(p.params.wheelbase * curvature);
}

ControlHub::Factory makeIdmFactory() {
    std::array<std::shared_ptr<Controller>, kVehicleTypeCount> idms;
    for (VehicleType t : kVehicleTypes)
        idms[static_cast<size_t>(index(t))] = std::make_shared<IdmController>(IdmParams::forType(t));
    return [idms](const Vehicle& v) { return idms[static_cast<size_t>(index(v.params.type))]; };
}
