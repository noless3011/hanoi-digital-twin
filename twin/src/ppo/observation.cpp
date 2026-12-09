#include "ppo/observation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppo {

namespace {
float clip(float x, float lim) { return std::clamp(x, -lim, lim); }
constexpr std::array<float, ObservationEncoder::kPathPoints> kPathDistances{2, 4, 7, 10, 15, 20};
}  // namespace

Eigen::VectorXf ObservationEncoder::encode(const Perception& p) {
    Eigen::VectorXf o = Eigen::VectorXf::Zero(kSize);
    int i = 0;
    const VehicleParams& prm = p.params;
    const float width = std::max(p.laneWidth, 0.1f);

    // ---- ego
    o(i++) = p.speed / std::max(prm.maxSpeed, 0.1f);
    o(i++) = clip(p.accel / std::max(prm.maxAccel, 0.1f), 3.0f);
    o(i++) = p.steer / std::max(prm.maxSteer, 0.01f);
    o(i++) = clip(p.lateralOffset / (width / 2), 2.0f);
    o(i++) = std::sin(p.headingError);
    o(i++) = std::cos(p.headingError);
    o(i++) = clip(p.distToLeftEdge / width, 2.0f);
    o(i++) = clip(p.distToRightEdge / width, 2.0f);
    o(i++) = width / 10.0f;
    o(i++) = std::min(p.distToRouteEnd, 100.0f) / 100.0f;
    o(i++) = p.routeEndsAtExit ? 1.0f : 0.0f;
    o(i++) = std::clamp(p.roadLeft / 10.0f, 0.0f, 2.0f);
    o(i++) = std::clamp(p.roadRight / 10.0f, 0.0f, 2.0f);

    // ---- path ahead (ego frame); preview point k is (k+1) * step metres ahead
    const auto& q = p.pathPreview;
    float step = q.size() > 1 ? std::max((q[1] - q[0]).length(), 0.1f) : 1.0f;
    for (float dist : kPathDistances) {
        if (!q.empty()) {
            size_t k = std::min(q.size() - 1, static_cast<size_t>(std::max(0L, std::lround(dist / step) - 1)));
            o(i) = clip(q[k].x / 20.0f, 2.0f);
            o(i + 1) = clip(q[k].y / 20.0f, 2.0f);
        }
        i += 2;
    }

    // ---- where I was 1..5 s ago, in my frame now
    for (int k = 0; k < kPast; ++k) {
        if (static_cast<size_t>(k) < p.pastPositions.size()) {
            o(i) = clip(p.pastPositions[static_cast<size_t>(k)].x / 50.0f, 2.0f);
            o(i + 1) = clip(p.pastPositions[static_cast<size_t>(k)].y / 50.0f, 2.0f);
        }
        i += 2;
    }

    // ---- the vehicle ahead on my path
    if (p.leader.id >= 0) {
        o(i) = std::clamp(1.0f - p.leader.gap / 50.0f, 0.0f, 1.0f);
        o(i + 1) = clip((p.leader.speed - p.speed) / 20.0f, 2.0f);
    }
    i += kLeader;

    // ---- vehicles heading for a conflict point on my path, not yet cleared by either of us
    {
        const std::vector<const ConflictInfo*> open = conflictSlots(p);
        for (size_t k = 0; k < open.size(); ++k) {
            const ConflictInfo& c = *open[k];
            int j = i + static_cast<int>(k) * kPerConflict;
            o(j + 0) = clip(c.distance / 50.0f, 2.0f);
            o(j + 1) = clip(c.otherDistance / 50.0f, 2.0f);
            o(j + 2) = clip(c.otherSpeed / 20.0f, 2.0f);
            o(j + 3) = c.kind == ConflictKind::Crossing ? 1.0f : -1.0f;
        }
        i += kConflicts * kPerConflict;
    }

    // ---- vehicles in my perception cone (nearest first), all in my frame
    const size_t n = std::min(p.tracked.size(), static_cast<size_t>(kOthers));
    for (size_t k = 0; k < n; ++k) {
        const TrackedVehicle& t = p.tracked[k];
        int j = i + static_cast<int>(k) * kPerOther;
        o(j + 0) = clip(t.pos.x / 50.0f, 2.0f);
        o(j + 1) = clip(t.pos.y / 50.0f, 2.0f);
        o(j + 2) = clip(t.vel.x / 20.0f, 2.0f);
        o(j + 3) = clip(t.vel.y / 20.0f, 2.0f);
        o(j + 4) = std::clamp(1.0f - t.gap / 20.0f, 0.0f, 1.0f);
        o(j + 5 + index(t.type)) = 1.0f;
    }
    i += kOthers * kPerOther;

    // ---- predicted free space
    const float R = std::max(p.rayRange, 1e-3f), H = std::max(p.rayHorizon, 1e-3f);
    for (const RayInfo& r : p.rays) {
        o(i++) = std::clamp(r.road / R, 0.0f, 1.0f);
        o(i++) = std::clamp(1.0f - r.body / R, 0.0f, 1.0f);
        o(i++) = std::clamp(1.0f - r.ttc / H, 0.0f, 1.0f);
    }
    return o;
}

std::vector<const ConflictInfo*> ObservationEncoder::conflictSlots(const Perception& p) {
    std::vector<const ConflictInfo*> open;
    for (const ConflictInfo& c : p.conflicts)
        if (c.distance > -c.clearance && c.otherDistance > -c.otherClearance) open.push_back(&c);
    std::stable_sort(open.begin(), open.end(), [](const ConflictInfo* a, const ConflictInfo* b) {
        return a->distance != b->distance ? a->distance < b->distance : a->otherDistance < b->otherDistance;
    });
    if (open.size() > static_cast<size_t>(kConflicts)) open.resize(static_cast<size_t>(kConflicts));
    return open;
}

std::vector<int> ObservationEncoder::observedIds(const Perception& p) {
    std::vector<int> ids;
    auto add = [&](int id) {
        if (id >= 0 && std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
    };
    add(p.leader.id);
    for (const ConflictInfo* c : conflictSlots(p)) add(c->otherId);
    for (size_t k = 0; k < p.tracked.size() && k < static_cast<size_t>(kOthers); ++k) add(p.tracked[k].id);
    for (int id : p.rayVehicles) add(id);
    return ids;
}

void checkNetworkShape(int obsSize, int actionSize) {
    if (obsSize == ObservationEncoder::kSize && actionSize == kActionSize) return;
    throw std::runtime_error("this policy was trained for " + std::to_string(obsSize) + " inputs and " +
                             std::to_string(actionSize) + " actions, but this build uses " +
                             std::to_string(ObservationEncoder::kSize) + " inputs and " + std::to_string(kActionSize) +
                             " actions (the observation changed since it was trained): train it again");
}

VehicleCommand decodeAction(const Eigen::VectorXf& action, const VehicleParams& params) {
    float lon = std::clamp(action(0), -1.0f, 1.0f);
    float lat = std::clamp(action(1), -1.0f, 1.0f);
    VehicleCommand cmd;
    cmd.accel = lon >= 0 ? lon * params.maxAccel : lon * params.maxDecel;
    cmd.steer = lat * params.maxSteer;
    return cmd;
}

Eigen::VectorXf encodeAction(const VehicleCommand& cmd, const VehicleParams& params) {
    Eigen::VectorXf a(kActionSize);
    a(0) = cmd.accel >= 0 ? cmd.accel / std::max(params.maxAccel, 1e-3f) : cmd.accel / std::max(params.maxDecel, 1e-3f);
    a(1) = cmd.steer / std::max(params.maxSteer, 1e-3f);
    return a.cwiseMax(-1.0f).cwiseMin(1.0f);
}

}  // namespace ppo
