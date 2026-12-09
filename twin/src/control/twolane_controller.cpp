#include "control/twolane_controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace {

constexpr const char* kModes[8] = {"FreeFlow",        "CarFollowing",     "ActiveEvasion",   "SafeYielding",
                                   "EmergencyShield", "OppositeOvertake", "AbortLaneChange", "CreepForward"};
enum Mode { FreeFlow, CarFollowing, ActiveEvasion, SafeYielding, EmergencyShield, OppositeOvertake, AbortLaneChange, CreepForward };
constexpr float kDeg = 3.14159265f / 180.0f;

float clampf(float x, float lo, float hi) { return std::min(std::max(x, lo), hi); }
float capped(float d, float cap) { return std::isfinite(d) ? std::min(d, cap) : cap; }

}  // namespace

std::array<float, 10> TwoLaneController::Mlp::forward(const std::array<float, 13>& x) const {
    std::vector<float> h(x.begin(), x.end());
    const size_t trunk = W.size() - 2;
    auto layer = [&](size_t k, const std::vector<float>& in) {
        std::vector<float> o(b[k]);
        for (size_t r = 0; r < o.size(); ++r)
            for (size_t c = 0; c < in.size(); ++c) o[r] += W[k][r][c] * in[c];
        return o;
    };
    for (size_t k = 0; k < trunk; ++k) {
        h = layer(k, h);
        for (float& v : h) v = std::max(v, 0.0f);
    }
    std::vector<float> modes = layer(trunk, h), ctrl = layer(trunk + 1, h);
    std::array<float, 10> out{};
    for (size_t i = 0; i < 8; ++i) out[i] = modes[i];
    out[8] = std::tanh(ctrl[0]);
    out[9] = std::tanh(ctrl[1]);
    return out;
}

TwoLaneController::Mlp TwoLaneController::Mlp::load(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path.string() + " (run twin\\models\\twolane\\extract_weights.py)");
    nlohmann::json j = nlohmann::json::parse(f);
    Mlp m;
    m.source = j.value("source", path.filename().string());
    auto add = [&](const nlohmann::json& L) {
        m.W.push_back(L.at("W").get<std::vector<std::vector<float>>>());
        m.b.push_back(L.at("b").get<std::vector<float>>());
    };
    for (const auto& L : j.at("trunk")) add(L);
    add(j.at("modes"));
    add(j.at("control"));
    if (m.W.front().front().size() != 13 || m.b[m.b.size() - 2].size() != 8 || m.b.back().size() != 2)
        throw std::runtime_error(path.string() + ": expected 13 inputs, 8 modes and 2 controls");
    if (j.contains("check")) {
        auto in = j["check"]["input"].get<std::vector<float>>();
        auto want = j["check"]["output"].get<std::vector<float>>();
        std::array<float, 13> x{};
        std::copy(in.begin(), in.end(), x.begin());
        auto got = m.forward(x);
        for (size_t i = 0; i < 10; ++i)
            if (std::abs(got[i] - want[i]) > 1e-3f)
                throw std::runtime_error(path.string() + ": the network does not reproduce its ONNX test output");
    }
    return m;
}

TwoLaneController::TwoLaneController(const std::filesystem::path& dir, uint64_t seed, float targetSpeed)
    : car_(Mlp::load(dir / "traffic_aif_agent.json")),
      motorcycle_(Mlp::load(dir / "traffic_motorcycle_agent.json")),
      targetSpeed_(targetSpeed),
      rng_(seed) {}

VehicleCommand TwoLaneController::act(const Perception& p) {
    const bool moto = p.params.type == VehicleType::Motorcycle;
    const Mlp& net = moto ? motorcycle_ : car_;
    now_ = std::max(now_, p.time);
    if (state_.size() > 4096)  // forget vehicles not seen for a while
        std::erase_if(state_, [&](const auto& kv) { return now_ - kv.second.time > 30.0f; });
    auto [it, isNew] = state_.try_emplace(p.id);
    State& s = it->second;
    if (isNew) {
        s.hurry = std::uniform_real_distribution<float>(0.75f, 1.35f)(rng_);
        s.laneCooldown = moto ? std::uniform_real_distribution<float>(0.8f, 2.0f)(rng_) : std::uniform_real_distribution<float>(2.0f, 5.0f)(rng_);
        s.oppositeCooldown = moto ? std::uniform_real_distribution<float>(1.2f, 2.5f)(rng_) : 3.0f;
    }
    const float dt = s.time >= 0 && p.time > s.time ? p.time - s.time : 0.1f;
    s.time = p.time;
    s.laneCooldown = std::max(0.0f, s.laneCooldown - dt);
    s.oppositeCooldown = std::max(0.0f, s.oppositeCooldown - dt);

    const float v = p.speed;
    const float target = targetSpeed_ * (1.0f + (s.hurry - 1.0f) * 0.6f);
    const float halfL = 0.5f * p.params.length, halfW = 0.5f * p.params.width;

    // lanes beside me
    const LaneSideInfo* sides[2] = {&p.laneLeft, &p.laneRight};  // 0 = left
    const LaneSideInfo* opposite = nullptr;
    for (const LaneSideInfo* l : sides)
        if (l->lane >= 0 && !l->sameDirection) opposite = l;
    // the centre line towards the opposite lane, sideways from me (+ = left), and which side it is on
    const float oppSign = opposite ? std::copysign(1.0f, opposite->centreOffset) : 0.0f;
    const float centreLine = opposite ? opposite->centreOffset - oppSign * 0.5f * opposite->width : 0.0f;

    // what is in front of my body (their front rays), and beside it. An oncoming vehicle counts only while I
    // overtake, or when it is at least 0.25 m on my side of the centre line (theirs: isIntrudingOurSide).
    float front = std::numeric_limits<float>::infinity(), frontSpeed = 0;
    int frontId = -1;
    float distLeft = 50.0f, distRight = 50.0f;
    for (const TrackedVehicle& o : p.tracked) {
        const float along = std::abs(o.pos.x) - (halfL + 0.5f * o.length);
        const float side = std::abs(o.pos.y) - (halfW + 0.5f * o.width);
        const bool oncoming = std::cos(o.heading) < 0;
        const bool counts = !oncoming || s.overtaking || !opposite || (centreLine - o.pos.y) * oppSign >= 0.25f;
        if (o.pos.x > 0 && side < 0.0f && counts && along < front) {
            front = std::max(along, 0.0f);
            frontSpeed = v + o.vel.x;
            frontId = o.id;
        }
        if (along < 0.0f) {
            float& d = o.pos.y > 0 ? distLeft : distRight;
            d = std::min(d, std::max(side, 0.0f));
        }
    }
    if (p.leader.id >= 0 && std::isfinite(p.leader.gap) && p.leader.gap < front) {
        front = std::max(p.leader.gap, 0.0f);
        frontSpeed = p.leader.speed;
        frontId = p.leader.id;
    }
    const bool hasFront = std::isfinite(front) && front < 60.0f;
    bool frontBraking = false;
    if (hasFront && frontId == s.front && dt > 0) frontBraking = (frontSpeed - s.frontSpeed) / dt < -0.5f;
    s.front = hasFront ? frontId : -1;
    s.frontSpeed = frontSpeed;
    const float gap = hasFront ? front : 50.0f;

    const float oppClear = opposite ? capped(opposite->clearAhead, 60.0f) : 0.0f;
    auto canGo = [&](int side) {
        const LaneSideInfo& l = *sides[side];
        return l.lane >= 0 && l.sameDirection && (side == 0 ? distLeft : distRight) >= 0.5f && l.clearAhead > 7.0f &&
               l.clearBehind > 5.0f;
    };
    int chosen = -1;
    float adjClear = 0;
    for (int side : {1, 0}) {  // right first, as theirs on a tie
        if (!canGo(side)) continue;
        const float c = capped(sides[side]->clearAhead, 60.0f);
        if (chosen < 0 || c > adjClear) { chosen = side; adjClear = c; }
    }
    int near = 1;
    for (const RouteNeighbor& n : p.routeNeighbors)
        if (std::abs(n.ds) < 5.0f && std::abs(n.offset) < 8.0f) ++near;

    auto& in = s.in;
    in[0] = clampf(v / 30.0f, 0, 1);
    in[1] = clampf(gap / 50.0f, 0, 1);
    in[2] = clampf((hasFront ? frontSpeed - v : 0.0f) / 15.0f, -1, 1);
    in[3] = clampf((target - v) / std::max(1.0f, target), -1, 1);
    in[4] = clampf(-p.lateralOffset / 3.4f, -1, 1);
    in[5] = clampf((distRight - distLeft) / 5.0f, -1, 1);
    in[6] = frontBraking ? 1.0f : 0.0f;
    in[7] = 0;
    in[8] = clampf(static_cast<float>(near) / 10.0f, 0, 1);
    in[9] = clampf(oppClear / 50.0f, 0, 1);
    in[10] = s.overtaking ? 1.0f : 0.0f;
    in[11] = s.changing ? 1.0f : 0.0f;
    in[12] = clampf(adjClear / 50.0f, 0, 1);
    s.out = net.forward(in);
    s.mode = static_cast<int>(std::max_element(s.out.begin(), s.out.begin() + 8) - s.out.begin());
    const float maxAccel = moto ? 12.0f : 8.0f;
    float accel = clampf(s.out[8] * maxAccel, moto ? -10.0f : -8.0f, moto ? 12.0f : 4.0f);
    const float steerNet = clampf(s.out[9] * (moto ? 0.70f : 0.45f), moto ? -0.70f : -0.45f, moto ? 0.70f : 0.45f);
    s.rule = "";

    // ---- manoeuvres
    const bool stoppedAhead = hasFront && frontSpeed < 0.5f && gap < 14.0f;
    const bool slowAhead = hasFront && !stoppedAhead && gap < 14.0f && frontSpeed < 0.7f * target;
    if (s.changing && p.lane == s.toLane && std::abs(p.lateralOffset) < 0.25f) s.changing = false;  // arrived
    if (s.mode == AbortLaneChange && s.changing) {
        if (p.lane == s.fromLane) s.toLane = s.fromLane;  // not crossed yet: back
        else s.changing = false;                           // crossed: stay, straighten up
        s.laneCooldown = 2.5f;
    } else if (!s.changing && !s.overtaking && s.laneCooldown <= 0 && chosen >= 0 &&
               (s.mode == ActiveEvasion || stoppedAhead || slowAhead)) {
        s.changing = true;
        s.fromLane = p.lane;
        s.toLane = sides[chosen]->lane;
        s.laneCooldown = 2.0f;
    }
    if (s.overtaking) {
        const bool hazard = !opposite || oppClear < 30.0f || gap < 28.0f;
        const bool passed = (!std::isfinite(p.leader.gap) || p.leader.id < 0 || p.leader.gap > 16.0f) && gap > 18.0f;
        if (hazard || passed || s.mode == AbortLaneChange) {
            s.overtaking = false;
            s.oppositeCooldown = std::uniform_real_distribution<float>(3.5f, 6.0f)(rng_);
        }
    } else if (s.mode == OppositeOvertake && opposite && s.oppositeCooldown <= 0 && oppClear >= 35.0f &&
               (opposite == &p.laneLeft ? distLeft : distRight) >= 0.55f && !s.changing) {
        s.overtaking = true;
        s.laneCooldown = 1.5f;
    }
    // where I am heading sideways, relative to my lane's centre (+ = left)
    bool steering = false;
    float targetOffset = p.lateralOffset;
    if (s.overtaking) {
        targetOffset = opposite->centreOffset + p.lateralOffset;
        steering = true;
    } else if (s.changing) {
        if (p.lane == s.toLane) {
            targetOffset = 0;
        } else {
            const LaneSideInfo* to = p.laneLeft.lane == s.toLane ? &p.laneLeft : p.laneRight.lane == s.toLane ? &p.laneRight : nullptr;
            if (to) targetOffset = to->centreOffset + p.lateralOffset;
            else s.changing = false;  // that lane is not beside me any more
        }
        steering = s.changing;
    } else {
        // their safe band (minSafeX / maxSafeX): the centre stays 0.6 m from the centre line on my side, and
        // inside the road; here: on a side with an opposite-direction lane 0.6 m from the border, on a side with
        // no lane at all the body stays on my lane. A same-direction lane beside me may be driven into freely.
        for (int side = 0; side < 2; ++side) {
            const LaneSideInfo& l = *sides[side];
            const float sign = side == 0 ? 1.0f : -1.0f;
            if (l.lane >= 0 && l.sameDirection) continue;
            const float border = sign * 0.5f * p.laneWidth;  // relative to my lane's centre
            const float limit = border - sign * (l.lane >= 0 ? 0.6f : halfW);
            if ((p.lateralOffset - limit) * sign > 0) {
                targetOffset = limit;
                steering = true;
            }
        }
    }

    // ---- speed rules
    accel *= std::sqrt(clampf(s.hurry, 0.7f, 1.4f));
    if (s.overtaking && oppClear > 30.0f) accel = std::max(accel, 1.5f);
    if (v >= target) accel = std::min(accel, 0.0f);
    if (hasFront) {
        const float emergency = std::max(2.5f, v * v / (2.0f * 24.0f) + (moto ? 1.5f : 2.2f));
        const float closing = v - frontSpeed;
        if (gap <= emergency || (closing > 0.6f && gap / closing < 1.0f) || gap < 1.8f) {
            accel = -p.params.maxDecel;
            s.rule = "emergency brake";
        } else if (gap < 16.0f && v > frontSpeed) {
            accel = std::min(accel, -4.0f);
            s.rule = "following";
        }
    }
    if (s.mode == CreepForward && !*s.rule) accel = std::max(accel, 0.45f);
    // theirs: on an open road (nothing within 16 m in front), a vehicle below 1.5 m/s sets off again
    if (gap >= 16.0f && v < 1.5f) {
        accel = std::max(accel, 1.8f);
        if (!*s.rule) s.rule = "open road: set off";
    }

    // ---- steering: their heading command (+ = right) on top of my lane's direction
    float yaw;  // their sign
    const float metres = -(targetOffset - p.lateralOffset);  // their "target x - x", + = right
    if (distRight < 0.5f) {
        yaw = -(0.5f - distRight) / 0.5f * 0.45f;
    } else if (distLeft < 0.5f) {
        yaw = (0.5f - distLeft) / 0.5f * 0.45f;
    } else if (steering) {
        const float lim = s.overtaking ? (moto ? 0.95f : 0.80f) : (moto ? 0.85f : 0.65f);
        yaw = clampf(metres * 0.80f + steerNet * (moto ? 0.55f : 0.40f), -lim, lim);
    } else {
        yaw = clampf(steerNet * (moto ? 0.50f : 0.35f), -0.30f, 0.30f);
        if (std::abs(yaw) < 0.02f) yaw = 0;
    }
    const float headingCmd = -yaw * (moto ? 28.0f : 18.0f) * kDeg;  // our sign: + = left
    float laneDir = -p.headingError;  // my lane's direction, in my frame
    if (p.pathPreview.size() >= 2) {   // the lane a little ahead (follows curves)
        const size_t k = std::min(p.pathPreview.size() - 1, static_cast<size_t>(std::max(2.0f, std::round(0.5f * v))));
        const tr::Vec2 d = p.pathPreview[k] - p.pathPreview[k - 1];
        if (d.lengthSq() > 1e-6f) laneDir = std::atan2(d.y, d.x);
    }
    // turn towards the commanded heading over about 0.5 s
    const float headingError = std::remainder(laneDir + headingCmd, 2.0f * 3.14159265f);
    const float turnRate = clampf(headingError / 0.5f, -(moto ? 65.0f : 45.0f) * kDeg, (moto ? 65.0f : 45.0f) * kDeg);
    const float steer = v > 0.1f ? std::atan(turnRate * p.params.wheelbase / v) : 0.0f;

    s.accel = accel;
    s.steer = steer;
    VehicleCommand cmd;
    cmd.accel = accel;
    cmd.steer = steer;
    return cmd;
}

std::string TwoLaneController::describe(int vehicleId) const {
    auto it = state_.find(vehicleId);
    if (it == state_.end()) return {};
    const State& s = it->second;
    char buf[640];
    std::snprintf(buf, sizeof buf,
                  "TwoLane network, hurry %.2f\n"
                  "in  v %.2f gap %.2f rel %+.2f err %+.2f off %+.2f side %+.2f brake %.0f dens %.1f\n"
                  "    opposite %.2f overtaking %.0f changing %.0f adjacent %.2f\n"
                  "mode %s%s%s\n"
                  "net accel %+.2f steer %+.2f -> accel %+.2f m/s2%s%s, steer %+.3f rad",
                  s.hurry, s.in[0], s.in[1], s.in[2], s.in[3], s.in[4], s.in[5], s.in[6], s.in[8], s.in[9], s.in[10], s.in[11],
                  s.in[12], kModes[s.mode], s.changing ? ", changing lane" : "", s.overtaking ? ", overtaking on the opposite side" : "",
                  s.out[8], s.out[9], s.accel, *s.rule ? ", " : "", s.rule, s.steer);
    return buf;
}

ControlHub::Factory makeTwoLaneFactory(std::shared_ptr<TwoLaneController> controller) {
    return [controller](const Vehicle&) { return controller; };
}
