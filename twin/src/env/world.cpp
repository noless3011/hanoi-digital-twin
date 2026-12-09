#include "env/world.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

// Vehicles on a sibling lane (same start node) this close to the start still overlap
// physically with our lane, so they count as potential leaders.
constexpr float kDivergeZone = 10.0f;
constexpr float kSpawnSideGap = 0.3f;  // [m] spawning beside a vehicle needs this much sideways clearance
constexpr float kSpawnRange = 60.0f;   // [m] vehicles farther than this from a spawn spot don't matter

struct Obb {
    tr::Vec2 centre, fwd, side;
    float halfLen, halfWid;
};

Obb makeObb(const Vehicle& v) {
    tr::Vec2 f = tr::Vec2::fromAngle(v.heading);
    return {v.pos, f, f.perp(), v.params.length * 0.5f, v.params.width * 0.5f};
}

// Separating axis test for two oriented rectangles.
bool overlap(const Obb& a, const Obb& b) {
    tr::Vec2 d = b.centre - a.centre;
    for (tr::Vec2 n : {a.fwd, a.side, b.fwd, b.side}) {
        float ra = a.halfLen * std::abs(a.fwd.dot(n)) + a.halfWid * std::abs(a.side.dot(n));
        float rb = b.halfLen * std::abs(b.fwd.dot(n)) + b.halfWid * std::abs(b.side.dot(n));
        if (std::abs(d.dot(n)) > ra + rb) return false;
    }
    return true;
}

float wrapAngle(float a) {
    while (a > tr::kPi) a -= 2 * tr::kPi;
    while (a <= -tr::kPi) a += 2 * tr::kPi;
    return a;
}

// Who caused a collision between a and b. Each one's approach speed is the part of its velocity
// pointing at the other's centre. A vehicle is at fault when it was driving into the other: its
// approach speed is at least kFaultMinApproach and at least kFaultShare of the larger of the two.
// Rear-end: the follower. Side impact / cutting in: the one that moved into the other. Head-on:
// both. A wreck (speed 0) is never at fault. If neither was approaching (a slow scrape), both are.
constexpr float kFaultMinApproach = 0.5f;  // [m/s]
constexpr float kFaultShare = 0.3f;

std::pair<bool, bool> crashFault(const Vehicle& a, const Vehicle& b) {
    tr::Vec2 d = b.pos - a.pos;
    float len = d.length();
    if (len < 1e-6f) return {true, true};
    tr::Vec2 u = d / len;
    float ap = a.crashed ? 0.0f : tr::Vec2::fromAngle(a.heading, a.speed).dot(u);
    float bp = b.crashed ? 0.0f : -tr::Vec2::fromAngle(b.heading, b.speed).dot(u);
    float top = std::max(ap, bp);
    if (top < kFaultMinApproach) return {!a.crashed, !b.crashed};
    float need = std::max(kFaultMinApproach, kFaultShare * top);
    return {ap >= need, bp >= need};
}

bool contains(const std::vector<int>& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

}  // namespace

World::World(const RoadNetwork& road) : road_(road) {}

int World::clearWrecks() {
    return static_cast<int>(std::erase_if(vehicles_, [](const Vehicle& v) { return v.crashed; }));
}

void World::reset() {
    vehicles_.clear();
    events_.clear();
    passing_.clear();
    time_ = 0;
    nextId_ = 0;
}

// ---------------------------------------------------------------------------
// Vehicle management
// ---------------------------------------------------------------------------

std::optional<float> World::spawnRoom(const SpawnSpec& spec, const VehicleParams& params) const {
    if (spec.route.empty()) return std::nullopt;
    const int lane0 = spec.route.front();
    const Pose base = road_.poseAt(lane0, std::clamp(spec.s, 0.0f, road_.lane(lane0).length));
    const tr::Vec2 at = base.pos + tr::Vec2::fromAngle(base.heading).perp() * spec.offset;
    const tr::Vec2 f = tr::Vec2::fromAngle(std::isnan(spec.heading) ? base.heading : spec.heading), side = f.perp();
    const float hl = params.length * 0.5f, hw = params.width * 0.5f;
    float speed = std::clamp(spec.speed, 0.0f, params.maxSpeed);
    std::vector<std::pair<float, float>> behind;  // (gap, its speed towards me)
    for (const Vehicle& o : vehicles_) {
        const tr::Vec2 rel = o.pos - at;
        if (rel.lengthSq() > kSpawnRange * kSpawnRange) continue;
        const tr::Vec2 of = tr::Vec2::fromAngle(o.heading), os = of.perp();
        const float ohl = o.params.length * 0.5f, ohw = o.params.width * 0.5f;
        // Its half extents along my heading and sideways (it may be turned against me).
        const float ex = ohl * std::abs(of.dot(f)) + ohw * std::abs(os.dot(f));
        const float ey = ohl * std::abs(of.dot(side)) + ohw * std::abs(os.dot(side));
        const float x = rel.dot(f), y = rel.dot(side);
        if (std::abs(y) >= hw + ey + kSpawnSideGap) continue;  // beside me: not in the way
        const float gap = std::abs(x) - hl - ex;                // bumper to bumper
        if (gap < kSpawnMinGap) return std::nullopt;
        const float along = std::max(o.speed * of.dot(f), 0.0f);  // its speed in my direction
        if (x > 0) speed = std::min(speed, along + (gap - kSpawnMinGap) / kSpawnHeadway);
        else behind.push_back({gap, along});
    }
    speed = std::max(speed, 0.0f);
    for (const auto& [gap, along] : behind)  // what comes from behind must be able to stay behind me
        if (gap < kSpawnMinGap + std::max(along - speed, 0.0f) * kSpawnHeadway) return std::nullopt;
    return speed;
}

std::optional<int> World::spawnAt(const SpawnSpec& spec, const VehicleParams& params) {
    if (spec.route.empty()) throw std::invalid_argument("spawnAt: empty route");
    for (size_t k = 0; k < spec.route.size(); ++k) {
        if (spec.route[k] < 0 || spec.route[k] >= road_.laneCount())
            throw std::invalid_argument("spawnAt: unknown lane " + std::to_string(spec.route[k]));
        if (k > 0 && !contains(road_.lane(spec.route[k - 1]).next, spec.route[k]))
            throw std::invalid_argument("spawnAt: lane " + road_.lane(spec.route[k]).name + " does not follow " +
                                        road_.lane(spec.route[k - 1]).name);
    }
    const std::optional<float> room = spawnRoom(spec, params);
    if (!room) return std::nullopt;

    Vehicle v;
    v.params = params;
    v.route = spec.route;
    v.lane = spec.route.front();
    const RoadLane& L = road_.lane(v.lane);
    v.s = std::clamp(spec.s, 0.0f, L.length);
    const Pose base = road_.poseAt(v.lane, v.s);
    v.pos = base.pos + tr::Vec2::fromAngle(base.heading).perp() * spec.offset;
    v.heading = std::isnan(spec.heading) ? base.heading : wrapAngle(spec.heading);
    v.lateralOffset = spec.offset;
    v.headingError = wrapAngle(v.heading - base.heading);
    v.speed = *room;
    v.destination = road_.lane(spec.route.back()).endNode();
    if (spec.targetS >= 0) {
        v.targetLane = spec.route.back();
        v.targetS = std::min(spec.targetS, road_.lane(v.targetLane).length);
    }
    v.outsideLane = std::abs(spec.offset) > L.width * 0.5f;
    v.surfaceRule = spec.surfaceRule;
    v.sourceId = spec.sourceId;
    return add(std::move(v));
}

std::optional<int> World::spawnScripted(std::shared_ptr<const ScriptPath> path, float pathStart,
                                        const VehicleParams& params, int sourceId) {
    if (!path || path->empty()) throw std::invalid_argument("spawnScripted: empty path");
    if (time_ - pathStart > path->end()) return std::nullopt;
    Vehicle v;
    v.params = params;
    v.script = std::move(path);
    v.scriptStart = pathStart;
    v.sourceId = sourceId;
    const ScriptPath::Sample now = v.script->at(time_ - pathStart);
    v.pos = now.pos;
    v.heading = now.heading;
    v.speed = now.speed;
    // Not on top of a driven vehicle, nor about to run into one: a recording can't react, so one that
    // appears inside or right in front of another vehicle would "crash" it.
    const tr::Vec2 myVel = tr::Vec2::fromAngle(v.heading, v.speed);
    for (const Vehicle& o : vehicles_) {
        if (o.scripted()) continue;  // recordings pass through each other
        const tr::Vec2 oVel = tr::Vec2::fromAngle(o.heading, o.speed);
        const float reach = (o.params.length + params.length) * 0.5f + kSpawnSideGap + (myVel - oVel).length() * kRecordingLookahead;
        if (tr::distanceSq(o.pos, v.pos) > reach * reach) continue;
        for (float t = 0.0f; t <= kRecordingLookahead + 1e-4f; t += 0.1f) {  // fine steps: fast crossings
            Obb mine = makeObb(v), theirs = makeObb(o);
            mine.centre += myVel * t;
            theirs.centre += oVel * t;
            mine.halfLen += kSpawnSideGap;
            mine.halfWid += kSpawnSideGap;
            if (overlap(mine, theirs)) return std::nullopt;
        }
    }
    placeOnNetwork(v);
    return add(std::move(v));
}

int World::add(Vehicle v) {
    v.id = nextId_++;
    v.spawnTime = time_;
    for (int k = 0; k < Vehicle::kTrailSize; ++k) {  // as if it had driven in straight at its initial speed
        size_t j = static_cast<size_t>((Vehicle::kTrailSize - k) % Vehicle::kTrailSize);
        float ago = Vehicle::kTrailInterval * static_cast<float>(k);
        v.trail[j] = v.pos - tr::Vec2::fromAngle(v.heading, v.speed * ago);
        v.trailTime[j] = time_ - ago;
    }
    v.trailHead = 0;
    vehicles_.push_back(std::move(v));
    return vehicles_.back().id;
}

void World::placeOnNetwork(Vehicle& v) const {
    if (!road_.onSurface(v.pos)) {
        v.lane = -1;
        v.s = v.lateralOffset = v.headingError = 0;
        return;
    }
    const RoadNetwork::Placement pl = road_.locate(v.pos, v.heading);
    v.lane = pl.lane;
    v.s = pl.at.s;
    v.lateralOffset = pl.at.offset;
    v.headingError = wrapAngle(v.heading - pl.at.heading);
}

bool World::remove(int id) {
    auto it = std::find_if(vehicles_.begin(), vehicles_.end(), [&](const Vehicle& v) { return v.id == id; });
    if (it == vehicles_.end()) return false;
    vehicles_.erase(it);
    return true;
}

const Vehicle* World::find(int id) const {
    for (const Vehicle& v : vehicles_)
        if (v.id == id) return &v;
    return nullptr;
}

Vehicle* World::findMut(int id) {
    return const_cast<Vehicle*>(std::as_const(*this).find(id));
}

bool World::setCommand(int id, const VehicleCommand& cmd) {
    Vehicle* v = findMut(id);
    if (!v) return false;
    if (v->crashed || v->scripted()) return true;  // a wreck, or a recording: nothing to drive
    v->command = cmd;
    if (cmd.nextLane < 0 || cmd.nextLane == v->plannedNextLane()) return true;
    if (v->targetLane >= 0 && v->routeIdx + 1 >= v->route.size()) return true;  // it leaves on this lane
    if (!contains(road_.lane(v->lane).next, cmd.nextLane) || !road_.fits(cmd.nextLane, v->params.width)) return false;
    replan(*v, cmd.nextLane);
    return true;
}

// Route = current lane, then `nextLane`, then the shortest path to the target lane (or the destination).
// If that is unreachable from there, head for the nearest exit instead.
void World::replan(Vehicle& v, int nextLane) {
    std::vector<int> tail;
    if (v.targetLane >= 0) {
        tail = road_.lanePath(nextLane, v.targetLane);
        if (tail.empty()) v.targetLane = -1;  // it can't get there any more: it leaves at an exit instead
    }
    if (tail.empty()) tail = road_.route(nextLane, v.destination, v.params.width);
    if (tail.empty()) tail = road_.route(nextLane, -1, v.params.width);
    if (tail.empty()) tail = {nextLane};
    v.route.assign(1, v.lane);
    v.route.insert(v.route.end(), tail.begin(), tail.end());
    v.routeIdx = 0;
}

// Onto `lane` (beside the current one, same direction). The target stays: reached from here directly, else
// a lane beside the target at the same place; with neither, the destination / nearest exit as replan does.
void World::changeLane(Vehicle& v, int lane) {
    std::vector<int> tail;
    if (v.targetLane >= 0) {
        tail = road_.lanePath(lane, v.targetLane);
        if (tail.empty()) {
            const tr::Vec2 target = road_.poseAt(v.targetLane, v.targetS).pos;
            for (const LaneNeighbor& n : road_.lane(v.targetLane).neighbors) {
                if (!n.sameDirection || !n.covers(v.targetS)) continue;
                tail = road_.lanePath(lane, n.lane);
                if (tail.empty()) continue;
                v.targetLane = n.lane;
                v.targetS = road_.project(n.lane, target).s;
                break;
            }
        }
        if (tail.empty()) v.targetLane = -1;
        else v.destination = road_.lane(tail.back()).endNode();
    }
    if (tail.empty()) tail = road_.route(lane, v.destination, v.params.width);
    if (tail.empty()) tail = road_.route(lane, -1, v.params.width);
    if (tail.empty()) tail = {lane};
    v.route = std::move(tail);
    v.routeIdx = 0;
    v.lane = lane;
    v.outsideLane = false;
}

// ---------------------------------------------------------------------------
// Physics
// ---------------------------------------------------------------------------

std::optional<float> World::distanceTo(const Vehicle& o, int lane, float s) const {
    if (o.lane == lane) return s - o.s;
    if (o.plannedNextLane() == lane) return road_.lane(o.lane).length - o.s + s;
    return std::nullopt;
}

bool World::followRoute(Vehicle& v) {
    // Hand over to the next route lane once past the end of the current one.
    while (v.routeIdx + 1 < v.route.size() && road_.overshoot(v.lane, v.pos) > 0) {
        ++v.routeIdx;
        v.lane = v.route[v.routeIdx];
    }

    LanePoint lp = road_.project(v.lane, v.pos);
    // Crossed the border into the lane beside, running the same way: now on that lane.
    if (laneChanges_ && std::abs(lp.offset) > road_.lane(v.lane).width * 0.5f) {
        const LaneNeighbor* n = road_.besideAt(v.lane, lp.s, lp.offset > 0);
        if (n && n->sameDirection && road_.fits(n->lane, v.params.width)) {
            const LanePoint q = road_.project(n->lane, v.pos);
            if (std::abs(q.offset) <= road_.lane(n->lane).width * 0.5f) {
                changeLane(v, n->lane);
                lp = q;
            }
        }
    }
    v.s = lp.s;
    v.lateralOffset = lp.offset;
    v.headingError = wrapAngle(v.heading - lp.heading);

    const RoadLane& L = road_.lane(v.lane);
    bool lastLane = v.routeIdx + 1 >= v.route.size();
    if (lastLane && v.targetLane == v.lane && v.s >= v.targetS - 1e-3f) {  // reached its target
        events_.push_back({EventType::Exited, v.id, -1, L.endNode(), true, v.pos});
        return true;
    }
    if (lastLane && v.targetLane < 0 && road_.isExit(L.endNode()) && L.length - v.s <= road_.exitRadius()) {
        events_.push_back({EventType::Exited, v.id, -1, L.endNode(), L.endNode() == v.destination, v.pos});
        return true;
    }
    // Placed beside its lane: the paved surface's rule until it is in the lane.
    if (v.outsideLane && std::abs(v.lateralOffset) <= L.width * 0.5f) v.outsideLane = false;
    // Off road: centre outside the current lane AND the route lanes either side of it, so cutting
    // across the corner between two consecutive lanes still counts as on the road.
    // With lane borders open, the lane beside counts too (either direction).
    auto inside = [&](int lane) { return std::abs(road_.project(lane, v.pos).offset) <= road_.lane(lane).width * 0.5f; };
    auto besideLane = [&] {
        if (!laneChanges_) return false;
        const LaneNeighbor* n = road_.besideAt(v.lane, v.s, v.lateralOffset > 0);
        return n && inside(n->lane);
    };
    bool onRoad = offRoadOnSurface_ || v.surfaceRule || v.outsideLane
                      ? road_.onSurface(v.pos)
                      : std::abs(v.lateralOffset) <= L.width * 0.5f || (v.routeIdx > 0 && inside(v.route[v.routeIdx - 1])) ||
                            (!lastLane && inside(v.route[v.routeIdx + 1])) || besideLane();
    if (!onRoad) {
        events_.push_back({EventType::OffRoad, v.id, -1, -1, false, v.pos});
        return true;
    }
    if (lastLane && road_.overshoot(v.lane, v.pos) > 0) {  // dead end: stop
        v.speed = 0;
        v.accel = 0;
    }
    return false;
}

const std::vector<WorldEvent>& World::step(float dt) {
    events_.clear();
    if (dt <= 0) return events_;

    std::vector<int> removed;

    // Kinematic bicycle model: accel changes speed, steering rotates the heading.
    for (Vehicle& v : vehicles_) {
        if (v.scripted()) {  // a recording: where it was at the new time, until its path ends
            const float pathTime = time_ + dt - v.scriptStart;
            if (pathTime > v.script->end() + 1e-4f) {
                events_.push_back({EventType::Exited, v.id, -1, -1, true, v.pos});
                removed.push_back(v.id);
                continue;
            }
            const ScriptPath::Sample next = v.script->at(pathTime);
            v.odometer += tr::distance(v.pos, next.pos);
            v.accel = (next.speed - v.speed) / dt;
            v.pos = next.pos;
            v.heading = next.heading;
            v.speed = next.speed;
            v.steer = 0;
            placeOnNetwork(v);
            continue;
        }
        if (v.crashed) {  // a wreck held on the road: does not move
            v.speed = v.accel = 0;
            continue;
        }
        const VehicleParams& p = v.params;
        float a = std::clamp(v.command.accel, -p.maxDecel, p.maxAccel);
        float steer = std::clamp(v.command.steer, -p.maxSteer, p.maxSteer);
        float vNew = std::clamp(v.speed + a * dt, 0.0f, p.maxSpeed);
        float ds = 0.5f * (v.speed + vNew) * dt;  // exact for constant accel, stops at v = 0
        float dHeading = ds / p.wheelbase * std::tan(steer);
        v.pos += tr::Vec2::fromAngle(v.heading + 0.5f * dHeading, ds);
        v.heading = wrapAngle(v.heading + dHeading);
        v.accel = (vNew - v.speed) / dt;
        v.speed = vNew;
        v.steer = steer;
        v.odometer += ds;
        if (followRoute(v)) removed.push_back(v.id);
    }

    // Collisions (O(n²) is fine for a few dozen cars).
    std::vector<int> crashed;
    std::set<std::pair<int, int>> passing;  // recording / driven pairs still passing through each other
    for (size_t i = 0; i < vehicles_.size(); ++i) {
        const Vehicle& a = vehicles_[i];
        if (contains(removed, a.id)) continue;
        Obb oa = makeObb(a);
        for (size_t j = i + 1; j < vehicles_.size(); ++j) {
            const Vehicle& b = vehicles_[j];
            if (contains(removed, b.id)) continue;
            if (tr::distanceSq(a.pos, b.pos) > (a.params.length + b.params.length) * (a.params.length + b.params.length))
                continue;
            if (a.crashed && b.crashed) continue;  // two wrecks: nothing new
            if (a.scripted() && b.scripted()) continue;  // two recordings: they did what they did
            if (!overlap(oa, makeObb(b))) continue;
            // Every vehicle that was still driving crashes now (running into a wreck counts too).
            tr::Vec2 where = tr::lerp(a.pos, b.pos, 0.5f);
            auto [faultA, faultB] = crashFault(a, b);
            // A recording does not react and never crashes: the driven one crashes only if it drove into
            // the recording; if the recording drove into it, they pass through each other (to the end).
            if (a.scripted() || b.scripted()) {
                const std::pair<int, int> key{std::min(a.id, b.id), std::max(a.id, b.id)};
                const bool drivenAtFault = a.scripted() ? faultB : faultA;
                if (passing_.count(key) || !drivenAtFault) {
                    passing.insert(key);
                    continue;
                }
                if (a.scripted()) faultA = false;
                if (b.scripted()) faultB = false;
            }
            auto record = [&](const Vehicle& v, const Vehicle& other, bool fault) {
                if (v.crashed || v.scripted()) return;
                if (contains(crashed, v.id)) {  // several collisions in one step: at fault in any of them
                    for (WorldEvent& e : events_)
                        if (e.type == EventType::Crashed && e.vehicle == v.id) e.atFault = e.atFault || fault;
                    return;
                }
                WorldEvent e{EventType::Crashed, v.id, other.id, -1, false, where};
                e.atFault = fault;
                events_.push_back(e);
                crashed.push_back(v.id);
            };
            record(a, b, faultA);
            record(b, a, faultB);
        }
    }
    passing_ = std::move(passing);
    time_ += dt;
    for (Vehicle& v : vehicles_)  // position trail
        if (time_ - v.trailTime[static_cast<size_t>(v.trailHead)] >= Vehicle::kTrailInterval - 1e-4f) {
            v.trailHead = (v.trailHead + 1) % Vehicle::kTrailSize;
            v.trail[static_cast<size_t>(v.trailHead)] = v.pos;
            v.trailTime[static_cast<size_t>(v.trailHead)] = time_;
        }
    if (crashHold_ > 0) {
        for (Vehicle& v : vehicles_)
            if (contains(crashed, v.id)) {
                v.crashed = true;
                v.crashTime = time_;
                v.speed = v.accel = v.steer = 0;
                v.command = {};
            }
        // Wrecks that have been there long enough are cleared away.
        for (const Vehicle& v : vehicles_)
            if (v.crashed && time_ - v.crashTime >= crashHold_ - 1e-4f) removed.push_back(v.id);
    } else {
        removed.insert(removed.end(), crashed.begin(), crashed.end());
        for (const Vehicle& v : vehicles_)  // wrecks from while they were held (hold turned off since)
            if (v.crashed) removed.push_back(v.id);
    }

    std::erase_if(vehicles_, [&](const Vehicle& v) { return contains(removed, v.id); });
    return events_;
}

// ---------------------------------------------------------------------------
// Perception
// ---------------------------------------------------------------------------

float World::remainingRoute(const Vehicle& v) const {
    float left = -v.s;
    for (size_t k = v.routeIdx; k < v.route.size(); ++k) left += road_.lane(v.route[k]).length;
    if (v.targetLane >= 0 && !v.route.empty() && v.route.back() == v.targetLane)
        left -= road_.lane(v.targetLane).length - v.targetS;
    return left;
}

Perception World::perceive(int id, const PerceptionConfig& cfg) const {
    const Vehicle* vp = find(id);
    if (!vp) throw std::out_of_range("World::perceive: unknown vehicle " + std::to_string(id));
    if (vp->scripted()) throw std::invalid_argument("World::perceive: vehicle " + std::to_string(id) + " is scripted");
    const Vehicle& v = *vp;
    const RoadLane& cur = road_.lane(v.lane);

    Perception p;
    p.id = v.id;
    p.time = time_;
    p.lane = v.lane;
    p.s = v.s;
    p.speed = v.speed;
    p.accel = v.accel;
    p.pos = v.pos;
    p.heading = v.heading;
    p.params = v.params;
    p.laneWidth = cur.width;
    p.laneLength = cur.length;
    p.distToLaneEnd = cur.length - v.s;
    p.steer = v.steer;
    p.lateralOffset = v.lateralOffset;
    p.headingError = v.headingError;
    p.distToLeftEdge = cur.width * 0.5f - v.lateralOffset;
    p.distToRightEdge = cur.width * 0.5f + v.lateralOffset;
    // The lanes beside mine, and who is on them ahead of / behind me
    for (int side = 0; side < 2; ++side) {
        const LaneNeighbor* n = road_.besideAt(v.lane, v.s, side == 0);
        if (!n) continue;
        LaneSideInfo& info = side == 0 ? p.laneLeft : p.laneRight;
        const RoadLane& N = road_.lane(n->lane);
        const LanePoint q = road_.project(n->lane, v.pos);
        info.lane = n->lane;
        info.sameDirection = n->sameDirection;
        info.centreOffset = n->sameDirection ? -q.offset : q.offset;
        info.width = N.width;
        const tr::Vec2 dir = tr::Vec2::fromAngle(v.heading);
        for (const Vehicle& o : vehicles_) {
            if (o.id == v.id || tr::distance(o.pos, v.pos) > cfg.lookahead + o.params.length) continue;
            const LanePoint oq = road_.project(n->lane, o.pos);
            if (std::abs(oq.offset) > 0.5f * (N.width + o.params.width) || road_.overshoot(n->lane, o.pos) > 0) continue;
            const float d = (o.pos - v.pos).dot(dir);
            const float gap = std::abs(d) - 0.5f * (v.params.length + o.params.length);
            const float along = o.speed * std::cos(o.heading - v.heading);
            if (d >= 0 && gap < info.clearAhead) { info.clearAhead = std::max(gap, 0.0f); info.aheadSpeed = along; }
            if (d < 0 && gap < info.clearBehind) { info.clearBehind = std::max(gap, 0.0f); info.behindSpeed = along; }
        }
    }
    {
        const tr::Vec2 left = tr::Vec2::fromAngle(v.heading).perp();
        p.roadLeft = road_.onRoadDistance(v.pos, left, cfg.roadBorderRange);
        p.roadRight = road_.onRoadDistance(v.pos, left * -1.0f, cfg.roadBorderRange);
    }
    p.pastPositions.clear();
    for (float sec : kPastSeconds) p.pastPositions.push_back((v.pastPosition(time_, sec) - v.pos).rotated(-v.heading));

    // Route
    p.destination = v.destination;
    p.plannedNextLane = v.plannedNextLane();
    for (int n : cur.next)
        if (road_.fits(n, v.params.width)) p.nextLaneOptions.push_back(n);
    p.distToRouteEnd = remainingRoute(v);
    int lastNode = road_.lane(v.route.back()).endNode();
    // A vehicle with a target leaves the road there: for it, that is the end of its route.
    p.routeEndsAtExit = v.targetLane >= 0 || road_.isExit(lastNode);
    p.routeReachesDestination = v.targetLane >= 0 || lastNode == v.destination;

    // Path lanes within lookahead; offset = path distance from me to the lane's start.
    struct PathLane { int lane; float offset; };
    std::vector<PathLane> path;
    float off = -v.s;
    for (size_t k = v.routeIdx; k < v.route.size() && off < cfg.lookahead; ++k) {
        path.push_back({v.route[k], off});
        off += road_.lane(v.route[k]).length;
    }

    // Centre line ahead, in the ego frame (clamped at the end of the route).
    {
        size_t k = v.routeIdx;
        float sOnLane = v.s;
        for (int i = 1; i <= cfg.previewCount; ++i) {
            sOnLane += cfg.previewStep;
            while (sOnLane > road_.lane(v.route[k]).length && k + 1 < v.route.size()) {
                sOnLane -= road_.lane(v.route[k]).length;
                ++k;
            }
            tr::Vec2 q = road_.poseAt(v.route[k], sOnLane).pos;
            p.pathPreview.push_back((q - v.pos).rotated(-v.heading));
            p.pathPreviewWidth.push_back(road_.lane(v.route[k]).width);
        }
    }

    // Leader: closest vehicle ahead on the path (or just past a diverge on a sibling lane).
    for (const PathLane& pl : path) {
        const RoadLane& L = road_.lane(pl.lane);
        for (const Vehicle& o : vehicles_) {
            if (o.id == v.id) continue;
            bool onPath = o.lane == pl.lane;
            bool justDiverged = o.s < kDivergeZone && contains(L.siblings, o.lane);
            if (!onPath && !justDiverged) continue;
            float d = pl.offset + o.s;
            if (d <= 0 || d > cfg.lookahead) continue;
            float gap = d - (v.params.length + o.params.length) * 0.5f;
            if (gap < p.leader.gap) {
                p.leader.id = o.id;
                p.leader.gap = gap;
                p.leader.speed = o.speed;
                p.leader.type = o.params.type;
            }
        }
    }
    const tr::Vec2 myVel = tr::Vec2::fromAngle(v.heading, v.speed);
    if (const Vehicle* l = p.leader.id >= 0 ? find(p.leader.id) : nullptr) {
        p.leader.relPos = (l->pos - v.pos).rotated(-v.heading);
        p.leader.relVel = (tr::Vec2::fromAngle(l->heading, l->speed) - myVel).rotated(-v.heading);
        p.leader.relHeading = wrapAngle(l->heading - v.heading);
        p.leader.width = l->params.width;
    }

    // Conflicts: vehicles heading for a merge/crossing point that lies on my path.
    for (const PathLane& pl : path) {
        const RoadLane& L = road_.lane(pl.lane);
        for (const Conflict& c : L.conflicts) {
            const RoadLane& other = road_.lane(c.otherLane);
            float d = pl.offset + c.s;
            float clear = v.params.length * 0.5f + other.width * 0.5f;
            if (d < -clear || d > cfg.lookahead) continue;
            for (const Vehicle& o : vehicles_) {
                if (o.id == v.id) continue;
                auto od = distanceTo(o, c.otherLane, c.otherS);
                float oclear = o.params.length * 0.5f + L.width * 0.5f;
                if (!od || *od < -oclear || *od > cfg.lookahead) continue;
                p.conflicts.push_back({c.kind, c.point, d, clear, o.id, c.otherLane, *od, oclear, o.speed, o.params.type});
            }
        }
    }
    std::sort(p.conflicts.begin(), p.conflicts.end(),
              [](const ConflictInfo& a, const ConflictInfo& b) { return a.distance < b.distance; });

    // Perception area, in my frame: a vehicle is tracked when its centre or any corner of its body is
    // inside. With sideReach > 0: the box beside me plus the fan ahead of it (see PerceptionConfig);
    // else the cone within coneRange of my centre and coneHalfAngle of my heading.
    {
        const float range = cfg.coneRange;
        const float halfAngle = cfg.coneHalfAngleDeg * tr::kPi / 180.0f;
        const float front = v.params.length * 0.5f, rear = -(front + cfg.rearReach), side = cfg.sideReach;
        const float widen = std::tan(std::min(halfAngle, 1.55f));
        auto inCone = [&](tr::Vec2 q) {
            float d2 = q.lengthSq();
            if (side > 0) {
                if (q.x >= rear && q.x <= front && std::abs(q.y) <= side) return true;  // beside me
                return q.x >= front && d2 <= range * range && std::abs(q.y) <= side + (q.x - front) * widen;
            }
            if (d2 > range * range) return false;
            return halfAngle >= tr::kPi || d2 < 1e-6f || std::abs(std::atan2(q.y, q.x)) <= halfAngle;
        };
        // Half size of a rectangle along a unit direction u (forward f, half length hl, half width hw).
        auto extent = [](tr::Vec2 u, tr::Vec2 f, float hl, float hw) {
            return hl * std::abs(f.dot(u)) + hw * std::abs(f.perp().dot(u));
        };
        const float myHl = v.params.length * 0.5f, myHw = v.params.width * 0.5f;
        for (const Vehicle& o : vehicles_) {
            if (o.id == v.id) continue;
            tr::Vec2 pos = (o.pos - v.pos).rotated(-v.heading);
            float relHeading = wrapAngle(o.heading - v.heading);
            tr::Vec2 f = tr::Vec2::fromAngle(relHeading), s = f.perp();
            float hl = o.params.length * 0.5f, hw = o.params.width * 0.5f;
            bool seen = inCone(pos) || inCone(pos + f * hl + s * hw) || inCone(pos + f * hl - s * hw) ||
                        inCone(pos - f * hl + s * hw) || inCone(pos - f * hl - s * hw);
            if (!seen) continue;
            tr::Vec2 vel = (tr::Vec2::fromAngle(o.heading, o.speed) - myVel).rotated(-v.heading);
            float dist = pos.length();
            tr::Vec2 u = dist > 1e-6f ? pos / dist : tr::Vec2{1, 0};
            float gap = dist - extent(u, {1, 0}, myHl, myHw) - extent(u, f, hl, hw);
            p.tracked.push_back({o.id, o.params.type, o.params.length, o.params.width, pos, vel, relHeading, dist,
                                 std::atan2(pos.y, pos.x), dist > 1e-6f ? -pos.dot(vel) / dist : 0.0f, gap});
        }
        std::sort(p.tracked.begin(), p.tracked.end(),
                  [](const TrackedVehicle& a, const TrackedVehicle& b) { return a.distance < b.distance; });
    }

    // Neighbours in my route's coordinates: each projected onto the centre line of my whole route.
    {
        struct Seg { tr::Vec2 a, dir; float len, s0, halfWidth; };
        std::vector<Seg> segs;
        float station = 0, myStation = 0;
        for (size_t k = 0; k < v.route.size(); ++k) {
            const RoadLane& L = road_.lane(v.route[k]);
            if (k == v.routeIdx) myStation = station + v.s;
            for (size_t i = 0; i + 1 < L.centre.size(); ++i) {
                tr::Vec2 d = L.centre[i + 1] - L.centre[i];
                float len = d.length();
                if (len > tr::kEpsilon) segs.push_back({L.centre[i], d / len, len, station + L.cumLen[i], L.width * 0.5f});
            }
            station += L.length;
        }

        float rr = cfg.routeNeighborRadius * cfg.routeNeighborRadius;
        std::vector<std::pair<float, RouteNeighbor>> found;
        for (const Vehicle& o : vehicles_) {
            if (o.id == v.id) continue;
            float dist2 = tr::distanceSq(o.pos, v.pos);
            if (dist2 > rr || segs.empty()) continue;
            float bestDist = std::numeric_limits<float>::infinity(), s = 0, off = 0, halfWidth = 0;
            tr::Vec2 dir;
            for (size_t i = 0; i < segs.size(); ++i) {
                const Seg& g = segs[i];
                tr::Vec2 rel = o.pos - g.a;
                float t = rel.dot(g.dir);
                float tc = std::clamp(t, 0.0f, g.len);
                // Beyond the ends of the route, extrapolate along the end segment.
                if ((i == 0 && t < 0) || (i + 1 == segs.size() && t > g.len)) tc = t;
                float dist = tr::distance(o.pos, g.a + g.dir * tc);
                if (dist < bestDist) {
                    bestDist = dist;
                    s = g.s0 + tc;
                    off = g.dir.cross(rel);
                    dir = g.dir;
                    halfWidth = g.halfWidth;
                }
            }
            float reach = halfWidth + cfg.routeCorridor;
            RouteNeighbor rn{o.id, o.params.type, o.params.length, o.params.width,
                             std::abs(off) <= reach && bestDist <= reach + 0.5f, s - myStation, off, dir, o.pos,
                             tr::Vec2::fromAngle(o.heading), tr::Vec2::fromAngle(o.heading, o.speed)};
            found.push_back({dist2, rn});
        }
        std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (auto& f : found) p.routeNeighbors.push_back(f.second);
    }

    // Free-space rays (RayInfo). Ray-box intersections in each other vehicle's frame (slab test),
    // the predicted one with the relative motion as the ray's direction, so its parameter is time.
    {
        const float R = cfg.rayRange, H = cfg.rayHorizon;
        p.rayRange = R;
        p.rayHorizon = H;
        const float myHl = v.params.length * 0.5f, myHw = v.params.width * 0.5f;
        const float V = std::max(v.speed, cfg.rayMinSpeed);
        // Smallest t in [0, tMax] where origin + dir * t is inside the box (axes f, f.perp(), half
        // extents ex, ey around c); infinity if never.
        auto entry = [](tr::Vec2 origin, tr::Vec2 dir, tr::Vec2 c, tr::Vec2 f, float ex, float ey, float tMax) {
            tr::Vec2 s = f.perp(), rel = origin - c;
            float lo = 0, hi = tMax;
            const float o[2] = {rel.dot(f), rel.dot(s)}, d[2] = {dir.dot(f), dir.dot(s)}, e[2] = {ex, ey};
            for (int k = 0; k < 2; ++k) {
                if (std::abs(d[k]) < 1e-9f) {
                    if (std::abs(o[k]) > e[k]) return std::numeric_limits<float>::infinity();
                    continue;
                }
                float t1 = (-e[k] - o[k]) / d[k], t2 = (e[k] - o[k]) / d[k];
                if (t1 > t2) std::swap(t1, t2);
                lo = std::max(lo, t1);
                hi = std::min(hi, t2);
                if (lo > hi) return std::numeric_limits<float>::infinity();
            }
            return lo;
        };
        const float reach2 = cfg.routeNeighborRadius * cfg.routeNeighborRadius;
        std::vector<const Vehicle*> others;
        for (const Vehicle& o : vehicles_)
            if (o.id != v.id && tr::distanceSq(o.pos, v.pos) <= reach2) others.push_back(&o);
        for (int k = 0; k < kRayCount; ++k) {
            RayInfo& ray = p.rays[static_cast<size_t>(k)];
            ray.angle = (-kRayHalfFovDeg + 2.0f * kRayHalfFovDeg * static_cast<float>(k) / (kRayCount - 1)) * tr::kPi / 180.0f;
            const tr::Vec2 dir = tr::Vec2::fromAngle(v.heading + ray.angle);
            ray.road = road_.onRoadDistance(v.pos, dir, R);
            ray.body = R;
            ray.ttc = H;
            // my front in this direction, as a point (bodies are widened by my half width)
            const float ext = myHl * std::abs(std::cos(ray.angle)) + myHw * std::abs(std::sin(ray.angle)) - myHw;
            const tr::Vec2 front = v.pos + dir * std::max(ext, 0.0f);
            int bodyId = -1, ttcId = -1;
            for (const Vehicle* o : others) {
                const tr::Vec2 f = tr::Vec2::fromAngle(o->heading);
                const float ex = o->params.length * 0.5f + myHw, ey = o->params.width * 0.5f + myHw;
                float b = entry(v.pos, dir, o->pos, f, ex, ey, R);
                if (b < ray.body) { ray.body = b; bodyId = o->id; }
                const tr::Vec2 oVel = o->crashed ? tr::Vec2{0, 0} : tr::Vec2::fromAngle(o->heading, o->speed);
                float t = entry(front, dir * V - oVel, o->pos, f, ex, ey, H);
                if (t < ray.ttc) { ray.ttc = t; ttcId = o->id; }
            }
            for (int id : {bodyId, ttcId})
                if (id >= 0 && !contains(p.rayVehicles, id)) p.rayVehicles.push_back(id);
        }
    }

    return p;
}
