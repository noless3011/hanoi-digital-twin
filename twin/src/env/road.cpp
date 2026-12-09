#include "env/road.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>

namespace {

// Two lanes conflict wherever their centre lines come closer than this: two cars on them
// could touch (a car's half width + half length is ~3.2 m).
constexpr float kProximity = 3.5f;
// Sampling step along lanes when searching for conflicts.
constexpr float kSampleStep = 0.25f;

}  // namespace

RoadNetwork::RoadNetwork(const Graph& g)
    : spawns_(g.spawns), exits_(g.exits), exitRadius_(g.exitRadius) {
    nodes_.reserve(g.nodes.size());
    for (const tr::Vec3& n : g.nodes) nodes_.push_back(n.xz());

    for (const Lane& l : g.lanes) {
        if (l.nodes.size() < 2) throw std::runtime_error("RoadNetwork: lane \"" + l.name + "\" has < 2 nodes");
        RoadLane r;
        r.name = l.name;
        r.width = l.width;
        r.nodes = l.nodes;
        float acc = 0;
        for (int n : l.nodes) {
            tr::Vec2 p = nodes_.at(static_cast<size_t>(n));
            if (!r.centre.empty()) acc += tr::distance(r.centre.back(), p);
            r.centre.push_back(p);
            r.cumLen.push_back(acc);
        }
        if (acc <= tr::kEpsilon) throw std::runtime_error("RoadNetwork: lane \"" + l.name + "\" has zero length");
        r.length = acc;
        for (const tr::Vec3& p : l.left) r.leftEdge.push_back(p.xz());
        for (const tr::Vec3& p : l.right) r.rightEdge.push_back(p.xz());
        lanes_.push_back(std::move(r));
    }

    buildTopology();
    buildConflicts();
    buildNeighbors();

    // Paved surface: per centre-line segment, the quad between the road edges (from street.json; a
    // lane without edges gets centre +- width / 2).
    for (const RoadLane& r : lanes_) {
        const bool edges = r.leftEdge.size() == r.centre.size() && r.rightEdge.size() == r.centre.size();
        for (size_t i = 0; i + 1 < r.centre.size(); ++i) {
            Quad q;
            if (edges) {
                q = {r.leftEdge[i], r.leftEdge[i + 1], r.rightEdge[i + 1], r.rightEdge[i]};
            } else {
                tr::Vec2 d = r.centre[i + 1] - r.centre[i];
                tr::Vec2 n = d.perp() * (r.width * 0.5f / std::max(d.length(), tr::kEpsilon));
                q = {r.centre[i] + n, r.centre[i + 1] + n, r.centre[i + 1] - n, r.centre[i] - n};
            }
            tr::Vec2 c = (q[0] + q[1] + q[2] + q[3]) * 0.25f;
            float rad = 0;
            for (const tr::Vec2& v : q) rad = std::max(rad, tr::distance(c, v));
            surface_.push_back(q);
            surfaceBounds_.push_back({c, rad});
        }
    }
}

float RoadNetwork::onRoadDistance(tr::Vec2 origin, tr::Vec2 dir, float maxDist) const {
    constexpr float kGap = 0.05f;
    // Where the ray (t in [-maxDist, maxDist]) is inside each quad: clip it against the quad's edges.
    std::vector<std::pair<float, float>> spans;
    for (size_t k = 0; k < surface_.size(); ++k) {
        const auto& [c, rad] = surfaceBounds_[k];
        if (tr::distance(c, origin) > maxDist + rad) continue;
        const Quad& q = surface_[k];
        float area = 0;
        for (int i = 0; i < 4; ++i) area += q[static_cast<size_t>(i)].cross(q[static_cast<size_t>((i + 1) % 4)]);
        if (std::abs(area) < 1e-6f) continue;
        float t0 = -maxDist, t1 = maxDist;
        bool empty = false;
        for (int i = 0; i < 4 && !empty; ++i) {
            tr::Vec2 a = q[static_cast<size_t>(i)], b = q[static_cast<size_t>((i + 1) % 4)];
            tr::Vec2 n = (b - a).perp() * (area > 0 ? 1.0f : -1.0f);  // points inside
            float num = n.dot(origin - a), den = n.dot(dir);
            if (std::abs(den) < 1e-9f) {
                empty = num < 0;
            } else if (den > 0) {
                t0 = std::max(t0, -num / den);
            } else {
                t1 = std::min(t1, -num / den);
            }
            empty = empty || t0 > t1;
        }
        if (!empty) spans.push_back({t0, t1});
    }
    // From the origin, follow overlapping (or nearly touching) spans as far as they go.
    std::sort(spans.begin(), spans.end());
    float reach = -1;
    for (const auto& [t0, t1] : spans)
        if (t0 <= kGap && t1 >= 0) reach = std::max(reach, t1);
    if (reach < 0) return 0;  // the origin is off the road
    for (const auto& [t0, t1] : spans)
        if (t0 <= reach + kGap && t1 > reach) reach = t1;
    return std::clamp(reach, 0.0f, maxDist);
}

bool RoadNetwork::onSurface(tr::Vec2 p) const {
    if (insideSurface(p)) return true;
    // Seams: lanes drawn side by side in Unity may leave a sliver between their edges (a few cm); a point
    // within kSurfaceSeam of a piece of road is on the road.
    for (size_t k = 0; k < surface_.size(); ++k) {
        const auto& [c, rad] = surfaceBounds_[k];
        if (tr::distance(c, p) > rad + kSurfaceSeam) continue;
        const Quad& q = surface_[k];
        for (int i = 0; i < 4; ++i) {
            tr::Vec2 a = q[static_cast<size_t>(i)], ab = q[static_cast<size_t>((i + 1) % 4)] - a;
            float len2 = ab.lengthSq();
            float t = len2 > 0 ? std::clamp((p - a).dot(ab) / len2, 0.0f, 1.0f) : 0.0f;
            if (tr::distance(a + ab * t, p) <= kSurfaceSeam) return true;
        }
    }
    return false;
}

bool RoadNetwork::insideSurface(tr::Vec2 p) const {
    for (size_t k = 0; k < surface_.size(); ++k) {
        const auto& [c, rad] = surfaceBounds_[k];
        if (tr::distance(c, p) > rad) continue;
        const Quad& q = surface_[k];
        float area = 0;
        for (int i = 0; i < 4; ++i) area += q[static_cast<size_t>(i)].cross(q[static_cast<size_t>((i + 1) % 4)]);
        if (std::abs(area) < 1e-6f) continue;
        bool inside = true;
        for (int i = 0; i < 4 && inside; ++i) {
            tr::Vec2 a = q[static_cast<size_t>(i)], b = q[static_cast<size_t>((i + 1) % 4)];
            inside = (b - a).cross(p - a) * (area > 0 ? 1.0f : -1.0f) >= -1e-4f;
        }
        if (inside) return true;
    }
    return false;
}

bool RoadNetwork::isExit(int node) const {
    return std::find(exits_.begin(), exits_.end(), node) != exits_.end();
}

void RoadNetwork::buildTopology() {
    for (int i = 0; i < laneCount(); ++i) {
        for (int j = 0; j < laneCount(); ++j) {
            if (i == j) continue;
            RoadLane& a = lanes_[static_cast<size_t>(i)];
            const RoadLane& b = lanes_[static_cast<size_t>(j)];
            if (a.endNode() == b.startNode()) {
                a.next.push_back(j);
                lanes_[static_cast<size_t>(j)].prev.push_back(i);
            }
            if (a.startNode() == b.startNode()) a.siblings.push_back(j);
        }
    }
}

void RoadNetwork::buildConflicts() {
    auto add = [&](int lane, Conflict c) { lanes_[static_cast<size_t>(lane)].conflicts.push_back(c); };

    for (int ia = 0; ia < laneCount(); ++ia) {
        for (int ib = ia + 1; ib < laneCount(); ++ib) {
            const RoadLane& A = lane(ia);
            const RoadLane& B = lane(ib);

            if (A.endNode() == B.endNode()) {
                tr::Vec2 p = nodes_[static_cast<size_t>(A.endNode())];
                add(ia, {ConflictKind::Merge, A.length, ib, B.length, p});
                add(ib, {ConflictKind::Merge, B.length, ia, A.length, p});
            }

            // Nodes both lanes pass through: closeness there is a merge / diverge / continuation,
            // which the merge conflict and leader logic already handle.
            std::vector<tr::Vec2> shared;
            for (int n : A.nodes)
                if (std::find(B.nodes.begin(), B.nodes.end(), n) != B.nodes.end())
                    shared.push_back(nodes_[static_cast<size_t>(n)]);

            // Walk along A; each contiguous stretch closer than kProximity to B is one conflict,
            // placed at the closest approach. Stretches touching a shared node are dropped.
            struct Region { float bestD, sA, sB; bool touchesShared; };
            std::vector<Region> regions;
            bool inRegion = false;
            int steps = static_cast<int>(std::ceil(A.length / kSampleStep));
            for (int k = 0; k <= steps; ++k) {
                float sA = std::min(A.length, static_cast<float>(k) * kSampleStep);
                tr::Vec2 p = poseAt(ia, sA).pos;
                LanePoint onB = project(ib, p);
                float sB = onB.s;
                float d = std::abs(onB.offset);
                if (d >= kProximity) { inRegion = false; continue; }
                if (!inRegion) regions.push_back({std::numeric_limits<float>::infinity(), 0, 0, false});
                inRegion = true;
                Region& r = regions.back();
                if (d < r.bestD) r = {d, sA, sB, r.touchesShared};
                for (tr::Vec2 n : shared)
                    if (tr::distance(n, p) < kProximity) r.touchesShared = true;
            }
            for (const Region& r : regions) {
                if (r.touchesShared) continue;
                tr::Vec2 p = tr::lerp(poseAt(ia, r.sA).pos, poseAt(ib, r.sB).pos, 0.5f);
                add(ia, {ConflictKind::Crossing, r.sA, ib, r.sB, p});
                add(ib, {ConflictKind::Crossing, r.sB, ia, r.sA, p});
            }
        }
    }

    for (RoadLane& l : lanes_)
        std::sort(l.conflicts.begin(), l.conflicts.end(),
                  [](const Conflict& a, const Conflict& b) { return a.s < b.s; });
}

void RoadNetwork::buildNeighbors() {
    constexpr float kStep = 1.0f;  // [m] sampling along each lane
    for (int ia = 0; ia < laneCount(); ++ia) {
        RoadLane& A = lanes_[static_cast<size_t>(ia)];
        for (int side = 0; side < 2; ++side) {
            const bool left = side == 0;
            // per other lane: the open stretch of A it currently lies beside
            std::vector<LaneNeighbor> open(static_cast<size_t>(laneCount()));
            auto close = [&](int ib) {
                LaneNeighbor& n = open[static_cast<size_t>(ib)];
                if (n.lane >= 0 && n.s1 - n.s0 >= kStep) A.neighbors.push_back(n);
                n.lane = -1;
            };
            const int steps = std::max(1, static_cast<int>(std::ceil(A.length / kStep)));
            for (int k = 0; k <= steps; ++k) {
                const float s = std::min(A.length, static_cast<float>(k) * kStep);
                const Pose at = poseAt(ia, s);
                const tr::Vec2 normal = tr::Vec2::fromAngle(at.heading).perp() * (left ? 1.0f : -1.0f);
                for (int ib = 0; ib < laneCount(); ++ib) {
                    if (ib == ia) continue;
                    const RoadLane& B = lane(ib);
                    // B's centre where A's border is crossed, sideways from A's centre by half both widths
                    const tr::Vec2 probe = at.pos + normal * (0.5f * A.width + 0.25f);
                    const LanePoint onB = project(ib, probe);
                    const float cos = std::cos(onB.heading - at.heading);
                    const LanePoint centre = project(ib, at.pos);
                    const float spacing = std::abs(centre.offset) - 0.5f * (A.width + B.width);
                    const bool beside = std::abs(onB.offset) <= 0.5f * B.width && overshoot(ib, probe) <= 0 &&
                                        onB.s > 0 && std::abs(cos) >= std::cos(kNeighborMaxAngle) &&
                                        std::abs(spacing) <= kNeighborGap;
                    LaneNeighbor& n = open[static_cast<size_t>(ib)];
                    if (beside) {
                        if (n.lane < 0) n = {ib, left, cos > 0, s, s};
                        n.s1 = s;
                    } else if (n.lane >= 0) {
                        close(ib);
                    }
                }
            }
            for (int ib = 0; ib < laneCount(); ++ib) close(ib);
        }
        std::sort(A.neighbors.begin(), A.neighbors.end(), [](const LaneNeighbor& a, const LaneNeighbor& b) { return a.s0 < b.s0; });
    }
}

const LaneNeighbor* RoadNetwork::besideAt(int laneIdx, float s, bool left) const {
    for (const LaneNeighbor& n : lane(laneIdx).neighbors)
        if (n.left == left && n.covers(s)) return &n;
    return nullptr;
}

Pose RoadNetwork::poseAt(int laneIdx, float s) const {
    const RoadLane& L = lane(laneIdx);
    s = std::clamp(s, 0.0f, L.length);
    auto it = std::upper_bound(L.cumLen.begin(), L.cumLen.end(), s);
    size_t i = it == L.cumLen.begin() ? 0 : static_cast<size_t>(it - L.cumLen.begin()) - 1;
    i = std::min(i, L.centre.size() - 2);
    float segLen = L.cumLen[i + 1] - L.cumLen[i];
    float t = segLen > 0 ? (s - L.cumLen[i]) / segLen : 0.0f;
    tr::Vec2 a = L.centre[i], b = L.centre[i + 1];
    return {tr::lerp(a, b, t), (b - a).angle()};
}

LanePoint RoadNetwork::project(int laneIdx, tr::Vec2 p) const {
    const RoadLane& L = lane(laneIdx);
    LanePoint best;
    float bestDist = std::numeric_limits<float>::infinity();
    for (size_t i = 0; i + 1 < L.centre.size(); ++i) {
        tr::Vec2 a = L.centre[i], ab = L.centre[i + 1] - a;
        float len2 = ab.lengthSq();
        float t = len2 > 0 ? std::clamp((p - a).dot(ab) / len2, 0.0f, 1.0f) : 0.0f;
        float d = tr::distance(a + ab * t, p);
        if (d < bestDist) {
            bestDist = d;
            float side = ab.cross(p - a);  // > 0: p is left of the lane
            best = {L.cumLen[i] + t * (L.cumLen[i + 1] - L.cumLen[i]), side >= 0 ? d : -d, ab.angle()};
        }
    }
    return best;
}

float RoadNetwork::overshoot(int laneIdx, tr::Vec2 p) const {
    const RoadLane& L = lane(laneIdx);
    size_t n = L.centre.size();
    tr::Vec2 dir = (L.centre[n - 1] - L.centre[n - 2]).normalized();
    return (p - L.centre[n - 1]).dot(dir);
}

RoadNetwork::Placement RoadNetwork::locate(tr::Vec2 p, float heading, const std::vector<int>& candidates) const {
    Placement best;
    auto consider = [&](int l) {
        if (l < 0 || l >= laneCount()) return;
        const RoadLane& L = lane(l);
        const size_t n = L.centre.size();
        if (n < 2) return;
        LanePoint lp = project(l, p);
        // Beyond an end, project() measures to the end point: split that into along and sideways.
        const tr::Vec2 d0 = (L.centre[1] - L.centre[0]).normalized(), d1 = (L.centre[n - 1] - L.centre[n - 2]).normalized();
        const float before = std::max((L.centre[0] - p).dot(d0), 0.0f);
        const float after = std::max((p - L.centre[n - 1]).dot(d1), 0.0f);
        if (before > 0) lp.offset = d0.cross(p - L.centre[0]);
        else if (after > 0) lp.offset = d1.cross(p - L.centre[n - 1]);
        float cost = std::max(std::abs(lp.offset) - L.width * 0.5f, 0.0f) + before + after;
        if (!std::isnan(heading)) {
            float dh = heading - lp.heading;
            while (dh > tr::kPi) dh -= 2 * tr::kPi;
            while (dh < -tr::kPi) dh += 2 * tr::kPi;
            cost += kLocateHeadingWeight * std::abs(dh);
        }
        if (cost < best.cost) best = {l, lp, cost};
    };
    if (candidates.empty())
        for (int l = 0; l < laneCount(); ++l) consider(l);
    else
        for (int l : candidates) consider(l);
    return best;
}

std::vector<int> RoadNetwork::lanePath(int from, int to) const {
    if (from < 0 || to < 0 || from >= laneCount() || to >= laneCount()) return {};
    if (from == to) return {from};
    const size_t n = static_cast<size_t>(laneCount());
    std::vector<float> dist(n, std::numeric_limits<float>::infinity());
    std::vector<int> prev(n, -1);
    using Item = std::pair<float, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<>> open;
    dist[static_cast<size_t>(from)] = 0;
    open.push({0.0f, from});
    while (!open.empty()) {
        auto [d, l] = open.top();
        open.pop();
        if (d > dist[static_cast<size_t>(l)]) continue;
        if (l == to) break;
        for (int next : lane(l).next) {
            float nd = d + lane(l).length;
            if (nd < dist[static_cast<size_t>(next)]) {
                dist[static_cast<size_t>(next)] = nd;
                prev[static_cast<size_t>(next)] = l;
                open.push({nd, next});
            }
        }
    }
    if (prev[static_cast<size_t>(to)] < 0) return {};
    std::vector<int> path{to};
    while (path.back() != from) path.push_back(prev[static_cast<size_t>(path.back())]);
    std::reverse(path.begin(), path.end());
    return path;
}

std::vector<int> RoadNetwork::lanesFrom(int node) const {
    std::vector<int> out;
    for (int i = 0; i < laneCount(); ++i)
        if (lane(i).startNode() == node) out.push_back(i);
    return out;
}

std::vector<int> RoadNetwork::shortestRoute(const std::vector<int>& starts, int targetNode, float vehicleWidth) const {
    const size_t n = lanes_.size();
    std::vector<float> dist(n, std::numeric_limits<float>::infinity());
    std::vector<int> parent(n, -1);
    using Item = std::pair<float, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<>> pq;
    for (int s : starts) {
        if (!fits(s, vehicleWidth)) continue;
        dist[static_cast<size_t>(s)] = lane(s).length;
        pq.push({lane(s).length, s});
    }

    int best = -1;
    while (!pq.empty()) {
        auto [d, i] = pq.top();
        pq.pop();
        if (d > dist[static_cast<size_t>(i)]) continue;
        const RoadLane& L = lane(i);
        bool target = targetNode >= 0 ? L.endNode() == targetNode : isExit(L.endNode());
        if (target) { best = i; break; }  // first target popped is the shortest
        for (int j : L.next) {
            if (!fits(j, vehicleWidth)) continue;
            float nd = d + lane(j).length;
            if (nd < dist[static_cast<size_t>(j)]) {
                dist[static_cast<size_t>(j)] = nd;
                parent[static_cast<size_t>(j)] = i;
                pq.push({nd, j});
            }
        }
    }
    if (best < 0) return {};
    std::vector<int> r;
    for (int i = best; i >= 0; i = parent[static_cast<size_t>(i)]) r.push_back(i);
    std::reverse(r.begin(), r.end());
    return r;
}

std::vector<int> RoadNetwork::route(int fromLane, int targetNode, float vehicleWidth) const {
    if (fromLane < 0 || fromLane >= laneCount()) return {};
    return shortestRoute({fromLane}, targetNode, vehicleWidth);
}

std::vector<int> RoadNetwork::routeFromNode(int startNode, int targetNode, float vehicleWidth) const {
    auto starts = lanesFrom(startNode);
    if (starts.empty()) return {};
    return shortestRoute(starts, targetNode, vehicleWidth);
}

std::vector<int> RoadNetwork::reachableExits(int startNode, float vehicleWidth) const {
    std::vector<int> out;
    for (int e : exits_)
        if (!routeFromNode(startNode, e, vehicleWidth).empty()) out.push_back(e);
    return out;
}
