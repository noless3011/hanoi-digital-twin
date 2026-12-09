#pragma once
// RoadNetwork: precomputed, immutable geometry/topology built once from a Graph.
// Everything is in the top-down (x, z) plane of the Unity scene.

#include <array>
#include <limits>
#include <string>
#include <vector>

#include "common.hpp"
#include "env/network.hpp"

enum class ConflictKind {
    Merge,     // both lanes end at the same node
    Crossing,  // centre lines cross, or pass close enough for cars to touch
};

// A point where this lane's path conflicts with another lane's path.
struct Conflict {
    ConflictKind kind;
    float s;          // distance along this lane [m]
    int otherLane;
    float otherS;     // distance along the other lane [m]
    tr::Vec2 point;
};

// A lane directly beside another one, sharing its border (its area starts where this lane's ends, within
// kNeighborGap), over the stretch [s0, s1] of this lane. A vehicle may cross that border: into a lane running
// the same way it changes lane, into one running the other way it is on the road there (overtaking on the
// opposite side) but keeps its own lane (World::followRoute).
struct LaneNeighbor {
    int lane = -1;
    bool left = false;           // on this lane's left (+ offset side)
    bool sameDirection = true;   // runs the same way (else the opposite way)
    float s0 = 0, s1 = 0;        // where along this lane it lies beside [m]
    bool covers(float s) const { return s >= s0 && s <= s1; }
};

struct RoadLane {
    std::string name;
    float width = 0;
    float length = 0;                 // arc length of the centre line [m]
    std::vector<int> nodes;           // graph nodes, in driving direction
    std::vector<tr::Vec2> centre;     // centre line points (x, z)
    std::vector<float> cumLen;        // cumLen[i] = arc length at centre[i]
    std::vector<tr::Vec2> leftEdge;   // road edges from street.json, one point per node
    std::vector<tr::Vec2> rightEdge;
    std::vector<int> next;            // lanes that start where this one ends
    std::vector<int> prev;            // lanes that end where this one starts
    std::vector<int> siblings;        // other lanes starting at the same node (diverge)
    std::vector<Conflict> conflicts;  // sorted by s
    std::vector<LaneNeighbor> neighbors;  // lanes beside it (see LaneNeighbor)

    int startNode() const { return nodes.front(); }
    int endNode() const { return nodes.back(); }
};

struct Pose {
    tr::Vec2 pos;
    float heading = 0;  // atan2(dz, dx)
};

// A point expressed relative to a lane's centre line.
struct LanePoint {
    float s = 0;        // arc length of the closest centre-line point
    float offset = 0;   // signed distance from the centre line, + = left
    float heading = 0;  // lane direction at s
};

class RoadNetwork {
public:
    explicit RoadNetwork(const Graph& g);

    const std::vector<RoadLane>& lanes() const { return lanes_; }
    const RoadLane& lane(int i) const { return lanes_[static_cast<size_t>(i)]; }
    int laneCount() const { return static_cast<int>(lanes_.size()); }

    const std::vector<tr::Vec2>& nodes() const { return nodes_; }
    const std::vector<int>& spawns() const { return spawns_; }
    const std::vector<int>& exits() const { return exits_; }
    float exitRadius() const { return exitRadius_; }
    bool isExit(int node) const;

    // Position/heading on the centre line of `lane` at distance `s` (clamped to the lane).
    Pose poseAt(int lane, float s) const;
    // Closest point on the lane's centre line to p.
    LanePoint project(int lane, tr::Vec2 p) const;
    // How far p lies beyond the lane's end, along its final direction (<= 0: not past the end).
    float overshoot(int lane, tr::Vec2 p) const;

    // The paved surface: every lane's area between its road edges, one quad per centre-line segment
    // (what the viewer draws grey).
    using Quad = std::array<tr::Vec2, 4>;
    const std::vector<Quad>& surface() const { return surface_; }
    // How far a ray from `origin` along the unit direction `dir` stays on the paved surface before it
    // reaches the road border (gaps up to 5 cm between pieces are bridged). 0 if `origin` is off the
    // road; at most `maxDist`.
    float onRoadDistance(tr::Vec2 origin, tr::Vec2 dir, float maxDist) const;
    // Whether p lies on the paved surface (inside some lane's area, or within kSurfaceSeam of one: lanes
    // drawn side by side can leave a sliver between their edges).
    bool onSurface(tr::Vec2 p) const;
    static constexpr float kSurfaceSeam = 0.15f;  // [m]

    // The lane beside `lane` at distance `s` along it, on the left or right (sharing the border); -1 if none.
    const LaneNeighbor* besideAt(int lane, float s, bool left) const;
    static constexpr float kNeighborGap = 0.5f;          // [m] how far apart two lanes' edges may be
    static constexpr float kNeighborMaxAngle = 0.35f;    // [rad] (20 deg) how far from parallel

    // Lanes starting at `node`.
    std::vector<int> lanesFrom(int node) const;

    // Where a vehicle at p, heading `heading` [rad, NaN: unknown], most likely is on the network: the lane
    // with the lowest cost = how far p lies outside the lane's area (beyond its edges, before its start,
    // after its end) [m] + kLocateHeadingWeight x the heading mismatch [rad]. Among `candidates` (empty:
    // every lane). `at.offset` may lie outside the lane (a vehicle beside it); at.s is clamped to the lane.
    struct Placement {
        int lane = -1;
        LanePoint at;
        float cost = std::numeric_limits<float>::infinity();
    };
    static constexpr float kLocateHeadingWeight = 4.0f;  // [m per rad]: 90 degrees off weighs like 6.3 m
    Placement locate(tr::Vec2 p, float heading, const std::vector<int>& candidates = {}) const;
    // Shortest (by length) lane sequence from lane `from` to lane `to`, both included (any width);
    // empty if `to` cannot be reached.
    std::vector<int> lanePath(int from, int to) const;

    // A vehicle may only use lanes at least as wide as itself.
    bool fits(int lane, float vehicleWidth) const { return lane >= 0 && lane < laneCount() && this->lane(lane).width >= vehicleWidth; }

    // Shortest (by length) lane sequence starting with `fromLane` and ending with a lane whose
    // end node is `targetNode` (targetNode < 0: any exit), using only lanes at least
    // `vehicleWidth` wide. Empty if unreachable.
    std::vector<int> route(int fromLane, int targetNode, float vehicleWidth = 0) const;
    // Same, starting from any lane that begins at `startNode`.
    std::vector<int> routeFromNode(int startNode, int targetNode, float vehicleWidth = 0) const;
    // Exit nodes reachable from `startNode` for a vehicle of this width.
    std::vector<int> reachableExits(int startNode, float vehicleWidth = 0) const;

private:
    bool insideSurface(tr::Vec2 p) const;
    void buildTopology();
    void buildConflicts();
    void buildNeighbors();
    std::vector<int> shortestRoute(const std::vector<int>& starts, int targetNode, float vehicleWidth) const;

    std::vector<tr::Vec2> nodes_;
    std::vector<RoadLane> lanes_;
    std::vector<Quad> surface_;
    std::vector<std::pair<tr::Vec2, float>> surfaceBounds_;  // per quad: centre, radius
    std::vector<int> spawns_;
    std::vector<int> exits_;
    float exitRadius_ = 0;
};
