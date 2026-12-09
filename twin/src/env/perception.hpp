#pragma once
// What a vehicle can observe. Produced by World::perceive(id); consumed by any controller
// (IDM, RL policy, ...). Pure data, no behaviour.
//
// "My frame" = centred on the perceiving vehicle: x forward along its heading, y to its left
// (top-down x-z plane). Positions, velocities and headings of others in my frame are relative to me.

#include <array>
#include <limits>
#include <vector>

#include "common.hpp"
#include "env/road.hpp"
#include "env/vehicle.hpp"

inline constexpr float kNoObstacle = std::numeric_limits<float>::infinity();
// Perception::pastPositions: where I was this many seconds ago.
inline constexpr std::array<float, 5> kPastSeconds{1, 2, 3, 4, 5};
// Perception::rays: this many rays, evenly from 90 deg right to 90 deg left of my heading.
inline constexpr int kRayCount = 15;
inline constexpr float kRayHalfFovDeg = 90.0f;

// Free space in one direction (from my centre, at `angle` from my heading, + = left). Every vehicle
// within routeNeighborRadius counts, wherever it is (not only lanes or the perception area).
//   road  how far the paved surface goes that way [m] (0 if I am off the road; at most rayRange)
//   body  how far until a vehicle body, as it is now [m] (rayRange if none). Bodies are widened by
//         my half width, so this is where my centre could go before touching one.
//   ttc   predicted: if I drove that way at my speed (at least rayMinSpeed) and everyone kept their
//         velocity, after how long I would touch a vehicle [s] (rayHorizon if not within it).
//         I am a point at my front in that direction, other bodies are widened by my half width.
struct RayInfo {
    float angle = 0;
    float road = 0, body = 0, ttc = 0;
};

// Nearest vehicle ahead along the planned path.
struct LeaderInfo {
    int id = -1;               // -1: nothing within lookahead
    float gap = kNoObstacle;   // bumper-to-bumper distance along my path [m]
    float speed = 0;
    VehicleType type = VehicleType::Car;
    // Where it is and how it moves, in my frame (x forward, y left)
    tr::Vec2 relPos;           // its centre [m]; relPos.y = its sideways offset from me
    tr::Vec2 relVel;           // its velocity minus mine [m/s]
    float relHeading = 0;      // its heading minus mine [rad], in (-pi, pi]
    float width = 0;           // its width [m] (how much of my way it blocks, with relPos.y)
};

// Another vehicle approaching a conflict point (merge/crossing) on my path.
// A vehicle "occupies" the conflict zone while |distance| < clearance.
struct ConflictInfo {
    ConflictKind kind;
    tr::Vec2 point;
    float distance;        // my centre -> point, along my path [m] (negative = past it)
    float clearance;       // my half length + half width of the other lane
    int otherId;
    int otherLane;
    float otherDistance;   // other centre -> point, along its path
    float otherClearance;
    float otherSpeed;
    VehicleType otherType;
};

// A vehicle inside my perception area (PerceptionConfig: the box beside me plus the fan ahead, or
// the plain cone): its centre or any corner of its body is inside.
// Everything is in my frame (centred on me, x forward, y left).
struct TrackedVehicle {
    int id;
    VehicleType type;
    float length, width;
    tr::Vec2 pos;         // its centre [m]
    tr::Vec2 vel;         // its velocity minus mine [m/s]
    float heading;        // its heading minus mine [rad], in (-pi, pi]
    float distance;       // |pos| [m]
    float bearing;        // direction of its centre, atan2(y, x) [rad] (0 = straight ahead)
    float closingSpeed;   // how fast the distance shrinks [m/s] (> 0 = getting closer)
    float gap;            // approximate distance between the two bodies [m] (<= 0: touching)
};

// A nearby vehicle seen in MY route's coordinates: projected onto the centre line of my planned
// route (all its lanes, including the ones already driven). This is the frame route-following
// driver models reason in: "how far ahead along my way, how far to the side of it".
struct RouteNeighbor {
    int id;
    VehicleType type;
    float length, width;
    bool onRoute;        // projects onto my route within its corridor (lane edge + routeCorridor)
    float ds;            // its station along my route minus mine [m] (> 0 = ahead, centre to centre)
    float offset;        // its sideways offset from my route's centre line [m], + = left
    tr::Vec2 routeDir;   // my route's direction where it projects (world, unit)
    tr::Vec2 pos;        // world position
    tr::Vec2 dir;        // world heading (unit)
    tr::Vec2 vel;        // world velocity
};

// The lane beside mine on one side, sharing the border (RoadNetwork LaneNeighbor), where I am now.
struct LaneSideInfo {
    int lane = -1;                    // -1: no lane there (the road's edge, or a gap)
    bool sameDirection = true;        // runs my way (crossing into it changes my lane) or the other way
    float centreOffset = 0;           // its centre line, sideways from me [m] (+ = left)
    float width = 0;
    // The nearest vehicles whose bodies are on it, along my heading, bumper to bumper (within lookahead):
    float clearAhead = kNoObstacle;   // [m]
    float clearBehind = kNoObstacle;  // [m]
    float aheadSpeed = 0;             // the one ahead: its speed along my heading [m/s] (< 0 = coming towards me)
    float behindSpeed = 0;
};

struct Perception {
    int id = -1;
    float time = 0;

    // Ego
    int lane = -1;
    float s = 0, speed = 0, accel = 0, steer = 0;
    tr::Vec2 pos;
    float heading = 0;
    VehicleParams params;  // includes params.type
    float laneWidth = 0, laneLength = 0, distToLaneEnd = 0;
    std::vector<tr::Vec2> pastPositions;  // where I was kPastSeconds ago, in my frame [m]

    // Position inside the lane
    float lateralOffset = 0;   // from the centre line [m], + = left
    float headingError = 0;    // tilt relative to the lane direction [rad], + = left
    float distToLeftEdge = 0;  // centre of the car to the lane edges [m] (< 0 = outside)
    float distToRightEdge = 0;
    // Sideways from my centre, square to my heading: how far the paved road goes (all lanes'
    // surface, RoadNetwork::onRoadDistance) before its border [m], capped at roadBorderRange;
    // 0 if my centre is off the road.
    float roadLeft = 0, roadRight = 0;
    // Centre line of the planned path ahead, sampled every PerceptionConfig::previewStep
    // metres from the car's current s, in the car's frame (x forward, y left).
    std::vector<tr::Vec2> pathPreview;
    std::vector<float> pathPreviewWidth;   // lane width at each pathPreview point [m]

    // Route
    int destination = -1;
    bool routeEndsAtExit = false;          // vehicle despawns at the end of its route
    bool routeReachesDestination = false;
    float distToRouteEnd = 0;              // [m]
    int plannedNextLane = -1;
    std::vector<int> nextLaneOptions;      // valid values for VehicleCommand::nextLane

    // The lanes beside mine (see LaneSideInfo)
    LaneSideInfo laneLeft, laneRight;

    // Surroundings
    LeaderInfo leader;
    std::vector<ConflictInfo> conflicts;   // sorted by distance
    std::vector<TrackedVehicle> tracked;   // everyone in my perception cone, sorted by distance
    std::vector<RouteNeighbor> routeNeighbors;  // within routeNeighborRadius, sorted by distance

    // Predicted free space around me (see RayInfo), and the ranges it was measured with.
    std::array<RayInfo, kRayCount> rays{};
    float rayRange = 0, rayHorizon = 0;
    std::vector<int> rayVehicles;  // the vehicles that set some ray's body or ttc
};
