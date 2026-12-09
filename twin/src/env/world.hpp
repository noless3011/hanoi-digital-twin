#pragma once
// World: the traffic simulation. Owns vehicles and advances physics; contains NO driving logic.
// Interaction interface:
//     spawnAt(...)      -> add a vehicle anywhere on the road network, with a target anywhere
//     spawnScripted(...)-> add a vehicle that replays a recorded path (not driven)
//     perceive(id)      -> what that vehicle observes
//     setCommand(id, c) -> what it should do (held until replaced)
//     step(dt)          -> advance physics, returns exit/crash events
// Whoever calls setCommand is the "driver": IDM, an RL policy, a keyboard, a script...

#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "env/perception.hpp"
#include "env/road.hpp"
#include "env/vehicle.hpp"

enum class EventType {
    Exited,   // left the road: reached its target, an exit at the end of its route, or (scripted) the end of its path
    Crashed,  // collided with another vehicle
    OffRoad,  // its centre left the lane
};

struct WorldEvent {
    EventType type;
    int vehicle;
    int other = -1;                   // Crashed: the vehicle it hit
    int node = -1;                    // Exited: the exit node
    bool reachedDestination = false;  // Exited: was it the vehicle's destination
    tr::Vec2 pos;                     // where it happened
    bool atFault = true;              // Crashed: it drove into the other (see World::step); false = it was hit
};

// Where a vehicle enters, anywhere on the road network, and where it leaves (World::spawnAt).
struct SpawnSpec {
    std::vector<int> route;    // lanes it will drive, in order (each one in the previous one's `next`)
    float s = 0;               // where it starts: distance along route.front() [m]
    float offset = 0;          // metres left of that lane's centre line; may lie outside the lane (on the road)
    float heading = std::numeric_limits<float>::quiet_NaN();  // [rad] (NaN: along the lane)
    float speed = 0;           // [m/s]; lowered if what is ahead is too close (see World::spawnRoom)
    float targetS = -1;        // leaves on reaching this distance along route.back() (< 0: at the route's
                               // end, where that is an exit)
    bool surfaceRule = false;  // off the road only off the paved surface (Vehicle::surfaceRule)
    int sourceId = -1;         // e.g. the video track it replays
};

struct PerceptionConfig {
    float lookahead = 80.0f;       // path distance scanned for leader / conflicts [m]
    // Perception area (Perception::tracked). With sideReach > 0: a box around me (to sideReach either
    // side of my centre, from rearReach behind my rear bumper to my front bumper) and, from its front
    // edge, a fan widening by coneHalfAngleDeg on each side out to coneRange from my centre.
    // sideReach = 0: the plain cone from my centre (coneRange, coneHalfAngleDeg; 180 = all around).
    float coneRange = 50.0f;        // how far [m]
    float coneHalfAngleDeg = 60.0f; // how fast the fan widens: half its opening angle [deg] (< 90 with the box)
    float sideReach = 6.0f;         // box: to each side of my centre [m] (0: no box, plain cone)
    float rearReach = 2.0f;         // box: behind my rear bumper [m]
    float roadBorderRange = 20.0f;  // Perception::roadLeft / roadRight are capped at this [m]
    float previewStep = 1.0f;      // path preview spacing [m]
    int previewCount = 20;         // number of path preview points
    float routeNeighborRadius = 80.0f;  // vehicles closer than this get route coordinates [m]
    float routeCorridor = 8.0f;    // a vehicle further than this beyond my lane edge is not "on" my route [m]
    // Free-space rays (Perception::rays)
    float rayRange = 30.0f;        // how far each ray looks [m]
    float rayHorizon = 3.0f;       // how far ahead the collision prediction looks [s]
    float rayMinSpeed = 3.0f;      // the prediction assumes I drive at least this fast [m/s]
};

class World {
public:
    // `road` must outlive the World.
    explicit World(const RoadNetwork& road);

    void reset();  // remove all vehicles, time = 0

    // How long crashed vehicles stay on the road as stopped obstacles before they are removed
    // [s]. 0 (default): removed at once. Infinity: they stay until clearWrecks(). While held they
    // block the road like any vehicle, and a vehicle that runs into one crashes too. Changing it
    // applies to the wrecks already there (a shorter time or 0 clears old ones on the next step).
    void setCrashHoldSeconds(float s) { crashHold_ = s; }
    // Off-road rule. false (default): a vehicle leaves the road when its centre is outside its
    // current route lane (and the route lanes before / after it). true: only when its centre is off
    // the paved surface altogether (RoadNetwork::onSurface): any lane's area may be used, e.g. to
    // pass on the other side or cut a corner, as long as it is road.
    void setOffRoadOnSurface(bool on) { offRoadOnSurface_ = on; }
    bool offRoadOnSurface() const { return offRoadOnSurface_; }
    // Lane borders (default on). A driven vehicle whose centre crosses its lane's border into the lane beside it
    // (RoadNetwork LaneNeighbor: the two share that border) is still on the road; if that lane runs the same
    // way, the vehicle changes onto it (its route is planned again from there, to its target or a lane beside
    // the target); if it runs the other way, it keeps its lane (overtaking on the opposite side). Off: the
    // old rule, a vehicle belongs to its route lanes only.
    void setLaneChanges(bool on) { laneChanges_ = on; }
    bool laneChanges() const { return laneChanges_; }
    float crashHoldSeconds() const { return crashHold_; }
    // Remove every wreck now. Returns how many.
    int clearWrecks();

    // Spawn a vehicle anywhere on the road network (see SpawnSpec). The route must be consecutive lanes
    // (std::invalid_argument otherwise); lane widths are not checked (a replayed vehicle goes where it
    // was seen). Returns nullopt if the spot is taken (spawnRoom). A vehicle placed outside its lane is
    // off the road only once it leaves the paved surface, until it has reached its lane.
    std::optional<int> spawnAt(const SpawnSpec& spec, const VehicleParams& params);
    // Whether there is room for that vehicle, and the fastest it may enter: spec.speed, lowered so it can
    // keep kSpawnHeadway to what is ahead of it. nullopt when something is within kSpawnMinGap ahead of or
    // behind it (bumper to bumper, counting only what overlaps it sideways), or a vehicle behind would run
    // into it. Straight-line geometry around the spot, so any lane (crossing lanes too) counts.
    std::optional<float> spawnRoom(const SpawnSpec& spec, const VehicleParams& params) const;
    // A scripted vehicle: plays `path` back as recorded (path time 0 = world time `pathStart`), from now
    // until the path ends (then it leaves with an Exited event). It takes no commands and is never
    // removed by the road rules; it is placed on the lane network wherever it is on the paved surface,
    // so drivers see it like any vehicle. It never crashes: a driven vehicle that runs into it does
    // (when the driven one is at fault), else they pass through each other. Returns its id; nullopt if
    // the path is over, or if it would touch a driven vehicle now or within kRecordingLookahead seconds
    // at their present speeds (try again later).
    std::optional<int> spawnScripted(std::shared_ptr<const ScriptPath> path, float pathStart, const VehicleParams& params,
                                     int sourceId = -1);
    static constexpr float kSpawnMinGap = 2.0f;   // [m]
    static constexpr float kRecordingLookahead = 0.8f;  // [s]
    static constexpr float kSpawnHeadway = 1.0f;  // [s]
    bool remove(int id);

    // Returns false if the id is unknown or nextLane isn't a successor of the current lane
    // (accel is still applied in the latter case). Crashed vehicles ignore commands.
    bool setCommand(int id, const VehicleCommand& cmd);

    // Advance by dt seconds. Exited / off-road vehicles are removed and reported; crashed ones are
    // reported once and removed now or after crashHoldSeconds.
    const std::vector<WorldEvent>& step(float dt);

    // Throws std::out_of_range for unknown ids, std::invalid_argument for scripted vehicles (nobody drives them).
    Perception perceive(int id, const PerceptionConfig& cfg = {}) const;
    // Path distance from a (driven) vehicle to where it leaves the road: its target, else its route's end.
    float remainingRoute(const Vehicle& v) const;

    const Vehicle* find(int id) const;
    const std::vector<Vehicle>& vehicles() const { return vehicles_; }
    const std::vector<WorldEvent>& lastEvents() const { return events_; }
    const RoadNetwork& road() const { return road_; }
    float time() const { return time_; }

private:
    Vehicle* findMut(int id);
    void replan(Vehicle& v, int nextLane);
    void changeLane(Vehicle& v, int lane);  // onto the lane beside it, route planned again from there
    int add(Vehicle v);              // assigns the id, fills the trail
    void placeOnNetwork(Vehicle& v) const;  // scripted: lane state from its position (-1 off the road)
    // Move to the next route lane when past the current one's end, recompute the
    // lane-relative state and check exit / off-road. Returns true if the vehicle leaves.
    bool followRoute(Vehicle& v);
    // Path distance from o's centre to point s on `lane`, if o is on that lane or about to enter it.
    std::optional<float> distanceTo(const Vehicle& o, int lane, float s) const;

    const RoadNetwork& road_;
    std::vector<Vehicle> vehicles_;
    std::vector<WorldEvent> events_;
    // Recording / driven pairs overlapping without the driven one at fault: they pass through each other
    // until they separate (the recording can't react, and while they overlap who is "approaching" whom
    // flips as their centres pass).
    std::set<std::pair<int, int>> passing_;
    float time_ = 0;
    int nextId_ = 0;
    float crashHold_ = 0;
    bool offRoadOnSurface_ = false;
    bool laneChanges_ = true;
};
