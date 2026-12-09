#pragma once
// Fixed-size observation vector from a Perception, and VehicleCommand from an action vector.
// Every feature is scaled to roughly [-1, 1] (or [0, 1]) so the networks see similar ranges.
//
// "My frame" = centred on this vehicle, x forward, y left. Observation (kSize = 158):
//   ego (13)        speed/maxSpeed, accel/maxAccel, steer/maxSteer, offset/(width/2),
//                   sin/cos(tilt), distance to left/right edge of my lane (/width), width/10,
//                   distance to route end (/100, capped), route ends at an exit (0/1),
//                   sideways distance to the road border left / right (/10, 0..2; all lanes' surface)
//   path (12)       centre line ahead at 2, 4, 7, 10, 15, 20 m, in my frame (x, y)/20
//   past (10)       where I was 1, 2, 3, 4, 5 s ago (kPastSeconds), in my frame now, (x, y)/50
//   leader (2)      the nearest vehicle ahead on my path (Perception::leader): closeness
//                   1 - gap/50 in [0, 1] (bumper to bumper; 1 = touching, 0 = 50 m or more / none),
//                   its speed minus mine /20 (0 if none)
//   conflicts (3 x 4) the 3 nearest vehicles heading for a crossing / merge point on my path
//                   (Perception::conflicts not yet cleared by either, by my distance to the point, then
//                   theirs), each: my distance to the point /50, its distance /50 (both capped at +-2,
//                   negative = past it), its speed /20, kind (+1 crossing, -1 merge; 0 = empty slot)
//   cone (8 x 8)    the 8 nearest vehicles in my perception area (Perception::tracked), each:
//                   position in my frame (x, y)/50, velocity relative to mine in my frame (x, y)/20,
//                   closeness of the two bodies 1 - gap/20 in [0, 1] (1 = touching, 0 = 20 m or more),
//                   type one-hot (car, motorcycle, bus). Values are capped at +-2; missing vehicles
//                   are all zeros (an all-zero one-hot = no vehicle in that slot).
//   rays (15 x 3)   predicted free space (Perception::rays), from 90 deg right to 90 deg left, each:
//                   road ahead that way road/rayRange (1 = paved all the way, 0 = border right here),
//                   closeness of a body now 1 - body/rayRange (0 = none within range),
//                   urgency 1 - ttc/rayHorizon (0 = driving that way hits nobody within the horizon,
//                   1 = touching now). Every vehicle within 80 m counts, not only the 8 slots.
// History: until run3 there were also a leader block (6) and a conflicts block (4 x 9): 177 inputs.
// run4 dropped them (135). run5 also dropped, per cone vehicle, the present flag, cos/sin of its
// heading, body gap, closing speed, length and width (14 -> 7 values): 79 inputs. run8 added the
// past block (my own positions 1-5 s ago): 89 inputs. run10 (second start) added the road border
// left / right (91), and its perception area became a box beside the vehicle plus a fan ahead.
// run12 brought conflicts back in a compact form (3 x 4, inserted before the cone block): 103.
// run13 added the leader block (2) and each cone vehicle's body closeness (8): 113. Centres alone
// hide how close a body is (a bus reaches 6 m from its centre), and the stall reward depends on
// the leader, which was not observed since run4. run17 added the free-space rays (45): 158.
// Action (kActionSize = 2), each clipped to [-1, 1]:
//   [0] longitudinal: > 0 accelerate (x maxAccel), < 0 brake (x maxDecel)
//   [1] steering (x maxSteer), + = left

#include <vector>

#include <Eigen/Dense>

#include "env/perception.hpp"
#include "env/vehicle.hpp"

namespace ppo {

class ObservationEncoder {
public:
    static constexpr int kEgo = 13;
    static constexpr int kPathPoints = 6;
    static constexpr int kPast = static_cast<int>(kPastSeconds.size());
    static constexpr int kLeader = 2;
    static constexpr int kConflicts = 3;
    static constexpr int kPerConflict = 4;
    static constexpr int kOthers = 8;
    static constexpr int kPerOther = 8;
    static constexpr int kRays = kRayCount;
    static constexpr int kPerRay = 3;
    static constexpr int kSize = kEgo + 2 * kPathPoints + 2 * kPast + kLeader + kConflicts * kPerConflict + kOthers * kPerOther +
                                  kRays * kPerRay;

    static Eigen::VectorXf encode(const Perception& p);

    // The vehicles encode() puts in the observation: the leader, the vehicles of the conflict
    // slots and of the cone slots, and those that set a ray's body or ttc. A driver restricted to these sees what the networks see
    // (ChoiceOptions::observedOnly).
    static std::vector<int> observedIds(const Perception& p);
    // The conflicts encode() uses, in slot order (open ones, nearest first, at most kConflicts).
    static std::vector<const ConflictInfo*> conflictSlots(const Perception& p);
};

inline constexpr int kActionSize = 2;

// Throws a clear error if a network was made for a different observation/action layout
// (e.g. a policy trained before the observation changed).
void checkNetworkShape(int obsSize, int actionSize);

VehicleCommand decodeAction(const Eigen::VectorXf& action, const VehicleParams& params);
// The inverse: the action vector that decodeAction() turns into this command (clipped to [-1, 1]).
// Used to record another driver's commands as network targets (behaviour cloning).
Eigen::VectorXf encodeAction(const VehicleCommand& cmd, const VehicleParams& params);

}  // namespace ppo
