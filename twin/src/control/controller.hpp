#pragma once
// Anything that can drive a vehicle: perception in, command out.
// Implement this for IDM, an RL policy, keyboard input, scripted behaviour, ...

#include <string>

#include "env/perception.hpp"
#include "env/vehicle.hpp"

class Controller {
public:
    virtual ~Controller() = default;
    virtual VehicleCommand act(const Perception& p) = 0;

    // Short human-readable name of this driver ("IDM", "neural", ...).
    virtual std::string name() const { return "controller"; }
    // What it decided last for this vehicle, for inspection (several lines; may be empty).
    virtual std::string describe(int /*vehicleId*/) const { return {}; }
};
