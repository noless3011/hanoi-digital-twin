#pragma once
// ControlHub: maps vehicle ids to controllers and drives them each step.
// Vehicles without an explicit controller get one from the default factory (if set).
// assign(id, nullptr) marks a vehicle as externally controlled: the hub leaves it alone and
// you call world.setCommand(id, ...) yourself (e.g. an RL training loop).

#include <functional>
#include <memory>
#include <unordered_map>

#include "control/controller.hpp"
#include "env/world.hpp"

class ControlHub {
public:
    using Factory = std::function<std::shared_ptr<Controller>(const Vehicle&)>;

    explicit ControlHub(Factory defaultFactory = {}) : factory_(std::move(defaultFactory)) {}

    void setDefaultFactory(Factory f) { factory_ = std::move(f); }
    void assign(int vehicleId, std::shared_ptr<Controller> c) { controllers_[vehicleId] = std::move(c); }
    void unassign(int vehicleId) { controllers_.erase(vehicleId); }  // back to the default
    Controller* controllerOf(int vehicleId) const;
    void clear() { controllers_.clear(); }

    // Perceive all vehicles first, then send every command (so the order doesn't matter).
    void update(World& world, const PerceptionConfig& cfg = {});

private:
    Factory factory_;
    std::unordered_map<int, std::shared_ptr<Controller>> controllers_;
};
