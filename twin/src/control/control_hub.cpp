#include "control/control_hub.hpp"

#include <utility>
#include <vector>

Controller* ControlHub::controllerOf(int vehicleId) const {
    auto it = controllers_.find(vehicleId);
    return it == controllers_.end() ? nullptr : it->second.get();
}

void ControlHub::update(World& world, const PerceptionConfig& cfg) {
    // Forget vehicles that left the world.
    std::erase_if(controllers_, [&](const auto& kv) { return world.find(kv.first) == nullptr; });

    std::vector<std::pair<int, VehicleCommand>> commands;
    for (const Vehicle& v : world.vehicles()) {
        if (v.crashed || v.scripted()) continue;  // a wreck held on the road, or a recording
        auto it = controllers_.find(v.id);
        if (it == controllers_.end()) {
            if (!factory_) continue;
            it = controllers_.emplace(v.id, factory_(v)).first;
        }
        if (!it->second) continue;  // externally controlled
        commands.emplace_back(v.id, it->second->act(world.perceive(v.id, cfg)));
    }
    for (const auto& [id, cmd] : commands) world.setCommand(id, cmd);
}
