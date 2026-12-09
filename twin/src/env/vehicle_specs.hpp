#pragma once
// VehicleSpecs: the physical parameters of each vehicle type (size, acceleration, braking, top speed,
// steering), from vehicles.json:
//
//   { "vehicles": { "car": { "length": 4.5, "width": 1.9, "wheelbase": 2.7, "maxAccel": 3, "maxDecel": 8,
//                            "maxSpeed": 20, "maxSteer": 0.6 },
//                   "motorcycle": { ... }, "bus": { ... } } }
//
// Every field is optional (VehicleParams::forType gives the rest). Traffic files from before random
// spawning was removed (traffic.json: "rate", "initialSpeed", "typeWeights", "spawns", "vehicles") still
// load: only their "vehicles" block is used. Vehicles come from video now (env/demand.hpp).

#include <array>
#include <filesystem>
#include <string>

#include <nlohmann/json_fwd.hpp>

#include "env/vehicle.hpp"

struct VehicleSpecs {
    std::array<VehicleParams, kVehicleTypeCount> params{
        VehicleParams::forType(VehicleType::Car),
        VehicleParams::forType(VehicleType::Motorcycle),
        VehicleParams::forType(VehicleType::Bus),
    };

    const VehicleParams& of(VehicleType t) const { return params[static_cast<size_t>(index(t))]; }

    // Unknown keys and wrong types are errors (`where` names the source in messages).
    static VehicleSpecs fromJson(const nlohmann::json& j, const std::string& where);
    static VehicleSpecs load(const std::filesystem::path& path);
    // {"vehicles": {...}}: the parameters that differ from the type's preset (all of them with `all`).
    nlohmann::ordered_json toJson(bool all = false) const;
};
