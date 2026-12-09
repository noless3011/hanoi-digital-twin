#include "env/vehicle_specs.hpp"

#include <cmath>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "json_util.hpp"

namespace {

// Overrides of one type's physical parameters, on top of its preset.
void readVehicle(const nlohmann::json& j, const std::string& where, VehicleParams& p) {
    jsonutil::Reader r(j, where);
    r.get("length", p.length);
    r.get("width", p.width);
    r.get("wheelbase", p.wheelbase);
    r.get("maxAccel", p.maxAccel);
    r.get("maxDecel", p.maxDecel);
    r.get("maxSpeed", p.maxSpeed);
    r.get("maxSteer", p.maxSteer);
    r.finish();
    if (p.length <= 0 || p.width <= 0 || p.wheelbase <= 0 || p.maxAccel <= 0 || p.maxDecel <= 0 || p.maxSpeed <= 0 ||
        p.maxSteer <= 0)
        throw std::runtime_error(where + ": vehicle parameters must be positive");
}

double num(float x) { return std::round(static_cast<double>(x) * 1000.0) / 1000.0; }

}  // namespace

VehicleSpecs VehicleSpecs::fromJson(const nlohmann::json& j, const std::string& where) {
    VehicleSpecs specs;
    jsonutil::Reader r(j, where);
    // Old traffic files: their random-traffic settings are read and ignored.
    for (const char* legacy : {"rate", "initialSpeed", "typeWeights", "spawns"}) r.sub(legacy);
    if (const auto* vehicles = r.sub("vehicles")) {
        jsonutil::Reader rv(*vehicles, r.path("vehicles"));
        for (VehicleType t : kVehicleTypes)
            if (const auto* v = rv.sub(toString(t)))
                readVehicle(*v, rv.path(toString(t)), specs.params[static_cast<size_t>(index(t))]);
        rv.finish();
    }
    r.finish();
    return specs;
}

VehicleSpecs VehicleSpecs::load(const std::filesystem::path& path) {
    return fromJson(jsonutil::parseFile(path), path.string() + ":");
}

nlohmann::ordered_json VehicleSpecs::toJson(bool all) const {
    using Json = nlohmann::ordered_json;
    Json vehicles = Json::object();
    for (VehicleType t : kVehicleTypes) {
        const VehicleParams& p = of(t);
        const VehicleParams d = VehicleParams::forType(t);
        Json o = Json::object();
        auto field = [&](const char* name, float value, float def) {
            if (all || value != def) o[name] = num(value);
        };
        field("length", p.length, d.length);
        field("width", p.width, d.width);
        field("wheelbase", p.wheelbase, d.wheelbase);
        field("maxAccel", p.maxAccel, d.maxAccel);
        field("maxDecel", p.maxDecel, d.maxDecel);
        field("maxSpeed", p.maxSpeed, d.maxSpeed);
        field("maxSteer", p.maxSteer, d.maxSteer);
        if (all || !o.empty()) vehicles[toString(t)] = o;
    }
    Json j;
    j["vehicles"] = vehicles;
    return j;
}
