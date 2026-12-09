#pragma once
// ImGui panels. They read state and write VizSettings (viewer-only) or UiActions
// (requests for the simulation); they never modify the World.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "env/vehicle_limits.hpp"
#include "env/world.hpp"
#include "viz/settings.hpp"

namespace viz {

struct TypeCounters {
    int spawned = 0, exited = 0, reachedDestination = 0, crashed = 0, offRoad = 0, stuck = 0, timedOut = 0;
    TypeCounters& operator+=(const TypeCounters& o) {
        spawned += o.spawned; exited += o.exited; reachedDestination += o.reachedDestination;
        crashed += o.crashed; offRoad += o.offRoad; stuck += o.stuck; timedOut += o.timedOut;
        return *this;
    }
};

struct SimCounters {
    std::array<TypeCounters, kVehicleTypeCount> byType{};
    TypeCounters& of(VehicleType t) { return byType[static_cast<size_t>(index(t))]; }
    TypeCounters total() const {
        TypeCounters t;
        for (const TypeCounters& c : byType) t += c;
        return t;
    }
};

struct SimInfo {
    float time = 0;
    int vehicles = 0;
    SimCounters counters;
    uint64_t seed = 0;
    int stepsLastFrame = 0;
    float crashHold = 0;   // World::crashHoldSeconds (0: wrecks removed at once, inf: kept)
    int wrecks = 0;        // wrecks on the road now
    VehicleLimits limits;  // stuck / timeout removal in effect
};

void drawSimPanel(VizSettings& s, const SimInfo& info, UiActions& act);
void drawLayersPanel(VizSettings& s);
// `driverName` / `driverInfo`: the selected vehicle's controller name and its describe() text.
void drawInspectorPanel(const World& world, int selectedId, int keyboardId, const std::string& driverName,
                        const std::string& driverInfo, VizSettings& s, UiActions& act);

}  // namespace viz
