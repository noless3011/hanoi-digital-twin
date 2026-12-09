#include "viz/panels.hpp"

#include <imgui.h>
#include <raylib.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "control/idm_controller.hpp"

namespace viz {

namespace {
constexpr float kRadToDeg = 180.0f / tr::kPi;

const char* laneName(const World& w, int lane) {
    return lane >= 0 && lane < w.road().laneCount() ? w.road().lane(lane).name.c_str() : "-";
}
}  // namespace

void drawSimPanel(VizSettings& s, const SimInfo& info, UiActions& act) {
    ImGui::SetNextWindowPos({10, 10}, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize({380, 500}, ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Simulation")) { ImGui::End(); return; }

    if (ImGui::Button(s.paused ? "Play  (Space)" : "Pause (Space)", {130, 0})) act.togglePause = true;
    ImGui::SameLine();
    ImGui::BeginDisabled(!s.paused);
    if (ImGui::Button("Step (N)", {130, 0})) act.step = true;
    ImGui::EndDisabled();

    ImGui::SliderFloat("Speed", &s.speed, 0.1f, 32.0f, "%.1fx", ImGuiSliderFlags_Logarithmic);
    ImGui::Checkbox("Interpolate motion", &s.interpolate);
    ImGui::Text("Sim time %.1f s  |  %d steps/frame", info.time, info.stepsLastFrame);
    ImGui::Text("FPS %d  |  %d vehicles", GetFPS(), info.vehicles);

    ImGui::SeparatorText("Run");
    ImGui::TextDisabled("Traffic: the video's vehicles (see the Demand panel)");
    static int seed = -1;
    if (seed < 0) seed = static_cast<int>(info.seed);
    ImGui::InputInt("Seed", &seed);
    seed = std::max(seed, 0);
    if (ImGui::Button("Reset (R)")) act.reset = static_cast<uint64_t>(seed);
    ImGui::SameLine();
    ImGui::TextDisabled("current seed %llu", static_cast<unsigned long long>(info.seed));

    ImGui::SeparatorText("Wrecks");
    {
        static float holdSecs = 0;  // the hold time to use when "Remove after" is on (kept while it's off)
        if (holdSecs <= 0) holdSecs = std::isfinite(info.crashHold) && info.crashHold > 0 ? info.crashHold : 25.0f;
        const float never = std::numeric_limits<float>::infinity();
        bool keep = info.crashHold > 0;
        bool timed = std::isfinite(info.crashHold);
        if (ImGui::Checkbox("Keep wrecks on the road", &keep)) act.crashHold = keep ? (timed ? holdSecs : never) : 0.0f;
        ImGui::BeginDisabled(!keep);
        if (ImGui::Checkbox("Remove after", &timed)) act.crashHold = timed ? holdSecs : never;
        ImGui::SameLine();
        ImGui::BeginDisabled(!timed);
        ImGui::SetNextItemWidth(-1);
        if (ImGui::SliderFloat("##holdSecs", &holdSecs, 1.0f, 120.0f, "%.0f s", ImGuiSliderFlags_Logarithmic))
            act.crashHold = holdSecs;
        ImGui::EndDisabled();
        ImGui::EndDisabled();
        if (!keep) ImGui::TextDisabled("crashed vehicles are removed at once");
        else if (!timed) ImGui::TextDisabled("wrecks stay until cleared");
        ImGui::Text("%d on the road", info.wrecks);
        ImGui::SameLine();
        ImGui::BeginDisabled(info.wrecks == 0);
        if (ImGui::Button("Clear wrecks now")) act.clearWrecks = true;
        ImGui::EndDisabled();
    }

    ImGui::SeparatorText("Removal (as in training)");
    if (info.limits.stuckSeconds > 0)
        ImGui::Text("stuck: slower than %.1f m/s for %.0f s", info.limits.stuckSpeed, info.limits.stuckSeconds);
    else
        ImGui::TextDisabled("stuck: never removed");
    if (info.limits.timeoutSeconds > 0) ImGui::Text("timeout: %.0f s on the road", info.limits.timeoutSeconds);
    else ImGui::TextDisabled("timeout: none");

    ImGui::SeparatorText("Counters");
    if (ImGui::BeginTable("counters", 7, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchSame)) {
        for (const char* h : {"", "spawned", "exited", "crashed", "off road", "stuck", "timeout"})
            ImGui::TableSetupColumn(h);
        ImGui::TableHeadersRow();
        auto row = [](const char* name, const TypeCounters& c) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn(); ImGui::TextUnformatted(name);
            ImGui::TableNextColumn(); ImGui::Text("%d", c.spawned);
            ImGui::TableNextColumn(); ImGui::Text("%d", c.exited);
            ImGui::TableNextColumn(); ImGui::Text("%d", c.crashed);
            ImGui::TableNextColumn(); ImGui::Text("%d", c.offRoad);
            ImGui::TableNextColumn(); ImGui::Text("%d", c.stuck);
            ImGui::TableNextColumn(); ImGui::Text("%d", c.timedOut);
        };
        for (VehicleType t : kVehicleTypes) row(toString(t), info.counters.byType[static_cast<size_t>(index(t))]);
        row("total", info.counters.total());
        ImGui::EndTable();
    }
    TypeCounters total = info.counters.total();
    ImGui::TextDisabled("%d of %d exits at the destination", total.reachedDestination, total.exited);
    ImGui::End();
}

void drawLayersPanel(VizSettings& s) {
    ImGui::SetNextWindowPos({10, 350}, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize({300, 420}, ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Layers")) { ImGui::End(); return; }

    ImGui::SeparatorText("Road");
    ImGui::Checkbox("Lane surface", &s.showLaneSurface);
    ImGui::Checkbox("Lane edges", &s.showLaneEdges);
    ImGui::Checkbox("Centre lines", &s.showCentreLines);
    ImGui::Checkbox("Direction arrows", &s.showArrows);
    ImGui::Checkbox("Spawn / exit nodes", &s.showNodes);
    ImGui::Checkbox("Lane & node labels", &s.showLaneNames);
    ImGui::Checkbox("Conflict points", &s.showConflicts);

    ImGui::SeparatorText("Vehicles");
    const char* modes[] = {"Type", "Speed", "Controller"};
    int mode = static_cast<int>(s.colorMode);
    if (ImGui::Combo("Colour by", &mode, modes, 3)) s.colorMode = static_cast<ColorMode>(mode);
    ImGui::Checkbox("Velocity vectors", &s.showVelocity);
    ImGui::Checkbox("Ids", &s.showIds);
    ImGui::Checkbox("Event effects", &s.showEffects);

    ImGui::SeparatorText("Selected vehicle");
    ImGui::Checkbox("Path preview", &s.showPathPreview);
    ImGui::Checkbox("Leader", &s.showLeader);
    ImGui::Checkbox("Conflicts (red = gives way)", &s.showVehicleConflicts);
    ImGui::Checkbox("Perception area + road border", &s.showCone);
    ImGui::End();
}

void drawInspectorPanel(const World& world, int selectedId, int keyboardId, const std::string& driverName,
                        const std::string& driverInfo, VizSettings& s, UiActions& act) {
    ImGui::SetNextWindowPos({static_cast<float>(GetScreenWidth()) - 330, 10}, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize({320, 600}, ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Inspector")) { ImGui::End(); return; }

    const Vehicle* v = selectedId >= 0 ? world.find(selectedId) : nullptr;
    if (!v) {
        ImGui::TextWrapped("Left-click a vehicle to inspect it.");
        if (keyboardId >= 0 && ImGui::Button("Release keyboard car")) act.releaseControl = true;
        ImGui::End();
        return;
    }
    if (v->scripted()) {  // a recording: nothing perceives or drives it
        ImGui::Text("Vehicle %d  (%s)", v->id, toString(v->params.type));
        ImGui::SameLine();
        ImGui::TextColored(ImVec4{0.75f, 0.75f, 0.78f, 1}, "[scripted]");
        ImGui::TextWrapped("Played back as recorded on video (track %d): off the road, standing, or too short "
                           "to drive. Drivers see it and must avoid it.", v->sourceId);
        if (ImGui::Button("Remove")) act.removeVehicle = v->id;
        ImGui::SameLine();
        ImGui::Checkbox("Follow (C)", &s.followSelected);
        ImGui::Text("Speed     %.2f m/s (%.0f km/h)", v->speed, v->speed * 3.6f);
        ImGui::Text("Lane      %s", laneName(world, v->lane));
        ImGui::Text("Path      %.1f s of %.1f s", world.time() - v->scriptStart - v->script->start(),
                    v->script->end() - v->script->start());
        ImGui::End();
        return;
    }
    Perception p = world.perceive(v->id, s.perception);

    ImGui::Text("Vehicle %d  (%s)", v->id, toString(v->params.type));
    ImGui::SameLine();
    ImGui::TextColored(v->id == keyboardId ? ImVec4{0.9f, 0.5f, 0.9f, 1} : ImVec4{0.4f, 0.65f, 0.9f, 1},
                       v->id == keyboardId ? "[keyboard]" : "[auto]");
    ImGui::TextDisabled("Driver: %s", driverName.c_str());
    if (v->sourceId >= 0) {
        ImGui::TextDisabled("From video track %d", v->sourceId);
        if (v->targetLane >= 0)
            ImGui::TextDisabled("Leaves at %.1f m along %s (where last seen)", v->targetS, laneName(world, v->targetLane));
    }
    if (v->id == keyboardId) {
        if (ImGui::Button("Release control")) act.releaseControl = true;
    } else if (ImGui::Button("Drive with keyboard (K)")) {
        act.takeControl = v->id;
    }
    ImGui::SameLine();
    if (ImGui::Button("Remove")) act.removeVehicle = v->id;
    ImGui::Checkbox("Follow (C)", &s.followSelected);

    ImGui::TextDisabled("%.1f x %.1f m, wheelbase %.1f m, max %.0f km/h", v->params.length, v->params.width,
                        v->params.wheelbase, v->params.maxSpeed * 3.6f);

    ImGui::SeparatorText("Motion");
    ImGui::Text("Speed     %.2f m/s (%.0f km/h)", p.speed, p.speed * 3.6f);
    ImGui::Text("Accel     %+.2f m/s2", p.accel);
    ImGui::Text("Steer     %+.1f deg", p.steer * kRadToDeg);
    ImGui::Text("Command   accel %+.2f  steer %+.1f deg", v->command.accel, v->command.steer * kRadToDeg);

    if (!driverInfo.empty()) {
        ImGui::SeparatorText("Driver");
        ImGui::TextUnformatted(driverInfo.c_str());
    }

    ImGui::SeparatorText("Lane");
    ImGui::Text("Lane      %s (#%d)", laneName(world, p.lane), p.lane);
    ImGui::Text("s         %.1f / %.1f m", p.s, p.laneLength);
    ImGui::Text("Offset    %+.2f m (width %.2f)", p.lateralOffset, p.laneWidth);
    ImGui::Text("Tilt      %+.1f deg", p.headingError * kRadToDeg);
    ImGui::Text("Edges     L %.2f m   R %.2f m", p.distToLeftEdge, p.distToRightEdge);
    ImGui::Text("Road      L %.2f m   R %.2f m (to the border)", p.roadLeft, p.roadRight);

    ImGui::SeparatorText("Route");
    ImGui::Text("Destination node %d %s", p.destination, p.routeReachesDestination ? "" : "(unreachable)");
    ImGui::Text("To route end %.1f m", p.distToRouteEnd);
    std::string route;
    for (size_t k = v->routeIdx; k < v->route.size(); ++k) route += (route.empty() ? "" : " > ") + world.road().lane(v->route[k]).name;
    ImGui::TextWrapped("%s", route.c_str());
    if (!p.nextLaneOptions.empty()) {
        std::string opts;
        for (size_t i = 0; i < p.nextLaneOptions.size(); ++i)
            opts += std::to_string(i + 1) + ":" + laneName(world, p.nextLaneOptions[i]) + "  ";
        ImGui::TextWrapped("Next options  %s", opts.c_str());
    }

    ImGui::SeparatorText("Surroundings");
    if (p.leader.id >= 0) {
        ImGui::Text("Leader %d (%s)  gap %.1f m  speed %.1f m/s", p.leader.id, toString(p.leader.type), p.leader.gap,
                    p.leader.speed);
        ImGui::Text("        at x %+.1f  y %+.1f m (sideways %+.1f m)", p.leader.relPos.x, p.leader.relPos.y,
                    p.leader.relPos.y);
    }
    else ImGui::TextDisabled("No leader within lookahead");
    ImGui::Text("In perception area: %zu", p.tracked.size());
    if (!p.tracked.empty() &&
        ImGui::BeginTable("tracked", 6, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        for (const char* h : {"id", "x", "y", "gap", "closing", "heading"}) ImGui::TableSetupColumn(h);
        ImGui::TableHeadersRow();
        for (size_t k = 0; k < std::min<size_t>(p.tracked.size(), 8); ++k) {  // what the network sees
            const TrackedVehicle& t = p.tracked[k];
            ImGui::TableNextRow();
            ImGui::TableNextColumn(); ImGui::Text("%d %.4s", t.id, toString(t.type));
            ImGui::TableNextColumn(); ImGui::Text("%+.1f", t.pos.x);
            ImGui::TableNextColumn(); ImGui::Text("%+.1f", t.pos.y);
            ImGui::TableNextColumn(); ImGui::Text("%.1f", t.gap);
            ImGui::TableNextColumn(); ImGui::Text("%+.1f", t.closingSpeed);
            ImGui::TableNextColumn(); ImGui::Text("%+.0f", t.heading * kRadToDeg);
        }
        ImGui::EndTable();
    }

    if (!p.conflicts.empty() && ImGui::BeginTable("conflicts", 4, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn("other");
        ImGui::TableSetupColumn("my dist");
        ImGui::TableSetupColumn("its dist");
        ImGui::TableSetupColumn("IDM");
        ImGui::TableHeadersRow();
        for (const ConflictInfo& c : p.conflicts) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn(); ImGui::Text("%d %s", c.otherId, toString(c.otherType));
            ImGui::TableNextColumn(); ImGui::Text("%.1f", c.distance);
            ImGui::TableNextColumn(); ImGui::Text("%.1f", c.otherDistance);
            ImGui::TableNextColumn();
            bool y = IdmController::mustYield(p, c.otherId);
            ImGui::TextColored(y ? ImVec4{0.95f, 0.35f, 0.3f, 1} : ImVec4{0.4f, 0.85f, 0.45f, 1}, y ? "yield" : "go");
        }
        ImGui::EndTable();
    }
    ImGui::End();
}

}  // namespace viz
