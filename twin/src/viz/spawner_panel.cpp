#include "viz/spawner_panel.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace viz {

namespace {

constexpr float kSliderWidth = 160.0f;

const ImVec4 kGood{0.45f, 0.85f, 0.5f, 1.0f};
const ImVec4 kWarn{0.95f, 0.75f, 0.3f, 1.0f};

// Type mix sliders with each type's resulting share. With `st`, types that can't use that spawn
// point (lanes too narrow) are disabled and don't count towards the shares.
bool typeMixEditor(TypeWeights& w, const SpawnPointStatus* st) {
    auto usable = [&](VehicleType t) { return !st || !st->reachableExits[static_cast<size_t>(index(t))].empty(); };
    float total = 0;
    for (VehicleType t : kVehicleTypes)
        if (usable(t)) total += std::max(w[static_cast<size_t>(index(t))], 0.0f);

    bool changed = false;
    for (VehicleType t : kVehicleTypes) {
        size_t i = static_cast<size_t>(index(t));
        bool ok = usable(t);
        ImGui::BeginDisabled(!ok);
        ImGui::SetNextItemWidth(kSliderWidth);
        changed |= ImGui::SliderFloat(toString(t), &w[i], 0.0f, 1.0f, "%.2f");
        ImGui::EndDisabled();
        ImGui::SameLine(kSliderWidth + 100);
        if (!ok) ImGui::TextDisabled("doesn't fit");
        else if (total > 0) ImGui::TextDisabled("%3.0f%%", 100.0f * std::max(w[i], 0.0f) / total);
        else ImGui::TextDisabled("  -");
    }
    if (total <= 0) ImGui::TextColored(kWarn, "All weights 0: nothing spawns here.");
    return changed;
}

std::string exitList(const std::vector<int>& exits) {
    std::string s;
    for (int e : exits) s += (s.empty() ? "E" : ", E") + std::to_string(e);
    return s;
}

}  // namespace

void drawSpawnerSettings(const SpawnerConfig& cfg, const std::vector<SpawnPointStatus>& status,
                      const std::string& trafficPath, const std::string& message, VizSettings& s, UiActions& act) {

    SpawnerConfig edit = cfg;
    bool changed = false;

    // ---- global
    ImGui::SeparatorText("All spawn points");
    ImGui::SetNextItemWidth(kSliderWidth);
    if (ImGui::InputFloat("Rate (veh/s)", &edit.rate, 0.05f, 0.5f, "%.2f")) {
        edit.rate = std::max(edit.rate, 0.0f);
        changed = true;
    }
    ImGui::SetItemTooltip("Vehicles per second from each spawn point (random arrivals)");
    ImGui::SetNextItemWidth(kSliderWidth);
    changed |= ImGui::SliderFloat("Spawn speed", &edit.initialSpeed, 0.0f, 15.0f, "%.1f m/s");
    ImGui::SetItemTooltip("Speed vehicles enter at (capped at each type's top speed)");
    ImGui::SetNextItemWidth(kSliderWidth);
    changed |= ImGui::SliderInt("Vehicles per arrival", &edit.groupSize, 1, 10, "1 - %d");
    ImGui::SetItemTooltip("Each arrival brings 1 to this many vehicles at once; they enter side by side\n"
                          "across the lane (as many as its width allows), the rest right after");
    ImGui::SetNextItemWidth(kSliderWidth);
    changed |= ImGui::SliderFloat("Side gap", &edit.lateralGap, 0.0f, 1.5f, "%.2f m");
    ImGui::SetItemTooltip("Space between vehicles entering side by side");
    ImGui::TextDisabled("Vehicle type mix");
    changed |= typeMixEditor(edit.typeWeights, nullptr);

    // ---- per spawn point
    ImGui::SeparatorText("Per spawn point");
    ImGui::TextDisabled("Hover a header to see the spawn point on the map.");
    for (const SpawnPointStatus& st : status) {
        ImGui::PushID(st.node);
        auto it = edit.spawnPoints.find(st.node);
        SpawnPointConfig pc = it != edit.spawnPoints.end() ? it->second : SpawnPointConfig{};

        char state[96];
        if (st.waiting)
            std::snprintf(state, sizeof state, "%d waiting for space", st.queued);
        else if (std::isinf(st.timeToNext) || edit.rateAt(st.node) <= 0)
            std::snprintf(state, sizeof state, "off");
        else
            std::snprintf(state, sizeof state, "next in %.1f s", std::max(st.timeToNext, 0.0f));
        char header[160];
        std::snprintf(header, sizeof header, "S%d   %d spawned   %s%s###spawn", st.node, st.spawned, state,
                      pc.rate || pc.typeWeights ? "   *" : "");
        bool open = ImGui::CollapsingHeader(header);
        if (ImGui::IsItemHovered()) s.highlightSpawn = st.node;

        if (open) {
            ImGui::Indent();
            bool pcChanged = false;

            bool ownRate = pc.rate.has_value();
            if (ImGui::Checkbox("Own rate", &ownRate)) {
                pc.rate = ownRate ? std::optional(edit.rate) : std::nullopt;
                pcChanged = true;
            }
            if (pc.rate) {
                ImGui::SameLine();
                ImGui::SetNextItemWidth(kSliderWidth - 60);
                if (ImGui::InputFloat("veh/s##rate", &*pc.rate, 0.05f, 0.5f, "%.2f")) {
                    *pc.rate = std::max(*pc.rate, 0.0f);
                    pcChanged = true;
                }
            } else {
                ImGui::SameLine();
                ImGui::TextDisabled("%.2f veh/s (global)", edit.rate);
            }

            bool ownMix = pc.typeWeights.has_value();
            if (ImGui::Checkbox("Own type mix", &ownMix)) {
                pc.typeWeights = ownMix ? std::optional(edit.typeWeights) : std::nullopt;
                pcChanged = true;
            }
            if (pc.typeWeights) {
                pcChanged |= typeMixEditor(*pc.typeWeights, &st);
            } else {
                ImGui::SameLine();
                ImGui::TextDisabled("(global)");
                TypeWeights shown = edit.typeWeights;  // read-only view of what applies here
                ImGui::BeginDisabled();
                typeMixEditor(shown, &st);
                ImGui::EndDisabled();
            }

            if (ImGui::TreeNode("Reachable exits")) {
                for (VehicleType t : kVehicleTypes) {
                    const auto& ex = st.reachableExits[static_cast<size_t>(index(t))];
                    if (ex.empty()) ImGui::TextDisabled("%-10s lanes too narrow", toString(t));
                    else ImGui::TextColored(kGood, "%-10s %s", toString(t), exitList(ex).c_str());
                }
                ImGui::TreePop();
            }

            if (ImGui::Button("Spawn now")) act.spawnNow = st.node;
            ImGui::SetItemTooltip("Make the next arrival due now (its vehicles still wait until there is space)");
            if (pc.rate || pc.typeWeights) {
                ImGui::SameLine();
                if (ImGui::Button("Use global settings")) {
                    pc = {};
                    pcChanged = true;
                }
            }

            if (pcChanged) {
                if (pc.rate || pc.typeWeights) edit.spawnPoints[st.node] = pc;
                else edit.spawnPoints.erase(st.node);
                changed = true;
            }
            ImGui::Unindent();
        }
        ImGui::PopID();
    }

    // ---- file
    ImGui::SeparatorText("Traffic file");
    ImGui::TextDisabled("%s", trafficPath.c_str());
    if (ImGui::Button("Save")) act.saveTraffic = true;
    ImGui::SetItemTooltip("Overwrite the file with these settings (comments in it are not kept)");
    ImGui::SameLine();
    if (ImGui::Button("Reload")) act.reloadTraffic = true;
    ImGui::SetItemTooltip("Discard changes and read the file again");
    ImGui::SameLine();
    if (ImGui::Button("Defaults")) {
        SpawnerConfig d;
        d.params = edit.params;
        edit = d;
        changed = true;
    }
    ImGui::SetItemTooltip("Built-in defaults, no per spawn settings (not saved until you press Save)");
    if (!message.empty()) ImGui::TextWrapped("%s", message.c_str());

    if (changed) act.spawnerConfig = edit;
}

}  // namespace viz
