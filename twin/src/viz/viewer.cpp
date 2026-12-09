#include "viz/viewer.hpp"

#include <imgui.h>
#include <raylib.h>
#include <rlImGui.h>
#include <rlgl.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <memory>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

#include "viz/conv.hpp"
#include "viz/file_dialog.hpp"
#include "viz/spawner_panel.hpp"

namespace viz {

namespace {
constexpr int kMaxStepsPerFrame = 200;  // avoid a spiral of death at high speeds
}

Viewer::Viewer(const RoadNetwork& road, ViewerConfig cfg)
    : road_(road),
      cfg_(cfg),
      world_(road),
      player_(cfg.demand.empty() ? nullptr
                                 : std::make_unique<DemandPlayer>(road, cfg.demand, cfg.vehicles, DemandPlayer::Options{false, false, cfg.seed})),
      spawner_(road, cfg.spawner, cfg.seed),
      randomTraffic_(cfg.randomTraffic || cfg.demand.empty()),
      keyboard_(std::make_shared<KeyboardController>()),
      seed_(cfg.seed),
      roadRenderer_(road) {
    hub_.setDefaultFactory(cfg_.driverFactory ? cfg_.driverFactory : makeIdmFactory());
    settings_.dt = cfg_.dt;
    settings_.perception = cfg_.perception;
    world_.setCrashHoldSeconds(cfg_.crashHoldSeconds);
    world_.setOffRoadOnSurface(cfg_.offRoadOnSurface);
    limits_.setLimits(cfg_.limits);

    if (cfg_.recordPath.empty()) {
        SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT | FLAG_VSYNC_HINT);
        InitWindow(cfg.width, cfg.height, "traffic_ppo");
    } else {
        // Fixed 720p frame (even sizes for H.264), no vsync: render as fast as possible.
        SetConfigFlags(FLAG_MSAA_4X_HINT);
        InitWindow(1280, 720, "traffic_ppo - recording");
    }
    SetExitKey(KEY_NULL);  // Esc deselects instead of quitting
    rlImGuiSetup(true);
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_DockingEnable;

    camera_.fit(road_);
    curr_ = prev_ = makeSnapshot(world_);
    if (!cfg_.demand.empty()) {
        const std::string first = cfg_.demand.front()->file.string();
        std::snprintf(trackingPath_, sizeof trackingPath_, "%s", first.c_str());
    }
}

// A tracking file (*.trajectories.json, converted in the background) or a demand file (*.demand.json).
void Viewer::loadDemand(const std::string& given) {
    namespace fs = std::filesystem;
    std::string path = given;
    path.erase(0, path.find_first_not_of(" \t\""));
    path.erase(path.find_last_not_of(" \t\"") + 1);
    if (path.empty()) { demandMessage_ = "Enter a tracking file (*.trajectories.json)."; return; }
    if (!fs::exists(path)) { demandMessage_ = "Not found: " + path; return; }
    if (converting_.valid()) { demandMessage_ = "Still loading the previous file."; return; }
    const std::string name = fs::path(path).filename().string();
    if (name.size() > 12 && name.substr(name.size() - 12) == ".demand.json") {
        converting_ = std::async(std::launch::deferred, [path] { return path; });
        finishLoading();
        return;
    }
    const fs::path root = cfg_.projectRoot.empty() ? fs::current_path() : fs::path(cfg_.projectRoot);
    const fs::path layout = root / "simulation" / "Assets" / "StreamingAssets" / "Traffic" / (cfg_.scene + ".camera-lanes.json");
    if (!fs::exists(layout)) { demandMessage_ = "No camera layout for this street: " + layout.string(); return; }
    std::string stem = name;
    if (const size_t k = stem.find(".trajectories.json"); k != std::string::npos) stem.erase(k);
    const fs::path out = root / "runs" / "demand" / (stem + ".demand.json");
    fs::create_directories(out.parent_path());
    const fs::path python = root / ".venv" / "Scripts" / "python.exe";
    const std::string cmd = "\"cd /d \"" + root.string() + "\" && \"" + python.string() +
                            "\" -m twin.measure.demand --layout \"" + layout.string() + "\" --video \"" +
                            fs::absolute(path).string() + "\" --out \"" + out.string() + "\" 2>&1\"";
    demandMessage_ = "Reading the tracks of " + name + " ...";
    converting_ = std::async(std::launch::async, [cmd, out] {
#ifdef _WIN32
        FILE* pipe = _popen(cmd.c_str(), "r");
#else
        FILE* pipe = popen(cmd.c_str(), "r");
#endif
        if (!pipe) return std::string("error: could not start Python");
        std::string log;
        char buf[512];
        while (std::fgets(buf, sizeof buf, pipe)) log += buf;
#ifdef _WIN32
        const int rc = _pclose(pipe);
#else
        const int rc = pclose(pipe);
#endif
        if (rc != 0 || !std::filesystem::exists(out)) {
            const size_t keep = log.size() > 400 ? log.size() - 400 : 0;
            return "error: " + log.substr(keep);
        }
        return out.string();
    });
}

// When the demand file is ready: replay it from the start (and switch to video demand).
void Viewer::finishLoading() {
    if (!converting_.valid()) return;
    if (converting_.wait_for(std::chrono::seconds(0)) == std::future_status::timeout) return;
    const std::string result = converting_.get();
    if (result.rfind("error: ", 0) == 0) {
        demandMessage_ = "Could not load it: " + result.substr(7);
        return;
    }
    try {
        auto clip = std::make_shared<const Demand>(Demand::load(result, road_));
        if (!clip->feed.empty() && !cfg_.scene.empty() && clip->feed != cfg_.scene) {
            demandMessage_ = "That video is from \"" + clip->feed + "\", this street is \"" + cfg_.scene + "\".";
            return;
        }
        cfg_.demand = {clip};
        player_ = std::make_unique<DemandPlayer>(road_, cfg_.demand, cfg_.vehicles, DemandPlayer::Options{false, false, seed_});
        randomTraffic_ = false;
        reset(seed_);
        demandMessage_ = "Playing " + std::filesystem::path(result).filename().string() + " (" +
                         std::to_string(clip->drivenCount() + clip->scriptedCount()) + " vehicles).";
    } catch (const std::exception& e) {
        demandMessage_ = std::string("Could not load it: ") + e.what();
    }
}

Viewer::~Viewer() {
    rlImGuiShutdown();
    CloseWindow();
}

void Viewer::run() {
    if (!cfg_.recordPath.empty()) {
        record();
        return;
    }
    while (!WindowShouldClose()) {
        UiActions act;
        handleInput(act);
        keyboard_->setInputEnabled(!ImGui::GetIO().WantCaptureKeyboard);

        // Fixed-step simulation.
        const float dt = settings_.dt;
        stepsLastFrame_ = 0;
        if (!settings_.paused) {
            accumulator_ = std::min(accumulator_ + GetFrameTime() * settings_.speed, dt * kMaxStepsPerFrame);
            while (accumulator_ >= dt) {
                stepSim();
                accumulator_ -= dt;
                ++stepsLastFrame_;
            }
        }

        float alpha = settings_.paused || !settings_.interpolate ? 1.0f : accumulator_ / dt;
        WorldSnapshot view = interpolate(prev_, curr_, alpha);

        effects_.update(GetFrameTime());
        if (settings_.followSelected)
            if (const VehicleView* v = view.find(selected_)) camera_.follow(v->pos);

        draw(view, act);
        applyActions(act);
    }
}

void Viewer::handleInput(UiActions& act) {
    const ImGuiIO& io = ImGui::GetIO();
    bool mouseFree = !io.WantCaptureMouse;
    camera_.handleInput(mouseFree);

    if (mouseFree && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
        tr::Vec2 p = camera_.screenToWorld(GetMousePosition());
        int best = -1;
        float bestD = std::numeric_limits<float>::infinity();
        for (const Vehicle& v : world_.vehicles()) {
            float d = tr::distance(v.pos, p);
            if (d < std::max(v.params.length * 0.6f, 1.5f) && d < bestD) { bestD = d; best = v.id; }
        }
        act.select = best;
    }

    if (io.WantCaptureKeyboard) return;
    if (IsKeyPressed(KEY_SPACE)) act.togglePause = true;
    if (IsKeyPressed(KEY_N)) act.step = true;
    if (IsKeyPressed(KEY_R)) act.reset = seed_;
    if (IsKeyPressed(KEY_F)) act.fitView = true;
    if (IsKeyPressed(KEY_C)) settings_.followSelected = !settings_.followSelected;
    if (IsKeyPressed(KEY_K) && selected_ >= 0) act.takeControl = selected_;
    if (IsKeyPressed(KEY_ESCAPE)) {
        if (keyboardId_ >= 0) act.releaseControl = true;
        else act.select = -1;
    }
}

void Viewer::stepSim() {
    const float dt = settings_.dt;
    auto counted = [&](int id) {
        VehicleType t = world_.find(id)->params.type;
        typeOf_[id] = t;
        ++counters_.of(t).spawned;
    };
    if (randomTraffic_) {
        for (int id : spawner_.update(world_, dt)) counted(id);
    } else if (player_) {
        for (const DemandPlayer::Entered& e : player_->update(world_, dt)) {
            if (cfg_.onArrival) cfg_.onArrival(e);
            counted(e.vehicle);
        }
    }
    hub_.update(world_, settings_.perception);
    for (const WorldEvent& e : world_.step(dt)) {
        TypeCounters& c = counters_.of(typeOf_.count(e.vehicle) ? typeOf_[e.vehicle] : VehicleType::Car);
        switch (e.type) {
            case EventType::Exited:
                ++c.exited;
                c.reachedDestination += e.reachedDestination;
                break;
            case EventType::Crashed: ++c.crashed; break;
            case EventType::OffRoad: ++c.offRoad; break;
        }
        typeOf_.erase(e.vehicle);
    }
    for (const LimitRemoval& r : limits_.apply(world_, dt)) {  // stuck / timed out, as in training
        TypeCounters& c = counters_.of(r.type);
        if (r.reason == LimitReason::Stuck) ++c.stuck;
        else ++c.timedOut;
        typeOf_.erase(r.vehicle);
    }
    if (keyboardId_ >= 0 && !world_.find(keyboardId_)) keyboardId_ = -1;
    if (selected_ >= 0 && !world_.find(selected_)) {
        selected_ = -1;
        settings_.followSelected = false;
    }

    prev_ = std::move(curr_);
    curr_ = makeSnapshot(world_);
    effects_.add(curr_.events);
}

void Viewer::reset(uint64_t seed) {
    seed_ = seed;
    world_.reset();
    if (player_) player_->reset(seed);
    spawner_.reset(seed);
    hub_.clear();
    keyboardId_ = -1;
    selected_ = -1;
    counters_ = {};
    typeOf_.clear();
    limits_.reset();
    effects_.clear();
    accumulator_ = 0;
    curr_ = prev_ = makeSnapshot(world_);
}

void Viewer::applyActions(const UiActions& act) {
    if (act.randomTraffic && *act.randomTraffic != randomTraffic_) {
        randomTraffic_ = *act.randomTraffic;
        reset(seed_);  // start over with the other source
    }
    if (act.reset) reset(*act.reset);
    finishLoading();
    if (act.spawnerConfig) spawner_.config() = *act.spawnerConfig;
    if (act.spawnNow) spawner_.spawnNow(*act.spawnNow);
    if (act.saveTraffic) {
        try {
            spawner_.config().save(cfg_.trafficPath);
            trafficMessage_ = "Saved to " + cfg_.trafficPath;
        } catch (const std::exception& e) {
            trafficMessage_ = std::string("Save failed: ") + e.what();
        }
    }
    if (act.reloadTraffic) {
        try {
            SpawnerConfig loaded = SpawnerConfig::load(cfg_.trafficPath);
            loaded.params = spawner_.config().params;
            spawner_.config() = loaded;
            trafficMessage_ = "Reloaded " + cfg_.trafficPath;
        } catch (const std::exception& e) {
            trafficMessage_ = std::string("Reload failed: ") + e.what();
        }
    }
    if (act.togglePause) settings_.paused = !settings_.paused;
    if (act.step && settings_.paused) stepSim();
    if (act.select) {
        selected_ = *act.select;
        if (selected_ < 0) settings_.followSelected = false;
    }
    if (act.releaseControl && keyboardId_ >= 0) {
        hub_.unassign(keyboardId_);  // back to IDM
        keyboardId_ = -1;
    }
    if (act.takeControl && world_.find(*act.takeControl) && !world_.find(*act.takeControl)->scripted()) {
        if (keyboardId_ >= 0) hub_.unassign(keyboardId_);
        keyboardId_ = *act.takeControl;
        keyboard_->reset();
        hub_.assign(keyboardId_, keyboard_);
    }
    if (act.removeVehicle) world_.remove(*act.removeVehicle);
    if (act.crashHold) world_.setCrashHoldSeconds(*act.crashHold);
    if (act.clearWrecks && world_.clearWrecks() > 0) {
        if (selected_ >= 0 && !world_.find(selected_)) selected_ = -1;
        curr_ = prev_ = makeSnapshot(world_);  // show it now, also while paused
    }
    if (act.fitView) {
        settings_.followSelected = false;
        camera_.fit(road_);
    }
}

void Viewer::drawScene(const WorldSnapshot& view, const std::optional<Perception>& perception) {
    ClearBackground(col::background);
    BeginMode2D(camera_.get());
    roadRenderer_.drawWorld(settings_, camera_);
    if (perception) debugRenderer_.drawWorld(*perception, view, settings_, camera_);
    vehicleRenderer_.drawWorld(view, settings_, camera_, selected_, keyboardId_);
    if (settings_.showEffects) effects_.drawWorld();
    EndMode2D();

    roadRenderer_.drawLabels(settings_, camera_);
    vehicleRenderer_.drawLabels(view, settings_, camera_);
    if (perception) debugRenderer_.drawLabels(*perception, view, settings_, camera_);
}

void Viewer::record() {
    const int fps = std::max(cfg_.recordFps, 1);
    const int frames = static_cast<int>(std::lround(cfg_.recordSeconds * static_cast<float>(fps)));
    const int w = GetRenderWidth() & ~1, h = GetRenderHeight() & ~1;
    const float dt = settings_.dt;
    const float frameDt = 1.0f / static_cast<float>(fps);

    std::string cmd = "ffmpeg -y -loglevel error -f rawvideo -pixel_format rgba -video_size " + std::to_string(w) +
                      "x" + std::to_string(h) + " -framerate " + std::to_string(fps) +
                      " -i - -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p \"" + cfg_.recordPath + "\"";
#ifdef _WIN32
    FILE* pipe = _popen(cmd.c_str(), "wb");
#else
    FILE* pipe = popen(cmd.c_str(), "w");
#endif
    if (!pipe) throw std::runtime_error("could not start ffmpeg (is it installed and on the PATH?)");
    std::printf("recording %d frames (%.0f s at %d fps) to %s\n", frames, cfg_.recordSeconds, fps,
                cfg_.recordPath.c_str());

    camera_.fit(road_);
    int f = 0;
    bool ok = true;
    for (; f < frames && !WindowShouldClose() && ok; ++f) {
        accumulator_ += frameDt;
        while (accumulator_ >= dt) {
            stepSim();
            accumulator_ -= dt;
        }
        WorldSnapshot view = interpolate(prev_, curr_, accumulator_ / dt);
        effects_.update(frameDt);

        BeginDrawing();
        drawScene(view, std::nullopt);
        // Caption: what this is, simulation time, how the traffic is doing.
        TypeCounters total = counters_.total();
        char hud[256];
        std::snprintf(hud, sizeof hud,
                      "t = %5.1f s   vehicles %d   exited %d   crashed %d   off-road %d   stuck %d   timed out %d",
                      world_.time(), static_cast<int>(world_.vehicles().size()), total.exited, total.crashed,
                      total.offRoad, total.stuck, total.timedOut);
        DrawRectangle(0, 0, w, 52, Fade(BLACK, 0.55f));
        if (!cfg_.caption.empty()) DrawText(cfg_.caption.c_str(), 14, 6, 20, col::label);
        DrawText(hud, 14, 30, 16, Fade(col::label, 0.85f));
        rlDrawRenderBatchActive();  // draw what is still batched (the caption) before reading the pixels
        unsigned char* pixels = rlReadScreenPixels(w, h);
        ok = std::fwrite(pixels, 1, static_cast<size_t>(w) * h * 4, pipe) == static_cast<size_t>(w) * h * 4;
        MemFree(pixels);
        EndDrawing();

        if (f % fps == 0) {
            char title[96];
            std::snprintf(title, sizeof title, "traffic_ppo - recording %d%%", 100 * f / std::max(frames, 1));
            SetWindowTitle(title);
        }
    }
#ifdef _WIN32
    int rc = _pclose(pipe);
#else
    int rc = pclose(pipe);
#endif
    if (!ok || rc != 0) throw std::runtime_error("ffmpeg failed while writing " + cfg_.recordPath);
    if (f < frames) std::printf("recording stopped early (window closed): %.1f s saved to %s\n",
                                static_cast<float>(f) / static_cast<float>(fps), cfg_.recordPath.c_str());
    else std::printf("saved %s\n", cfg_.recordPath.c_str());
}

void Viewer::draw(const WorldSnapshot& view, UiActions& act) {
    std::optional<Perception> perception;
    if (const Vehicle* v = selected_ >= 0 ? world_.find(selected_) : nullptr; v && !v->scripted())
        perception = world_.perceive(selected_, settings_.perception);

    BeginDrawing();
    drawScene(view, perception);
    if (settings_.paused) DrawText("PAUSED", GetScreenWidth() / 2 - 40, 12, 20, col::label);
    if (keyboardId_ >= 0)
        DrawText("Keyboard: W/S throttle-brake  A/D steer  1-3 next lane  Esc release", 330, GetScreenHeight() - 26,
                 16, col::keyboardCar);

    rlImGuiBegin();
    ImGui::DockSpaceOverViewport(0, nullptr, ImGuiDockNodeFlags_PassthruCentralNode);
    SimInfo info;
    info.time = world_.time();
    info.vehicles = static_cast<int>(world_.vehicles().size());
    info.counters = counters_;
    info.seed = seed_;
    info.stepsLastFrame = stepsLastFrame_;
    info.crashHold = world_.crashHoldSeconds();
    info.limits = limits_.limits();
    for (const Vehicle& v : world_.vehicles()) info.wrecks += v.crashed ? 1 : 0;
    drawSimPanel(settings_, info, act);
    // One "Spawner" window for the traffic: the source switch, then the random spawner's settings or the video file.
    settings_.highlightSpawn = -1;
    ImGui::SetNextWindowPos({320, 10}, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize({360, 600}, ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Spawner")) {
        int source = randomTraffic_ ? 1 : 0;
        if (ImGui::RadioButton("Video demand", &source, 0) && randomTraffic_) act.randomTraffic = false;
        ImGui::SetItemTooltip("Replay a real video: every tracked vehicle enters where and when it was seen");
        ImGui::SameLine();
        if (ImGui::RadioButton("Random spawner", &source, 1) && !randomTraffic_) act.randomTraffic = true;
        ImGui::SetItemTooltip("Random arrivals at the street's spawn points, set by the numbers below");
        ImGui::Separator();
        if (randomTraffic_) {
            drawSpawnerSettings(spawner_.config(), spawner_.status(), cfg_.trafficPath, trafficMessage_, settings_, act);
        } else {
            ImGui::TextUnformatted("Video file");
            ImGui::SetNextItemWidth(-1);
            const bool enter = ImGui::InputText("##tracking", trackingPath_, sizeof trackingPath_, ImGuiInputTextFlags_EnterReturnsTrue);
            ImGui::SetItemTooltip("A video's tracks (*.trajectories.json) or a demand file (*.demand.json)");
            ImGui::BeginDisabled(converting_.valid());
            if (ImGui::Button("Browse...")) {
                if (auto f = openFileDialog("Video to play", "Video tracks", "*.trajectories.json;*.demand.json", trackingPath_)) {
                    std::snprintf(trackingPath_, sizeof trackingPath_, "%s", f->c_str());
                    loadDemand(*f);
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("Play") || enter) loadDemand(trackingPath_);
            ImGui::EndDisabled();
            if (!demandMessage_.empty()) ImGui::TextWrapped("%s", demandMessage_.c_str());
        }
    }
    ImGui::End();
    drawLayersPanel(settings_);
    std::string driverName = "-", driverInfo;
    if (const Controller* c = selected_ >= 0 ? hub_.controllerOf(selected_) : nullptr) {
        driverName = c->name();
        driverInfo = c->describe(selected_);
    }
    drawInspectorPanel(world_, selected_, keyboardId_, driverName, driverInfo, settings_, act);
    rlImGuiEnd();

    EndDrawing();
}

}  // namespace viz
