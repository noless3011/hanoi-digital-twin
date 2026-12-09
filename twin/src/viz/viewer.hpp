#pragma once
// Viewer: window + frame loop. Runs the simulation at a fixed dt (decoupled from the frame
// rate), draws interpolated snapshots, and applies UI actions between steps.
//
// Hotkeys: Space pause | N step | R reset | F fit view | C follow selected
//          K keyboard-drive selected | Esc deselect / release
// Mouse:   left click select | right/middle drag pan | wheel zoom

#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

#include "control/control_hub.hpp"
#include "control/idm_controller.hpp"
#include "env/demand.hpp"
#include "env/spawner.hpp"
#include "env/road.hpp"
#include "env/vehicle_specs.hpp"
#include "env/vehicle_limits.hpp"
#include "env/world.hpp"
#include "viz/camera.hpp"
#include "viz/debug_renderer.hpp"
#include "viz/effects.hpp"
#include "viz/keyboard_controller.hpp"
#include "viz/panels.hpp"
#include "viz/road_renderer.hpp"
#include "viz/settings.hpp"
#include "viz/snapshot.hpp"
#include "viz/vehicle_renderer.hpp"

namespace viz {

struct ViewerConfig {
    int width = 1400, height = 850;
    uint64_t seed = 1;
    VehicleSpecs vehicles;                     // each vehicle type's physical parameters
    ControlHub::Factory driverFactory;         // who drives the traffic (empty: IDM)
    float dt = 0.1f;                           // simulation step [s]
    PerceptionConfig perception;               // what drivers see (match the training run's)
    float crashHoldSeconds = 0;                // crashed vehicles stay on the road this long (0: removed)
    bool offRoadOnSurface = false;             // World::setOffRoadOnSurface (the run's env.offRoad)
    VehicleLimits limits;                      // stuck / timeout removal (match the training run's)
    // The traffic: video clips played one after another (env/demand.hpp); R starts them again.
    // onArrival is called for each vehicle that enters (e.g. to preset the choice driver).
    std::vector<std::shared_ptr<const Demand>> demand;
    std::function<void(const DemandPlayer::Entered&)> onArrival;
    // The other traffic source: random arrivals at the street's spawn points (env/spawner.hpp), edited in the
    // Spawner panel and saved to / reloaded from trafficPath. randomTraffic: start with it instead of the video.
    SpawnerConfig spawner;
    // Video demand from a tracking file typed into the Demand panel: a *.trajectories.json is turned into a
    // demand file by `python -m twin.measure.demand` (projectRoot/.venv, the scene's camera-lanes layout in
    // projectRoot/simulation/Assets/StreamingAssets/Traffic/<scene>.camera-lanes.json, output in
    // projectRoot/runs/demand/); a *.demand.json is used as it is.
    std::string projectRoot;
    std::string scene;
    std::string trafficPath = "traffic.json";
    bool randomTraffic = false;

    // Recording: with recordPath set, run() records a video instead of being interactive.
    // Time in the video is simulation time (a fixed step per frame), so a 120 s video shows
    // exactly 120 s of traffic however fast or slow rendering is. Needs ffmpeg on the PATH.
    std::string recordPath;                    // .mp4 to write
    float recordSeconds = 120.0f;
    int recordFps = 30;
    std::string caption;                       // shown in the video's corner
};

class Viewer {
public:
    // `road` must outlive the Viewer. Opens the window.
    Viewer(const RoadNetwork& road, ViewerConfig cfg = {});
    ~Viewer();
    Viewer(const Viewer&) = delete;
    Viewer& operator=(const Viewer&) = delete;

    void run();  // until the window is closed

private:
    void handleInput(UiActions& act);
    void stepSim();
    void applyActions(const UiActions& act);
    void reset(uint64_t seed);
    void draw(const WorldSnapshot& view, UiActions& act);
    void drawScene(const WorldSnapshot& view, const std::optional<Perception>& perception);
    void record();

    const RoadNetwork& road_;
    ViewerConfig cfg_;

    // Simulation
    World world_;
    std::unique_ptr<DemandPlayer> player_;
    // the Demand panel's tracking file and its loading (conversion runs in the background)
    char trackingPath_[1024] = {};
    std::string demandMessage_;
    std::future<std::string> converting_;   // the demand file it wrote, or "error: ..."
    void loadDemand(const std::string& path);
    void finishLoading();
    Spawner spawner_;
    bool randomTraffic_ = false;
    std::string trafficMessage_;
    ControlHub hub_;
    std::shared_ptr<KeyboardController> keyboard_;
    int keyboardId_ = -1;
    uint64_t seed_;
    SimCounters counters_;
    std::unordered_map<int, VehicleType> typeOf_;  // for counting events of removed vehicles
    LimitEnforcer limits_;                          // removes stuck / timed-out vehicles as in training

    // View
    VizSettings settings_;
    CameraController camera_;
    RoadRenderer roadRenderer_;
    VehicleRenderer vehicleRenderer_;
    DebugRenderer debugRenderer_;
    Effects effects_;
    WorldSnapshot prev_, curr_;
    float accumulator_ = 0;
    int stepsLastFrame_ = 0;
    int selected_ = -1;
};

}  // namespace viz
