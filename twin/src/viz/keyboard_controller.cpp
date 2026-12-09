#include "viz/keyboard_controller.hpp"

#include <raylib.h>

#include <algorithm>
#include <cmath>

namespace viz {

namespace {
constexpr float kSteerRate = 1.5f;    // wheel turn speed while a key is held [rad/s]
constexpr float kCentreRate = 3.0f;   // self-centering speed [rad/s]
constexpr float kRollingDecel = 0.4f; // deceleration with no pedal [m/s²]

bool down(int a, int b) { return IsKeyDown(a) || IsKeyDown(b); }
}  // namespace

VehicleCommand KeyboardController::act(const Perception& p) {
    float dt = lastTime_ < 0 ? 0.0f : std::max(0.0f, p.time - lastTime_);
    lastTime_ = p.time;

    VehicleCommand cmd;
    cmd.accel = -kRollingDecel;
    float steerInput = 0;

    if (enabled_) {
        if (down(KEY_W, KEY_UP)) cmd.accel = 0.8f * p.params.maxAccel;
        if (down(KEY_S, KEY_DOWN)) cmd.accel = -0.7f * p.params.maxDecel;
        if (down(KEY_A, KEY_LEFT)) steerInput += 1;
        if (down(KEY_D, KEY_RIGHT)) steerInput -= 1;
        for (int i = 0; i < 3; ++i)
            if (IsKeyDown(KEY_ONE + i) && i < static_cast<int>(p.nextLaneOptions.size()))
                cmd.nextLane = p.nextLaneOptions[static_cast<size_t>(i)];
    }

    float target = steerInput * 0.8f * p.params.maxSteer;
    float rate = steerInput != 0 ? kSteerRate : kCentreRate;
    float delta = std::clamp(target - steer_, -rate * dt, rate * dt);
    steer_ += delta;
    cmd.steer = steer_;
    return cmd;
}

}  // namespace viz
