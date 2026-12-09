#pragma once
// Human driver. A normal Controller, plugged into ControlHub like IDM or an RL policy.
// Lives in viz/ only because it reads raylib input.
//   W / Up     accelerate        A / Left   steer left
//   S / Down   brake             D / Right  steer right
//   1..3       pick the 1st/2nd/3rd successor lane at the next junction

#include "control/controller.hpp"

namespace viz {

class KeyboardController : public Controller {
public:
    VehicleCommand act(const Perception& p) override;
    std::string name() const override { return "keyboard"; }

    // Disable while ImGui is typing into a text field.
    void setInputEnabled(bool enabled) { enabled_ = enabled; }
    void reset() { steer_ = 0; lastTime_ = -1; }

private:
    bool enabled_ = true;
    float steer_ = 0;       // smoothed steering angle [rad]
    float lastTime_ = -1;
};

}  // namespace viz
