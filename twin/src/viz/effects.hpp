#pragma once
// Short-lived markers for world events (crash, exit, off-road). Ages in real time,
// so they fade out even while the simulation is paused.

#include <vector>

#include "env/world.hpp"

namespace viz {

class Effects {
public:
    void add(const std::vector<WorldEvent>& events);
    void update(float realDt);
    void drawWorld() const;
    void clear() { items_.clear(); }

private:
    struct Item {
        EventType type;
        tr::Vec2 pos;
        float age = 0;
    };
    static constexpr float kLife = 1.5f;  // [s]
    std::vector<Item> items_;
};

}  // namespace viz
