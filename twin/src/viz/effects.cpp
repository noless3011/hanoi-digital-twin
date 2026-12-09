#include "viz/effects.hpp"

#include <algorithm>

#include "viz/conv.hpp"

namespace viz {

void Effects::add(const std::vector<WorldEvent>& events) {
    for (const WorldEvent& e : events) {
        if (e.type == EventType::Crashed && e.vehicle > e.other) continue;  // one marker per crash pair
        items_.push_back({e.type, e.pos});
    }
}

void Effects::update(float realDt) {
    for (Item& i : items_) i.age += realDt;
    std::erase_if(items_, [](const Item& i) { return i.age >= kLife; });
}

void Effects::drawWorld() const {
    for (const Item& i : items_) {
        float t = i.age / kLife;
        Color c = i.type == EventType::Crashed ? Color{255, 70, 60, 255}
                : i.type == EventType::Exited  ? col::spawn
                                               : Color{255, 160, 40, 255};
        float r = (i.type == EventType::Crashed ? 1.0f + 5.0f * t : 0.5f + 2.5f * t);
        Vector2 p = toRl(i.pos);
        DrawRing(p, r * 0.8f, r, 0, 360, 32, Fade(c, 1.0f - t));
        if (i.type == EventType::Crashed) DrawCircleV(p, 0.8f, Fade(c, 1.0f - t));
    }
}

}  // namespace viz
