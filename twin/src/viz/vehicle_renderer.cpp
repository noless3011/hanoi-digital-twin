#include "viz/vehicle_renderer.hpp"

#include <algorithm>
#include <string>

#include "viz/conv.hpp"

namespace viz {

namespace {

constexpr Color kWheel{20, 20, 22, 255};

// Filled oriented rectangle centred at c.
void drawBox(tr::Vec2 c, float heading, float len, float wid, Color color) {
    Vector2 p = toRl(c);
    DrawRectanglePro({p.x, p.y, len, wid}, {len * 0.5f, wid * 0.5f}, toRlDeg(heading), color);
}

Color typeColor(VehicleType t) {
    switch (t) {
        case VehicleType::Motorcycle: return col::motorcycle;
        case VehicleType::Bus: return col::bus;
        case VehicleType::Car: break;
    }
    return col::car;
}

Color bodyColor(const VehicleView& v, const VizSettings& s, int keyboardId) {
    if (v.id == keyboardId && s.colorMode != ColorMode::Speed) return col::keyboardCar;
    switch (s.colorMode) {
        case ColorMode::Speed: {
            float t = std::clamp(v.speed / std::max(v.maxSpeed, 0.1f), 0.0f, 1.0f);
            return ColorLerp(Color{220, 70, 60, 255}, Color{80, 210, 110, 255}, t);
        }
        case ColorMode::Controller: return col::car;
        case ColorMode::Type: break;
    }
    return typeColor(v.type);
}

// Axles sit +-wheelbase/2 from the centre; front wheels turn with the steering angle.
void drawCar(const VehicleView& v, Color body) {
    tr::Vec2 f = tr::Vec2::fromAngle(v.heading), side = f.perp();
    float L = v.length, W = v.width, hb = v.wheelbase * 0.5f;
    for (float sx : {-1.0f, 1.0f}) {
        drawBox(v.pos - f * hb + side * (sx * W * 0.45f), v.heading, L * 0.16f, W * 0.2f, kWheel);
        drawBox(v.pos + f * hb + side * (sx * W * 0.45f), v.heading + v.steer, L * 0.16f, W * 0.2f, kWheel);
    }
    drawBox(v.pos, v.heading, L * 0.96f, W * 0.86f, body);
    drawBox(v.pos + f * (L * 0.17f), v.heading, L * 0.16f, W * 0.7f, ColorBrightness(body, -0.55f));  // windshield
}

// Two in-line wheels, slim body, rider's helmet.
void drawMotorcycle(const VehicleView& v, Color body) {
    tr::Vec2 f = tr::Vec2::fromAngle(v.heading);
    float L = v.length, W = v.width, hb = v.wheelbase * 0.5f;
    drawBox(v.pos - f * hb, v.heading, L * 0.28f, W * 0.25f, kWheel);
    drawBox(v.pos + f * hb, v.heading + v.steer, L * 0.28f, W * 0.25f, kWheel);
    drawBox(v.pos, v.heading, L * 0.7f, W * 0.45f, body);
    drawBox(v.pos + f * (hb * 0.9f), v.heading + v.steer, W * 0.12f, W * 0.95f, ColorBrightness(body, -0.4f));  // handlebar
    DrawCircleV(toRl(v.pos - f * (L * 0.05f)), W * 0.3f, ColorBrightness(body, 0.35f));                     // helmet
}

// Long body, windshield at the front, a row of windows down each side.
void drawBus(const VehicleView& v, Color body) {
    tr::Vec2 f = tr::Vec2::fromAngle(v.heading), side = f.perp();
    float L = v.length, W = v.width, hb = v.wheelbase * 0.5f;
    for (float sx : {-1.0f, 1.0f}) {
        drawBox(v.pos - f * hb + side * (sx * W * 0.45f), v.heading, 1.0f, W * 0.18f, kWheel);
        drawBox(v.pos + f * hb + side * (sx * W * 0.45f), v.heading + v.steer, 1.0f, W * 0.18f, kWheel);
    }
    drawBox(v.pos, v.heading, L * 0.98f, W * 0.9f, body);
    Color glass = ColorBrightness(body, -0.55f);
    drawBox(v.pos + f * (L * 0.46f), v.heading, L * 0.04f, W * 0.8f, glass);  // windshield
    constexpr int kWindows = 6;
    for (int i = 0; i < kWindows; ++i) {
        float x = -L * 0.38f + (static_cast<float>(i) + 0.5f) * (L * 0.76f / kWindows);
        for (float sx : {-1.0f, 1.0f})
            drawBox(v.pos + f * x + side * (sx * W * 0.33f), v.heading, L * 0.09f, W * 0.12f, glass);
    }
}

}  // namespace

void VehicleRenderer::drawWorld(const WorldSnapshot& snap, const VizSettings& s, const CameraController& cam,
                                int selectedId, int keyboardId) const {
    for (const VehicleView& v : snap.vehicles) {
        Color body = bodyColor(v, s, keyboardId);
        if (v.crashed) body = ColorLerp(body, Color{70, 70, 74, 255}, 0.7f);  // a wreck: greyed out
        if (v.scripted) body = ColorLerp(body, Color{120, 122, 128, 255}, 0.6f);  // a recording: faded
        switch (v.type) {
            case VehicleType::Car: drawCar(v, body); break;
            case VehicleType::Motorcycle: drawMotorcycle(v, body); break;
            case VehicleType::Bus: drawBus(v, body); break;
        }

        tr::Vec2 f = tr::Vec2::fromAngle(v.heading);
        if (v.crashed) {  // red cross over the wreck
            tr::Vec2 side = f.perp();
            float hl = v.length * 0.45f, hw = v.width * 0.45f;
            drawLine(v.pos - f * hl - side * hw, v.pos + f * hl + side * hw, cam.px(2.5f), Color{235, 60, 50, 255});
            drawLine(v.pos - f * hl + side * hw, v.pos + f * hl - side * hw, cam.px(2.5f), Color{235, 60, 50, 255});
        }
        if (s.showVelocity && v.speed > 0.05f)
            drawLine(v.pos, v.pos + f * (v.speed * 0.5f), cam.px(2.0f), Fade(col::label, 0.8f));  // 0.5 s ahead

        if (v.scripted)  // a recording: light outline
            drawOrientedRectLines(v.pos, v.heading, v.length + 0.2f, v.width + 0.2f, cam.px(1.0f),
                                  Color{205, 207, 212, 200});
        if (v.id == selectedId)
            drawOrientedRectLines(v.pos, v.heading, v.length + 0.5f, v.width + 0.5f, cam.px(2.0f), col::selected);
    }
}

void VehicleRenderer::drawLabels(const WorldSnapshot& snap, const VizSettings& s, const CameraController& cam) const {
    if (!s.showIds) return;
    for (const VehicleView& v : snap.vehicles) {
        Vector2 p = cam.worldToScreen(v.pos);
        std::string txt = std::to_string(v.id);
        DrawText(txt.c_str(), static_cast<int>(p.x) - MeasureText(txt.c_str(), 10) / 2, static_cast<int>(p.y) - 18, 10,
                 col::label);
    }
}

}  // namespace viz
