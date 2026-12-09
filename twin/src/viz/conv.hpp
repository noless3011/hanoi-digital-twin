#pragma once
// Conversions between the simulation's top-down plane and raylib's 2D world space.
// Unity's ground plane is (x, z) with z "forward"; on screen y points down, so z is flipped.
// Every viz file goes through these helpers: never convert by hand.

#include <raylib.h>

#include <utility>

#include "common.hpp"

namespace viz {

inline Vector2 toRl(tr::Vec2 p) { return {p.x, -p.y}; }
inline tr::Vec2 fromRl(Vector2 p) { return {p.x, -p.y}; }
// Sim heading (rad, CCW from +x in the x-z plane) -> raylib rotation (degrees, clockwise on screen).
inline float toRlDeg(float heading) { return -heading * RAD2DEG; }

// Triangle in sim coordinates; fixes the winding raylib needs (it culls the other one).
inline void drawTriangle(tr::Vec2 a, tr::Vec2 b, tr::Vec2 c, Color col) {
    Vector2 A = toRl(a), B = toRl(b), C = toRl(c);
    float cross = (B.x - A.x) * (C.y - A.y) - (B.y - A.y) * (C.x - A.x);
    if (cross > 0) std::swap(B, C);
    DrawTriangle(A, B, C, col);
}

inline void drawLine(tr::Vec2 a, tr::Vec2 b, float thick, Color col) { DrawLineEx(toRl(a), toRl(b), thick, col); }

// Outline of an oriented rectangle (centre, heading, full length/width).
inline void drawOrientedRectLines(tr::Vec2 c, float heading, float len, float wid, float thick, Color col) {
    tr::Vec2 f = tr::Vec2::fromAngle(heading) * (len * 0.5f), s = tr::Vec2::fromAngle(heading).perp() * (wid * 0.5f);
    tr::Vec2 p[4] = {c + f + s, c + f - s, c - f - s, c - f + s};
    for (int i = 0; i < 4; ++i) drawLine(p[i], p[(i + 1) % 4], thick, col);
}

// Palette
namespace col {
inline constexpr Color background{24, 26, 31, 255};
inline constexpr Color road{58, 61, 68, 255};
inline constexpr Color roadEdge{170, 172, 178, 255};
inline constexpr Color centreLine{220, 190, 70, 200};
inline constexpr Color arrow{120, 124, 132, 255};
inline constexpr Color spawn{80, 200, 120, 255};
inline constexpr Color exit{230, 90, 80, 255};
inline constexpr Color conflict{240, 150, 50, 200};
inline constexpr Color car{90, 160, 230, 255};
inline constexpr Color motorcycle{240, 150, 60, 255};
inline constexpr Color bus{150, 210, 90, 255};
inline constexpr Color keyboardCar{230, 120, 220, 255};
inline constexpr Color selected{255, 255, 255, 255};
inline constexpr Color preview{90, 220, 230, 255};
inline constexpr Color leader{250, 220, 80, 255};
inline constexpr Color yieldTo{240, 80, 70, 255};
inline constexpr Color priority{90, 220, 110, 255};
inline constexpr Color label{230, 230, 235, 255};
}  // namespace col

}  // namespace viz
