#pragma once
// Shared math types for the environment, PPO and visualisation.
// Header-only, no graphics dependency (raylib has its own global Vector2/Vector3,
// so ours live in namespace `tr` as Vec2/Vec3 to avoid name clashes).

#include <cmath>
#include <ostream>

namespace tr {

inline constexpr float kEpsilon = 1e-6f;
inline constexpr float kPi = 3.14159265358979323846f;

// ---------------------------------------------------------------------------
// Vec2
// ---------------------------------------------------------------------------
struct Vec2 {
    float x = 0, y = 0;

    constexpr Vec2() = default;
    constexpr Vec2(float x_, float y_) : x(x_), y(y_) {}

    constexpr Vec2 operator-() const { return {-x, -y}; }
    constexpr Vec2 operator+(Vec2 o) const { return {x + o.x, y + o.y}; }
    constexpr Vec2 operator-(Vec2 o) const { return {x - o.x, y - o.y}; }
    constexpr Vec2 operator*(float s) const { return {x * s, y * s}; }
    constexpr Vec2 operator/(float s) const { return {x / s, y / s}; }
    constexpr Vec2& operator+=(Vec2 o) { x += o.x; y += o.y; return *this; }
    constexpr Vec2& operator-=(Vec2 o) { x -= o.x; y -= o.y; return *this; }
    constexpr Vec2& operator*=(float s) { x *= s; y *= s; return *this; }
    constexpr Vec2& operator/=(float s) { x /= s; y /= s; return *this; }
    constexpr bool operator==(const Vec2&) const = default;

    constexpr float dot(Vec2 o) const { return x * o.x + y * o.y; }
    // 2D cross product (z of the 3D cross): > 0 if o is counter-clockwise from this.
    constexpr float cross(Vec2 o) const { return x * o.y - y * o.x; }
    constexpr float lengthSq() const { return dot(*this); }
    float length() const { return std::sqrt(lengthSq()); }

    // Unit vector; returns {0,0} for (near-)zero vectors instead of NaN.
    Vec2 normalized() const {
        float l = length();
        return l > kEpsilon ? *this / l : Vec2{};
    }
    // Perpendicular, rotated +90° (counter-clockwise in a y-up frame).
    constexpr Vec2 perp() const { return {-y, x}; }
    // Rotate by `rad` radians (counter-clockwise in a y-up frame).
    Vec2 rotated(float rad) const {
        float c = std::cos(rad), s = std::sin(rad);
        return {x * c - y * s, x * s + y * c};
    }
    // Heading angle in radians, atan2(y, x), in (-pi, pi].
    float angle() const { return std::atan2(y, x); }

    static Vec2 fromAngle(float rad, float len = 1.0f) { return {std::cos(rad) * len, std::sin(rad) * len}; }
};

constexpr Vec2 operator*(float s, Vec2 v) { return v * s; }

inline float distance(Vec2 a, Vec2 b) { return (a - b).length(); }
constexpr float distanceSq(Vec2 a, Vec2 b) { return (a - b).lengthSq(); }
constexpr Vec2 lerp(Vec2 a, Vec2 b, float t) { return a + (b - a) * t; }
constexpr float dot(Vec2 a, Vec2 b) { return a.dot(b); }
constexpr float cross(Vec2 a, Vec2 b) { return a.cross(b); }
// Signed angle from a to b in radians, in (-pi, pi].
inline float signedAngle(Vec2 a, Vec2 b) { return std::atan2(a.cross(b), a.dot(b)); }

inline std::ostream& operator<<(std::ostream& os, Vec2 v) {
    return os << '(' << v.x << ", " << v.y << ')';
}

// ---------------------------------------------------------------------------
// Vec3
// ---------------------------------------------------------------------------
struct Vec3 {
    float x = 0, y = 0, z = 0;

    constexpr Vec3() = default;
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    constexpr Vec3 operator-() const { return {-x, -y, -z}; }
    constexpr Vec3 operator+(Vec3 o) const { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(Vec3 o) const { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    constexpr Vec3& operator+=(Vec3 o) { x += o.x; y += o.y; z += o.z; return *this; }
    constexpr Vec3& operator-=(Vec3 o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    constexpr Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
    constexpr Vec3& operator/=(float s) { x /= s; y /= s; z /= s; return *this; }
    constexpr bool operator==(const Vec3&) const = default;

    constexpr float dot(Vec3 o) const { return x * o.x + y * o.y + z * o.z; }
    constexpr Vec3 cross(Vec3 o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    constexpr float lengthSq() const { return dot(*this); }
    float length() const { return std::sqrt(lengthSq()); }

    // Unit vector; returns {0,0,0} for (near-)zero vectors instead of NaN.
    Vec3 normalized() const {
        float l = length();
        return l > kEpsilon ? *this / l : Vec3{};
    }

    // Top-down projection of a Unity world point (y is up): (x, z).
    // This is the 2D plane the traffic simulation runs in.
    constexpr Vec2 xz() const { return {x, z}; }
};

constexpr Vec3 operator*(float s, Vec3 v) { return v * s; }

inline float distance(Vec3 a, Vec3 b) { return (a - b).length(); }
constexpr float distanceSq(Vec3 a, Vec3 b) { return (a - b).lengthSq(); }
constexpr Vec3 lerp(Vec3 a, Vec3 b, float t) { return a + (b - a) * t; }
constexpr float dot(Vec3 a, Vec3 b) { return a.dot(b); }
constexpr Vec3 cross(Vec3 a, Vec3 b) { return a.cross(b); }

inline std::ostream& operator<<(std::ostream& os, Vec3 v) {
    return os << '(' << v.x << ", " << v.y << ", " << v.z << ')';
}

}  // namespace tr
