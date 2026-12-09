#include "control/choice_controller.hpp"

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "ppo/observation.hpp"

namespace {

// Constants of twin/behaviour/choice.py.
constexpr int ACC_LEVELS = 6;
constexpr int LAT_LEVELS = 5;
constexpr std::array<float, LAT_LEVELS> LATERAL{-1.0f, -0.3f, 0.0f, 0.3f, 1.0f};  // share of vlat
constexpr int K = ACC_LEVELS * LAT_LEVELS;  // candidate actions
constexpr int M = 5;                        // TIME_SAMPLES: prediction points over tau
constexpr float HIT_COST = 3.0f;            // added risk when bodies would overlap
constexpr float EFFORT = 0.05f;             // weight of effort
constexpr float STICK = 0.03f;              // bonus for repeating the last action
constexpr float EDGE = 5.0f;                // cost per m2 beyond the road edge
constexpr float CAUTION_SPREAD = 0.3f;      // log-normal sigma of caution between drivers
constexpr float MAX_SIDE_SLIP = 0.5f;       // sideways speed <= this share of forward speed,
constexpr float SHUFFLE = 0.2f;             //   plus this much (m/s)
constexpr float RELAX_S = 0.5f;             // time to close the last gap to the desired speed
constexpr float WAIT_SPEED = 0.5f;          // below this a driver is waiting (m/s)
constexpr float MAX_IMPATIENCE = 5.0f;
constexpr float LATERAL_REACH_M = 14.0f;    // vehicles further aside are not considered
constexpr float STANDING_SPEED = 1.0f;      // slower than this, a vehicle is an obstacle to steer round
constexpr float KEEP_CLEAR = 2.0f;          // weight of resting in a waiting crosser's way (x w_risk)
constexpr float KEEP_CLEAR_M = 4.0f;        // how far ahead of a waiting crosser is kept clear (m)
constexpr float CROSSER_SPEED = 2.0f;       // a crossing vehicle slower than this is waiting (m/s)
constexpr float REST_SPEED = 1.0f;          // ending an action slower than this is coming to rest
// Engine constants (twin/engine.py)
constexpr float NEAR_FRAME_M = 8.0f;        // gaps to vehicles this close are also measured straight ahead

// Driver bookkeeping (not in the twin)
constexpr float FORGET_AFTER_S = 5.0f;      // drop drivers not seen for this long

float sq(float x) { return x * x; }
float clamp01(float x) { return std::clamp(x, 0.0f, 1.0f); }

float* field(ChoiceParams& p, const std::string& name) {
    if (name == "v0") return &p.v0;
    if (name == "v0_spread") return &p.v0_spread;
    if (name == "v0_seen") return &p.v0_seen;
    if (name == "a") return &p.a;
    if (name == "b") return &p.b;
    if (name == "T") return &p.T;
    if (name == "s0") return &p.s0;
    if (name == "clat") return &p.clat;
    if (name == "vlat") return &p.vlat;
    if (name == "w_pos") return &p.w_pos;
    if (name == "tau") return &p.tau;
    if (name == "w_risk") return &p.w_risk;
    if (name == "T_imp") return &p.T_imp;
    return nullptr;
}

// The twin's built-in per-kind ratios (params.py RATIOS), for files that don't list their own.
void setDefaultRatios(ChoiceModelConfig& cfg) {
    auto& car = cfg.ratios[static_cast<size_t>(index(VehicleType::Car))];
    car = {{"v0", 0.95f}, {"a", 0.8f}, {"T", 1.4f}, {"s0", 2.0f}, {"clat", 1.6f}, {"vlat", 0.6f}};
    auto& bus = cfg.ratios[static_cast<size_t>(index(VehicleType::Bus))];
    bus = {{"v0", 0.8f}, {"a", 0.55f}, {"T", 1.8f}, {"s0", 2.5f}, {"clat", 2.0f}, {"vlat", 0.45f}};
}

}  // namespace

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

ChoiceParams ChoiceModelConfig::forType(VehicleType t) const {
    ChoiceParams p = base;
    for (const auto& [name, ratio] : ratios[static_cast<size_t>(index(t))])
        if (float* f = field(p, name)) *f *= ratio;
    return p;
}

ChoiceModelConfig ChoiceModelConfig::load(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("ChoiceModelConfig: cannot open " + path.string());
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(f);
    } catch (const nlohmann::json::parse_error& e) {
        throw std::runtime_error("ChoiceModelConfig: parse error in " + path.string() + ": " + e.what());
    }
    std::string schema = j.value("schema", "");
    if (schema != "twin-params" && schema != "twin-choice-params")
        throw std::runtime_error("ChoiceModelConfig: " + path.string() + " is not a twin parameter file");

    ChoiceModelConfig cfg;
    cfg.model = j.value("model", "choice");
    setDefaultRatios(cfg);
    // Values not in the file keep the twin's defaults (choice-core: v0_spread, vlat, T_imp).
    for (const auto& [name, value] : j.at("values").items()) {
        float* fld = field(cfg.base, name);
        if (!fld) throw std::runtime_error("ChoiceModelConfig: unknown parameter \"" + name + "\"");
        *fld = value.get<float>();
    }
    if (j.contains("ratios")) {
        for (VehicleType t : kVehicleTypes) {
            auto it = j["ratios"].find(toString(t));
            if (it == j["ratios"].end()) continue;
            auto& r = cfg.ratios[static_cast<size_t>(index(t))];
            for (const auto& [name, value] : it->items()) {
                if (!field(cfg.base, name)) throw std::runtime_error("ChoiceModelConfig: unknown ratio \"" + name + "\"");
                r[name] = value.get<float>();  // file ratios override the defaults, like ParamSet
            }
        }
    }
    return cfg;
}

// ---------------------------------------------------------------------------
// Controller
// ---------------------------------------------------------------------------

ChoiceController::ChoiceController(ChoiceModelConfig cfg, uint64_t seed, ChoiceOptions options)
    : cfg_(std::move(cfg)), options_(options), rng_(seed) {}

std::string ChoiceController::name() const {
    std::string s = "choice (" + cfg_.model;
    if (!options_.randomDrivers) s += ", identical drivers";
    if (options_.observedOnly) s += ", sees what the networks see";
    if (options_.drivableEdges) s += ", whole paved road";
    return s + ")";
}

void ChoiceController::preset(int vehicleId, std::optional<float> seenSpeed, std::optional<float> offset) {
    presets_[vehicleId] = {seenSpeed, offset};
}

const ChoiceController::Decision* ChoiceController::lastDecision(int vehicleId) const {
    auto it = drivers_.find(vehicleId);
    return it == drivers_.end() ? nullptr : &it->second.decision;
}

std::string ChoiceController::describe(int vehicleId) const {
    auto it = drivers_.find(vehicleId);
    if (it == drivers_.end() || it->second.decision.action < 0) return {};
    static const char* accNames[] = {"brake hard", "brake", "ease off", "hold", "speed up", "accelerate"};
    static const char* latNames[] = {"right", "slightly right", "straight", "slightly left", "left"};
    const Driver& d = it->second;
    const Decision& c = d.decision;
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "choice  %s, %s\nacc %+.2f  sideways %+.2f m/s  cost %.3f\n"
                  "desired %.1f m/s  caution %.2f  waited %.1f s",
                  accNames[c.action / LAT_LEVELS], latNames[c.action % LAT_LEVELS], c.acc, c.vd, c.cost, d.prm.v0,
                  d.caution, d.wait);
    return buf;
}

float ChoiceController::urge(const Driver& d) const {
    return std::min(1.0f + d.wait / d.prm.T_imp, MAX_IMPATIENCE);
}

void ChoiceController::forgetStale(float now) {
    if (now < lastPrune_) {  // the world was reset: ids are reused
        drivers_.clear();
        lastPrune_ = now;
        return;
    }
    if (now - lastPrune_ < 1.0f) return;
    lastPrune_ = now;
    std::erase_if(drivers_, [&](const auto& kv) { return kv.second.lastTime < now - FORGET_AFTER_S; });
}

// sample_driver(): desired speed and caution drawn once, plus a preferred position across the road.
ChoiceController::Driver& ChoiceController::driverFor(const Perception& p) {
    auto it = drivers_.find(p.id);
    if (it != drivers_.end() && it->second.lastTime <= p.time) return it->second;

    Driver d;
    d.prm = cfg_.forType(p.params.type);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    float uPos = 0.5f;  // identical drivers: the type's desired speed, caution 1, middle of the lane
    if (options_.randomDrivers) {
        d.prm.v0 *= std::exp(d.prm.v0_spread * normal(rng_));
        d.caution = std::exp(CAUTION_SPREAD * normal(rng_));
        uPos = uniform(rng_);
    }
    float right = -p.laneWidth * 0.5f, left = p.laneWidth * 0.5f, w = p.params.width;
    float lo = right + w / 2, hi = left - w / 2;
    float dPref = lo + (hi - lo) * (0.15f + 0.7f * uPos);
    if (auto pr = presets_.find(p.id); pr != presets_.end()) {  // a vehicle from video
        if (pr->second.seenSpeed) d.prm.v0 = d.prm.v0_seen * *pr->second.seenSpeed;
        if (pr->second.offset) dPref = std::clamp(*pr->second.offset, std::min(lo, hi), std::max(lo, hi));  // its side, in the lane
        presets_.erase(pr);
    }
    d.pref = (dPref - right) / std::max(left - right, 1e-6f);
    return drivers_[p.id] = d;
}

// Lane width `x` metres ahead along the path.
static float widthAhead(const Perception& p, float x) {
    const auto& w = p.pathPreviewWidth;
    if (w.empty() || x < 1.0f) return p.laneWidth;
    float step = p.pathPreview.size() > 1 ? (p.pathPreview[1] - p.pathPreview[0]).length() : 1.0f;
    size_t k = static_cast<size_t>(std::lround(x / std::max(step, 0.1f))) - 1;
    return w[std::min(k, w.size() - 1)];
}

// Steering that produces sideways speed vd: pure pursuit towards the point on the path ahead,
// shifted sideways to where the vehicle would be after driving there at vd.
float ChoiceController::steerFor(const Perception& p, float vd) const {
    const auto& q = p.pathPreview;
    if (q.size() < 3) return 0;
    float step = std::max((q[1] - q[0]).length(), 0.1f);
    float lookahead = std::max(2.0f + 0.3f * p.speed, 0.8f * p.params.wheelbase + 1.0f);
    int idx = std::clamp(static_cast<int>(std::lround(lookahead / step)) - 1, 1, static_cast<int>(q.size()) - 2);
    tr::Vec2 dir = (q[static_cast<size_t>(idx) + 1] - q[static_cast<size_t>(idx) - 1]).normalized();
    float along = static_cast<float>(idx + 1) * step;
    float vRoute = std::max(p.speed * std::cos(p.headingError), 1.0f);
    float dTarget = p.lateralOffset + vd * along / vRoute;
    tr::Vec2 target = q[static_cast<size_t>(idx)] + dir.perp() * dTarget;
    float d2 = target.lengthSq();
    if (d2 < 1e-4f) return 0;
    return std::atan(p.params.wheelbase * 2.0f * target.y / d2);
}

VehicleCommand ChoiceController::act(const Perception& p) {
    forgetStale(p.time);
    Driver& dr = driverFor(p);
    const ChoiceParams& P = dr.prm;

    // after_move() of the previous step: time spent waiting.
    float dt = dr.lastTime >= 0 && p.time > dr.lastTime ? p.time - dr.lastTime : 0.0f;
    if (dt > 0) dr.wait = p.speed < WAIT_SPEED ? dr.wait + dt : std::max(dr.wait - 2 * dt, 0.0f);
    dr.lastTime = p.time;
    const float stepDt = dt > 0 ? dt : 0.1f;

    // ---- own state in route coordinates
    const float psi = p.headingError;
    const float v = std::max(p.speed * std::cos(psi), 0.0f);  // speed along the route
    const float d = p.lateralOffset;
    const float L = p.params.length, W = p.params.width;
    const float tiltSin = std::abs(std::sin(psi));
    const float half = W / 2 * std::sqrt(1 - tiltSin * tiltSin) + L / 2 * tiltSin;
    const float horizon = std::max(30.0f, 4 * v + 10);
    const tr::Vec2 tanI = tr::Vec2::fromAngle(p.heading - psi), nrmI = tanI.perp();
    const float v0 = P.v0, a = P.a, b = P.b, tau = P.tau;

    // ---- candidate actions: (acceleration, speed it stops changing at) x sideways speed
    std::array<float, M> t{};
    for (int m = 0; m < M; ++m) t[m] = tau * static_cast<float>(m + 1) / M;
    // Clipped to what this vehicle can do, so the predictions match what the World will execute.
    auto feasible = [&](float x) { return std::clamp(x, -p.params.maxDecel, p.params.maxAccel); };
    const std::array<float, ACC_LEVELS> acc6{feasible(-2 * b), feasible(-b), feasible(-0.4f * b), 0.0f,
                                             feasible(0.5f * a), feasible(a)};
    const std::array<float, ACC_LEVELS> lim6{0.0f, 0.0f, v > v0 ? v0 : 0.0f, v, std::max(v, v0), std::max(v, v0)};

    std::array<float, K> acc{}, lim{}, vd{}, vEnd{}, dEnd{}, dsEnd{}, cost{};
    std::array<std::array<float, M>, K> ds{}, vt{}, dT{};
    for (int ai = 0; ai < ACC_LEVELS; ++ai) {
        for (int li = 0; li < LAT_LEVELS; ++li) {
            int k = ai * LAT_LEVELS + li;
            acc[k] = acc6[ai];
            lim[k] = lim6[ai];
            float tChange = acc[k] != 0 ? (lim[k] - v) / acc[k] : std::numeric_limits<float>::infinity();
            for (int m = 0; m < M; ++m) {
                float tt = std::min(t[m], tChange);
                ds[k][m] = v * tt + acc[k] * tt * tt / 2 + lim[k] * (t[m] - tt);
                vt[k][m] = v + acc[k] * tt;
            }
            vEnd[k] = vt[k][M - 1];
            dsEnd[k] = ds[k][M - 1];
            float vMean = ds[k][M - 1] / tau;
            float slip = SHUFFLE + MAX_SIDE_SLIP * vMean;
            vd[k] = std::clamp(LATERAL[li] * P.vlat, -slip, slip);
            for (int m = 0; m < M; ++m) dT[k][m] = d + vd[k] * t[m];
            dEnd[k] = dT[k][M - 1];
        }
    }

    // ---- progress, position, effort
    const float u = urge(dr);
    const float wAhead = widthAhead(p, v * tau / 2);
    const float right = -wAhead / 2, left = wAhead / 2;
    const bool paved = options_.drivableEdges && (p.roadLeft > 0 || p.roadRight > 0);
    const float lo = (paved ? d - p.roadRight : right) + half, hi = (paved ? d + p.roadLeft : left) - half;
    const float target = right + dr.pref * (left - right);  // its own lane in either case
    const float outsideNow = std::max(lo - d, 0.0f) + std::max(d - hi, 0.0f);
    for (int k = 0; k < K; ++k) {
        cost[k] = u * sq((vEnd[k] - v0) / v0);
        cost[k] += P.w_pos * sq(dEnd[k] - target);
        float outside = std::max(lo - dEnd[k], 0.0f) + std::max(dEnd[k] - hi, 0.0f);
        cost[k] += EDGE * sq(std::max(outside - outsideNow, 0.0f)) + EDGE * 0.2f * sq(outside);
        cost[k] += EFFORT * (sq((vEnd[k] - v) / tau / b) + sq(vd[k] / P.vlat));
    }

    // ---- other vehicles
    std::array<float, K> risk{}, openRoad{}, keepClear{};
    const std::vector<int> observed = options_.observedOnly ? ppo::ObservationEncoder::observedIds(p) : std::vector<int>{};
    for (const RouteNeighbor& n : p.routeNeighbors) {
        // observedOnly: exactly the vehicles the networks observe (spatial perception area, leader,
        // conflict slots), whether or not they are on my route; otherwise the ones on my route.
        if (options_.observedOnly) {
            if (std::find(observed.begin(), observed.end(), n.id) == observed.end()) continue;
        } else if (!n.onRoute) {
            continue;
        }
        // How the twin engine sees j from i (engine.py view()).
        float hd = n.dir.dot(n.routeDir);  // heading_dot
        float cosA = std::abs(hd), sinA = std::sqrt(std::max(0.0f, 1 - cosA * cosA));
        float longExt = cosA * n.length / 2 + sinA * n.width / 2;
        float latExt = sinA * n.length / 2 + cosA * n.width / 2;
        float vLong = n.vel.dot(n.routeDir);
        float gap0 = n.ds - L / 2 - longExt;
        tr::Vec2 rel = n.pos - p.pos;
        float lon = rel.dot(tanI), lat = rel.dot(nrmI);
        if (lon > 0 && lon < NEAR_FRAME_M && std::abs(lat) < half + latExt + 0.5f)
            gap0 = std::min(gap0, lon - L / 2 - longExt);
        float span = L + 2 * longExt;
        if (!(gap0 > -span && gap0 < horizon && std::abs(n.offset - d) < LATERAL_REACH_M)) continue;

        // risk: closeness at the predicted positions
        float vjLat = n.vel.dot(nrmI);
        float narrow = 2 * std::min(half, latExt);
        for (int k = 0; k < K; ++k) {
            float worst = 0;
            for (int m = 0; m < M; ++m) {
                float g = gap0 + vLong * t[m] - ds[k][m];
                float side = std::abs(n.offset + vjLat * t[m] - dT[k][m]) - (half + latExt);
                float wanted = P.s0 + P.T * vt[k][m];
                float pLong = g > -span ? clamp01(1 - g / wanted) : 0.0f;
                float pSide = clamp01((P.clat - side) / (P.clat + narrow));
                float depth = std::min(std::min(-g, g + span), -side);
                float r = pLong * pLong * pSide + (depth > 0 ? HIT_COST * (1 + depth) : 0.0f);
                worst = std::max(worst, r);
            }
            risk[k] += worst;
        }

        // open road: a slower (or oncoming, or standing) vehicle in line ahead caps the speed
        float speedJ = n.vel.length();
        if (gap0 > 0 && (std::abs(hd) > 0.7f || speedJ < STANDING_SPEED)) {
            float cap = std::max(vLong, 0.0f) + gap0 / (tau + P.T);
            float shortfall = clamp01((v0 - cap) / v0);
            for (int k = 0; k < K; ++k) {
                float sideEnd = std::abs(n.offset - dEnd[k]) - (half + latExt);
                float blocked = shortfall * clamp01((P.clat - sideEnd) / (P.clat + narrow));
                openRoad[k] = std::max(openRoad[k], blocked);
            }
        }

        // keep clear: don't come to rest in the way of a vehicle waiting to cross
        if (std::abs(hd) <= 0.7f && speedJ < CROSSER_SPEED) {
            float hn = n.dir.dot(nrmI);
            float reach = n.length / 2 + KEEP_CLEAR_M / 2;
            float zS = n.ds + reach * hd, zD = n.offset + reach * hn;
            float zLong = std::abs(hd) * KEEP_CLEAR_M / 2 + std::abs(hn) * n.width / 2 + L / 2;
            float zSide = std::abs(hn) * KEEP_CLEAR_M / 2 + std::abs(hd) * n.width / 2 + half;
            bool thereNow = std::abs(zS) < zLong && std::abs(zD - d) < zSide;
            auto other = drivers_.find(n.id);
            float urgeJ = other != drivers_.end() ? urge(other->second) : 1.0f;
            float weight = KEEP_CLEAR * urgeJ / u;
            for (int k = 0; k < K; ++k) {
                bool there = std::abs(zS - dsEnd[k]) < zLong && std::abs(zD - dEnd[k]) < zSide;
                if (there && vEnd[k] < REST_SPEED && !thereNow) keepClear[k] = std::max(keepClear[k], weight);
            }
        }
    }
    const float riskWeight = P.w_risk * dr.caution;
    for (int k = 0; k < K; ++k) cost[k] += riskWeight * risk[k] + u * sq(openRoad[k]) + riskWeight * keepClear[k];

    // ---- choose
    if (dr.last >= 0) cost[static_cast<size_t>(dr.last)] -= STICK;
    int best = static_cast<int>(std::min_element(cost.begin(), cost.end()) - cost.begin());
    dr.last = best;

    // The chosen acceleration, stopping at its speed limit (easing in over RELAX_S near it).
    float room = lim[best] - v, chosen = acc[best];
    float accOut = chosen > 0 ? std::min(chosen, std::max(room, 0.0f) / RELAX_S)
                 : chosen < 0 ? std::max(chosen, std::min(room, 0.0f) / stepDt)
                              : 0.0f;
    dr.decision = {best, accOut, vd[best], cost[best]};
    return {accOut, steerFor(p, vd[best]), -1};
}

ControlHub::Factory makeChoiceFactory(std::shared_ptr<ChoiceController> controller) {
    return [controller](const Vehicle&) { return controller; };
}
