#include "control/neural_controller.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

NeuralController::NeuralController(NeuralConfig cfg) : cfg_(std::move(cfg)), rng_(cfg_.seed ^ 0x9E3779B97F4A7C15ull) {
    for (VehicleType t : kVehicleTypes) {
        // A different, reproducible initialisation per type.
        uint64_t seed = cfg_.seed * 1000003ull + static_cast<uint64_t>(index(t)) + 1;
        nets_[static_cast<size_t>(index(t))] =
            ppo::ActorCritic(ppo::ObservationEncoder::kSize, ppo::kActionSize, cfg_.hidden, seed, cfg_.initialLogStd);
    }
}

NeuralController::NeuralController(NeuralConfig cfg, ppo::Policy policy)
    : cfg_(std::move(cfg)), nets_(std::move(policy)), rng_(cfg_.seed ^ 0x9E3779B97F4A7C15ull) {
    for (const ppo::ActorCritic& net : nets_) ppo::checkNetworkShape(net.obsSize(), net.actionSize());
}

VehicleCommand NeuralController::act(const Perception& p) {
    // Forget vehicles not seen for a while (or all of them after a reset of the world).
    if (p.time < lastPrune_ || p.time - lastPrune_ >= 1.0f) {
        if (p.time < lastPrune_) last_.clear();
        std::erase_if(last_, [&](const auto& kv) { return kv.second.time < p.time - 5.0f; });
        lastPrune_ = p.time;
    }

    const ppo::ActorCritic& net = network(p.params.type);
    Eigen::VectorXf obs = ppo::ObservationEncoder::encode(p);
    auto [it, isNew] = last_.try_emplace(p.id);
    Last& l = it->second;
    if (isNew || l.type != p.params.type) l.memory = net.initialState();
    Eigen::VectorXf feat = net.features(obs, l.memory);
    Eigen::VectorXf mean = net.actionMean(feat);
    Eigen::VectorXf action = cfg_.sample ? net.sampleAction(feat, rng_) : mean;
    l.type = p.params.type;
    l.mean = mean;
    l.action = action;
    l.value = net.value(feat);
    l.time = p.time;
    return ppo::decodeAction(action, p.params);
}

std::string NeuralController::describe(int vehicleId) const {
    auto it = last_.find(vehicleId);
    if (it == last_.end()) return {};
    const Last& l = it->second;
    const ppo::ActorCritic& net = network(l.type);
    std::string layers = net.describeLayers();
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "%s network %s (%ld params)\n"
                  "mean    lon %+.3f  steer %+.3f\n"
                  "action  lon %+.3f  steer %+.3f%s\n"
                  "value   %+.3f",
                  toString(l.type), layers.c_str(), net.parameterCount(), l.mean(0), l.mean(1), l.action(0),
                  l.action(1), cfg_.sample ? "  (sampled)" : "", l.value);
    return buf;
}

ControlHub::Factory makeNeuralFactory(std::shared_ptr<NeuralController> controller) {
    return [controller](const Vehicle&) { return controller; };
}
