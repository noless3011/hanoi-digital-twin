#pragma once
// Drives vehicles with neural networks: one ppo::ActorCritic per vehicle type, chosen by the
// vehicle's type. Each step: Perception -> ObservationEncoder -> actor -> decodeAction.
// Recurrent networks keep a memory per vehicle (zero when first seen, forgotten with the vehicle).
// With `sample` the action is drawn from the Gaussian policy (as PPO does while collecting
// experience); otherwise the mean action is used.

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>

#include "control/control_hub.hpp"
#include "control/controller.hpp"
#include "ppo/checkpoint.hpp"
#include "ppo/network.hpp"
#include "ppo/observation.hpp"

struct NeuralConfig {
    std::vector<int> hidden{64, 64};  // hidden layer sizes (actor and critic)
    uint64_t seed = 1;                // network initialisation (each type gets its own stream)
    bool sample = false;              // sample actions instead of using the mean
    float initialLogStd = -0.5f;      // initial action noise (std ~0.6, in [-1, 1] action units)
};

class NeuralController : public Controller {
public:
    // Random networks, one per vehicle type.
    explicit NeuralController(NeuralConfig cfg);
    // Given networks (e.g. ppo::loadPolicy of a trained policy).
    NeuralController(NeuralConfig cfg, ppo::Policy policy);

    VehicleCommand act(const Perception& p) override;
    std::string name() const override { return "neural"; }
    std::string describe(int vehicleId) const override;

    ppo::ActorCritic& network(VehicleType t) { return nets_[static_cast<size_t>(index(t))]; }
    const ppo::ActorCritic& network(VehicleType t) const { return nets_[static_cast<size_t>(index(t))]; }
    const NeuralConfig& config() const { return cfg_; }

private:
    struct Last {
        VehicleType type;
        Eigen::VectorXf mean, action;
        float value = 0;
        float time = 0;
        ppo::LstmState memory;  // recurrent networks
    };

    NeuralConfig cfg_;
    ppo::Policy nets_;
    std::mt19937_64 rng_;
    std::unordered_map<int, Last> last_;
    float lastPrune_ = 0;
};

ControlHub::Factory makeNeuralFactory(std::shared_ptr<NeuralController> controller);
