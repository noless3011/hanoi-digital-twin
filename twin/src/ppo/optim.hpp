#pragma once
// Adam optimiser over a list of parameter tensors, with global gradient-norm clipping.

#include <vector>

#include <Eigen/Dense>

#include "ppo/network.hpp"

namespace ppo {

// A parameter tensor and its gradient, as flat float arrays of `size` elements.
struct ParamRef {
    float* value;
    const float* grad;
    Eigen::Index size;
};

// All parameters of an ActorCritic paired with the matching entries of `grad`
// (always in the same order, so an optimiser's state stays aligned).
std::vector<ParamRef> parameters(ActorCritic& net, const ActorCriticGrad& grad);

class Adam {
public:
    explicit Adam(float lr = 3e-4f, float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-5f)
        : lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps) {}

    // Scale the gradients down to global norm `maxNorm` if larger (maxNorm <= 0: no clipping),
    // then take one step. Returns the gradient norm before clipping.
    float step(const std::vector<ParamRef>& params, float maxNorm);

    void setLr(float lr) { lr_ = lr; }
    float lr() const { return lr_; }

private:
    float lr_, beta1_, beta2_, eps_;
    long t_ = 0;
    std::vector<Vec> m_, v_;
};

}  // namespace ppo
