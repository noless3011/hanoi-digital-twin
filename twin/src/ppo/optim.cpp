#include "ppo/optim.hpp"

#include <cmath>
#include <stdexcept>

namespace ppo {

namespace {
void addMlp(std::vector<ParamRef>& out, Mlp& net, const MlpGrad& g) {
    for (size_t k = 0; k < net.weights().size(); ++k) {
        out.push_back({net.weights()[k].data(), g.dW[k].data(), net.weights()[k].size()});
        out.push_back({net.biases()[k].data(), g.db[k].data(), net.biases()[k].size()});
    }
}
}  // namespace

std::vector<ParamRef> parameters(ActorCritic& net, const ActorCriticGrad& grad) {
    std::vector<ParamRef> out;
    addMlp(out, net.actor(), grad.actor);
    addMlp(out, net.critic(), grad.critic);
    out.push_back({net.logStd().data(), grad.logStd.data(), net.logStd().size()});
    if (net.recurrent()) {
        Lstm& l = net.lstm();
        out.push_back({l.wx().data(), grad.lstm.dWx.data(), l.wx().size()});
        out.push_back({l.wh().data(), grad.lstm.dWh.data(), l.wh().size()});
        out.push_back({l.b().data(), grad.lstm.db.data(), l.b().size()});
    }
    return out;
}

float Adam::step(const std::vector<ParamRef>& params, float maxNorm) {
    if (m_.empty()) {
        for (const ParamRef& p : params) {
            m_.push_back(Vec::Zero(p.size));
            v_.push_back(Vec::Zero(p.size));
        }
    }
    if (m_.size() != params.size()) throw std::logic_error("Adam: parameter list changed");

    double sq = 0;
    for (const ParamRef& p : params) sq += Eigen::Map<const Vec>(p.grad, p.size).squaredNorm();
    float norm = static_cast<float>(std::sqrt(sq));
    float scale = maxNorm > 0 && norm > maxNorm ? maxNorm / (norm + 1e-6f) : 1.0f;

    ++t_;
    const float c1 = 1.0f - std::pow(beta1_, static_cast<float>(t_));
    const float c2 = 1.0f - std::pow(beta2_, static_cast<float>(t_));
    for (size_t i = 0; i < params.size(); ++i) {
        Eigen::Map<Vec> value(params[i].value, params[i].size);
        Vec g = Eigen::Map<const Vec>(params[i].grad, params[i].size) * scale;
        m_[i] = beta1_ * m_[i] + (1 - beta1_) * g;
        v_[i] = beta2_ * v_[i] + (1 - beta2_) * g.cwiseProduct(g);
        value.array() -= lr_ * (m_[i].array() / c1) / ((v_[i].array() / c2).sqrt() + eps_);
    }
    return norm;
}

}  // namespace ppo
