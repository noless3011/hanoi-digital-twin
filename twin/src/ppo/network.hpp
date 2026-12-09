#pragma once
// Neural networks for PPO, written with Eigen (no ML framework).
//   Mlp          fully connected layers, tanh hidden activations, linear output
//   Lstm         one LSTM layer (gates i, f, g, o), stepped one sample at a time or run over
//                batched sequences with backpropagation through time
//   ActorCritic  a Gaussian policy (actor MLP -> action mean, learned log std per action)
//                and a value function (critic MLP -> scalar), as used by PPO.
//                Optionally recurrent: an LSTM shared by actor and critic reads the observation each
//                step and keeps a memory (h, c) per vehicle; the heads then see [observation; h]
//                (the observation is passed on unchanged, so memory is added, not substituted).
// Value normalisation (PpoConfig::normalizeValues): the critic's output is a normalised value;
// value() = valueMean + valueStd * critic output. The statistics are running mean / std of the
// returns, kept by the PPO update (PopArt-style: when they change, the critic's last layer is
// rescaled so that value() is unchanged). Without normalisation they stay 0 / 1.
// Initialisation is orthogonal (the usual PPO choice): hidden layers gain sqrt(2), policy output
// gain 0.01 (actions start near 0), value output gain 1. Biases start at 0. LSTM: orthogonal per
// gate (gain 1), biases 0 except the forget gate's (1: remember by default).

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace ppo {

using Vec = Eigen::VectorXf;
using Mat = Eigen::MatrixXf;

// Gradients of an Mlp's parameters (same shapes as its weights and biases).
struct MlpGrad {
    std::vector<Mat> dW;
    std::vector<Vec> db;
};

// What a batched forward pass keeps for backward: acts[0] = input, acts[k] = output of layer k.
struct MlpCache {
    std::vector<Mat> acts;
};

class Mlp {
public:
    Mlp() = default;
    // sizes = {inputs, hidden..., outputs}
    Mlp(const std::vector<int>& sizes, float hiddenGain, float outputGain, std::mt19937_64& rng);
    Mlp(std::vector<Mat> weights, std::vector<Vec> biases);

    Vec forward(const Vec& x) const;
    // Batched: columns of X are samples. With a cache, keeps what backward() needs.
    Mat forward(const Mat& X, MlpCache* cache) const;
    // dY = dLoss/dOutput (outputs x batch) for the forward pass that filled `cache`.
    // Adds dLoss/dParameters to `grad`; with dX, also sets dLoss/dInput (inputs x batch).
    void backward(const MlpCache& cache, const Mat& dY, MlpGrad& grad, Mat* dX = nullptr) const;
    MlpGrad zeroGrad() const;

    int inputSize() const { return weights_.empty() ? 0 : static_cast<int>(weights_.front().cols()); }
    int outputSize() const { return weights_.empty() ? 0 : static_cast<int>(weights_.back().rows()); }
    std::vector<int> sizes() const;
    long parameterCount() const;

    // Layer k maps layer k's input (cols) to its output (rows): y = W x + b.
    std::vector<Mat>& weights() { return weights_; }
    std::vector<Vec>& biases() { return biases_; }
    const std::vector<Mat>& weights() const { return weights_; }
    const std::vector<Vec>& biases() const { return biases_; }

private:
    std::vector<Mat> weights_;
    std::vector<Vec> biases_;
};

// Orthogonal matrix (rows x cols) scaled by gain.
Mat orthogonal(int rows, int cols, float gain, std::mt19937_64& rng);

// A recurrent network's memory: hidden state h and cell state c (empty for feed-forward networks).
struct LstmState {
    Vec h, c;
};

struct LstmGrad {
    Mat dWx, dWh;
    Vec db;
};

// Per time step of a batched sequence forward pass, what backward needs.
struct LstmCache {
    std::vector<Mat> x, hPrev, cPrev, i, f, g, o, tanhC;
};

class Lstm {
public:
    Lstm() = default;
    Lstm(int inputs, int hidden, std::mt19937_64& rng);
    // Gate blocks are stacked in rows: i, f, g, o (4 * hidden rows).
    Lstm(Mat wx, Mat wh, Vec b);

    // One step for one sample: state <- LSTM(x, state).
    void step(const Vec& x, LstmState& state) const;
    // X[t] = inputs at step t (inputs x batch), h0 / c0 = states before step 0 (hidden x batch).
    // Returns h after each step. With a cache, keeps what backward() needs.
    std::vector<Mat> forward(const std::vector<Mat>& X, const Mat& h0, const Mat& c0, LstmCache* cache) const;
    // dH[t] = dLoss / d(h after step t). Adds dLoss/dParameters to `grad` (no gradient into h0 / c0:
    // those are states recorded during the rollout, treated as constants).
    void backward(const LstmCache& cache, const std::vector<Mat>& dH, LstmGrad& grad) const;
    LstmGrad zeroGrad() const;

    bool empty() const { return wx_.size() == 0; }
    int inputSize() const { return static_cast<int>(wx_.cols()); }
    int hiddenSize() const { return static_cast<int>(wh_.cols()); }
    long parameterCount() const { return static_cast<long>(wx_.size() + wh_.size() + b_.size()); }

    Mat& wx() { return wx_; }
    Mat& wh() { return wh_; }
    Vec& b() { return b_; }
    const Mat& wx() const { return wx_; }
    const Mat& wh() const { return wh_; }
    const Vec& b() const { return b_; }

private:
    Mat wx_, wh_;  // (4H x inputs), (4H x H)
    Vec b_;        // 4H
};

struct ActorCriticGrad {
    MlpGrad actor, critic;
    Vec logStd;
    LstmGrad lstm;  // recurrent networks only
};

class ActorCritic {
public:
    ActorCritic() = default;
    ActorCritic(Mlp actor, Mlp critic, Vec logStd, Lstm lstm = {});
    // Random network. hidden = sizes of the hidden layers (same for actor and critic);
    // lstm > 0: recurrent, with an LSTM of that many units in front of the heads.
    ActorCritic(int obsSize, int actionSize, const std::vector<int>& hidden, uint64_t seed,
                float initialLogStd = 0.0f, int lstm = 0);

    // What the heads see: the observation itself (feed-forward), or [obs; h] after stepping the
    // memory with this observation (recurrent: `state` is updated).
    Vec features(const Vec& obs, LstmState& state) const;
    // Zeros (empty for feed-forward networks): the memory of a vehicle that just appeared.
    LstmState initialState() const;

    // From features() (for a feed-forward network these are just the observation).
    Vec actionMean(const Vec& features) const { return actor_.forward(features); }
    // Mean + std * N(0, 1), per action.
    Vec sampleAction(const Vec& features, std::mt19937_64& rng) const;
    float value(const Vec& features) const { return valueMean_ + valueStd_ * critic_.forward(features)(0); }
    float valueMean() const { return valueMean_; }
    float valueStd() const { return valueStd_; }
    // New return statistics; the critic's last layer is rescaled so value() stays the same.
    void setValueStats(float mean, float std);
    // The statistics a saved critic was trained with (no rescaling).
    void restoreValueStats(float mean, float std) { valueMean_ = mean; valueStd_ = std; }
    Vec actionStd() const { return logStd_.array().exp(); }

    bool recurrent() const { return !lstm_.empty(); }
    int memorySize() const { return recurrent() ? lstm_.hiddenSize() : 0; }
    int obsSize() const { return actor_.inputSize() - memorySize(); }
    int actionSize() const { return actor_.outputSize(); }
    long parameterCount() const {
        return actor_.parameterCount() + critic_.parameterCount() + logStd_.size() + lstm_.parameterCount();
    }
    ActorCriticGrad zeroGrad() const {
        return {actor_.zeroGrad(), critic_.zeroGrad(), Vec::Zero(logStd_.size()),
                recurrent() ? lstm_.zeroGrad() : LstmGrad{}};
    }
    // The same function in bigger networks (same number of hidden layers, each at least as wide;
    // LSTM at least as wide): every old weight is kept, new units get fresh random incoming
    // weights and zero outgoing weights, so the outputs (actions, value, memory of the old units)
    // are exactly unchanged and training grows into the new units from there.
    ActorCritic widened(const std::vector<int>& hidden, int lstm, uint64_t seed) const;
    // "89-64-64-2", or "89-lstm64-(89+64)-64-64-2" for a recurrent network.
    std::string describeLayers() const;

    Mlp& actor() { return actor_; }
    Mlp& critic() { return critic_; }
    Vec& logStd() { return logStd_; }
    Lstm& lstm() { return lstm_; }
    const Mlp& actor() const { return actor_; }
    const Mlp& critic() const { return critic_; }
    const Vec& logStd() const { return logStd_; }
    const Lstm& lstm() const { return lstm_; }

private:
    Mlp actor_, critic_;
    Vec logStd_;
    Lstm lstm_;  // empty: feed-forward
    float valueMean_ = 0, valueStd_ = 1;  // value normalisation (see above)
};

}  // namespace ppo
