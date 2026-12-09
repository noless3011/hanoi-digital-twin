#pragma once
// The PPO update (clipped surrogate objective), following CleanRL's ppo_continuous_action:
//   loss = policy loss - entCoef * entropy + vfCoef * 0.5 * mean((V - return)^2)
//   policy loss = mean(-min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A))
// with advantages normalised per minibatch, several epochs of shuffled minibatches, one Adam
// optimiser for actor, critic and log std, gradient-norm clipping and optional KL early stop.
//
// Recurrent networks (an LSTM in front of the heads) train on sequences instead of single samples,
// as in CleanRL's ppo_atari_lstm / SB3's RecurrentPPO: each vehicle trajectory in the batch is cut
// into chunks of sequenceLength steps; a chunk starts from the memory the vehicle had at that step
// during the rollout (recorded in the batch) and is replayed through the LSTM with backpropagation
// through time inside the chunk. Minibatches are shuffled chunks totalling ~minibatchSize samples.
//
// normalizeValues: before each update the running mean / std of the returns are updated
// (exponential average, kValueStatsRate per update; the first update takes the batch's) and the
// critic learns (return - mean) / std (ActorCritic::setValueStats keeps its predictions). The
// value loss is then in these normalised units, so its size no longer depends on the reward scale.
// criticTrainsLstm = false: the value loss trains only the critic head; the shared LSTM learns
// from the policy loss alone (the critic still reads the LSTM's output).

#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "ppo/network.hpp"
#include "ppo/optim.hpp"

namespace ppo {

// Diagonal Gaussian
float gaussianLogProb(const Vec& action, const Vec& mean, const Vec& logStd);
float gaussianEntropy(const Vec& logStd);

struct PpoConfig {
    float learningRate = 3e-4f;
    float gamma = 0.99f;          // discount
    float lambda = 0.95f;         // GAE
    float clip = 0.2f;            // ratio clip
    float entropyCoef = 0.0f;
    float valueCoef = 0.5f;
    float maxGradNorm = 0.5f;
    int epochs = 10;
    int minibatchSize = 256;
    float targetKl = 0.0f;        // stop the epochs early above this approx KL (0 = never)
    bool normalizeAdvantages = true;
    int sequenceLength = 16;      // recurrent networks: steps per training chunk (BPTT length)
    bool normalizeValues = false; // the critic learns normalised returns (see above)
    bool criticTrainsLstm = true; // recurrent: the value loss's gradient also trains the shared LSTM
};

inline constexpr float kValueStatsRate = 0.1f;  // normalizeValues: weight of each new batch

// Experience for one network (one vehicle type). Advantages and returns are filled by GAE.
// Trajectories are stored one after another; trackStarts[k] = index of trajectory k's first step.
// states[i] = the network's memory before step i (recurrent networks only; else empty).
struct Batch {
    std::vector<Vec> obs, actions;
    std::vector<float> logProbs, values, advantages, returns;
    std::vector<LstmState> states;
    std::vector<size_t> trackStarts;
    size_t size() const { return obs.size(); }
    void clear();
    void truncate(size_t n);  // keep the first n steps
};

// GAE over one trajectory: `nextValue` is V(state after the last step) when the trajectory was cut
// off, 0 when it ended (terminal). Writes advantages and returns (= advantages + values).
void computeGae(const std::vector<float>& rewards, const std::vector<float>& values, float nextValue,
                float gamma, float lambda, std::vector<float>& advantages, std::vector<float>& returns);

struct UpdateStats {
    int samples = 0;
    float policyLoss = 0, valueLoss = 0, entropy = 0;
    float approxKl = 0, clipFraction = 0, explainedVariance = 0;
    float gradNorm = 0;
    int epochsDone = 0;
    float entropyCoef = 0;            // used in this update
    float valueMean = 0, valueStd = 1;  // the critic's return statistics after this update
};

class PpoUpdater {
public:
    PpoUpdater(ActorCritic& net, PpoConfig cfg) : net_(&net), cfg_(cfg), adam_(cfg.learningRate) {}

    UpdateStats update(const Batch& batch, std::mt19937_64& rng, float learningRate);
    // From the next update on (entropy annealing).
    void setEntropyCoef(float c) { cfg_.entropyCoef = c; }
    // Critic only: the policy (actor, log std, LSTM) is left as it is; only the value head learns.
    void setCriticOnly(bool on) { criticOnly_ = on; }

    // One minibatch: computes the loss and its gradient (exposed for gradient checking).
    // Returns the total loss; fills grad (zeroed first) and the loss parts.
    // `obs` are the heads' inputs (ActorCritic::features); with dFeatures, also dLoss/dFeatures.
    float lossAndGrad(const Mat& obs, const Mat& actions, const Vec& oldLogProbs, const Vec& advantages,
                      const Vec& returns, ActorCriticGrad& grad, UpdateStats* parts = nullptr,
                      Mat* dFeatures = nullptr) const;

    // Recurrent networks: one minibatch of chunks, each [begin, end) of `batch` (inside one
    // trajectory), replayed from batch.states[begin]. Same outputs as lossAndGrad.
    float sequenceLossAndGrad(const Batch& batch, const std::vector<std::pair<size_t, size_t>>& chunks,
                              ActorCriticGrad& grad, UpdateStats* parts = nullptr) const;

private:
    void finishStats(const Batch& batch, UpdateStats& stats) const;

    ActorCritic* net_;
    PpoConfig cfg_;
    Adam adam_;
    bool valueStatsStarted_ = false;
    bool criticOnly_ = false;  // normalizeValues: the first update takes the batch's statistics
};

}  // namespace ppo
