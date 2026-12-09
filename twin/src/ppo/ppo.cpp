#include "ppo/ppo.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ppo {

namespace {
constexpr float kLog2Pi = 1.8378770664093453f;  // log(2 pi)
}

float gaussianLogProb(const Vec& action, const Vec& mean, const Vec& logStd) {
    Vec z = (action - mean).cwiseProduct((-logStd).array().exp().matrix());
    return -0.5f * z.squaredNorm() - logStd.sum() - 0.5f * static_cast<float>(action.size()) * kLog2Pi;
}

float gaussianEntropy(const Vec& logStd) {
    return logStd.sum() + 0.5f * static_cast<float>(logStd.size()) * (1.0f + kLog2Pi);
}

void Batch::clear() {
    obs.clear();
    actions.clear();
    logProbs.clear();
    values.clear();
    advantages.clear();
    returns.clear();
    states.clear();
    trackStarts.clear();
}

void Batch::truncate(size_t n) {
    if (n >= size()) return;
    obs.resize(n);
    actions.resize(n);
    logProbs.resize(n);
    values.resize(n);
    advantages.resize(n);
    returns.resize(n);
    if (states.size() > n) states.resize(n);
    while (!trackStarts.empty() && trackStarts.back() >= n) trackStarts.pop_back();
}

void computeGae(const std::vector<float>& rewards, const std::vector<float>& values, float nextValue,
                float gamma, float lambda, std::vector<float>& advantages, std::vector<float>& returns) {
    const size_t n = rewards.size();
    size_t base = advantages.size();
    advantages.resize(base + n);
    returns.resize(base + n);
    float gae = 0;
    for (size_t t = n; t-- > 0;) {
        float next = t + 1 < n ? values[t + 1] : nextValue;
        float delta = rewards[t] + gamma * next - values[t];
        gae = delta + gamma * lambda * gae;
        advantages[base + t] = gae;
        returns[base + t] = gae + values[t];
    }
}

namespace {
void normalize(Vec& adv) {
    float mu = adv.mean();
    float sd = std::sqrt((adv.array() - mu).square().mean());
    adv = (adv.array() - mu) / (sd + 1e-8f);
}
}  // namespace

float PpoUpdater::lossAndGrad(const Mat& obs, const Mat& actions, const Vec& oldLogProbs, const Vec& advantages,
                              const Vec& returns, ActorCriticGrad& grad, UpdateStats* parts, Mat* dFeatures) const {
    const ActorCritic& net = *net_;
    grad = net.zeroGrad();
    const auto m = obs.cols();
    const float invM = 1.0f / static_cast<float>(m);
    const Vec& logStd = net.logStd();
    const Vec invVar = (-2.0f * logStd).array().exp();
    const float logNorm = logStd.sum() + 0.5f * static_cast<float>(logStd.size()) * kLog2Pi;

    MlpCache actorCache, criticCache;
    const float valueMean = net.valueMean(), invValueStd = 1.0f / net.valueStd();  // targets in critic units
    Mat mean = net.actor().forward(obs, &actorCache);
    Mat value = net.critic().forward(obs, &criticCache);

    // ---- policy: clipped surrogate
    Mat dMean = Mat::Zero(mean.rows(), m);
    float policyLoss = 0, kl = 0, clipped = 0;
    for (Eigen::Index j = 0; j < m; ++j) {
        Vec diff = actions.col(j) - mean.col(j);
        float logp = -0.5f * diff.cwiseProduct(diff).dot(invVar) - logNorm;
        float logRatio = logp - oldLogProbs(j);
        float ratio = std::exp(logRatio);
        float a = advantages(j);
        float surr1 = ratio * a;
        float surr2 = std::clamp(ratio, 1.0f - cfg_.clip, 1.0f + cfg_.clip) * a;
        policyLoss += -std::min(surr1, surr2) * invM;
        // d(-min)/d(logp): the unclipped term is the active one when it is the smaller
        float dLogp = (surr1 <= surr2 ? -a * ratio : 0.0f) * invM;
        dMean.col(j) = dLogp * diff.cwiseProduct(invVar);                       // dlogp/dmean
        grad.logStd += dLogp * (diff.cwiseProduct(diff).cwiseProduct(invVar).array() - 1.0f).matrix();  // dlogp/dlogstd
        kl += ((ratio - 1.0f) - logRatio) * invM;
        clipped += (std::abs(ratio - 1.0f) > cfg_.clip ? 1.0f : 0.0f) * invM;
    }

    // ---- entropy bonus (independent of the samples): d(entropy)/d(logstd) = 1
    float entropy = gaussianEntropy(logStd);
    grad.logStd.array() -= cfg_.entropyCoef;

    // ---- value
    Mat dValue = Mat::Zero(1, m);
    float valueLoss = 0;
    for (Eigen::Index j = 0; j < m; ++j) {
        float err = value(0, j) - (returns(j) - valueMean) * invValueStd;
        valueLoss += 0.5f * err * err * invM;
        dValue(0, j) = cfg_.valueCoef * err * invM;
    }

    if (dFeatures) {
        Mat dCritic;
        net.actor().backward(actorCache, dMean, grad.actor, dFeatures);
        if (cfg_.criticTrainsLstm) {
            net.critic().backward(criticCache, dValue, grad.critic, &dCritic);
            *dFeatures += dCritic;
        } else {
            net.critic().backward(criticCache, dValue, grad.critic);
        }
    } else {
        net.actor().backward(actorCache, dMean, grad.actor);
        net.critic().backward(criticCache, dValue, grad.critic);
    }

    if (parts) {
        parts->policyLoss = policyLoss;
        parts->valueLoss = valueLoss;
        parts->entropy = entropy;
        parts->approxKl = kl;
        parts->clipFraction = clipped;
    }
    return policyLoss - cfg_.entropyCoef * entropy + cfg_.valueCoef * valueLoss;
}

float PpoUpdater::sequenceLossAndGrad(const Batch& batch, const std::vector<std::pair<size_t, size_t>>& chunks,
                                      ActorCriticGrad& grad, UpdateStats* parts) const {
    const ActorCritic& net = *net_;
    const Lstm& lstm = net.lstm();
    const int obsDim = net.obsSize(), H = net.memorySize(), actDim = net.actionSize();
    const auto B = static_cast<Eigen::Index>(chunks.size());
    size_t T = 0, m = 0;
    for (const auto& [a, b] : chunks) {
        T = std::max(T, b - a);
        m += b - a;
    }

    // Inputs per time step (chunks shorter than T are padded with zeros at the end; the padding
    // gets no loss, so it sends no gradient back), and the recorded memory each chunk starts from.
    std::vector<Mat> X(T, Mat::Zero(obsDim, B));
    Mat h0(H, B), c0(H, B);
    for (Eigen::Index k = 0; k < B; ++k) {
        const auto [a, b] = chunks[static_cast<size_t>(k)];
        h0.col(k) = batch.states[a].h;
        c0.col(k) = batch.states[a].c;
        for (size_t t = 0; t < b - a; ++t) X[t].col(k) = batch.obs[a + t];
    }
    LstmCache cache;
    std::vector<Mat> Hs = lstm.forward(X, h0, c0, &cache);

    // The valid steps, flattened: heads' inputs [obs; h] and the targets.
    const auto M = static_cast<Eigen::Index>(m);
    Mat feat(obsDim + H, M), act(actDim, M);
    Vec oldLogp(M), adv(M), ret(M);
    Eigen::Index j = 0;
    for (Eigen::Index k = 0; k < B; ++k) {
        const auto [a, b] = chunks[static_cast<size_t>(k)];
        for (size_t t = 0; t < b - a; ++t, ++j) {
            const size_t i = a + t;
            feat.col(j).head(obsDim) = X[t].col(k);
            feat.col(j).tail(H) = Hs[t].col(k);
            act.col(j) = batch.actions[i];
            oldLogp(j) = batch.logProbs[i];
            adv(j) = batch.advantages[i];
            ret(j) = batch.returns[i];
        }
    }
    if (cfg_.normalizeAdvantages) normalize(adv);

    Mat dFeat;
    float loss = lossAndGrad(feat, act, oldLogp, adv, ret, grad, parts, &dFeat);

    std::vector<Mat> dH(T, Mat::Zero(H, B));
    j = 0;
    for (Eigen::Index k = 0; k < B; ++k) {
        const auto [a, b] = chunks[static_cast<size_t>(k)];
        for (size_t t = 0; t < b - a; ++t, ++j) dH[t].col(k) = dFeat.col(j).tail(H);
    }
    lstm.backward(cache, dH, grad.lstm);  // grad was zeroed by lossAndGrad
    return loss;
}

void PpoUpdater::finishStats(const Batch& batch, UpdateStats& stats) const {
    const size_t n = batch.size();
    stats.entropy = gaussianEntropy(net_->logStd());
    // Explained variance of the values the rollout was collected with.
    float meanRet = std::accumulate(batch.returns.begin(), batch.returns.end(), 0.0f) / static_cast<float>(n);
    float varRet = 0, varErr = 0, meanErr = 0;
    for (size_t i = 0; i < n; ++i) meanErr += (batch.returns[i] - batch.values[i]) / static_cast<float>(n);
    for (size_t i = 0; i < n; ++i) {
        varRet += (batch.returns[i] - meanRet) * (batch.returns[i] - meanRet);
        float e = batch.returns[i] - batch.values[i] - meanErr;
        varErr += e * e;
    }
    stats.explainedVariance = varRet > 0 ? 1.0f - varErr / varRet : 0.0f;
}

UpdateStats PpoUpdater::update(const Batch& batch, std::mt19937_64& rng, float learningRate) {
    UpdateStats stats;
    const size_t n = batch.size();
    stats.samples = static_cast<int>(n);
    stats.entropyCoef = cfg_.entropyCoef;
    if (n < 2) return stats;
    adam_.setLr(learningRate);

    if (cfg_.normalizeValues) {
        double sum = 0, sumSq = 0;
        for (float r : batch.returns) { sum += r; sumSq += static_cast<double>(r) * r; }
        double m = sum / static_cast<double>(n), sq = sumSq / static_cast<double>(n);
        if (valueStatsStarted_) {
            const double oldMean = net_->valueMean(), oldStd = net_->valueStd();
            const double oldSq = oldStd * oldStd + oldMean * oldMean;
            m = (1.0 - kValueStatsRate) * oldMean + kValueStatsRate * m;
            sq = (1.0 - kValueStatsRate) * oldSq + kValueStatsRate * sq;
        }
        valueStatsStarted_ = true;
        const float sd = static_cast<float>(std::sqrt(std::max(sq - m * m, 1e-4)));
        net_->setValueStats(static_cast<float>(m), std::max(sd, 0.01f));
    }

    const bool recurrent = net_->recurrent();
    if (recurrent && batch.states.size() != n) throw std::logic_error("PPO: recurrent batch without memory states");
    const int obsDim = static_cast<int>(batch.obs[0].size());
    const int actDim = static_cast<int>(batch.actions[0].size());
    const size_t mb = std::min(n, static_cast<size_t>(std::max(cfg_.minibatchSize, 2)));

    // Recurrent: the batch's trajectories cut into chunks of at most sequenceLength steps.
    std::vector<std::pair<size_t, size_t>> chunks;
    if (recurrent) {
        const size_t L = static_cast<size_t>(std::max(cfg_.sequenceLength, 1));
        std::vector<size_t> starts = batch.trackStarts;
        if (starts.empty() || starts.front() != 0) starts.insert(starts.begin(), 0);
        for (size_t k = 0; k < starts.size(); ++k) {
            const size_t end = std::min(k + 1 < starts.size() ? starts[k + 1] : n, n);
            for (size_t a = starts[k]; a < end; a += L) chunks.emplace_back(a, std::min(a + L, end));
        }
    }

    std::vector<size_t> idx(recurrent ? chunks.size() : n);
    std::iota(idx.begin(), idx.end(), 0);
    ActorCriticGrad grad;
    float sumPolicy = 0, sumValue = 0, sumKl = 0, sumClip = 0, sumNorm = 0;
    int steps = 0;
    std::vector<std::pair<size_t, size_t>> mbChunks;

    for (int epoch = 0; epoch < cfg_.epochs; ++epoch) {
        std::shuffle(idx.begin(), idx.end(), rng);
        float epochKl = 0;
        int epochSteps = 0;
        for (size_t start = 0; start < idx.size();) {
            UpdateStats parts;
            if (recurrent) {
                // chunks until the minibatch holds ~mb samples
                mbChunks.clear();
                size_t m = 0;
                while (start < idx.size() && m < mb) {
                    const auto& c = chunks[idx[start++]];
                    mbChunks.push_back(c);
                    m += c.second - c.first;
                }
                if (m < 2) continue;
                sequenceLossAndGrad(batch, mbChunks, grad, &parts);
            } else {
                const size_t m = std::min(mb, n - start);
                const size_t first = start;
                start += mb;
                if (m < 2) continue;
                Mat obs(obsDim, static_cast<Eigen::Index>(m)), act(actDim, static_cast<Eigen::Index>(m));
                Vec oldLogp(m), adv(m), ret(m);
                for (size_t j = 0; j < m; ++j) {
                    size_t i = idx[first + j];
                    obs.col(static_cast<Eigen::Index>(j)) = batch.obs[i];
                    act.col(static_cast<Eigen::Index>(j)) = batch.actions[i];
                    oldLogp(static_cast<Eigen::Index>(j)) = batch.logProbs[i];
                    adv(static_cast<Eigen::Index>(j)) = batch.advantages[i];
                    ret(static_cast<Eigen::Index>(j)) = batch.returns[i];
                }
                if (cfg_.normalizeAdvantages) normalize(adv);
                lossAndGrad(obs, act, oldLogp, adv, ret, grad, &parts);
            }
            if (criticOnly_) {
                grad.actor = net_->actor().zeroGrad();
                grad.logStd.setZero();
                if (net_->recurrent()) grad.lstm = net_->lstm().zeroGrad();
            }
            sumNorm += adam_.step(parameters(*net_, grad), cfg_.maxGradNorm);
            sumPolicy += parts.policyLoss;
            sumValue += parts.valueLoss;
            sumKl += parts.approxKl;
            sumClip += parts.clipFraction;
            epochKl += parts.approxKl;
            ++steps;
            ++epochSteps;
        }
        stats.epochsDone = epoch + 1;
        if (cfg_.targetKl > 0 && epochSteps > 0 && epochKl / static_cast<float>(epochSteps) > cfg_.targetKl) break;
    }

    if (steps > 0) {
        float inv = 1.0f / static_cast<float>(steps);
        stats.policyLoss = sumPolicy * inv;
        stats.valueLoss = sumValue * inv;
        stats.approxKl = sumKl * inv;
        stats.clipFraction = sumClip * inv;
        stats.gradNorm = sumNorm * inv;
    }
    finishStats(batch, stats);
    stats.valueMean = net_->valueMean();
    stats.valueStd = net_->valueStd();
    return stats;
}

}  // namespace ppo
