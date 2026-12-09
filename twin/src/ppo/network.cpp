#include "ppo/network.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <Eigen/QR>

namespace ppo {

Mat orthogonal(int rows, int cols, float gain, std::mt19937_64& rng) {
    const int n = std::max(rows, cols), m = std::min(rows, cols);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    Mat a(n, m);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < m; ++j) a(i, j) = normal(rng);
    Eigen::HouseholderQR<Mat> qr(a);
    Mat q = qr.householderQ() * Mat::Identity(n, m);
    // Make the decomposition unique (and the distribution uniform): sign of R's diagonal.
    const Mat& r = qr.matrixQR();
    for (int j = 0; j < m; ++j)
        if (r(j, j) < 0) q.col(j) *= -1.0f;
    Mat w = rows >= cols ? q : Mat(q.transpose());
    return gain * w;
}

Mlp::Mlp(const std::vector<int>& sizes, float hiddenGain, float outputGain, std::mt19937_64& rng) {
    if (sizes.size() < 2) throw std::invalid_argument("Mlp: need at least input and output sizes");
    for (size_t k = 0; k + 1 < sizes.size(); ++k) {
        bool last = k + 2 == sizes.size();
        weights_.push_back(orthogonal(sizes[k + 1], sizes[k], last ? outputGain : hiddenGain, rng));
        biases_.push_back(Vec::Zero(sizes[k + 1]));
    }
}

Mlp::Mlp(std::vector<Mat> weights, std::vector<Vec> biases) : weights_(std::move(weights)), biases_(std::move(biases)) {
    if (weights_.size() != biases_.size() || weights_.empty()) throw std::invalid_argument("Mlp: bad layers");
    for (size_t k = 0; k < weights_.size(); ++k) {
        if (biases_[k].size() != weights_[k].rows()) throw std::invalid_argument("Mlp: bias size mismatch");
        if (k > 0 && weights_[k].cols() != weights_[k - 1].rows()) throw std::invalid_argument("Mlp: layer size mismatch");
    }
}

Mat Mlp::forward(const Mat& X, MlpCache* cache) const {
    if (cache) cache->acts.assign(1, X);
    Mat h = X;
    for (size_t k = 0; k < weights_.size(); ++k) {
        Mat z = weights_[k] * h;
        z.colwise() += biases_[k];
        if (k + 1 < weights_.size()) z = z.array().tanh();
        h = std::move(z);
        if (cache) cache->acts.push_back(h);
    }
    return h;
}

void Mlp::backward(const MlpCache& cache, const Mat& dY, MlpGrad& grad, Mat* dX) const {
    Mat d = dY;  // dLoss / d(output of layer k); the last layer is linear
    for (size_t k = weights_.size(); k-- > 0;) {
        const Mat& in = cache.acts[k];
        grad.dW[k].noalias() += d * in.transpose();
        grad.db[k] += d.rowwise().sum();
        if (k == 0 && dX) *dX = weights_[0].transpose() * d;
        if (k > 0) {
            Mat dIn = weights_[k].transpose() * d;
            d = dIn.array() * (1.0f - in.array().square());  // `in` is tanh output of layer k-1
        }
    }
}

MlpGrad Mlp::zeroGrad() const {
    MlpGrad g;
    for (size_t k = 0; k < weights_.size(); ++k) {
        g.dW.push_back(Mat::Zero(weights_[k].rows(), weights_[k].cols()));
        g.db.push_back(Vec::Zero(biases_[k].size()));
    }
    return g;
}

Vec Mlp::forward(const Vec& x) const {
    Vec h = x;
    for (size_t k = 0; k < weights_.size(); ++k) {
        h = weights_[k] * h + biases_[k];
        if (k + 1 < weights_.size()) h = h.array().tanh();
    }
    return h;
}

std::vector<int> Mlp::sizes() const {
    std::vector<int> s;
    if (weights_.empty()) return s;
    s.push_back(inputSize());
    for (const Mat& w : weights_) s.push_back(static_cast<int>(w.rows()));
    return s;
}

long Mlp::parameterCount() const {
    long n = 0;
    for (size_t k = 0; k < weights_.size(); ++k) n += weights_[k].size() + biases_[k].size();
    return n;
}

// ---- LSTM

namespace {
Mat sigmoid(const Mat& z) { return (1.0f + (-z.array()).exp()).inverse().matrix(); }
}  // namespace

Lstm::Lstm(int inputs, int hidden, std::mt19937_64& rng) {
    if (inputs < 1 || hidden < 1) throw std::invalid_argument("Lstm: sizes must be >= 1");
    wx_.resize(4 * hidden, inputs);
    wh_.resize(4 * hidden, hidden);
    for (int gate = 0; gate < 4; ++gate) {
        wx_.middleRows(gate * hidden, hidden) = orthogonal(hidden, inputs, 1.0f, rng);
        wh_.middleRows(gate * hidden, hidden) = orthogonal(hidden, hidden, 1.0f, rng);
    }
    b_ = Vec::Zero(4 * hidden);
    b_.segment(hidden, hidden).setOnes();  // forget gate
}

Lstm::Lstm(Mat wx, Mat wh, Vec b) : wx_(std::move(wx)), wh_(std::move(wh)), b_(std::move(b)) {
    const auto h = wh_.cols();
    if (h < 1 || wh_.rows() != 4 * h || wx_.rows() != 4 * h || b_.size() != 4 * h || wx_.cols() < 1)
        throw std::invalid_argument("Lstm: bad shapes");
}

void Lstm::step(const Vec& x, LstmState& s) const {
    const int H = hiddenSize();
    Vec z = wx_ * x + wh_ * s.h + b_;
    Vec i = sigmoid(z.segment(0, H)), f = sigmoid(z.segment(H, H)), o = sigmoid(z.segment(3 * H, H));
    Vec g = z.segment(2 * H, H).array().tanh();
    s.c = f.cwiseProduct(s.c) + i.cwiseProduct(g);
    s.h = o.cwiseProduct(Vec(s.c.array().tanh()));
}

std::vector<Mat> Lstm::forward(const std::vector<Mat>& X, const Mat& h0, const Mat& c0, LstmCache* cache) const {
    const int H = hiddenSize();
    std::vector<Mat> out;
    out.reserve(X.size());
    if (cache) *cache = LstmCache{};
    Mat h = h0, c = c0;
    for (const Mat& x : X) {
        Mat z = wx_ * x + wh_ * h;
        z.colwise() += b_;
        Mat i = sigmoid(z.middleRows(0, H)), f = sigmoid(z.middleRows(H, H)), o = sigmoid(z.middleRows(3 * H, H));
        Mat g = z.middleRows(2 * H, H).array().tanh();
        Mat cNew = f.cwiseProduct(c) + i.cwiseProduct(g);
        Mat tc = cNew.array().tanh();
        Mat hNew = o.cwiseProduct(tc);
        if (cache) {
            cache->x.push_back(x);
            cache->hPrev.push_back(h);
            cache->cPrev.push_back(c);
            cache->i.push_back(std::move(i));
            cache->f.push_back(std::move(f));
            cache->g.push_back(std::move(g));
            cache->o.push_back(std::move(o));
            cache->tanhC.push_back(std::move(tc));
        }
        h = hNew;
        c = std::move(cNew);
        out.push_back(std::move(hNew));
    }
    return out;
}

void Lstm::backward(const LstmCache& cache, const std::vector<Mat>& dH, LstmGrad& grad) const {
    const int H = hiddenSize();
    const size_t T = cache.x.size();
    if (T == 0) return;
    const auto B = cache.x[0].cols();
    Mat dh = Mat::Zero(H, B), dc = Mat::Zero(H, B), dz(4 * H, B);
    for (size_t t = T; t-- > 0;) {
        dh += dH[t];
        const Mat &i = cache.i[t], &f = cache.f[t], &g = cache.g[t], &o = cache.o[t], &tc = cache.tanhC[t];
        dc.array() += dh.array() * o.array() * (1.0f - tc.array().square());
        dz.middleRows(0, H) = (dc.array() * g.array() * i.array() * (1.0f - i.array())).matrix();
        dz.middleRows(H, H) = (dc.array() * cache.cPrev[t].array() * f.array() * (1.0f - f.array())).matrix();
        dz.middleRows(2 * H, H) = (dc.array() * i.array() * (1.0f - g.array().square())).matrix();
        dz.middleRows(3 * H, H) = (dh.array() * tc.array() * o.array() * (1.0f - o.array())).matrix();
        grad.dWx.noalias() += dz * cache.x[t].transpose();
        grad.dWh.noalias() += dz * cache.hPrev[t].transpose();
        grad.db += dz.rowwise().sum();
        dh.noalias() = wh_.transpose() * dz;
        dc = dc.cwiseProduct(f);
    }
}

LstmGrad Lstm::zeroGrad() const {
    return {Mat::Zero(wx_.rows(), wx_.cols()), Mat::Zero(wh_.rows(), wh_.cols()), Vec::Zero(b_.size())};
}

// ---- ActorCritic

ActorCritic::ActorCritic(Mlp actor, Mlp critic, Vec logStd, Lstm lstm)
    : actor_(std::move(actor)), critic_(std::move(critic)), logStd_(std::move(logStd)), lstm_(std::move(lstm)) {
    if (actor_.inputSize() != critic_.inputSize()) throw std::invalid_argument("ActorCritic: actor / critic inputs differ");
    if (recurrent() && lstm_.inputSize() + lstm_.hiddenSize() != actor_.inputSize())
        throw std::invalid_argument("ActorCritic: heads must take [observation; LSTM output]");
}

ActorCritic ActorCritic::widened(const std::vector<int>& hidden, int lstm, uint64_t seed) const {
    const int obs = obsSize(), H = memorySize(), L = std::max(lstm, 0);
    if (recurrent() != (L > 0)) throw std::invalid_argument("widen: recurrent and feed-forward networks do not mix");
    if (L < H) throw std::invalid_argument("widen: the LSTM can only grow");
    const std::vector<int> old = actor_.sizes();  // {in, hidden..., out}
    if (hidden.size() + 2 != old.size()) throw std::invalid_argument("widen: the number of hidden layers must stay the same");
    for (size_t k = 0; k < hidden.size(); ++k)
        if (hidden[k] < old[k + 1]) throw std::invalid_argument("widen: hidden layers can only grow");

    ActorCritic n(obs, actionSize(), hidden, seed, 0.0f, L);
    if (recurrent()) {
        Mat wx = n.lstm_.wx(), wh = n.lstm_.wh();
        Vec b = n.lstm_.b();
        for (int gate = 0; gate < 4; ++gate) {
            wx.block(gate * L, 0, H, obs) = lstm_.wx().block(gate * H, 0, H, obs);
            wh.block(gate * L, 0, H, H) = lstm_.wh().block(gate * H, 0, H, H);
            wh.block(gate * L, H, H, L - H).setZero();  // old units ignore the new units' memory
            b.segment(gate * L, H) = lstm_.b().segment(gate * H, H);
        }
        n.lstm_ = Lstm(std::move(wx), std::move(wh), std::move(b));
    }
    // Heads: inputs [obs; h_old; h_new] keep the old inputs first, hidden layers keep old units first.
    auto widen = [](const Mlp& from, Mlp& to) {
        for (size_t k = 0; k < from.weights().size(); ++k) {
            const Mat& w = from.weights()[k];
            Mat& W = to.weights()[k];
            W.topLeftCorner(w.rows(), w.cols()) = w;
            W.block(0, w.cols(), w.rows(), W.cols() - w.cols()).setZero();  // old units ignore new inputs
            to.biases()[k].head(w.rows()) = from.biases()[k];
        }
    };
    widen(actor_, n.actor_);
    widen(critic_, n.critic_);
    n.logStd_ = logStd_;
    n.valueMean_ = valueMean_;
    n.valueStd_ = valueStd_;
    return n;
}

ActorCritic::ActorCritic(int obsSize, int actionSize, const std::vector<int>& hidden, uint64_t seed,
                         float initialLogStd, int lstm) {
    std::mt19937_64 rng(seed);
    const int headIn = obsSize + std::max(lstm, 0);
    std::vector<int> actorSizes{headIn}, criticSizes{headIn};
    actorSizes.insert(actorSizes.end(), hidden.begin(), hidden.end());
    criticSizes.insert(criticSizes.end(), hidden.begin(), hidden.end());
    actorSizes.push_back(actionSize);
    criticSizes.push_back(1);
    const float hiddenGain = std::sqrt(2.0f);
    actor_ = Mlp(actorSizes, hiddenGain, 0.01f, rng);
    critic_ = Mlp(criticSizes, hiddenGain, 1.0f, rng);
    logStd_ = Vec::Constant(actionSize, initialLogStd);
    if (lstm > 0) lstm_ = Lstm(obsSize, lstm, rng);  // drawn last: feed-forward networks stay as before
}

void ActorCritic::setValueStats(float mean, float std) {
    // out_new = (valueStd_ * out + valueMean_ - mean) / std  for every input
    Mat& w = critic_.weights().back();
    Vec& b = critic_.biases().back();
    w *= valueStd_ / std;
    b = ((valueStd_ * b.array() + valueMean_ - mean) / std).matrix();
    valueMean_ = mean;
    valueStd_ = std;
}

LstmState ActorCritic::initialState() const {
    if (!recurrent()) return {};
    return {Vec::Zero(memorySize()), Vec::Zero(memorySize())};
}

Vec ActorCritic::features(const Vec& obs, LstmState& state) const {
    if (!recurrent()) return obs;
    if (state.h.size() != memorySize()) state = initialState();
    lstm_.step(obs, state);
    Vec f(obs.size() + memorySize());
    f << obs, state.h;
    return f;
}

std::string ActorCritic::describeLayers() const {
    std::string s;
    std::vector<int> sizes = actor_.sizes();
    if (recurrent()) {
        s = std::to_string(obsSize()) + "-lstm" + std::to_string(memorySize()) + "-(" + std::to_string(obsSize()) +
            "+" + std::to_string(memorySize()) + ")";
        sizes.erase(sizes.begin());
    }
    for (int n : sizes) s += (s.empty() ? "" : "-") + std::to_string(n);
    return s;
}

Vec ActorCritic::sampleAction(const Vec& features, std::mt19937_64& rng) const {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    Vec mean = actionMean(features);
    Vec std = actionStd();
    for (int i = 0; i < mean.size(); ++i) mean(i) += std(i) * normal(rng);
    return mean;
}

}  // namespace ppo
