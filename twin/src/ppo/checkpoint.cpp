#include "ppo/checkpoint.hpp"

#include <cstdint>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ppo {

namespace {
constexpr char kMagic[4] = {'P', 'P', 'O', 'T'};
constexpr uint32_t kVersion = 1;            // feed-forward only
constexpr uint32_t kVersionRecurrent = 2;   // + LSTM
constexpr uint32_t kVersionValueStats = 3;  // + value normalisation statistics

void writeU32(std::ofstream& f, uint32_t x) { f.write(reinterpret_cast<const char*>(&x), sizeof x); }
void writeFloats(std::ofstream& f, const float* p, Eigen::Index n) {
    f.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n * static_cast<Eigen::Index>(sizeof(float))));
}

uint32_t readU32(std::ifstream& f) {
    uint32_t x = 0;
    if (!f.read(reinterpret_cast<char*>(&x), sizeof x)) throw std::runtime_error("policy file truncated");
    return x;
}
void readFloats(std::ifstream& f, float* p, Eigen::Index n) {
    if (!f.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(n * static_cast<Eigen::Index>(sizeof(float)))))
        throw std::runtime_error("policy file truncated");
}
uint32_t readSize(std::ifstream& f) {
    uint32_t n = readU32(f);
    if (n == 0 || n > 100000) throw std::runtime_error("policy file corrupt (bad size)");
    return n;
}

void writeMlp(std::ofstream& f, const Mlp& m) {
    writeU32(f, static_cast<uint32_t>(m.weights().size()));
    for (size_t k = 0; k < m.weights().size(); ++k) {
        const Mat& w = m.weights()[k];
        writeU32(f, static_cast<uint32_t>(w.rows()));
        writeU32(f, static_cast<uint32_t>(w.cols()));
        writeFloats(f, w.data(), w.size());
        writeFloats(f, m.biases()[k].data(), m.biases()[k].size());
    }
}

void writeMat(std::ofstream& f, const Mat& m) {
    writeU32(f, static_cast<uint32_t>(m.rows()));
    writeU32(f, static_cast<uint32_t>(m.cols()));
    writeFloats(f, m.data(), m.size());
}

Mat readMat(std::ifstream& f) {
    uint32_t rows = readSize(f), cols = readSize(f);
    Mat m(rows, cols);
    readFloats(f, m.data(), m.size());
    return m;
}

Mlp readMlp(std::ifstream& f) {
    uint32_t layers = readSize(f);
    std::vector<Mat> w;
    std::vector<Vec> b;
    for (uint32_t k = 0; k < layers; ++k) {
        uint32_t rows = readSize(f), cols = readSize(f);
        w.emplace_back(rows, cols);
        readFloats(f, w.back().data(), w.back().size());
        b.emplace_back(rows);
        readFloats(f, b.back().data(), b.back().size());
    }
    return Mlp(std::move(w), std::move(b));
}
}  // namespace

void savePolicy(const std::filesystem::path& path, const Policy& policy) {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path.string());
    bool recurrent = false, valueStats = false;
    for (const ActorCritic& net : policy) {
        recurrent = recurrent || net.recurrent();
        valueStats = valueStats || net.valueMean() != 0.0f || net.valueStd() != 1.0f;
    }
    const uint32_t version = valueStats ? kVersionValueStats : recurrent ? kVersionRecurrent : kVersion;
    f.write(kMagic, 4);
    writeU32(f, version);
    writeU32(f, static_cast<uint32_t>(policy.size()));
    for (const ActorCritic& net : policy) {
        writeMlp(f, net.actor());
        writeMlp(f, net.critic());
        writeU32(f, static_cast<uint32_t>(net.logStd().size()));
        writeFloats(f, net.logStd().data(), net.logStd().size());
        if (version < kVersionRecurrent) continue;
        writeU32(f, static_cast<uint32_t>(net.memorySize()));
        if (net.recurrent()) {
            writeMat(f, net.lstm().wx());
            writeMat(f, net.lstm().wh());
            writeU32(f, static_cast<uint32_t>(net.lstm().b().size()));
            writeFloats(f, net.lstm().b().data(), net.lstm().b().size());
        }
        if (version < kVersionValueStats) continue;
        const float stats[2] = {net.valueMean(), net.valueStd()};
        writeFloats(f, stats, 2);
    }
    if (!f) throw std::runtime_error("error writing " + path.string());
}

Policy loadPolicy(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open policy file " + path.string());
    char magic[4];
    if (!f.read(magic, 4) || std::memcmp(magic, kMagic, 4) != 0)
        throw std::runtime_error(path.string() + " is not a policy file");
    const uint32_t version = readU32(f);
    if (version != kVersion && version != kVersionRecurrent && version != kVersionValueStats)
        throw std::runtime_error(path.string() + ": unsupported policy file version");
    if (readU32(f) != kVehicleTypeCount) throw std::runtime_error(path.string() + ": wrong number of vehicle types");
    Policy policy;
    for (ActorCritic& net : policy) {
        Mlp actor = readMlp(f), critic = readMlp(f);
        Vec logStd(readSize(f));
        readFloats(f, logStd.data(), logStd.size());
        Lstm lstm;
        if (version >= kVersionRecurrent) {
            uint32_t units = readU32(f);
            if (units > 100000) throw std::runtime_error(path.string() + ": corrupt (bad LSTM size)");
            if (units > 0) {
                Mat wx = readMat(f), wh = readMat(f);
                Vec b(readSize(f));
                readFloats(f, b.data(), b.size());
                if (wh.cols() != units || wh.rows() != 4 * units || wx.rows() != 4 * units || b.size() != 4 * units)
                    throw std::runtime_error(path.string() + ": inconsistent LSTM shapes");
                lstm = Lstm(std::move(wx), std::move(wh), std::move(b));
            }
        }
        float stats[2] = {0.0f, 1.0f};
        if (version >= kVersionValueStats) {
            readFloats(f, stats, 2);
            if (!(stats[1] > 0.0f) || !std::isfinite(stats[0]) || !std::isfinite(stats[1]))
                throw std::runtime_error(path.string() + ": corrupt (bad value statistics)");
        }
        if (actor.inputSize() != critic.inputSize() || actor.outputSize() != logStd.size() || critic.outputSize() != 1 ||
            (!lstm.empty() && lstm.inputSize() + lstm.hiddenSize() != actor.inputSize()))
            throw std::runtime_error(path.string() + ": inconsistent network shapes");
        net = ActorCritic(std::move(actor), std::move(critic), std::move(logStd), std::move(lstm));
        net.restoreValueStats(stats[0], stats[1]);
    }
    return policy;
}

}  // namespace ppo
