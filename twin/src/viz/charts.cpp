#include "viz/charts.hpp"

#include <implot.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>

namespace viz {

namespace fs = std::filesystem;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr const char* kTypes[] = {"car", "motorcycle", "bus"};

ImVec4 hex(unsigned rgb, float a = 1.0f) {
    return ImVec4(((rgb >> 16) & 0xff) / 255.0f, ((rgb >> 8) & 0xff) / 255.0f, (rgb & 0xff) / 255.0f, a);
}
const ImVec4 kTypeColor[] = {hex(0x3c8ad6), hex(0xe8892f), hex(0x5fae3c)};  // as in the viewer and plot.py
struct Outcome { const char* col; const char* label; ImVec4 color; };
const Outcome kOutcomes[] = {{"exits", "exit", hex(0x2e9e4f)},      {"crashes", "crash", hex(0xd64541)},
                             {"off_road", "off-road", hex(0xe8a23a)}, {"timeouts", "timeout", hex(0x7f8c8d)},
                             {"stuck", "stuck", hex(0x8e44ad)}};

// Rolling statistics, as pandas' rolling(window, min_periods=1).
std::vector<double> rollingSum(const std::vector<double>& v, int w) {  // NaN counts as 0
    std::vector<double> out(v.size());
    double s = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        s += std::isnan(v[i]) ? 0.0 : v[i];
        if (i >= static_cast<size_t>(w)) s -= std::isnan(v[i - w]) ? 0.0 : v[i - w];
        out[i] = s;
    }
    return out;
}

std::vector<double> rollingMean(const std::vector<double>& v, int w) {  // of the non-NaN values
    std::vector<double> out(v.size());
    double s = 0;
    int n = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (!std::isnan(v[i])) { s += v[i]; ++n; }
        if (i >= static_cast<size_t>(w) && !std::isnan(v[i - w])) { s -= v[i - w]; --n; }
        out[i] = n > 0 ? s / n : kNaN;
    }
    return out;
}

std::vector<double> ratio(const std::vector<double>& num, const std::vector<double>& den) {
    std::vector<double> out(num.size());
    for (size_t i = 0; i < num.size(); ++i) out[i] = den[i] > 0 ? num[i] / den[i] : kNaN;
    return out;
}

fs::path epDir(const fs::path& eps, int k) { return eps / ("ep" + std::to_string(k)); }

}  // namespace

// ---- LogTable

void LogTable::beginEpisode(const std::string& name, const std::string& header) {
    map_.clear();
    std::stringstream ss(header);
    std::string col;
    while (std::getline(ss, col, ',')) {
        if (!col.empty() && col.back() == '\r') col.pop_back();
        auto it = index_.find(col);
        if (it == index_.end()) {
            it = index_.emplace(col, cols_.size()).first;
            cols_.emplace_back(x_.size(), kNaN);
        }
        map_.push_back(it->second);
    }
    epStarts_.push_back(static_cast<double>(x_.size()));
    epNames_.push_back(name);
}

void LogTable::addRow(const std::string& line) {
    const size_t n = x_.size();
    for (auto& c : cols_) c.push_back(kNaN);
    size_t k = 0, pos = 0;
    while (pos <= line.size() && k < map_.size()) {
        size_t comma = line.find(',', pos);
        if (comma == std::string::npos) comma = line.size();
        std::string field = line.substr(pos, comma - pos);
        char* end = nullptr;
        double v = std::strtod(field.c_str(), &end);
        if (end != field.c_str()) cols_[map_[k]][n] = v;
        ++k;
        pos = comma + 1;
    }
    x_.push_back(static_cast<double>(n));
}

const std::vector<double>& LogTable::col(const std::string& name) const {
    auto it = index_.find(name);
    if (it != index_.end()) return cols_[it->second];
    missing_.assign(x_.size(), kNaN);
    return missing_;
}

LogTable loadRunLogs(const fs::path& eps) {
    LogTable t;
    for (int k = 0;; ++k) {
        std::ifstream f(epDir(eps, k) / "train_log.csv");
        std::string header;
        if (!f || !std::getline(f, header)) break;
        const double start = static_cast<double>(t.size());
        t.beginEpisode("ep" + std::to_string(k), header);
        for (std::string line; std::getline(f, line);)
            if (!line.empty() && line != "\r") t.addRow(line);
        std::ifstream changes(epDir(eps, k) / "reward_changes.csv");
        std::string line;
        std::getline(changes, line);  // header
        while (std::getline(changes, line)) {
            char* end = nullptr;
            double it = std::strtod(line.c_str(), &end);
            if (end != line.c_str()) t.rewardMarks.push_back(start + it);
        }
    }
    return t;
}

std::string runLogsSignature(const fs::path& eps) {
    std::string sig;
    std::error_code ec;
    for (int k = 0;; ++k) {
        fs::path log = epDir(eps, k) / "train_log.csv";
        if (!fs::exists(log, ec)) break;
        for (const fs::path& p : {log, epDir(eps, k) / "reward_changes.csv"}) {
            auto size = fs::file_size(p, ec);
            sig += std::to_string(ec ? 0 : size) + ",";
            auto time = fs::last_write_time(p, ec);
            sig += std::to_string(ec ? 0 : time.time_since_epoch().count()) + ";";
        }
    }
    return sig;
}

// ---- Charts

void Charts::build(const LogTable& t, float dt) {
    const int w = std::max(window, 1);
    tabs_.clear();

    Tab outcomes{"How episodes end", 1, {}};
    for (int k = 0; k < 3; ++k) {
        const std::string p = std::string(kTypes[k]) + "_";
        Chart c{std::string(kTypes[k]) + ": share of episodes", {}, false, true, 0, 1.0, ""};
        const auto& eps = t.col(p + "episodes");
        double total = 0;
        for (double e : eps) total += std::isnan(e) ? 0 : e;
        if (total == 0) c.empty = std::string("no ") + kTypes[k] + " episodes";
        auto den = rollingSum(eps, w);
        for (const Outcome& o : kOutcomes)
            c.lines.push_back({o.label, o.color, 1.5f, true, ratio(rollingSum(t.col(p + o.col), w), den)});
        outcomes.charts.push_back(std::move(c));
    }
    tabs_.push_back(std::move(outcomes));

    Tab ret{"Return and length", 1, {}};
    Chart cr{"mean episode return", {}, false, false, 0, 0, ""};
    Chart cl{"mean episode length [s]", {}, false, false, 0, 0, ""};
    for (int k = 0; k < 3; ++k) {
        const std::string p = std::string(kTypes[k]) + "_";
        const auto& eps = t.col(p + "episodes");
        const auto& mr = t.col(p + "mean_return");
        const auto& ml = t.col(p + "mean_length");
        std::vector<double> rs(t.size()), ls(t.size());
        for (size_t i = 0; i < t.size(); ++i) {
            double e = std::isnan(eps[i]) ? 0 : eps[i];
            rs[i] = e > 0 ? mr[i] * e : 0;
            ls[i] = e > 0 ? ml[i] * e * dt : 0;
        }
        auto den = rollingSum(eps, w);
        cr.lines.push_back({kTypes[k], kTypeColor[k], 1.5f, true, ratio(rollingSum(rs, w), den)});
        cl.lines.push_back({kTypes[k], kTypeColor[k], 1.5f, true, ratio(rollingSum(ls, w), den)});
    }
    ret.charts.push_back(std::move(cr));
    ret.charts.push_back(std::move(cl));
    tabs_.push_back(std::move(ret));

    Tab ppoTab{"PPO updates", 2, {}};
    struct Metric { const char* col; const char* title; bool log; };
    const Metric metrics[] = {{"policy_loss", "policy loss", false},   {"value_loss", "value loss", true},
                              {"approx_kl", "approx KL", false},       {"clip_fraction", "clip fraction", false},
                              {"explained_variance", "explained variance", false}, {"action_std", "action std", false}};
    for (const Metric& m : metrics) {
        Chart c{m.title, {}, m.log, false, 0, 0, ""};
        if (std::string(m.col) == "explained_variance") { c.fixedY = true; c.yMin = -0.5; c.yMax = 1.05; }
        for (int k = 0; k < 3; ++k) {
            const std::string p = std::string(kTypes[k]) + "_";
            const auto& samples = t.col(p + "samples");
            const auto& v = t.col(p + m.col);
            std::vector<double> y(t.size());
            for (size_t i = 0; i < t.size(); ++i) y[i] = samples[i] > 0 ? v[i] : kNaN;  // no update while frozen
            ImVec4 faint = kTypeColor[k];
            faint.w = 0.25f;
            c.lines.push_back({std::string(kTypes[k]) + "##raw", faint, 1.0f, false, y});
            c.lines.push_back({kTypes[k], kTypeColor[k], 1.5f, true, rollingMean(y, w)});
        }
        ppoTab.charts.push_back(std::move(c));
    }
    tabs_.push_back(std::move(ppoTab));

    Tab prog{"Training progress", 1, {}};
    Chart cs{"samples trained on (all episodes)", {}, false, false, 0, 0, ""};
    Chart clr{"learning rate", {}, false, false, 0, 0, ""};
    for (int k = 0; k < 3; ++k) {
        const std::string p = std::string(kTypes[k]) + "_";
        const auto& samples = t.col(p + "samples");
        std::vector<double> cum(t.size());
        double s = 0;
        for (size_t i = 0; i < t.size(); ++i) cum[i] = s += std::isnan(samples[i]) ? 0 : samples[i];
        cs.lines.push_back({kTypes[k], kTypeColor[k], 1.5f, true, cum});
        clr.lines.push_back({kTypes[k], kTypeColor[k], 1.5f, true, t.col(p + "learning_rate")});
    }
    prog.charts.push_back(std::move(cs));
    prog.charts.push_back(std::move(clr));
    tabs_.push_back(std::move(prog));
}

void Charts::drawChart(const Chart& c, const LogTable& t, ImVec2 size) const {
    if (!ImPlot::BeginPlot(c.title.c_str(), size)) return;
    ImPlotAxisFlags xf = autoFit ? ImPlotAxisFlags_AutoFit : 0;
    ImPlotAxisFlags yf = autoFit && !c.fixedY ? ImPlotAxisFlags_AutoFit : 0;
    ImPlot::SetupAxes(nullptr, nullptr, xf, yf);
    if (c.logY) ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
    if (c.fixedY) ImPlot::SetupAxisLimits(ImAxis_Y1, c.yMin, c.yMax, ImPlotCond_Always);
    ImPlot::SetupLegend(ImPlotLocation_NorthWest);
    ImPlot::SetupFinish();

    // Long runs: every k-th point only (about 2 per pixel), to keep drawing cheap.
    const int n = static_cast<int>(t.size());
    const int k = std::max(1, static_cast<int>(n / std::max(2.0f * size.x, 200.0f)));
    for (const Line& l : c.lines) {
        if (n == 0) break;
        ImPlotSpec spec;
        spec.LineColor = l.color;
        spec.LineWeight = l.weight;
        spec.Stride = k * static_cast<int>(sizeof(double));
        if (!l.legend) spec.Flags = ImPlotItemFlags_NoLegend;
        ImPlot::PlotLine(l.label.c_str(), t.x().data(), l.y.data(), (n + k - 1) / k, spec);
    }
    const auto& starts = t.epStarts();
    if (!starts.empty()) {
        ImPlotSpec spec;
        spec.LineColor = ImVec4(0.6f, 0.6f, 0.6f, 0.5f);
        spec.Flags = ImPlotItemFlags_NoLegend;
        ImPlot::PlotInfLines("##episodes", starts.data(), static_cast<int>(starts.size()), spec);
        for (size_t e = 0; e < starts.size(); ++e)
            ImPlot::TagX(starts[e], ImVec4(0.35f, 0.35f, 0.35f, 1.0f), "%s", t.epNames()[e].c_str());
    }
    if (!t.rewardMarks.empty()) {
        ImPlotSpec spec;
        spec.LineColor = ImVec4(0.95f, 0.8f, 0.2f, 0.8f);
        spec.LineWeight = 1.5f;
        spec.Flags = ImPlotItemFlags_NoLegend;
        ImPlot::PlotInfLines("##rewards", t.rewardMarks.data(), static_cast<int>(t.rewardMarks.size()), spec);
    }
    if (!c.empty.empty()) {
        ImPlotRect r = ImPlot::GetPlotLimits();
        ImPlot::PlotText(c.empty.c_str(), (r.X.Min + r.X.Max) / 2, (r.Y.Min + r.Y.Max) / 2);
    }
    ImPlot::EndPlot();
}

void Charts::draw(const LogTable& table, float dt) {
    if (dirty_ || window != builtWindow_) {
        build(table, dt);
        dirty_ = false;
        builtWindow_ = window;
    }
    if (table.size() == 0) {
        ImGui::TextDisabled("No training logs yet: train ep0 first.");
        return;
    }
    if (!ImGui::BeginTabBar("charts")) return;
    for (const Tab& tab : tabs_) {
        if (!ImGui::BeginTabItem(tab.name.c_str())) continue;
        const int cols = tab.columns;
        const int rows = static_cast<int>((tab.charts.size() + cols - 1) / cols);
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float sp = ImGui::GetStyle().ItemSpacing.x;
        ImVec2 size((avail.x - sp * (cols - 1)) / cols, std::max((avail.y - sp * (rows - 1)) / rows, 120.0f));
        for (size_t c = 0; c < tab.charts.size(); ++c) {
            if (c % cols != 0) ImGui::SameLine();
            drawChart(tab.charts[c], table, size);
        }
        ImGui::EndTabItem();
    }
    ImGui::EndTabBar();
}

}  // namespace viz
