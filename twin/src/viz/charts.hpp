#pragma once
// Training charts (ImPlot), the same as a run's plot.py: every episode's train_log.csv end to end.
//   How episodes end   per vehicle type: share of episodes ending in exit / crash / off-road / timeout / stuck
//   Return and length  mean episode return and length per vehicle type
//   PPO updates        policy / value loss, approx KL, clip fraction, explained variance, action std
//   Training progress  samples trained on (all episodes) and learning rate
// Rates over a moving window of iterations, weighted by how many episodes ended (as plot.py).
// Grey lines: where an episode starts. Yellow lines: where rewards were changed by hand.

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include <imgui.h>

namespace viz {

// train_log.csv rows of several episodes, end to end, by column name.
class LogTable {
public:
    void beginEpisode(const std::string& name, const std::string& header);
    void addRow(const std::string& line);
    size_t size() const { return x_.size(); }
    const std::vector<double>& x() const { return x_; }
    const std::vector<double>& col(const std::string& name) const;  // all NaN if missing
    const std::vector<double>& epStarts() const { return epStarts_; }
    const std::vector<std::string>& epNames() const { return epNames_; }
    std::vector<double> rewardMarks;  // x of reward changes

private:
    std::vector<size_t> map_;  // current header's column -> storage
    std::unordered_map<std::string, size_t> index_;
    std::vector<std::vector<double>> cols_;
    std::vector<double> x_, epStarts_;
    std::vector<std::string> epNames_;
    mutable std::vector<double> missing_;
};

// eps/ep0, ep1, ... train_log.csv (and reward_changes.csv), stopping at the first episode without a log.
LogTable loadRunLogs(const std::filesystem::path& epsDir);
// Something that changes when any of those files changes (sizes and times), to reload cheaply.
std::string runLogsSignature(const std::filesystem::path& epsDir);

class Charts {
public:
    // Draws the chart tabs in the current ImGui window. dt: simulation step (lengths in seconds).
    void draw(const LogTable& table, float dt);
    void invalidate() { dirty_ = true; }  // the table was reloaded

    int window = 50;      // moving window [iterations]
    bool autoFit = true;  // axes follow the data (untick to zoom / pan)

private:
    struct Line {
        std::string label;
        ImVec4 color;
        float weight = 1.5f;
        bool legend = true;
        std::vector<double> y;
    };
    struct Chart {
        std::string title;
        std::vector<Line> lines;
        bool logY = false, fixedY = false;
        double yMin = 0, yMax = 1;
        std::string empty;  // shown when there is nothing to plot
    };
    struct Tab {
        std::string name;
        int columns = 1;
        std::vector<Chart> charts;
    };
    void build(const LogTable& t, float dt);
    void drawChart(const Chart& c, const LogTable& t, ImVec2 size) const;

    std::vector<Tab> tabs_;
    bool dirty_ = true;
    int builtWindow_ = -1;
};

}  // namespace viz
