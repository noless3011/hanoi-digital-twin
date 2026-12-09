#include "viz/run_app.hpp"

#include <imgui.h>
#include <implot.h>
#include <raylib.h>
#include <rlImGui.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "json_util.hpp"
#include "ppo/training_run.hpp"
#include "viz/charts.hpp"
#include "viz/process.hpp"

namespace viz {

namespace fs = std::filesystem;

namespace {

const ImVec4 kGreen(0.4f, 0.9f, 0.4f, 1), kYellow(0.95f, 0.8f, 0.2f, 1), kBlue(0.6f, 0.8f, 1.0f, 1),
    kRed(1.0f, 0.45f, 0.4f, 1);

bool sameRewards(const ppo::RewardConfig& a, const ppo::RewardConfig& b) {
    for (const ppo::RewardField& f : ppo::kRewardFields)
        if (a.*f.member != b.*f.member) return false;
    return true;
}

std::string fmtFloat(float v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g", static_cast<double>(v));
    return buf;
}

std::string readText(const fs::path& p) {
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string now() {
    std::time_t t = std::time(nullptr);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%d %H:%M:%S", std::localtime(&t));
    return buf;
}

// ---- compare report (as the console menus wrote it)

struct Counts { int spawned = 0, exited = 0, crashed = 0, offroad = 0, timeout = 0, stuck = 0; };
constexpr const char* kTypeNames[] = {"car", "motorcycle", "bus", "total"};

std::map<std::string, Counts> parseCounts(const std::vector<std::string>& lines) {
    std::map<std::string, Counts> c;
    for (const char* t : kTypeNames) c[t] = {};
    for (const std::string& l : lines) {
        if (l.empty() || (l[0] != ' ' && l[0] != '\t')) continue;
        char name[32];
        Counts n;
        if (std::sscanf(l.c_str(), " %31[^:]: spawned %d, exited %d, crashed %d, off-road %d, timed out %d, stuck %d", name,
                        &n.spawned, &n.exited, &n.crashed, &n.offroad, &n.timeout, &n.stuck) != 7)
            continue;
        for (const std::string& key : {std::string(name), std::string("total")}) {
            Counts& d = c[key];
            d.spawned += n.spawned; d.exited += n.exited; d.crashed += n.crashed;
            d.offroad += n.offroad; d.timeout += n.timeout; d.stuck += n.stuck;
        }
    }
    return c;
}

std::string pct(double x) {
    char b[16];
    std::snprintf(b, sizeof b, "%.0f%%", 100.0 * x);
    return b;
}

std::string compareRow(const std::string& type, const std::string& driver, const Counts& t, float seconds) {
    const double ended = std::max(t.exited + t.crashed + t.offroad + t.timeout + t.stuck, 1);
    char b[256];
    std::snprintf(b, sizeof b, "%-11s %-8s %8d %7d %10.1f %7d %8d %9d %6d %7s %7s %7s %9s %7s", type.c_str(), driver.c_str(),
                  t.spawned, t.exited, t.exited / (seconds / 60.0), t.crashed, t.offroad, t.timeout, t.stuck,
                  pct(t.exited / ended).c_str(), pct(t.crashed / ended).c_str(), pct(t.offroad / ended).c_str(),
                  pct(t.timeout / ended).c_str(), pct(t.stuck / ended).c_str());
    return b;
}

std::string firstWith(const std::vector<std::string>& lines, const std::string& prefix) {
    for (const std::string& l : lines)
        if (l.rfind(prefix, 0) == 0) return l;
    return {};
}

// ---- episodes on disk

struct EpInfo {
    int k = 0;
    fs::path dir;
    bool trained = false, policy = false, video = false, compare = false, log = false;
    std::string trainedText;
    int clips = -1;   // entries in "demand" (-1: none given)
    long long seed = -1;
};

}  // namespace

class App {
public:
    explicit App(const RunAppConfig& cfg)
        : cfg_(cfg), eps_(cfg.runDir / "eps"), root_((cfg.runDir / ".." / "..").lexically_normal()),
          run_(cfg.runDir.filename().string()) {
        if (run_.empty()) run_ = cfg.runDir.parent_path().filename().string();
        refresh();
        worker_ = std::thread([this] { work(); });
        if (cfg_.autoStart) startAuto();
    }

    int loop();

private:
    enum class Kind { Train, Record, Compare };
    struct Task { Kind kind; int ep; };
    static const char* verb(Kind k) { return k == Kind::Train ? "train" : k == Kind::Record ? "record" : "compare"; }

    fs::path epDir(int k) const { return eps_ / ("ep" + std::to_string(k)); }

    void print(const std::string& line) {
        std::cout << line << "\n" << std::flush;
        std::lock_guard<std::mutex> lock(logMutex_);
        log_.push_back(line);
        if (log_.size() > 4000) log_.erase(log_.begin(), log_.begin() + 1000);
        logGrew_ = true;
    }

    // ---- state from disk

    void refresh() {
        std::vector<EpInfo> eps;
        for (int k = 0;; ++k) {
            EpInfo e;
            e.k = k;
            e.dir = epDir(k);
            if (!fs::exists(e.dir / "train.json")) break;
            e.trained = fs::exists(e.dir / "trained.txt");
            e.policy = fs::exists(e.dir / "policy.bin");
            e.video = fs::exists(e.dir / ("ep" + std::to_string(k) + ".mp4"));
            e.compare = fs::exists(e.dir / "compare.txt");
            e.log = fs::exists(e.dir / "train_log.csv");
            if (e.trained) {
                e.trainedText = readText(e.dir / "trained.txt");
                while (!e.trainedText.empty() && (e.trainedText.back() == '\n' || e.trainedText.back() == '\r'))
                    e.trainedText.pop_back();
            }
            try {
                nlohmann::json j = jsonutil::parseFile(e.dir / "train.json");
                if (j.contains("demand")) e.clips = j["demand"].is_array() ? static_cast<int>(j["demand"].size()) : 1;
                if (j.contains("seed") && j["seed"].is_number()) e.seed = j["seed"].get<long long>();
                if (k == 0 && j.contains("env") && j["env"].contains("dt")) dt_ = j["env"]["dt"].get<float>();
            } catch (...) {
            }
            eps.push_back(std::move(e));
        }
        episodes_ = std::move(eps);
        next_ = -1;
        for (const EpInfo& e : episodes_)
            if (!e.trained) { next_ = e.k; break; }
        int latest = 0;  // the latest trained episode: selected at start, and followed as new ones finish
        for (const EpInfo& e : episodes_)
            if (e.trained) latest = e.k;
        if (selected_ < 0 || selected_ >= static_cast<int>(episodes_.size()) || selected_ == latestTrained_)
            selected_ = latest;
        latestTrained_ = latest;
        // what the next training would start with
        nextBase_.reset();
        if (next_ >= 0) {
            try {
                nextBase_ = ppo::episodeRewards(epDir(next_), next_ > 0 ? epDir(next_ - 1) : fs::path());
            } catch (const std::exception& e) {
                print(std::string("cannot read rewards: ") + e.what());
            }
        }
        std::string sig = runLogsSignature(eps_);
        if (sig != logSig_) {
            logSig_ = sig;
            table_ = loadRunLogs(eps_);
            charts_.invalidate();
        }
    }

    // ---- task queue (worker thread)

    void enqueue(Kind kind, int ep) {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.push_back({kind, ep});
        cv_.notify_all();
    }

    void startAuto() {
        std::lock_guard<std::mutex> lock(mutex_);
        auto_ = true;
        print("auto: train + record + compare every remaining episode (Stop auto: after the current step)");
        if (queue_.empty() && !current_) enqueueAutoNext();
        cv_.notify_all();
    }

    void stopAuto() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (auto_) print("auto: stopping after the current step");
        auto_ = false;
        queue_.clear();
    }

    void enqueueAutoNext() {  // under mutex_
        int k = -1;
        for (int i = 0;; ++i) {
            if (!fs::exists(epDir(i) / "train.json")) break;
            if (!fs::exists(epDir(i) / "trained.txt")) { k = i; break; }
        }
        if (k < 0) {
            auto_ = false;
            print("auto: all episodes trained, recorded and compared");
            return;
        }
        queue_.push_back({Kind::Train, k});
        queue_.push_back({Kind::Record, k});
        queue_.push_back({Kind::Compare, k});
    }

    void work() {
        for (;;) {
            Task t;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [&] { return quitting_ || !queue_.empty(); });
                if (quitting_) return;
                t = queue_.front();
                queue_.pop_front();
                current_ = t;
            }
            bool ok = false;
            try {
                ok = t.kind == Kind::Train ? train(t.ep) : t.kind == Kind::Record ? record(t.ep) : compare(t.ep);
            } catch (const std::exception& e) {
                print(std::string("error: ") + e.what());
            }
            std::lock_guard<std::mutex> lock(mutex_);
            current_.reset();
            if (!ok) {
                if (auto_) print(std::string("auto: stopped (") + verb(t.kind) + " ep" + std::to_string(t.ep) + " failed)");
                auto_ = false;
                queue_.clear();
            }
            if (auto_ && queue_.empty() && !quitting_) enqueueAutoNext();
        }
    }

    std::pair<int, std::vector<std::string>> git(const std::string& args) {
        std::vector<std::string> out;
        int code = runCommand("git -C " + quoted(root_) + " " + args, [&](const std::string& l) { out.push_back(l); });
        return {code, out};
    }

    // Commit uncommitted changes under root_ (this project's folder) and nothing else: root_ sits inside a
    // larger repository, whose other changes must not be swept into a training snapshot. Returns the
    // short hash of HEAD ("" without git).
    std::string snapshot(int k) {
        auto [code, dirty] = git("status --porcelain -- .");
        if (code != 0) { print("git not available: no code snapshot"); return ""; }
        if (!dirty.empty()) {
            git("add -A -- .");
            auto [c, out] = git("commit -q -m \"" + run_ + " ep" + std::to_string(k) + ": snapshot before training\" -- .");
            if (c != 0) print("git commit failed: no code snapshot");
        }
        auto [c2, hash] = git("rev-parse --short HEAD");
        std::string h = c2 == 0 && !hash.empty() ? hash[0] : "";
        if (!h.empty()) print("code snapshot: " + h + (dirty.empty() ? " (no changes)" : " (new commit)"));
        return h;
    }

    bool train(int k) {
        const fs::path dir = epDir(k);
        if (fs::exists(dir / "trained.txt")) { print("ep" + std::to_string(k) + " is already trained"); return true; }
        const std::string hash = snapshot(k);
        print("--- training ep" + std::to_string(k) + " ---");
        ppo::TrainingSpec spec = ppo::TrainingSpec::load(dir / "train.json", cfg_.defaultStreet, cfg_.defaultVehicles);
        std::optional<ppo::RewardConfig> chosen;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            chosen = nextRewards_;
            nextRewards_.reset();
        }
        const fs::path prev = k > 0 ? epDir(k - 1) / "config.json" : fs::path();
        if (chosen) {
            spec.trainer.reward = *chosen;
            print("rewards: as set in the app");
        } else if (!prev.empty() && fs::exists(prev)) {
            std::vector<std::string> changed;
            spec.trainer.reward = ppo::episodeRewards(dir, epDir(k - 1), &changed);
            std::string note;
            for (const std::string& c : changed) note += (note.empty() ? "" : ", ") + c;
            print("rewards: as ep" + std::to_string(k - 1) + " ended (" + prev.string() + ")" +
                  (note.empty() ? "" : "; from train.json (changed for this episode): " + note));
        }
        {
            std::lock_guard<std::mutex> lock(control_.mutex);
            control_.paused = control_.saveNow = control_.endEpisode = control_.stop = false;
            control_.pendingReward.reset();
        }
        ppo::TrainOutcome outcome = ppo::runTraining(spec, &control_, [this](const std::string& l) { print(l); });
        if (outcome == ppo::TrainOutcome::Stopped) {
            print("training ep" + std::to_string(k) + " stopped: not counted as trained");
            return false;
        }
        std::ofstream(dir / "trained.txt") << "trained " << now() << (hash.empty() ? "" : " at commit " + hash) << "\n";
        print("ep" + std::to_string(k) + " trained: " + (dir / "policy.bin").string());
        return true;
    }

    bool record(int k) {
        const fs::path dir = epDir(k);
        const fs::path video = dir / ("ep" + std::to_string(k) + ".mp4");
        char secs[16];
        std::snprintf(secs, sizeof secs, "%g", static_cast<double>(cfg_.recordSeconds));
        print("--- recording ep" + std::to_string(k) + " (" + secs + " s) -> " + video.string() + " ---");
        int code = runCommand(quoted(cfg_.exe) + " --run " + quoted(dir) + " --record " + quoted(video) +
                                  " --record-seconds " + secs,
                              [this](const std::string& l) {
                                  if (l.rfind("INFO:", 0) != 0) print(l);
                              });
        if (code != 0) { print("recording ep" + std::to_string(k) + " failed (exit code " + std::to_string(code) + ")"); return false; }
        return true;
    }

    bool compare(int k) {
        const fs::path dir = epDir(k);
        const std::string name = "ep" + std::to_string(k);
        char secs[16], seed[32];
        std::snprintf(secs, sizeof secs, "%g", static_cast<double>(cfg_.compareSeconds));
        std::snprintf(seed, sizeof seed, "%llu", static_cast<unsigned long long>(cfg_.compareSeed));
        print("--- comparing " + name + " with the choice model (" + secs + " s, seed " + seed + ") ---");
        const std::string base = quoted(cfg_.exe) + " --run " + quoted(dir) + " --headless " + secs + " --seed " + seed;
        std::vector<std::string> nn, ch;
        int c1 = runCommand(base, [&](const std::string& l) { nn.push_back(l); });
        if (c1 != 0) { for (auto& l : nn) print(l); print("compare failed (policy run)"); return false; }
        int c2 = runCommand(base + " --driver choice", [&](const std::string& l) { ch.push_back(l); });
        if (c2 != 0) { for (auto& l : ch) print(l); print("compare failed (choice run)"); return false; }

        std::string conditions = firstWith(nn, "t=");
        if (auto sp = conditions.find(' '); sp != std::string::npos) conditions = conditions.substr(sp + 1);
        if (conditions.rfind("driver ", 0) == 0)
            if (auto c = conditions.find(", "); c != std::string::npos) conditions = conditions.substr(c + 2);
        auto replayLine = [](const std::string& l) {  // "replay: ..." without the label
            return l.rfind("replay: ", 0) == 0 ? l.substr(8) : l;
        };
        auto cn = parseCounts(nn), cc = parseCounts(ch);
        const float seconds = cfg_.compareSeconds;
        std::vector<std::string> report;
        report.push_back(name + " vs the choice model - " + secs + " s simulated, " + conditions);
        char h[256];
        std::snprintf(h, sizeof h, "%-11s %-8s %8s %7s %10s %7s %8s %9s %6s %7s %7s %7s %9s %7s", "type", "driver", "spawned",
                      "exited", "exits/min", "crashed", "off-road", "timed out", "stuck", "exit %", "crash %", "off %",
                      "timeout %", "stuck %");
        report.push_back(h);
        for (const char* t : kTypeNames) {
            report.push_back(compareRow(t, name, cn[t], seconds));
            report.push_back(compareRow("", "choice", cc[t], seconds));
        }
        report.push_back("vehicles from the video (late: waited for room; gave up: never found room):");
        report.push_back("  " + name + ":   " + replayLine(firstWith(nn, "replay: ")));
        report.push_back("  choice: " + replayLine(firstWith(ch, "replay: ")));
        report.push_back("(% = share of the vehicles that left the road, by how they left it)");
        std::ofstream f(dir / "compare.txt");
        for (const std::string& l : report) {
            f << l << "\n";
            print(l);
        }
        print("saved " + (dir / "compare.txt").string());
        return true;
    }

    // ---- UI

    void drawRunPanel();
    void drawTrainingPanel();
    void drawRewardsPanel();
    void drawMain();
    bool busy() {
        std::lock_guard<std::mutex> lock(mutex_);
        return current_.has_value() || !queue_.empty();
    }

    RunAppConfig cfg_;
    fs::path eps_, root_;
    std::string run_;
    float dt_ = 0.1f;

    // from disk (UI thread)
    std::vector<EpInfo> episodes_;
    int next_ = -1, selected_ = -1, latestTrained_ = -1;
    std::optional<ppo::RewardConfig> nextBase_;
    LogTable table_;
    std::string logSig_;
    Charts charts_;
    double lastRefresh_ = 0;

    // tasks
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Task> queue_;
    std::optional<Task> current_;
    bool auto_ = false, quitting_ = false;
    std::optional<ppo::RewardConfig> nextRewards_;  // set in the app while idle: the next training uses them
    std::thread worker_;
    ppo::TrainingControl control_;

    // output log
    std::mutex logMutex_;
    std::vector<std::string> log_;
    bool logGrew_ = false;

    // reward editor
    ppo::RewardConfig edit_, editBase_;
    bool editInit_ = false;
    bool quitAsked_ = false;
    int mainTab_ = 0;
};

void App::drawRunPanel() {
    std::optional<Task> cur;
    size_t queued;
    bool autoOn;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cur = current_;
        queued = queue_.size();
        autoOn = auto_;
    }
    ImGui::Text("%s", run_.c_str());
    ImGui::TextDisabled("%s", cfg_.runDir.string().c_str());
    if (cur) ImGui::TextColored(kBlue, "%sing ep%d ...", cur->kind == Kind::Train ? "train" : cur->kind == Kind::Record ? "record" : "compar", cur->ep);
    else ImGui::TextColored(kGreen, "idle");
    if (queued > 0) { ImGui::SameLine(); ImGui::TextDisabled("(+%zu queued)", queued); }
    if (autoOn) { ImGui::SameLine(); ImGui::TextColored(kYellow, "AUTO"); }

    const bool nextQueued = [&] {
        std::lock_guard<std::mutex> lock(mutex_);
        if (current_ && current_->kind == Kind::Train) return true;
        for (const Task& t : queue_) if (t.kind == Kind::Train) return true;
        return false;
    }();
    ImGui::BeginDisabled(next_ < 0 || nextQueued);
    std::string trainLabel = next_ >= 0 ? "Train ep" + std::to_string(next_) : "All trained";
    if (ImGui::Button(trainLabel.c_str(), ImVec2(120, 0))) enqueue(Kind::Train, next_);
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (!autoOn) {
        ImGui::BeginDisabled(next_ < 0);
        std::string autoLabel = next_ >= 0 ? "Auto ep" + std::to_string(next_) + ".." + "ep" + std::to_string(episodes_.size() - 1) : "Auto";
        if (ImGui::Button(autoLabel.c_str(), ImVec2(130, 0))) startAuto();
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("train + record + compare each remaining episode");
    } else if (ImGui::Button("Stop auto", ImVec2(130, 0))) {
        stopAuto();
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(queued == 0);
    if (ImGui::Button("Clear queue")) { std::lock_guard<std::mutex> lock(mutex_); queue_.clear(); }
    ImGui::EndDisabled();

    ImGui::Spacing();
    if (ImGui::BeginTable("eps", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_ScrollY,
                          ImVec2(0, 23.0f * std::min<float>(static_cast<float>(episodes_.size()) + 1.0f, 11.0f)))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("ep", ImGuiTableColumnFlags_WidthFixed, 34);
        ImGui::TableSetupColumn("clips", ImGuiTableColumnFlags_WidthFixed, 50);
        ImGui::TableSetupColumn("status", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("video", ImGuiTableColumnFlags_WidthFixed, 40);
        ImGui::TableSetupColumn("cmp", ImGuiTableColumnFlags_WidthFixed, 30);
        ImGui::TableHeadersRow();
        for (const EpInfo& e : episodes_) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            std::string label = "ep" + std::to_string(e.k);
            if (ImGui::Selectable(label.c_str(), selected_ == e.k, ImGuiSelectableFlags_SpanAllColumns)) selected_ = e.k;
            if (!e.trainedText.empty() && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", e.trainedText.c_str());
            ImGui::TableNextColumn();
            if (e.clips >= 0) ImGui::Text("%d", e.clips);
            ImGui::TableNextColumn();
            const bool training = cur && cur->kind == Kind::Train && cur->ep == e.k;
            if (training) ImGui::TextColored(kBlue, "training");
            else if (e.trained) ImGui::TextColored(kGreen, "trained");
            else if (e.log) ImGui::TextColored(kRed, "interrupted");
            else if (e.k == next_) ImGui::TextDisabled("next");
            else ImGui::TextDisabled("-");
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(e.video ? "yes" : "");
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(e.compare ? "yes" : "");
        }
        ImGui::EndTable();
    }

    if (selected_ >= 0 && selected_ < static_cast<int>(episodes_.size())) {
        const EpInfo& e = episodes_[static_cast<size_t>(selected_)];
        ImGui::Text("ep%d:", e.k);
        ImGui::SameLine();
        ImGui::BeginDisabled(!e.policy);
        if (ImGui::Button("View")) {
            print("opening the viewer for ep" + std::to_string(e.k));
            startDetached(quoted(cfg_.exe) + " --run " + quoted(e.dir));
        }
        ImGui::SameLine();
        if (ImGui::Button("Record")) enqueue(Kind::Record, e.k);
        ImGui::SameLine();
        if (ImGui::Button("Compare")) enqueue(Kind::Compare, e.k);
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(!e.video);
        if (ImGui::Button("Play")) startDetached(quoted(e.dir / ("ep" + std::to_string(e.k) + ".mp4")));
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Folder")) startDetached("explorer " + quoted(e.dir));
        if (!e.policy) ImGui::TextDisabled("no policy yet (train it first)");
        else if (e.policy && !e.trained) ImGui::TextDisabled("policy from an unfinished training");
    }
}

void App::drawTrainingPanel() {
    bool running, paused;
    std::string status, lastChange;
    {
        std::lock_guard<std::mutex> lock(control_.mutex);
        running = control_.running;
        paused = control_.paused;
        status = control_.status;
        lastChange = control_.lastChange;
    }
    if (!running) {
        ImGui::TextDisabled("not training");
        return;
    }
    if (paused) ImGui::TextColored(kYellow, "paused (after the current iteration)");
    ImGui::PushTextWrapPos(0);
    ImGui::TextUnformatted(status.empty() ? "starting ..." : status.c_str());
    ImGui::PopTextWrapPos();
    if (ImGui::Button(paused ? "Resume" : "Pause", ImVec2(80, 0))) {
        std::lock_guard<std::mutex> lock(control_.mutex);
        control_.paused = !control_.paused;
        control_.wake.notify_all();
    }
    ImGui::SameLine();
    if (ImGui::Button("Save policy now")) {
        std::lock_guard<std::mutex> lock(control_.mutex);
        control_.saveNow = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("End episode...")) ImGui::OpenPopup("End episode");
    ImGui::SameLine();
    if (ImGui::Button("Stop...")) ImGui::OpenPopup("Stop training");
    if (ImGui::BeginPopupModal("End episode", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextUnformatted("Finish this episode now, as if every type had used its budget?\n"
                               "The policy is saved and the episode counts as trained (auto mode goes on).");
        if (ImGui::Button("End episode", ImVec2(120, 0))) {
            std::lock_guard<std::mutex> lock(control_.mutex);
            control_.endEpisode = true;
            control_.paused = false;
            control_.wake.notify_all();
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(120, 0))) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (ImGui::BeginPopupModal("Stop training", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextUnformatted("Stop this training? The policy is saved, but the episode does not count as\n"
                               "trained: it is trained again (from the start) next time. Auto mode stops.");
        if (ImGui::Button("Stop training", ImVec2(120, 0))) {
            std::lock_guard<std::mutex> lock(control_.mutex);
            control_.stop = true;
            control_.paused = false;
            control_.wake.notify_all();
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(120, 0))) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (!lastChange.empty()) {
        ImGui::PushTextWrapPos(0);
        ImGui::TextDisabled("last reward change %s", lastChange.c_str());
        ImGui::PopTextWrapPos();
    }
}

void App::drawRewardsPanel() {
    bool running;
    bool pending;
    ppo::RewardConfig active;
    {
        std::lock_guard<std::mutex> lock(control_.mutex);
        running = control_.running;
        pending = control_.pendingReward.has_value();
        active = control_.reward;
    }
    std::optional<ppo::RewardConfig> chosen;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        chosen = nextRewards_;
    }
    if (!running) {
        if (chosen) active = *chosen;
        else if (nextBase_) active = *nextBase_;
        else {
            ImGui::TextDisabled("no episode left to train");
            return;
        }
    }
    // Follow outside changes (a training started, applied, ...) unless the user is editing.
    if (!editInit_ || !sameRewards(active, editBase_)) {
        if (!editInit_ || sameRewards(edit_, editBase_)) edit_ = active;
        editBase_ = active;
        editInit_ = true;
    }
    if (running) ImGui::TextDisabled("Apply: used from the next iteration on.");
    else if (chosen) ImGui::TextColored(kYellow, "set here: ep%d will start with these", next_);
    else ImGui::TextDisabled("ep%d will start with these (%s). Apply to change.", next_,
                             next_ > 0 ? "as the previous episode ended" : "its train.json");

    bool dirty = false;
    if (ImGui::BeginTable("rewards", 2, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("key", ImGuiTableColumnFlags_WidthFixed, 100);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);
        for (const ppo::RewardField& f : ppo::kRewardFields) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            const bool changed = edit_.*f.member != active.*f.member;
            dirty = dirty || changed;
            if (changed) ImGui::TextColored(kYellow, "%s", f.key);
            else ImGui::TextUnformatted(f.key);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s\nin use: %s", f.help, fmtFloat(active.*f.member).c_str());
            ImGui::TableNextColumn();
            ImGui::SetNextItemWidth(-1);
            ImGui::PushID(f.key);
            ImGui::InputFloat("##v", &(edit_.*f.member), 0.01f, 1.0f, "%.4g");
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    // Reward-design warnings for the edited values (before Apply).
    {
        // Every way of failing should cost about the same: if one is much cheaper, the policy learns to
        // end its episodes that way instead of trying (e.g. stopping until "stuck", or leaving the road).
        struct Failure { const char* key; float value; };
        std::vector<Failure> fails{{"crash", edit_.crash}, {"offRoad", edit_.offRoad}, {"stuck", edit_.stuck}};
        if (edit_.timeout != 0) fails.push_back({"timeout", edit_.timeout});
        auto cheapest = *std::max_element(fails.begin(), fails.end(),
                                          [](const Failure& a, const Failure& b) { return a.value < b.value; });
        auto dearest = *std::min_element(fails.begin(), fails.end(),
                                         [](const Failure& a, const Failure& b) { return a.value < b.value; });
        ImGui::PushTextWrapPos(0);
        if (cheapest.value > 0)
            ImGui::TextColored(kRed, "! %s is a reward (%s), not a penalty.", cheapest.key, fmtFloat(cheapest.value).c_str());
        else if (dearest.value < 0 && cheapest.value > 0.75f * dearest.value)
            ImGui::TextColored(kRed,
                               "! Cheapest way to fail: %s (%s) vs %s (%s). The policy may learn to end episodes "
                               "that way. Keep crash / offRoad / stuck / timeout about equal.",
                               cheapest.key, fmtFloat(cheapest.value).c_str(), dearest.key, fmtFloat(dearest.value).c_str());
        if (edit_.steering > 0.05f)
            ImGui::TextColored(kRed, "! steering %s: full lock costs %s per step, more than driving earns (~0.1): "
                               "turns become expensive. Keep it <= 0.01.",
                               fmtFloat(edit_.steering).c_str(), fmtFloat(edit_.steering).c_str());
        if (edit_.reachedExit > 10.0f * std::max(std::abs(dearest.value), 1.0f))
            ImGui::TextColored(kYellow, "! reachedExit %s is far larger than everything else: it only helps once "
                               "vehicles already reach exits, and makes value estimates unstable.",
                               fmtFloat(edit_.reachedExit).c_str());
        ImGui::PopTextWrapPos();
    }
    ImGui::BeginDisabled(!dirty);
    if (ImGui::Button("Apply", ImVec2(100, 0))) {
        if (running) {
            std::lock_guard<std::mutex> lock(control_.mutex);
            control_.pendingReward = edit_;
            control_.wake.notify_all();
        } else {
            std::lock_guard<std::mutex> lock(mutex_);
            nextRewards_ = edit_;
            print("rewards set for the next training (ep" + std::to_string(next_) + ")");
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Revert", ImVec2(100, 0))) edit_ = active;
    ImGui::EndDisabled();
    if (!running && chosen) {
        ImGui::SameLine();
        if (ImGui::Button("Reset")) {
            std::lock_guard<std::mutex> lock(mutex_);
            nextRewards_.reset();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("forget these: start as the previous episode ended");
    }
    if (pending) ImGui::TextColored(kYellow, "applying at the next iteration ...");
}

void App::drawMain() {
    if (ImGui::BeginTabBar("main")) {
        if (ImGui::BeginTabItem("Charts")) {
            ImGui::SetNextItemWidth(160);
            ImGui::SliderInt("moving window", &charts_.window, 1, 500);
            ImGui::SameLine();
            ImGui::Checkbox("auto-fit axes (untick to zoom / pan)", &charts_.autoFit);
            ImGui::SameLine();
            ImGui::TextDisabled("%zu iterations, %zu episodes", table_.size(), table_.epNames().size());
            charts_.draw(table_, dt_);
            ImGui::EndTabItem();
        }
        std::string cmpLabel = "Comparison (ep" + std::to_string(std::max(selected_, 0)) + ")###cmp";
        if (ImGui::BeginTabItem(cmpLabel.c_str())) {
            fs::path f = epDir(std::max(selected_, 0)) / "compare.txt";
            if (fs::exists(f)) ImGui::TextUnformatted(readText(f).c_str());
            else ImGui::TextDisabled("No comparison for this episode yet (Compare).");
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}

int App::loop() {
    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT);
    InitWindow(1650, 980, ("traffic_ppo - " + run_).c_str());
    SetTargetFPS(30);  // leave the CPU to training
    SetExitKey(KEY_NULL);
    rlImGuiSetup(true);
    ImPlot::CreateContext();
    ImGui::GetStyle().AntiAliasedLinesUseTex = false;  // texture lines show long thin segments dashed here

    while (true) {
        if (GetTime() - lastRefresh_ > 1.0) {
            refresh();
            lastRefresh_ = GetTime();
        }
        if (WindowShouldClose()) {
            if (busy()) quitAsked_ = true;
            else break;
        }

        BeginDrawing();
        ClearBackground(Color{30, 30, 34, 255});
        rlImGuiBegin();
        const float W = static_cast<float>(GetScreenWidth()), H = static_cast<float>(GetScreenHeight());
        const float panelW = 420, logH = 190;
        const ImGuiWindowFlags fixed = ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                                       ImGuiWindowFlags_NoSavedSettings;

        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(panelW, H));
        ImGui::Begin("Run", nullptr, fixed);
        if (ImGui::CollapsingHeader("Episodes", ImGuiTreeNodeFlags_DefaultOpen)) drawRunPanel();
        if (ImGui::CollapsingHeader("Training", ImGuiTreeNodeFlags_DefaultOpen)) drawTrainingPanel();
        if (ImGui::CollapsingHeader("Rewards and penalties", ImGuiTreeNodeFlags_DefaultOpen)) drawRewardsPanel();
        ImGui::End();

        ImGui::SetNextWindowPos(ImVec2(panelW, 0));
        ImGui::SetNextWindowSize(ImVec2(W - panelW, H - logH));
        ImGui::Begin("Main", nullptr, fixed | ImGuiWindowFlags_NoTitleBar);
        drawMain();
        ImGui::End();

        ImGui::SetNextWindowPos(ImVec2(panelW, H - logH));
        ImGui::SetNextWindowSize(ImVec2(W - panelW, logH));
        ImGui::Begin("Output", nullptr, fixed);
        {
            std::lock_guard<std::mutex> lock(logMutex_);
            ImGuiListClipper clipper;
            clipper.Begin(static_cast<int>(log_.size()));
            while (clipper.Step())
                for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) ImGui::TextUnformatted(log_[static_cast<size_t>(i)].c_str());
            if (logGrew_ && ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 40) ImGui::SetScrollHereY(1.0f);
            logGrew_ = false;
        }
        ImGui::End();

        bool quitNow = false;
        if (quitAsked_) ImGui::OpenPopup("Quit");
        if (ImGui::BeginPopupModal("Quit", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted("Something is still running (or queued).\n"
                                   "Quit anyway? A training is stopped (policy saved, not counted as trained);\n"
                                   "a recording / comparison in progress is finished first (window closed).");
            if (ImGui::Button("Quit", ImVec2(120, 0))) quitNow = true;
            ImGui::SameLine();
            if (ImGui::Button("Cancel", ImVec2(120, 0))) { quitAsked_ = false; ImGui::CloseCurrentPopup(); }
            ImGui::EndPopup();
        }

        rlImGuiEnd();
        EndDrawing();
        if (quitNow) break;
    }

    // shut down: stop a training (after its current iteration), wait for a recording / comparison
    bool trainingNow;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        quitting_ = true;
        auto_ = false;
        queue_.clear();
        trainingNow = current_ && current_->kind == Kind::Train;
        cv_.notify_all();
    }
    {
        std::lock_guard<std::mutex> lock(control_.mutex);
        control_.stop = true;
        control_.paused = false;
        control_.wake.notify_all();
    }
    ImPlot::DestroyContext();
    rlImGuiShutdown();
    CloseWindow();
    if (busy() && !trainingNow) std::cout << "waiting for the current recording / comparison to finish ...\n" << std::flush;
    worker_.join();
    return 0;
}

int runApp(const RunAppConfig& cfg) {
    if (!fs::exists(cfg.runDir / "eps" / "ep0" / "train.json"))
        throw std::runtime_error(cfg.runDir.string() + " has no eps\\ep0\\train.json");
    App app(cfg);
    return app.loop();
}

}  // namespace viz
