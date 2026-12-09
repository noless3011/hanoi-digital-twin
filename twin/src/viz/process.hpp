#pragma once
// Child processes for the run app: run one and collect its output line by line, or start one that
// runs on its own (e.g. a viewer window). Commands use cmd.exe syntax (quote paths with quoted()).

#include <filesystem>
#include <functional>
#include <string>

namespace viz {

// The running program's own .exe (falls back to argv[0]).
std::filesystem::path currentExecutable(const char* argv0);

// "path" in double quotes.
std::string quoted(const std::filesystem::path& p);

// Runs `cmd` and waits; every line it prints (stdout and stderr) goes to onLine. Returns its exit
// code (-1 if it could not be started).
int runCommand(const std::string& cmd, const std::function<void(const std::string&)>& onLine);

// Starts `cmd` without waiting for it.
void startDetached(const std::string& cmd);

}  // namespace viz
