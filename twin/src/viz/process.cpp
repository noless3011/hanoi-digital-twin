// No raylib here: <windows.h> clashes with it (CloseWindow, Rectangle, ...).
#include "viz/process.hpp"

#include <cstdio>
#include <cstdlib>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace viz {

std::filesystem::path currentExecutable(const char* argv0) {
#ifdef _WIN32
    wchar_t buf[MAX_PATH * 4];
    DWORD n = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(sizeof buf / sizeof buf[0]));
    if (n > 0 && n < sizeof buf / sizeof buf[0]) return std::filesystem::path(std::wstring(buf, n));
#endif
    return std::filesystem::absolute(argv0).lexically_normal();
}

std::string quoted(const std::filesystem::path& p) {
    std::string s = p.string();
    // A trailing backslash would escape the closing quote ("C:\dir\" -> C:\dir" ...): drop it.
    while (s.size() > 3 && (s.back() == '\\' || s.back() == '/')) s.pop_back();
    return "\"" + s + "\"";
}

int runCommand(const std::string& cmd, const std::function<void(const std::string&)>& onLine) {
#ifdef _WIN32
    // cmd /c strips the outermost quotes of the whole line: wrap it once more.
    FILE* pipe = _popen(("\"" + cmd + " 2>&1\"").c_str(), "r");
#else
    FILE* pipe = popen((cmd + " 2>&1").c_str(), "r");
#endif
    if (!pipe) return -1;
    std::string line;
    char buf[1024];
    while (std::fgets(buf, sizeof buf, pipe)) {
        line += buf;
        if (!line.empty() && line.back() == '\n') {
            while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
            onLine(line);
            line.clear();
        }
    }
    if (!line.empty()) onLine(line);
#ifdef _WIN32
    return _pclose(pipe);
#else
    int status = pclose(pipe);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

void startDetached(const std::string& cmd) {
#ifdef _WIN32
    std::system(("\"start \"\" " + cmd + "\"").c_str());
#else
    std::system((cmd + " &").c_str());
#endif
}

}  // namespace viz
