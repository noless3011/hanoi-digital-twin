#include "viz/file_dialog.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <commdlg.h>
#endif

#include <filesystem>
#include <vector>

namespace viz {

std::optional<std::string> openFileDialog(const std::string& title, const std::string& description,
                                          const std::string& pattern, const std::string& start) {
#ifdef _WIN32
    std::string filter = description + " (" + pattern + ")";
    filter.push_back('\0');
    filter += pattern;
    filter.push_back('\0');
    filter += "All files (*.*)";
    filter.push_back('\0');
    filter += "*.*";
    filter.push_back('\0');
    std::vector<char> file(4096, '\0');
    std::string dir;
    if (!start.empty()) {
        std::filesystem::path p(start);
        std::error_code ec;
        dir = (std::filesystem::is_directory(p, ec) ? p : p.parent_path()).string();
    }
    OPENFILENAMEA ofn{};
    ofn.lStructSize = sizeof ofn;
    ofn.lpstrFilter = filter.c_str();
    ofn.lpstrFile = file.data();
    ofn.nMaxFile = static_cast<DWORD>(file.size());
    ofn.lpstrInitialDir = dir.empty() ? nullptr : dir.c_str();
    ofn.lpstrTitle = title.c_str();
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameA(&ofn)) return std::string(file.data());
#else
    (void)title, (void)description, (void)pattern, (void)start;
#endif
    return std::nullopt;
}

}  // namespace viz
