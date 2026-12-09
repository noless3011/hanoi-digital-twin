#pragma once
// A native "open file" dialog (Windows; elsewhere it returns nothing). Blocks until closed.

#include <optional>
#include <string>

namespace viz {

// `filter`: pairs of description and pattern, e.g. {"Tracks", "*.trajectories.json;*.demand.json"}.
// `start`: a file or folder to open the dialog at (may be empty).
std::optional<std::string> openFileDialog(const std::string& title, const std::string& description,
                                          const std::string& pattern, const std::string& start);

}  // namespace viz
