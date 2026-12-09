#pragma once
// Strict reading of JSON config objects: every key must be read (unknown keys are errors, so a typo
// is reported instead of silently ignored), and type errors say where they are.
//
//   jsonutil::Reader r(j, "train.json: ppo");
//   r.get("epochs", cfg.epochs);              // optional: leaves cfg.epochs if the key is missing
//   if (auto* sub = r.sub("reward")) ...       // nested object (nullptr if missing)
//   r.finish();                               // throws on keys nobody asked for

#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace jsonutil {

// Parse a file; // and /* */ comments are allowed.
inline nlohmann::json parseFile(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path.string());
    try {
        return nlohmann::json::parse(f, nullptr, true, /*ignore_comments=*/true);
    } catch (const nlohmann::json::parse_error& e) {
        throw std::runtime_error(path.string() + ": " + e.what());
    }
}

class Reader {
public:
    Reader(const nlohmann::json& j, std::string where) : j_(j), where_(std::move(where)) {
        if (!j_.is_object())
            throw std::runtime_error(where_ + (!where_.empty() && where_.back() == ':' ? "" : ":") +
                                     " expected an object { ... }");
    }

    // Reads `key` into `out` if present. Returns whether it was present.
    template <class T>
    bool get(const char* key, T& out) {
        auto it = j_.find(key);
        if (it == j_.end()) return false;
        used_.insert(key);
        if (it->is_null()) return false;  // "key": null = use the default
        try {
            out = it->template get<T>();
        } catch (const nlohmann::json::exception&) {
            throw std::runtime_error(path(key) + ": wrong type (" + std::string(it->type_name()) + ")");
        }
        return true;
    }

    // Nested value (object, array, string, ...); nullptr if missing or null.
    const nlohmann::json* sub(const char* key) {
        auto it = j_.find(key);
        if (it == j_.end()) return nullptr;
        used_.insert(key);
        return it->is_null() ? nullptr : &*it;
    }

    // "file.json: ppo.epochs" (a file-level `where` ends with ':')
    std::string path(const std::string& key) const {
        return where_ + (where_.empty() || where_.back() == ':' ? " " : ".") + key;
    }
    const std::string& where() const { return where_; }

    // Throws if the object has keys that were never read.
    void finish() const {
        for (const auto& [key, value] : j_.items())
            if (!used_.count(key)) throw std::runtime_error(path(key) + ": unknown key");
    }

private:
    const nlohmann::json& j_;
    std::string where_;
    std::set<std::string> used_;
};

}  // namespace jsonutil
