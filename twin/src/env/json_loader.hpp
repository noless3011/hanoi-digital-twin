#pragma once
// Loads a "lane-graph" street.json (exported from Unity) into a Graph.
// Points in the file are either [x, z] (top-down, y = ground_y) or [x, y, z].

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#include "common.hpp"
#include "env/network.hpp"

class JSONLoader {
public:
    static Graph load(const std::filesystem::path& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("JSONLoader: cannot open " + path.string());

        nlohmann::json j;
        try {
            j = nlohmann::json::parse(f);
        } catch (const nlohmann::json::parse_error& e) {
            throw std::runtime_error("JSONLoader: parse error in " + path.string() + ": " + e.what());
        }
        try {
            return fromJson(j);
        } catch (const nlohmann::json::exception& e) {
            throw std::runtime_error("JSONLoader: bad field in " + path.string() + ": " + e.what());
        }
    }

    static Graph fromJson(const nlohmann::json& j) {
        if (j.value("schema", "") != "lane-graph")
            throw std::runtime_error("JSONLoader: schema is not \"lane-graph\"");
        if (j.value("version", 0) != 1)
            throw std::runtime_error("JSONLoader: unsupported version");

        const float groundY = j.value("ground_y", 0.0f);
        Graph g;
        g.exitRadius = j.value("exit_radius", 0.0f);
        g.groundY = groundY;
        g.scene = j.value("scene", "");

        for (const auto& p : j.at("nodes")) g.nodes.push_back(toVec3(p, groundY));
        g.spawns = j.at("spawns").get<std::vector<int>>();
        g.exits = j.at("exits").get<std::vector<int>>();
        for (int i : g.spawns) checkIndex(i, g, "spawns");
        for (int i : g.exits) checkIndex(i, g, "exits");

        for (const auto& jl : j.at("lanes")) {
            Lane lane;
            lane.name = jl.value("name", "");
            lane.width = jl.at("width").get<float>();
            lane.length = jl.at("length").get<float>();
            lane.nodes = jl.at("nodes").get<std::vector<int>>();
            for (const auto& p : jl.at("left")) lane.left.push_back(toVec3(p, groundY));
            for (const auto& p : jl.at("right")) lane.right.push_back(toVec3(p, groundY));

            const std::string where = "lane \"" + lane.name + "\"";
            if (lane.nodes.size() < 2)
                throw std::runtime_error("JSONLoader: " + where + " needs at least 2 nodes");
            if (lane.left.size() != lane.nodes.size() || lane.right.size() != lane.nodes.size())
                throw std::runtime_error("JSONLoader: " + where + " left/right count != node count");
            for (int i : lane.nodes) checkIndex(i, g, where);

            for (size_t k = 1; k < lane.nodes.size(); ++k)
                g.edges.emplace_back(lane.nodes[k - 1], lane.nodes[k]);
            g.lanes.push_back(std::move(lane));
        }
        return g;
    }

private:
    // [x, z] -> (x, groundY, z);  [x, y, z] -> (x, y, z)
    static tr::Vec3 toVec3(const nlohmann::json& p, float groundY) {
        if (!p.is_array()) throw std::runtime_error("JSONLoader: point is not an array");
        if (p.size() == 2) return {p[0].get<float>(), groundY, p[1].get<float>()};
        if (p.size() == 3) return {p[0].get<float>(), p[1].get<float>(), p[2].get<float>()};
        throw std::runtime_error("JSONLoader: point must have 2 or 3 components");
    }

    static void checkIndex(int i, const Graph& g, const std::string& where) {
        if (i < 0 || i >= static_cast<int>(g.nodes.size()))
            throw std::runtime_error("JSONLoader: node index " + std::to_string(i) +
                                     " out of range in " + where);
    }
};
