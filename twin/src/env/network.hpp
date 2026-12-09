#pragma once
#include <string>
#include <utility>
#include <vector>
#include "common.hpp"

// One lane from street.json: a polyline through graph nodes, with its road edges.
struct Lane {
    std::string name;
    float width = 0;
    float length = 0;
    std::vector<int> nodes;        // node indices, in driving direction
    std::vector<tr::Vec3> left;    // left road edge, one point per node
    std::vector<tr::Vec3> right;   // right road edge, one point per node
};

struct Graph {
    std::vector<tr::Vec3> nodes;               // Unity world positions (y = ground)
    std::vector<std::pair<int, int>> edges;    // directed (from, to), consecutive lane nodes
    std::vector<int> spawns;
    std::vector<int> exits;
    std::vector<Lane> lanes;
    float exitRadius = 0;
    float groundY = 0;        // height of the ground plane (Unity y)
    std::string scene;        // the Unity scene the file was exported from ("" if not given)
};
