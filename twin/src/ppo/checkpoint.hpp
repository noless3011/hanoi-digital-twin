#pragma once
// Save / load one ActorCritic per vehicle type (a trained "policy") as a small binary file:
//   "PPOT" | u32 version | u32 typeCount | per type: actor, critic (u32 layers, per layer
//   u32 rows, u32 cols, rows*cols floats column-major, rows floats bias), logStd (u32 n, n floats)
// Version 2 adds, per type after logStd: u32 lstm units H (0 = feed-forward), and with H > 0 the
// LSTM's Wx (u32 rows, u32 cols, floats), Wh (the same) and bias (u32 n, n floats).
// Version 3 is version 2 plus, per type at the end, f32 valueMean, f32 valueStd (value
// normalisation, see ActorCritic). Written only when some type uses them (else version 1 / 2,
// as before); every version loads (older ones with mean 0, std 1).

#include <array>
#include <filesystem>

#include "env/vehicle.hpp"
#include "ppo/network.hpp"

namespace ppo {

using Policy = std::array<ActorCritic, kVehicleTypeCount>;  // indexed by index(VehicleType)

void savePolicy(const std::filesystem::path& path, const Policy& policy);
Policy loadPolicy(const std::filesystem::path& path);  // throws on errors

}  // namespace ppo
