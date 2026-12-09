"""The TwoLaneSim road and traffic as files for traffic_ppo: twolane.street.json and twolane.demand.json.

    .venv\\Scripts\\python.exe twin\\models\\twolane\\make_scene.py [--seconds 300] [--seed 1]
    twin\\build\\bin\\traffic_ppo.exe twin\\models\\twolane\\twolane.street.json --demand twin\\models\\twolane\\twolane.demand.json --driver twolane

Road (TwoLaneSim README 5.1, TrafficSpawner): straight, 500 m along z, 16 m wide, four 4 m lanes with no median:
Lane 0 at x = -6 and Lane 1 at x = -2 run towards -z, Lane 2 at x = +2 and Lane 3 at x = +6 towards +z. Lanes 1 and 2
share the centre line, so (World lane borders) a vehicle may overtake on the opposite side; 0/1 and 2/3 are
same-direction neighbours (lane changes). Exits within 10 m of each end (TwoLaneSim teleports vehicles at 490 / 10 m).

Traffic: the simulator has no random spawning (every vehicle comes from a demand file), so this writes TrafficSpawner's
layout as one: per lane 2 cars and 7 motorcycles in a shuffled order, the first 20-50 m from the lane's start, then
18-36 m (car) or 6-14 m (motorcycle) apart, motorcycles alternately 0.65 m left / right of the lane centre, all at
t = 0. TwoLaneSim puts a vehicle that reaches the end back at the start; here the same vehicle enters again at the
lane's start (10 m in) every lap (480 m at --lap-speed), so the road stays about as full. Each "track" is a straight
line at --lap-speed along its lane; the drivers decide how they really drive.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
LENGTH, WIDTH = 500.0, 4.0
LANES = [("Lane 0", -6.0, -1), ("Lane 1", -2.0, -1), ("Lane 2", 2.0, +1), ("Lane 3", 6.0, +1)]


def street():
    nodes, lanes, spawns, exits = [], [], [], []
    for name, x, direction in LANES:
        z0, z1 = (0.0, LENGTH) if direction > 0 else (LENGTH, 0.0)
        a, b = len(nodes), len(nodes) + 1
        nodes += [[x, z0], [x, z1]]
        # left of the driving direction: -x driving +z, +x driving -z
        lx, rx = (x - WIDTH / 2, x + WIDTH / 2) if direction > 0 else (x + WIDTH / 2, x - WIDTH / 2)
        lanes.append({"name": name, "width": WIDTH, "length": LENGTH, "nodes": [a, b],
                      "left": [[lx, z0], [lx, z1]], "right": [[rx, z0], [rx, z1]]})
        spawns.append(a)
        exits.append(b)
    return {"schema": "lane-graph", "version": 1, "scene": "twolane", "ground_y": 0, "exit_radius": 10,
            "nodes": nodes, "spawns": spawns, "exits": exits, "lanes": lanes, "lights": []}


def demand(seconds, seed, lap_speed, dt=0.2):
    rng = random.Random(seed)
    vehicles, track = [], 0

    def add(kind, name, x, direction, z_start, t0):
        nonlocal track
        z_end = LENGTH if direction > 0 else 0.0
        n = max(2, int(abs(z_end - z_start) / (lap_speed * dt)) + 1)
        xz = []
        for k in range(n):
            z = z_start + direction * min(k * lap_speed * dt, abs(z_end - z_start))
            xz += [round(x, 3), round(z, 3)]
        vehicles.append({"track_id": track, "kind": kind, "t0": round(t0, 2), "route": [name],
                         "seen_speed_mps": lap_speed, "xz": xz})
        track += 1

    for name, lane_x, direction in LANES:
        kinds = ["car"] * 2 + ["motorcycle"] * 7
        rng.shuffle(kinds)
        along = rng.uniform(20, 50)  # from the lane's start
        for v, kind in enumerate(kinds):
            x = lane_x + ((-0.65 if v % 2 == 0 else 0.65) if kind == "motorcycle" else 0.0)
            z = along if direction > 0 else LENGTH - along
            # this vehicle, then again at the lane's start every lap
            add(kind, name, x, direction, z, 0.0)
            t = (LENGTH - 10 - along) / lap_speed
            while t < seconds:
                add(kind, name, x, direction, 10.0 if direction > 0 else LENGTH - 10.0, t)
                t += (LENGTH - 20) / lap_speed
            along += rng.uniform(18, 36) if kind == "car" else rng.uniform(6, 14)
    vehicles.sort(key=lambda v: v["t0"])
    return {"schema": "twin-demand", "version": 2, "feed": "twolane", "video": "TwoLaneSim TrafficSpawner layout",
            "duration_s": seconds, "sample_dt": dt, "vehicles": vehicles}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lap-speed", type=float, default=12.0, help="[m/s] how fast the recorded lines go")
    args = ap.parse_args(argv)
    (HERE / "twolane.street.json").write_text(json.dumps(street(), indent=1), encoding="utf-8")
    d = demand(args.seconds, args.seed, args.lap_speed)
    (HERE / "twolane.demand.json").write_text(json.dumps(d), encoding="utf-8")
    print(f"twolane.street.json: 4 lanes x {LENGTH:.0f} m; twolane.demand.json: {len(d['vehicles'])} entries over "
          f"{args.seconds:.0f} s ({sum(v['t0'] == 0 for v in d['vehicles'])} on the road at the start)")


if __name__ == "__main__":
    main()
