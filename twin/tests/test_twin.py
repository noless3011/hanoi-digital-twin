"""Fast checks of the Python side of the twin: the road network built from a camera layout, track
measurement, and reading a simulation trajectories file in the format the C++ simulator writes
(`traffic_ppo --headless S --trajectories FILE`, src/env/trajectory_recorder.hpp)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from twin.measure import demand, image
from twin.measure.demand import Arrival
from twin.measure.image_score import wasserstein
from twin.measure.tracks import Track, kalman_smooth, load, load_matched, match_routes, stitch
from twin.network import Network

ROOT = Path(__file__).resolve().parents[2]
LAYOUT = ROOT / "simulation/Assets/StreamingAssets/Traffic/ngoclam.camera-lanes.json"


def simulated_file(path, network, route=0, speed=6.0, seconds=6.0, fps=10.0):
    """One vehicle driving along `route` of `network` at constant speed, written as the C++ recorder does."""
    t = np.arange(0, seconds, 1 / fps)
    s = 2.0 + speed * t
    xy, _, _ = network.world(np.full(len(t), route), s, np.zeros(len(t)))
    heading = np.gradient(xy, axis=0)
    heading /= np.linalg.norm(heading, axis=1, keepdims=True)
    obs = [{"time_s": round(float(ti), 3), "world_position": [float(p[0]), 0.0, float(p[1])], "speed_mps": speed,
            "heading": [float(h[0]), float(h[1])], "station_m": float(si), "offset_m": 0.0}
           for ti, p, h, si in zip(t, xy, heading, s)]
    data = {"schema": "vehicle-trajectories", "version": 1, "source": "simulation", "feed": "ngoclam",
            "duration_s": seconds, "fps": fps, "world_coordinate_system": "unity_xz_metres",
            "vehicles": [{"track_id": 0, "kind": "car", "route": "Lane 1", "termination": "end_of_run",
                          "observations": obs}]}
    Path(path).write_text(json.dumps(data), encoding="utf-8")


@unittest.skipUnless(LAYOUT.exists(), "needs the ngoclam camera layout")
class LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = Network.from_layout(LAYOUT)

    def test_projection_round_trip(self):
        for r in range(len(self.net.routes)):
            s = np.linspace(5, self.net.length[r] - 5, 9)
            d = np.zeros(9)
            xy, _, _ = self.net.world(np.full(9, r), s, d)
            s2, d2, ok, _ = self.net.project(np.full(9, r), xy)
            self.assertTrue(ok.all())
            np.testing.assert_allclose(s2, s, atol=0.15)
            np.testing.assert_allclose(d2, d, atol=0.15)

    def test_reads_a_simulation_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sim.trajectories.json"
            simulated_file(path, self.net)
            tracks, meta = load(path)
            self.assertTrue(meta["simulated"])
            self.assertEqual(len(tracks), 1)
            self.assertAlmostEqual(float(np.median(np.linalg.norm(tracks[0].vel, axis=1))), 6.0, delta=0.05)
            match_routes(tracks, self.net)
            self.assertIn(0, tracks[0].candidates)
            boxes = image.from_simulation_file(path, image.Camera(LAYOUT))
            self.assertGreaterEqual(boxes.t.size, 0)

    def test_demand_file_holds_every_track(self):
        """The demand file for the C++ simulator: each track with its path every SAMPLE_DT s and its route's lanes."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sim.trajectories.json"
            simulated_file(path, self.net, route=0, seconds=6.0)
            tracks, meta = load_matched(path, self.net)
            layout = json.loads(LAYOUT.read_text(encoding="utf-8-sig"))
            d = demand.to_json(tracks, self.net, layout, meta=meta)
            self.assertEqual((d["schema"], d["version"]), ("twin-demand", 2))
            self.assertAlmostEqual(d["sample_dt"], demand.SAMPLE_DT)
            self.assertEqual(len(d["vehicles"]), 1)
            v = d["vehicles"][0]
            names = {lane["id"]: lane["name"] for lane in layout["lanes"]}
            self.assertEqual(v["route"], [names[i] for i in self.net.routes[tracks[0].route].lanes])
            self.assertEqual(len(v["xz"]) % 2, 0)
            self.assertAlmostEqual(len(v["xz"]) / 2, 6.0 / demand.SAMPLE_DT, delta=2)
            first = np.array(v["xz"][:2])
            np.testing.assert_allclose(first, tracks[0].xy[0], atol=0.01)


class MeasureTests(unittest.TestCase):
    def test_kalman_recovers_speed(self):
        rng = np.random.default_rng(0)
        t = np.arange(0, 10, 0.04)
        truth = np.stack([5 * t, np.zeros_like(t)], axis=1)
        _, vel = kalman_smooth(t, truth + rng.normal(0, 0.3, truth.shape))
        self.assertAlmostEqual(float(np.median(vel[20:-20, 0])), 5.0, delta=0.15)

    def test_stitch_joins_a_broken_track(self):
        t1, t2 = np.arange(0, 2, 0.1), np.arange(2.5, 4, 0.1)
        a = Track(1, "car", t1, np.stack([5 * t1, 0 * t1], 1), np.tile([5.0, 0.0], (len(t1), 1)),
                  raw_t=t1, raw_xy=np.stack([5 * t1, 0 * t1], 1), source_ids=[1])
        b = Track(2, "car", t2, np.stack([5 * t2, 0 * t2], 1), np.tile([5.0, 0.0], (len(t2), 1)),
                  raw_t=t2, raw_xy=np.stack([5 * t2, 0 * t2], 1), source_ids=[2])
        joined = stitch([a, b])
        self.assertEqual(len(joined), 1)
        self.assertEqual(joined[0].source_ids, [1, 2])

    def test_wasserstein(self):
        self.assertAlmostEqual(wasserstein([0, 1, 2], [1, 2, 3]), 1.0)

    def test_arrivals_sort_by_time(self):
        self.assertEqual([a.t for a in sorted([Arrival(2.0, "car", 0), Arrival(1.0, "bus", 1)])], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
