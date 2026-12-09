import unittest
from pathlib import Path

from twin.calibrate.compare import clip_name, driver_args


class DriverArgsTest(unittest.TestCase):
    def test_params_is_the_choice_driver(self):
        args = driver_args("params:twin/fitcore.json")
        self.assertEqual(args[0], "--params")
        self.assertTrue(Path(args[1]).is_absolute())

    def test_policy_is_the_neural_driver(self):
        args = driver_args("policy:twin/params/x.policy.bin")
        self.assertEqual(args[:3], ["--driver", "neural", "--nn-load"])
        self.assertTrue(args[3].endswith("x.policy.bin"))

    def test_rejects_other_kinds(self):
        for bad in ("fitcore.json", "model:choice", "policy:"):
            with self.assertRaises(ValueError):
                driver_args(bad)

    def test_clip_name(self):
        self.assertEqual(clip_name(Path("d/ngoclam-seg-0021-1.trajectories.json")), "ngoclam-seg-0021-1")


if __name__ == "__main__":
    unittest.main()
