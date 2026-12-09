"""Real vs simulated video of one clip: a 2 x 2 grid, 1920 x 1080.

    top left: simulation A (default: the choice model, twin/fitcore.json)  | top right: simulation B
    bottom left: the real camera video                                     | bottom right: the real tracks, top-down

Each simulation is traffic_ppo --headless on the clip's demand; the top-down panels are measure/topdown_video
(CPU); ffmpeg puts them together. A and B are NAME=params:FILE (choice driver) or NAME=policy:FILE (neural driver).

    .venv\\Scripts\\python.exe -m twin.measure.compare_video --layout L.camera-lanes.json `
        --video data\\ngoclam-tracks\\ngoclam-20261117-seg-0021-144800.trajectories.json `
        --camera data\\ngoclam-20261117\\seg-0021-144800.mp4 `
        --b "neural network cloned from video=policy:twin\\params\\ngoclam-video-clone.policy.bin" `
        --out media\\ngoclam-fit\\all-vehicles\\real-vs-neural-seg0021.mp4
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..calibrate.compare import driver_args

TWIN = Path(__file__).resolve().parents[1]
ROOT = TWIN.parent
LOW = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
FONT = "C\\:/Windows/Fonts/arial.ttf" if os.name == "nt" else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _run(cmd, **kw):
    subprocess.run([str(c) for c in cmd], check=True, creationflags=LOW, **kw)


def _label(text: str) -> str:
    return text.replace("\\", "/").replace(":", "\\:").replace(",", "\\,").replace("'", "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True, help="the clip's *.trajectories.json")
    ap.add_argument("--camera", type=Path, required=True, help="the clip's camera video")
    ap.add_argument("--a", default=f"choice model (fitcore.json)=params:{TWIN / 'fitcore.json'}",
                    help="top left: NAME=params:FILE or NAME=policy:FILE")
    ap.add_argument("--b", required=True, help="top right: NAME=params:FILE or NAME=policy:FILE")
    ap.add_argument("--street", type=Path, default=TWIN / "street.json")
    ap.add_argument("--vehicles", type=Path, default=TWIN / "vehicles.json")
    ap.add_argument("--exe", type=Path, default=TWIN / "build" / "bin" / "traffic_ppo.exe")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--work", type=Path, help="intermediate files (default: runs/compare-video/<clip>)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    name = args.video.name.replace(".trajectories.json", "")
    work = args.work or ROOT / "runs" / "compare-video" / name
    work.mkdir(parents=True, exist_ok=True)
    demand = work / f"{name}.demand.json"
    if not demand.exists():
        from ..calibrate import compare
        compare.main(["prepare", "--layout", str(args.layout), "--video", str(args.video), "--out", str(work),
                      "--workers", "1", "--street", str(args.street), "--vehicles", str(args.vehicles)])

    panels = {}
    for key, spec in (("a", args.a), ("b", args.b)):
        label, _, driver = spec.rpartition("=")
        try:
            dargs = driver_args(driver)
        except ValueError as e:
            ap.error(f"--{key}: {e}")
        label = label or Path(driver.partition(":")[2]).stem
        traj = work / f"sim-{key}.trajectories.json"
        with (work / f"sim-{key}.log").open("w") as log:
            _run([args.exe, args.street, "--vehicles", args.vehicles, "--headless", "--demand", demand,
                  "--seed", args.seed, "--trajectories", traj, *dargs], stdout=log, stderr=subprocess.STDOUT)
        panels[key] = (label, traj)

    py = sys.executable
    topdown = [py, "-m", "twin.measure.topdown_video", "--layout", args.layout, "--street", args.street,
               "--video", args.video, "--size", "960", "540"]
    jobs = [topdown + ["--simulation", panels["a"][1], "--show", "simulation", "--title", panels["a"][0],
                       "--out", work / "sim-a.mp4"],
            topdown + ["--simulation", panels["b"][1], "--show", "simulation", "--title", panels["b"][0],
                       "--out", work / "sim-b.mp4"],
            topdown + ["--simulation", panels["b"][1], "--title", "real", "--out", work / "real-topdown.mp4"]]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda c: _run(c, cwd=ROOT, stdout=subprocess.DEVNULL), jobs))

    labels = [f"SIMULATION - {panels['a'][0]}", f"SIMULATION - {panels['b'][0]}", "REAL camera video",
              "REAL tracked vehicles, projected to the ground"]
    parts = [f"[{i}:v]fps=30,scale=960:540,setsar=1,drawtext=fontfile='{FONT}':text='{_label(t)}':fontsize=26:"
             f"fontcolor=white:box=1:boxcolor=black@0.85:boxborderw=6:x=(w-text_w)/2:y=h-58[p{i}]"
             for i, t in enumerate(labels)]
    graph = ";".join(parts) + ";[p0][p1][p2][p3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0:shortest=1[v]"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _run(["ffmpeg", "-y", "-v", "error", "-threads", "2", "-i", work / "sim-a.mp4", "-i", work / "sim-b.mp4",
          "-i", args.camera, "-i", work / "real-topdown.mp4", "-filter_complex", graph, "-map", "[v]", "-an",
          "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", args.out])
    for key in ("a", "b"):
        lines = [ln for ln in (work / f"sim-{key}.log").read_text().splitlines()
                 if ln.startswith(("  car:", "  motorcycle:", "  bus:", "replay")) and "spawned" in ln or ln.startswith("replay")]
        print(panels[key][0], *lines, sep="\n  ")
    print("->", args.out)


if __name__ == "__main__":
    main()
