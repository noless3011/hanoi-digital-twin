"""Fit the C++ simulator's choice-driver parameters to video, by CMA-ES on the image-space score.

Python only drives the search; every simulation is the C++ program (twin/build/bin/traffic_ppo.exe):

  1. Each clip is prepared once: its vehicles are written as a demand file (measure/demand.py; the simulator
     puts every tracked vehicle where and when it was seen) and the video's boxes are turned into image
     features (measure/image_score.py).
  2. A candidate is a parameter file: the starting file (default twin/fitcore.json) with the searched
     values replaced. For each clip and seed the simulator runs
         traffic_ppo --headless --demand CLIP.demand.json --params CANDIDATE.json --seed S --trajectories T
     and its trajectories are projected into the camera image and scored against the video.
  3. The objective is the mean over clips and seeds of
         score + CRASH_WEIGHT x (crashed + off-road) / driven vehicles entered
               + JAM_WEIGHT x (driven vehicles that never found room, or still wait for it at the end) / driven vehicles
     (real traffic does not collide, and a candidate that jams the road fails to replay the clip).

Within a generation every candidate runs with the same seeds, so candidates differ only by their parameters;
the seeds change from one generation to the next (--seeds + 1000 x the generation), so the search cannot
settle on parameters that only suit one draw of the drivers. Each generation's best value is therefore a
noisy estimate: the best candidate of each of the last --top-k generations and the final distribution mean
are re-scored on --select-seeds, which nothing else uses, together with the starting values, and the best
of those is kept (so a search that found nothing better returns the start). It is then scored
on --check-seeds on the fit clips and on the --holdout clips, which the search never sees.

Runs and scoring go to a pool of --workers processes at below-normal priority (the simulator too).
--generations 0 only scores the starting parameters.

    .venv\\Scripts\\python.exe -m twin.calibrate.search --layout L.camera-lanes.json `
        --video (ls runs\\ngoclam\\ngoclam-20261117-seg-000*.trajectories.json) `
        --holdout (ls runs\\ngoclam\\ngoclam-20261117-seg-001*.trajectories.json) --out runs\\twin\\cpp-fit

Writes OUT/fitted.params.json (use it with traffic_ppo --params) and OUT/report.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

TWIN = Path(__file__).resolve().parents[1]
CRASH_WEIGHT = 0.5        # objective += this * (crashed + off-road) / vehicles entered
JAM_WEIGHT = 1.0          # objective += this * share of the driven vehicles that never got in
RUN_TIMEOUT_S = 300
SEED_STRIDE = 1000        # generation g runs seeds --seeds + SEED_STRIDE * g
TOP_K = 6

# Searchable parameters of the choice driver (ChoiceParams in src/control/choice_controller.hpp):
# name -> (low, high, log scale). Bounds are the archived Python twin's (behaviour/params.py SPECS).
SPECS = {
    "v0": (3.0, 14.0, True),
    "v0_spread": (0.02, 0.5, True),
    "v0_seen": (0.7, 1.6, True),
    "a": (0.5, 4.0, True),
    "b": (1.0, 5.0, True),
    "T": (0.1, 2.5, True),
    "s0": (0.2, 3.0, True),
    "clat": (0.05, 1.5, True),
    "vlat": (0.2, 2.0, True),
    "w_pos": (0.005, 2.0, True),
    "tau": (0.8, 3.5, False),
    "w_risk": (0.3, 30.0, True),
    "T_imp": (3.0, 60.0, True),
}

_W = {}  # per-worker state


# ------------------------------------------------------------------ parameters

def to_unit(name, value):
    lo, hi, log = SPECS[name]
    value = min(max(value, lo), hi)
    return math.log(value / lo) / math.log(hi / lo) if log else (value - lo) / (hi - lo)


def from_unit(name, u):
    lo, hi, log = SPECS[name]
    u = min(max(float(u), 0.0), 1.0)
    return lo * (hi / lo) ** u if log else lo + u * (hi - lo)


def candidate_file(base, values, path):
    """The starting parameter file with `values` replaced, written to `path`."""
    data = json.loads(json.dumps(base))
    data.setdefault("values", {}).update({k: round(float(v), 6) for k, v in values.items()})
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path


# ------------------------------------------------------------------ workers

def _lower_priority():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
    else:
        os.nice(5)


def _init(state):
    _lower_priority()
    from ..measure import image
    from ..network import Network
    _W.update(state)
    _W["camera"] = image.Camera(state["layout"])
    _W["gates"] = image.gates(_W["camera"])
    _W["network"] = Network.from_layout(state["layout"])


def _prepare(task):
    """A clip: write its demand file and compute the video's image features."""
    video, demand_path = task
    from ..measure import image, image_score
    from ..measure.demand import to_json
    from ..measure.tracks import load_matched
    network, camera = _W["network"], _W["camera"]
    tracks, meta = load_matched(video, network)
    layout = json.loads(Path(_W["layout"]).read_text(encoding="utf-8-sig"))
    Path(demand_path).write_text(json.dumps(to_json(tracks, network, layout, meta=meta)), encoding="utf-8")
    features = image_score.features(image.from_video(video, camera, tracks), _W["gates"])
    return {"name": Path(video).name.replace(".trajectories.json", ""), "demand": str(demand_path),
            "duration": meta["duration_s"], "tracks": len(tracks), "features": features}


_TYPE_LINE = re.compile(r"^\s+(\w+): spawned (\d+), exited (\d+), crashed (\d+), off-road (\d+), timed out (\d+), "
                        r"stuck (\d+)", re.M)
_REPLAY_LINE = re.compile(r"^replay: (\d+) driven entered .*?, (\d+) gave up .*?, (\d+) waiting for room", re.M)


def run_simulator(clip, params_path, seed, trajectories):
    """Runs the C++ simulator on a clip's demand. Returns its counts (parsed from its output)."""
    cmd = [_W["exe"], _W["street"], "--vehicles", _W["vehicles"], "--headless", "--demand", clip["demand"],
           "--params", str(params_path), "--seed", str(seed), "--trajectories", str(trajectories)]
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=RUN_TIMEOUT_S, creationflags=flags)
    if proc.returncode != 0:
        raise RuntimeError(f"traffic_ppo failed on {clip['name']}: {proc.stderr.strip() or proc.stdout[-500:]}")
    counts = {"entered": 0, "crashed": 0, "off_road": 0, "exited": 0}
    for m in _TYPE_LINE.finditer(proc.stdout):
        counts["exited"] += int(m.group(3))
        counts["crashed"] += int(m.group(4))
        counts["off_road"] += int(m.group(5))
    m = _REPLAY_LINE.search(proc.stdout)
    if not m:
        raise RuntimeError(f"traffic_ppo printed no replay summary on {clip['name']}:\n{proc.stdout[-500:]}")
    counts["entered"], counts["missed"] = int(m.group(1)), int(m.group(2)) + int(m.group(3))
    return counts


def _evaluate(task):
    """One simulation of one clip, scored. task: (parameter file, clip index, seed)."""
    params_path, k, seed = task
    from ..measure import image, image_score
    clip = _W["clips"][k]
    trajectories = Path(_W["work"]) / f"{uuid.uuid4().hex}.trajectories.json"
    try:
        counts = run_simulator(clip, params_path, seed, trajectories)
        boxes = image.from_simulation_file(trajectories, _W["camera"], duration=clip["duration"])
    finally:
        trajectories.unlink(missing_ok=True)
    s = image_score.score(clip["features"], image_score.features(boxes, _W["gates"]))
    entered = max(counts["entered"], 1)
    return {"total": s["total"], "parts": s["parts"],
            "crash_share": (counts["crashed"] + counts["off_road"]) / entered,
            "waiting_share": counts["missed"] / max(counts["entered"] + counts["missed"], 1),
            "exited_share": counts["exited"] / entered}


# ------------------------------------------------------------------ objective

def objective(rows):
    return float(np.mean([r["total"] + CRASH_WEIGHT * r["crash_share"] + JAM_WEIGHT * r["waiting_share"]
                          for r in rows]))


def summarise(rows):
    parts = sorted({p for r in rows for p in r["parts"]})
    mean = lambda key: round(float(np.mean([r[key] for r in rows])), 4)
    return {"objective": round(objective(rows), 4), "score": mean("total"),
            "parts": {p: round(float(np.mean([r["parts"][p] for r in rows if p in r["parts"]])), 4) for p in parts},
            "crash_share": mean("crash_share"), "waiting_share": mean("waiting_share"),
            "exited_share": mean("exited_share")}


class Evaluator:
    """Writes candidate files and runs their simulations on the pool."""

    def __init__(self, pool, base, work):
        self.pool, self.base, self.work = pool, base, Path(work)
        self.count = 0

    def file(self, values):
        self.count += 1
        return candidate_file(self.base, values, self.work / f"candidate-{self.count:05d}.params.json")

    def rows(self, values_list, clips, seeds):
        """For each values dict, its rows over clips x seeds."""
        files = [self.file(v) for v in values_list]
        tasks = [(str(f), k, s) for f in files for k in clips for s in seeds]
        rows = list(self.pool.map(_evaluate, tasks, chunksize=1))
        per = len(clips) * len(seeds)
        for f in files:
            f.unlink(missing_ok=True)
        return [rows[i * per:(i + 1) * per] for i in range(len(files))]

    def check(self, values, clips, seeds):
        return summarise(self.rows([values], clips, seeds)[0])


def search(ev, start, names, clips, *, generations, popsize, seeds, sigma, cma_seed, rotate, top_k, log=print):
    """CMA-ES in the unit cube of `names`. Returns (the best candidate of each of the last top_k generations as
    (value, generation, values), the final distribution mean, history)."""
    from cmaes import CMA
    opt = CMA(mean=np.array([to_unit(n, start[n]) for n in names]), sigma=sigma,
              bounds=np.tile([0.0, 1.0], (len(names), 1)), population_size=popsize, seed=cma_seed)
    as_values = lambda x: {**start, **{n: from_unit(n, u) for n, u in zip(names, x)}}
    history, top, best, started = [], [], np.inf, time.perf_counter()
    for g in range(generations):
        xs = [opt.ask() for _ in range(popsize)]
        candidates = [as_values(x) for x in xs]
        gen_seeds = [s + SEED_STRIDE * g for s in seeds] if rotate else list(seeds)
        rows = ev.rows(candidates, clips, gen_seeds)
        values = [objective(r) for r in rows]
        opt.tell(list(zip(xs, values)))
        i = int(np.argmin(values))
        best = min(best, values[i])
        top = (top + [(values[i], g, candidates[i])])[-top_k:]
        history.append({"generation": g, "best": round(values[i], 4), "median": round(float(np.median(values)), 4)})
        log(f"gen {g:3d}  best {values[i]:.4f}  median {np.median(values):.4f}  best so far {best:.4f}  "
            f"{time.perf_counter() - started:.0f} s")
    return top, as_values(opt.mean), history


# ------------------------------------------------------------------ main

def main(argv=None):
    global CRASH_WEIGHT, JAM_WEIGHT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", type=Path, required=True, help="camera-lanes JSON of the scene")
    parser.add_argument("--video", type=Path, nargs="+", required=True, help="clips to fit on")
    parser.add_argument("--holdout", type=Path, nargs="*", default=[], help="clips to check on")
    parser.add_argument("--params", type=Path, default=TWIN / "fitcore.json", help="starting parameter file")
    parser.add_argument("--names", nargs="*", help=f"parameters to search (default: those in the starting file); "
                                                   f"any of {', '.join(SPECS)}")
    parser.add_argument("--exe", type=Path, default=TWIN / "build" / "bin" / "traffic_ppo.exe")
    parser.add_argument("--street", type=Path, default=TWIN / "street.json")
    parser.add_argument("--vehicles", type=Path, default=TWIN / "vehicles.json",
                        help="vehicle types' sizes and limits")
    parser.add_argument("--generations", type=int, default=25)
    parser.add_argument("--popsize", type=int, default=12)
    parser.add_argument("--sigma", type=float, default=0.2, help="initial search width, as a share of each range")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2],
                        help="seeds of each candidate's runs in generation 0 (later: + 1000 x generation)")
    parser.add_argument("--fixed-seeds", action="store_true", help="run every generation on --seeds unchanged")
    parser.add_argument("--cma-seed", type=int, default=1)
    parser.add_argument("--select-seeds", type=int, nargs="+", default=[21, 22])
    parser.add_argument("--check-seeds", type=int, nargs="+", default=[11, 12, 13])
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--crash-weight", type=float, default=CRASH_WEIGHT)
    parser.add_argument("--jam-weight", type=float, default=JAM_WEIGHT)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    CRASH_WEIGHT, JAM_WEIGHT = args.crash_weight, args.jam_weight

    if not args.exe.exists():
        parser.error(f"{args.exe} not found: build it with twin\\build.bat")
    base = json.loads(args.params.read_text(encoding="utf-8-sig"))
    start = {n: float(v) for n, v in base.get("values", {}).items() if n in SPECS}
    names = tuple(args.names or start)
    for n in names:
        if n not in SPECS:
            parser.error(f"unknown parameter {n} (searchable: {', '.join(SPECS)})")
        start.setdefault(n, float(np.sqrt(SPECS[n][0] * SPECS[n][1]) if SPECS[n][2] else np.mean(SPECS[n][:2])))

    args.out.mkdir(parents=True, exist_ok=True)
    work = args.out / "work"
    (work / "clips").mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    state = {"layout": str(args.layout), "exe": str(args.exe), "street": str(args.street),
             "vehicles": str(args.vehicles), "work": str(work)}
    videos = list(args.video) + list(args.holdout)
    _lower_priority()

    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(state,)) as prep:
        clips = list(prep.map(_prepare, [(str(v), str(work / "clips" / (v.name.replace(".trajectories.json", "")
                                                                         + ".demand.json"))) for v in videos]))
    fit, hold = list(range(len(args.video))), list(range(len(args.video), len(clips)))
    print(f"{len(fit)} clips to fit, {len(hold)} held out ({sum(c['tracks'] for c in clips)} tracked vehicles); "
          f"searching {len(names)} parameters: {', '.join(names)}; {args.workers} workers")

    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=({**state, "clips": clips},)) as pool:
        ev = Evaluator(pool, base, work)
        report = {"start_file": str(args.params), "names": names,
                  "weights": {"crash": CRASH_WEIGHT, "jam": JAM_WEIGHT},
                  "seeds": {"cma": args.cma_seed, "search": args.seeds, "rotate": not args.fixed_seeds,
                            "select": args.select_seeds, "check": args.check_seeds},
                  "fit_clips": [clips[k]["name"] for k in fit], "holdout_clips": [clips[k]["name"] for k in hold],
                  "before": {"fit": ev.check(start, fit, args.check_seeds)}}
        print("start   :", json.dumps(report["before"]["fit"]))
        fitted, chosen = start, "start"
        if args.generations > 0:
            top, mean, history = search(ev, start, names, fit, generations=args.generations, popsize=args.popsize,
                                        seeds=args.seeds, sigma=args.sigma, cma_seed=args.cma_seed,
                                        rotate=not args.fixed_seeds, top_k=args.top_k)
            shortlist = {"start": start, "mean": mean, **{f"gen{g}": c for _, g, c in top}}
            labels = list(shortlist)
            rows = ev.rows([shortlist[label] for label in labels], fit, args.select_seeds)
            selection = {label: round(objective(r), 4) for label, r in zip(labels, rows)}
            chosen = min(selection, key=selection.get)
            fitted = shortlist[chosen]
            print("selection:", json.dumps(selection), "->", chosen)
            report["selection"] = {"search_values": {f"gen{g}": round(v, 4) for v, g, _ in top},
                                   "select_objective": selection, "taken": chosen}
            report["history"] = history
            report["after"] = {"fit": ev.check(fitted, fit, args.check_seeds)}
            print("fitted  :", json.dumps(report["after"]["fit"]))
        if hold:
            report["before"]["holdout"] = ev.check(start, hold, args.check_seeds)
            if args.generations > 0:
                report["after"]["holdout"] = ev.check(fitted, hold, args.check_seeds)
                print("holdout : start", report["before"]["holdout"]["objective"],
                      " fitted", report["after"]["holdout"]["objective"])
            else:
                print("holdout :", json.dumps(report["before"]["holdout"]))

    report["parameters"] = {n: {"start": round(start[n], 4), "fitted": round(fitted[n], 4),
                                "bounds": list(SPECS[n][:2])} for n in names}
    for n, row in report["parameters"].items():
        print(f"  {n:10s} {json.dumps(row)}")
    report["wall_s"] = round(time.perf_counter() - started, 1)
    out_params = candidate_file(base, fitted, args.out / "fitted.params.json")
    (args.out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"Done in {report['wall_s']:.0f} s -> {out_params}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
