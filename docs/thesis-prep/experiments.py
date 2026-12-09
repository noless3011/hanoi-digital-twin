"""Runs the thesis experiments on Ngoc Lam with one split of the clips, in time order:

    train 0001-0024   CMA-ES fits the choice driver on these; neural drivers are cloned from these
    val   0025-0032   only choose between finished candidates (CMA run, DAgger round, cloning run)
    test  0033-0041   scored once, at the end, by the final table

    .venv\\Scripts\\python.exe -u docs\\thesis-prep\\experiments.py [--workers 8] [--only STEP ...]

Steps (each skipped if its output exists, so an interrupted run resumes):
    clips     demand files of all clips (runs/thesis/clips)
    fits      CMA-ES with three CMA seeds, 25 generations of 12, and once without the crash / jam penalties
    clones    behaviour cloning + DAgger with three seeds
    val       every candidate on the val clips -> which fit and which clone are "the" fit and clone
    test      every candidate on the test clips, seeds 11-13
    train     the same on the training clips (seed 11 only)
    hand      the hand-chosen parameters (the defaults in the specs of fitcore.json) on all three sets; added
              after the test scores were seen, as a baseline: nothing is selected with it
    noise     the score of two runs of the same driver with different seeds (the noise floor)
    dataset   track statistics of every clip
Results (JSON, parameter files, policies) go to docs/thesis-prep/results; scratch to runs/thesis.
build_ngoclam.py draws the figures and tables from the results.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
RESULTS, WORK = HERE / "results", ROOT / "runs" / "thesis"
LAYOUT = ROOT / "simulation/Assets/StreamingAssets/Traffic/ngoclam.camera-lanes.json"
EXE = ROOT / "twin/build/bin/traffic_ppo.exe"
START = ROOT / "twin/fitcore.json"
LOW = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
TRAIN, VAL, TEST = range(1, 25), range(25, 33), range(33, 42)
FITS = {"fit-s1": ["--cma-seed", "1"], "fit-s2": ["--cma-seed", "2"], "fit-s3": ["--cma-seed", "3"],
        "fit-nopenalty": ["--cma-seed", "1", "--crash-weight", "0", "--jam-weight", "0"]}
CLONES = {"clone-s1": 1, "clone-s2": 2, "clone-s3": 3}


def videos(numbers):
    out = []
    for k in numbers:
        found = sorted((ROOT / "data/ngoclam-tracks").glob(f"ngoclam-20261117-seg-{k:04d}-*.trajectories.json"))
        assert len(found) == 1, (k, found)
        out.append(found[0])
    return out


def run(cmd, log):
    """Runs a command at below-normal priority with its output in a log file."""
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] {log.stem}", flush=True)
    started = time.perf_counter()
    with open(log, "w", encoding="utf-8") as f:
        subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, check=True, cwd=ROOT, creationflags=LOW)
    return round(time.perf_counter() - started, 1)


def module(name, *args):
    return [sys.executable, "-u", "-m", name, *args]


# ------------------------------------------------------------------ steps

def step_clips(a):
    if len(list((WORK / "clips").glob("*.demand.json"))) == 41:
        return
    run(module("twin.calibrate.compare", "prepare", "--layout", LAYOUT, "--video", *videos(range(1, 42)),
               "--workers", a.workers, "--out", WORK / "clips"), WORK / "logs/clips.log")


def step_fits(a):
    for name, extra in FITS.items():
        if (RESULTS / f"{name}.report.json").exists():
            continue
        out = WORK / "fits" / name
        run(module("twin.calibrate.search", "--layout", LAYOUT, "--video", *videos(TRAIN), "--holdout", *videos(VAL),
                   "--params", START, "--generations", a.generations, "--popsize", 12, "--workers", a.workers,
                   "--out", out, *extra), WORK / f"logs/{name}.log")
        shutil.copy(out / "fitted.params.json", RESULTS / f"{name}.params.json")
        shutil.copy(WORK / f"logs/{name}.log", RESULTS / f"{name}.log.txt")
        shutil.copy(out / "report.json", RESULTS / f"{name}.report.json")  # last: marks the step done


def step_clones(a):
    base = {"street": str(ROOT / "twin/street.json"), "vehicles": str(ROOT / "twin/vehicles.json"), "init": None,
            "network": {"hidden": [64, 64], "lstm": 0},
            "teacher": {"maxLead": 3.0, "gapTime": 1.5, "speedTau": 0.6, "lookTime": 0.8, "minLook": 2.5, "accelWindow": 0.4},
            "dropBeforeFailure": 2.0, "overtime": 15.0, "samplesPerType": 400000,
            "clone": {"epochs": 30, "learningRate": 0.001, "minibatchSize": 512, "validation": 0.1, "patience": 5,
                      "logStd": [-1.6, -2.3]},
            "dagger": {"rounds": 6, "samplesPerType": 300000, "beta": [0.5, 0.2, 0.0]}}
    demand = lambda ks: [str(WORK / "clips" / v.name.replace(".trajectories.json", ".demand.json")) for v in videos(ks)]
    for name, seed in CLONES.items():
        if (RESULTS / f"{name}.json").exists():
            continue
        out = WORK / "clones" / name
        out.mkdir(parents=True, exist_ok=True)
        config = {**base, "demand": demand(TRAIN), "evalDemand": demand(VAL), "output": str(out), "seed": seed}
        path = WORK / "clones" / f"{name}.config.json"
        path.write_text(json.dumps(config, indent=1), encoding="utf-8")
        wall = run([EXE, "--video-clone", path], WORK / f"logs/{name}.log")
        for f, to in (("policy.bin", "policy.bin"), ("policy_round0.bin", "round0.policy.bin"),
                      ("eval_log.csv", "eval_log.csv"), ("clone_log.csv", "clone_log.csv")):
            if (out / f).exists():
                shutil.copy(out / f, RESULTS / f"{name}.{to}")
        shutil.copy(WORK / f"logs/{name}.log", RESULTS / f"{name}.log.txt")
        (RESULTS / f"{name}.json").write_text(json.dumps({"config": config, "wall_s": wall}, indent=1), encoding="utf-8")


def configs():
    out = ["idm=idm", f"choice-default=params:{START}"]
    out += [f"{n}=params:{RESULTS / (n + '.params.json')}" for n in FITS]
    out += [f"{n}-round0=policy:{RESULTS / (n + '.round0.policy.bin')}" for n in list(CLONES)[:1]]
    return out + [f"{n}=policy:{RESULTS / (n + '.policy.bin')}" for n in CLONES]


def score(a, split, numbers, seeds):
    if (RESULTS / f"score-{split}.json").exists():
        return
    tmp = WORK / f"score-{split}.json"
    run(module("twin.calibrate.compare", "score", "--layout", LAYOUT, "--video", *videos(numbers), "--config", *configs(),
               "--seeds", *seeds, "--workers", a.workers, "--out", tmp), WORK / f"logs/score-{split}.log")
    shutil.copy(tmp, RESULTS / f"score-{split}.json")


def step_val(a):
    score(a, "val", VAL, [31, 32, 33])
    s = json.loads((RESULTS / "score-val.json").read_text(encoding="utf-8"))["configs"]
    pick = lambda names: min(names, key=lambda n: s[n]["objective"])
    chosen = {"fit": pick([n for n in FITS if n != "fit-nopenalty"]), "clone": pick(list(CLONES)),
              "rule": "lowest objective on the val clips, seeds 31-33"}
    (RESULTS / "chosen.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")
    print(chosen, flush=True)


def step_test(a):
    score(a, "test", TEST, [11, 12, 13])


def step_train(a):
    score(a, "train", TRAIN, [11])


def step_hand(a):
    data = json.loads(START.read_text(encoding="utf-8"))
    data["values"] = {spec[0]: spec[1] for spec in data["specs"]}
    params = RESULTS / "hand.params.json"
    params.write_text(json.dumps(data, indent=1), encoding="utf-8")
    for split, numbers, seeds in (("val", VAL, [31, 32, 33]), ("test", TEST, [11, 12, 13]), ("train", TRAIN, [11])):
        out = RESULTS / f"score-hand-{split}.json"
        if not out.exists():
            run(module("twin.calibrate.compare", "score", "--layout", LAYOUT, "--video", *videos(numbers), "--config",
                       f"hand=params:{params}", "--seeds", *seeds, "--workers", a.workers, "--out", out),
                WORK / f"logs/score-hand-{split}.log")


def _features(task):
    """Image features of one run of one clip (seed), for the noise floor."""
    params, k, seed = task
    from twin.calibrate import search as S
    from twin.measure import image, image_score
    W = S._W
    clip, path = W["clips"][k], Path(W["work"]) / f"noise-{k}-{seed}.trajectories.json"
    try:
        S.run_simulator(clip, params, seed, path)
        return image_score.features(image.from_simulation_file(path, W["camera"], duration=clip["duration"]), W["gates"])
    finally:
        path.unlink(missing_ok=True)


def step_noise(a):
    if (RESULTS / "noise.json").exists():
        return
    from twin.calibrate import search as S
    from twin.measure import image_score
    chosen = json.loads((RESULTS / "chosen.json").read_text(encoding="utf-8"))["fit"]
    params, seeds = str(RESULTS / f"{chosen}.params.json"), [11, 12, 13]
    work = WORK / "noise"
    work.mkdir(parents=True, exist_ok=True)
    state = {"layout": str(LAYOUT), "exe": str(EXE), "street": str(ROOT / "twin/street.json"),
             "vehicles": str(ROOT / "twin/vehicles.json"), "work": str(work)}
    with ProcessPoolExecutor(a.workers, initializer=S._init, initargs=(state,)) as pool:
        clips = list(pool.map(S._prepare, [(str(v), str(work / (v.name + ".demand.json"))) for v in videos(TEST)]))
    with ProcessPoolExecutor(a.workers, initializer=S._init, initargs=({**state, "clips": clips},)) as pool:
        tasks = [(params, k, s) for k in range(len(clips)) for s in seeds]
        feats = dict(zip([t[1:] for t in tasks], pool.map(_features, tasks, chunksize=1)))
    rows = []
    for k, c in enumerate(clips):
        for s1, s2 in itertools.combinations(seeds, 2):
            r = image_score.score(feats[k, s1], feats[k, s2])
            rows.append({"clip": c["name"], "seeds": [s1, s2], "total": r["total"], "parts": r["parts"]})
    out = {"driver": chosen, "score": float(np.mean([r["total"] for r in rows])), "rows": rows}
    (RESULTS / "noise.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def _clip_stats(v):
    from twin.measure.tracking_error import _robust_sd
    from twin.measure.tracks import load, match_routes, stitch
    from twin.network import Network
    network = Network.from_layout(LAYOUT)
    layout = json.loads(LAYOUT.read_text(encoding="utf-8-sig"))
    cam = layout.get("camera", {}).get("position")
    raw, meta = load(v)
    st = match_routes(stitch(raw), network)
    res, dist = [], []
    for tr in raw:
        smooth = np.stack([np.interp(tr.raw_t, tr.t, tr.xy[:, i]) for i in (0, 1)], axis=1)
        res.append(np.linalg.norm(tr.raw_xy - smooth, axis=1))
        if cam:
            dist.append(np.linalg.norm(tr.raw_xy - np.array([cam[0], cam[2]]), axis=1))
    res, by = np.concatenate(res), {}
    if dist:
        dist = np.concatenate(dist)
        for lo in range(0, 80, 10):
            sel = (dist >= lo) & (dist < lo + 10)
            if sel.sum() >= 20:
                by[str(lo)] = round(_robust_sd(res[sel]) or 0, 3)
    kinds = {}
    for tr in st:
        kinds[tr.kind] = kinds.get(tr.kind, 0) + 1
    demand = json.loads((WORK / "clips" / v.name.replace(".trajectories.json", ".demand.json")).read_text(encoding="utf-8"))
    return {"clip": v.name.replace(".trajectories.json", ""), "duration_s": meta["duration_s"], "raw_tracks": len(raw),
            "stitched_tracks": len(st), "kinds": kinds, "median_track_s": float(np.median([t.duration for t in st])),
            "noise_sd_m": round(_robust_sd(res) or 0, 3), "noise_by_distance": by,
            "off_layout_share": sum(t.route < 0 for t in st) / max(len(st), 1),
            "demand_tracks": len(demand.get("vehicles", []))}


def step_dataset(a):
    if (RESULTS / "dataset.json").exists():
        return
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(_clip_stats, videos(range(1, 42))))
    split = lambda n: "train" if n in TRAIN else "val" if n in VAL else "test"
    for i, r in enumerate(rows, 1):
        r["split"] = split(i)
    (RESULTS / "dataset.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


STEPS = {"clips": step_clips, "dataset": step_dataset, "clones": step_clones, "fits": step_fits, "val": step_val,
         "test": step_test, "train": step_train, "hand": step_hand, "noise": step_noise}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--generations", type=int, default=25)
    ap.add_argument("--only", nargs="*", choices=list(STEPS))
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, f in STEPS.items():
        if not a.only or name in a.only:
            f(a)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
