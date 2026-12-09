"""Score drivers against video the way the fit does, and write clips' demand files.

    python -m twin.calibrate.compare prepare --layout L --video CLIPS... --out DIR
        Writes DIR/<clip>.demand.json for each clip (what traffic_ppo --demand and --video-clone replay).

    python -m twin.calibrate.compare score --layout L --video CLIPS... \\
        --config choice=params:twin/fitcore.json clone=policy:twin/params/ngoclam-video-clone.policy.bin \\
        --seeds 11 12 13 --out runs/clone/score.json
        Each configuration replays each clip with each seed in traffic_ppo --headless; the run is projected into
        the camera image and scored (measure/image_score), plus the crash / off-road and jam shares, exactly as
        twin.calibrate.search scores a candidate. NAME=params:FILE is the choice driver with that parameter
        file; NAME=policy:FILE the neural driver with those networks (mean action, so the same run for every seed).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import search as S

TWIN = S.TWIN


def clip_name(video: Path) -> str:
    return video.name.replace(".trajectories.json", "")


def driver_args(spec: str) -> list[str]:
    """'params:FILE' -> choice driver with FILE; 'policy:FILE' -> neural driver with FILE; 'idm' -> IDM driver."""
    if spec == "idm":
        return ["--driver", "idm"]
    kind, _, path = spec.partition(":")
    if kind == "params" and path:
        return ["--params", str(Path(path).resolve())]
    if kind == "policy" and path:
        return ["--driver", "neural", "--nn-load", str(Path(path).resolve())]
    raise ValueError(f"expected params:FILE, policy:FILE or idm, got {spec!r}")


def _evaluate(task):
    """One configuration on one clip with one seed, scored (search._evaluate with the driver as an argument)."""
    dargs, k, seed = task
    from ..measure import image, image_score
    W = S._W
    clip = W["clips"][k]
    trajectories = Path(W["work"]) / f"{uuid.uuid4().hex}.trajectories.json"
    cmd = [W["exe"], W["street"], "--vehicles", W["vehicles"], "--headless", "--demand", clip["demand"],
           "--seed", str(seed), "--trajectories", str(trajectories), *dargs]
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=S.RUN_TIMEOUT_S, creationflags=flags)
        if proc.returncode != 0:
            raise RuntimeError(f"traffic_ppo failed on {clip['name']}: {proc.stderr.strip() or proc.stdout[-500:]}")
        counts = {"crashed": 0, "off_road": 0, "exited": 0}
        for m in S._TYPE_LINE.finditer(proc.stdout):
            counts["exited"] += int(m.group(3))
            counts["crashed"] += int(m.group(4))
            counts["off_road"] += int(m.group(5))
        m = S._REPLAY_LINE.search(proc.stdout)
        if not m:
            raise RuntimeError(f"traffic_ppo printed no replay summary on {clip['name']}:\n{proc.stdout[-500:]}")
        entered, missed = int(m.group(1)), int(m.group(2)) + int(m.group(3))
        boxes = image.from_simulation_file(trajectories, W["camera"], duration=clip["duration"])
    finally:
        trajectories.unlink(missing_ok=True)
    s = image_score.score(clip["features"], image_score.features(boxes, W["gates"]))
    return {"clip": clip["name"], "seed": seed, "total": s["total"], "parts": s["parts"],
            "crash_share": (counts["crashed"] + counts["off_road"]) / max(entered, 1),
            "waiting_share": missed / max(entered + missed, 1),
            "exited_share": counts["exited"] / max(entered, 1)}


def _state(args, work: Path) -> dict:
    return {"layout": str(args.layout), "exe": str(args.exe), "street": str(args.street),
            "vehicles": str(args.vehicles), "work": str(work)}


def prepare_clips(args, out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=S._init, initargs=(_state(args, out),)) as pool:
        return list(pool.map(S._prepare, [(str(v), str(out / f"{clip_name(v)}.demand.json")) for v in args.video]))


def cmd_prepare(args):
    for c in prepare_clips(args, args.out):
        print(f"{c['name']}: {c['tracks']} tracks, {c['duration']:.0f} s -> {c['demand']}")


def cmd_score(args):
    try:
        configs = {name: driver_args(spec) for name, _, spec in (item.partition("=") for item in args.config)}
    except ValueError as e:
        raise SystemExit(f"--config NAME=params:FILE, NAME=policy:FILE or NAME=idm: {e}")
    work = args.work or args.out.parent / (args.out.stem + "-work")
    work.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    clips = prepare_clips(args, work / "clips")
    print(f"{len(clips)} clips, {len(configs)} configurations x {len(args.seeds)} seeds; {args.workers} workers")
    report = {"clips": [c["name"] for c in clips], "seeds": args.seeds, "configs": {}}
    with ProcessPoolExecutor(args.workers, initializer=S._init,
                             initargs=({**_state(args, work), "clips": clips},)) as pool:
        for name, dargs in configs.items():
            rows = list(pool.map(_evaluate, [(dargs, k, s) for k in range(len(clips)) for s in args.seeds], chunksize=1))
            summary = S.summarise(rows)
            summary["per_clip"] = {c["name"]: round(float(np.mean([r["total"] for r in rows if r["clip"] == c["name"]])), 4)
                                   for c in clips}
            report["configs"][name] = {"driver": dargs, **summary, "rows": rows}
            print(f"{name:14s} objective {summary['objective']:.4f}  score {summary['score']:.4f}  "
                  f"crash {summary['crash_share']:.3f}  waiting {summary['waiting_share']:.3f}  "
                  f"parts {json.dumps(summary['parts'])}")
    report["wall_s"] = round(time.perf_counter() - started, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"Done in {report['wall_s']:.0f} s -> {args.out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "score"):
        q = sub.add_parser(name)
        q.add_argument("--layout", type=Path, required=True, help="camera-lanes JSON of the scene")
        q.add_argument("--video", type=Path, nargs="+", required=True, help="the clips' *.trajectories.json")
        q.add_argument("--exe", type=Path, default=TWIN / "build" / "bin" / "traffic_ppo.exe")
        q.add_argument("--street", type=Path, default=TWIN / "street.json")
        q.add_argument("--vehicles", type=Path, default=TWIN / "vehicles.json")
        q.add_argument("--workers", type=int, default=3)
        q.add_argument("--out", type=Path, required=True)
        if name == "score":
            q.add_argument("--config", nargs="+", required=True, help="NAME=params:FILE, NAME=policy:FILE or NAME=idm")
            q.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
            q.add_argument("--work", type=Path, help="scratch folder (default: next to --out)")
    args = p.parse_args(argv)
    S._lower_priority()
    {"prepare": cmd_prepare, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
