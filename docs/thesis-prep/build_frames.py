"""Frame comparison of the Ngoc Lam test clip: the vehicles the camera sees at a few moments, in the video and
in the simulation driven by each model, drawn as image boxes on the empty road.

    clip-frames   rows: moments of the clip; columns: video and three drivers

    .venv\\Scripts\\python.exe docs\\thesis-prep\\build_frames.py [--clip 34] [--seed 11] [--times 40 100]

Boxes are what the image-space score compares (twin/measure/image.py): the tracker's boxes for the video,
the projected 3-D boxes for the simulation. The background is the per-pixel median of frames across the
clip, so parked or moving vehicles of the video do not show through under the simulated boxes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_ngoclam as B  # noqa: E402
import experiments as E  # noqa: E402
from twin.calibrate.compare import driver_args  # noqa: E402
from twin.measure import image  # noqa: E402
from twin.measure.tracks import KIND_MAP, load_matched  # noqa: E402
from twin.network import Network  # noqa: E402
from twin.vehicles import DIMENSIONS  # noqa: E402

plt = B.plt
GROUP = {0: ("Xe hai bánh", B.BLUE), 1: ("Ô tô và xe lớn hơn", B.ORANGE)}
DRIVERS = (("Lựa chọn, ban đầu", lambda c: f"params:{E.RESULTS / 'hand.params.json'}"),
           ("Lựa chọn, hiệu chỉnh", lambda c: f"params:{E.RESULTS / (c['fit'] + '.params.json')}"),
           ("Mạng nơ-ron", lambda c: f"policy:{E.RESULTS / (c['clone'] + '.policy.bin')}"))


def empty_road(mp4, samples=60):
    cap = cv2.VideoCapture(str(mp4))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for k in np.linspace(0, n - 1, samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, img = cap.read()
        if ok:
            frames.append(img)
    cap.release()
    return cv2.cvtColor(np.median(np.stack(frames), axis=0).astype(np.uint8), cv2.COLOR_BGR2RGB)


def video_boxes(path, matched, t):
    """[(group, x1, y1, x2, y2)] normalised, of the route-matched tracks at time t."""
    keep = {raw for tr in matched for raw in tr.source_ids}
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    step = 1 / float(data.get("fps") or 25.0)
    out = []
    for v in data["vehicles"]:
        kind = KIND_MAP.get(v.get("kind"))
        if kind is None or int(v["track_id"]) not in keep:
            continue
        o = min(v["observations"], key=lambda o: abs(o["time_s"] - t))
        if abs(o["time_s"] - t) <= step and o.get("box"):
            out.append((0 if kind in image.TWO_WHEEL else 1, *o["box"]))
    return out


def sim_boxes(path, camera, t):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    step = 1 / float(data.get("fps") or 10.0)
    rows = []
    for v in data["vehicles"]:
        o = min(v["observations"], key=lambda o: abs(o["time_s"] - t))
        if abs(o["time_s"] - t) <= step / 2:
            rows.append((v["kind"], o))
    if not rows:
        return []
    xy = np.array([(o["world_position"][0], o["world_position"][2]) for _, o in rows])
    heading = np.array([o["heading"] for _, o in rows])
    dims = np.array([DIMENSIONS[k] + (image.HEIGHTS[k],) for k, _ in rows])
    box, front = camera.boxes(xy, heading, dims[:, 0], dims[:, 1], dims[:, 2])
    out = []
    for (k, _), b, f in zip(rows, box, front):
        if f and b[2] > 0 and b[0] < 1 and b[3] > 0 and b[1] < 1:
            out.append((0 if k in image.TWO_WHEEL else 1, *np.clip(b, 0, 1)))
    return out


def visible(boxes, camera):
    """Drop what the score drops: boxes cut by the frame edge and vehicles too far away."""
    out = []
    for g, x1, y1, x2, y2 in boxes:
        x, y = (x1 + x2) / 2 * camera.width, y2 * camera.height
        cut = x1 <= image.EDGE or x2 >= 1 - image.EDGE or y2 >= 1 - image.EDGE
        if not cut and camera.scale(np.array([x]), np.array([y]))[0] >= image.MIN_SCALE:
            out.append((g, x1, y1, x2, y2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", type=int, default=34)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--times", type=float, nargs="+", default=[100.0])
    a = ap.parse_args()
    chosen = B.load("chosen.json")
    video = E.videos([a.clip])[0]
    name = video.name.replace(".trajectories.json", "")
    camera, network = image.Camera(E.LAYOUT), Network.from_layout(E.LAYOUT)
    matched, _ = load_matched(video, network)
    mp4 = next((E.ROOT / "data/ngoclam-20261117").glob(f"seg-{a.clip:04d}-*.mp4"))
    back = empty_road(mp4)

    boxes = {t: {"Video": visible(video_boxes(video, matched, t), camera)} for t in a.times}
    for label, spec in DRIVERS:
        out = E.WORK / "frame-figure.trajectories.json"
        subprocess.run([str(x) for x in (E.EXE, E.ROOT / "twin/street.json", "--vehicles", E.ROOT / "twin/vehicles.json", "--headless",
                        "--demand", E.WORK / "clips" / f"{name}.demand.json", "--seed", a.seed, "--trajectories", out,
                        *driver_args(spec(chosen)))], check=True, stdout=subprocess.DEVNULL, creationflags=E.LOW)
        for t in a.times:
            boxes[t][label] = visible(sim_boxes(out, camera, t), camera)
        out.unlink()

    cols = ["Video"] + [d[0] for d in DRIVERS]
    h, w = back.shape[:2]
    one = len(a.times) == 1   # one moment: 2 x 2 panels, large enough to read
    shape = (2, 2) if one else (len(a.times), len(cols))
    fig, axes = plt.subplots(*shape, figsize=(7.2, 4.5) if one else (7.4, 1.25 * len(a.times) + 0.5), squeeze=False)
    for r, t in enumerate(a.times):
        for c, k in enumerate(cols):
            ax = axes.flat[c] if one else axes[r, c]
            ax.imshow(back)
            for g, x1, y1, x2, y2 in boxes[t][k]:
                ax.add_patch(plt.Rectangle((x1 * w, y1 * h), (x2 - x1) * w, (y2 - y1) * h, fill=False, lw=1.2, ec=GROUP[g][1]))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if one or r == 0:
                ax.set_title(k, fontsize=10)
            if not one and c == 0:
                ax.set_ylabel(f"$t$ = {B.vn(t, 0)} s", fontsize=9)
            ax.text(0.98, 0.04, f"{len(boxes[t][k])} xe", transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                    color="white", bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.6))
    handles = [plt.Line2D([], [], color=col, lw=2, label=lab) for lab, col in GROUP.values()]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.3, h_pad=0.3)
    B.save(fig, "clip-frames")
    counts = {str(t): {k: len(v) for k, v in d.items()} for t, d in boxes.items()}
    (B.OUT / "numbers-frames.json").write_text(json.dumps({"clip": name, "seed": a.seed, "counts": counts}, indent=1,
                                                          ensure_ascii=False), encoding="utf-8")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
