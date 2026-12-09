"""Figures of the Ngoc Lam experiments that need the camera video or new simulator runs (build_ngoclam.py does the rest):

    data-sample     one camera frame with the tracks of that moment
    clip-occupancy  mean number of vehicles per image cell on one test clip: video and three drivers
    clip-time       vehicles in the picture, and their median image speed, over that clip

    .venv\\Scripts\\python.exe docs\\thesis-prep\\build_images.py [--clip 34] [--seed 11]

The clip and seed are the ones where the hand-chosen parameters are furthest from the video; the thesis says so.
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
import build_ngoclam as B  # noqa: E402  (style and save)
import experiments as E  # noqa: E402
from twin.calibrate.compare import driver_args  # noqa: E402
from twin.measure import image, image_score  # noqa: E402
from twin.measure.tracks import load_matched  # noqa: E402
from twin.network import Network  # noqa: E402

plt = B.plt
KIND = {"motorcycle": ("Xe máy", B.BLUE), "car": ("Ô tô con", B.ORANGE), "van": ("Xe van", B.GREEN), "bus": ("Xe buýt", "#b45309")}


def frame(number, t):
    mp4 = next((E.ROOT / "data/ngoclam-20261117").glob(f"seg-{number:04d}-*.mp4"))
    cap = cv2.VideoCapture(str(mp4))
    cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * t)
    ok, img = cap.read()
    cap.release()
    assert ok, mp4
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def data_sample(number, t):
    img = frame(number, t)
    data = json.loads(E.videos([number])[0].read_text(encoding="utf-8-sig"))
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.imshow(img)
    h, w = img.shape[:2]
    seen = {}
    for v in data["vehicles"]:
        o = min(v["observations"], key=lambda o: abs(o["time_s"] - t))
        if abs(o["time_s"] - t) > 0.05 or not o.get("box") or v["kind"] not in KIND:
            continue
        x1, y1, x2, y2 = o["box"]
        seen[v["kind"]] = seen.get(v["kind"], 0) + 1
        ax.add_patch(plt.Rectangle((x1 * w, y1 * h), (x2 - x1) * w, (y2 - y1) * h, fill=False, lw=1.0, ec=KIND[v["kind"]][1]))
    ax.axis("off")
    handles = [plt.Line2D([], [], color=c, lw=2, label=f"{lab} ({seen[k]})") for k, (lab, c) in KIND.items() if k in seen]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
    B.save(fig, "data-sample")
    return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", type=int, default=34)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--time", type=float, default=60.0, help="seconds into the clip of the sample frame")
    a = ap.parse_args()
    chosen = B.load("chosen.json")
    video = E.videos([a.clip])[0]
    name = video.name.replace(".trajectories.json", "")
    camera, network = image.Camera(E.LAYOUT), Network.from_layout(E.LAYOUT)
    tracks, meta = load_matched(video, network)
    runs = {"Video": image.from_video(video, camera, tracks)}
    for label, spec in (("Lựa chọn, ban đầu", f"params:{E.RESULTS / 'hand.params.json'}"),
                        ("Lựa chọn, hiệu chỉnh", f"params:{E.RESULTS / (chosen['fit'] + '.params.json')}"),
                        ("Mạng nơ-ron", f"policy:{E.RESULTS / (chosen['clone'] + '.policy.bin')}")):
        out = E.WORK / "image-figure.trajectories.json"
        subprocess.run([str(x) for x in (E.EXE, E.ROOT / "twin/street.json", "--vehicles", E.ROOT / "twin/vehicles.json", "--headless",
                        "--demand", E.WORK / "clips" / f"{name}.demand.json", "--seed", a.seed, "--trajectories", out,
                        *driver_args(spec))], check=True, stdout=subprocess.DEVNULL, creationflags=E.LOW)
        runs[label] = image.from_simulation_file(out, camera, duration=meta["duration_s"])
        out.unlink()
    col = {"Video": B.INK, "Lựa chọn, ban đầu": "#8a8984", "Lựa chọn, hiệu chỉnh": B.BLUE, "Mạng nơ-ron": B.ORANGE}
    feats = {k: image_score.features(v, image.gates(camera)) for k, v in runs.items()}
    stats = {k: round(image_score.score(feats["Video"], f)["total"], 3) for k, f in feats.items() if k != "Video"}

    back = cv2.cvtColor(frame(a.clip, a.time), cv2.COLOR_RGB2GRAY)
    back = cv2.resize(back, (camera.width, camera.height)).astype(float) * 0.45 + 140
    top = max(f["map"].max() for f in feats.values())
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6))
    for ax, (k, f) in zip(axes.flat, feats.items()):
        ax.imshow(back, cmap="gray", vmin=0, vmax=255)
        m = f["map"].T
        im = ax.imshow(np.ma.masked_less(m, 0.02 * top), cmap="Blues", vmin=0, vmax=top, alpha=0.8,
                       extent=(0, m.shape[1] * image_score.CELL_PX, m.shape[0] * image_score.CELL_PX, 0), interpolation="nearest")
        ax.set_xlim(0, camera.width)
        ax.set_ylim(camera.height, 0)
        ax.set_title(k + (f" ($D$ = {B.vn(stats[k])})" if k in stats else ""))
        ax.axis("off")
    fig.tight_layout()
    bar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    bar.set_label("Số xe trung bình trong một ô")
    B.comma(bar.ax.yaxis)
    B.save(fig, "clip-occupancy")

    fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.4), sharex=True)
    numbers = {"clip": name, "seed": a.seed, "score": stats}
    edges = np.arange(0, meta["duration_s"] + 1, 10.0)
    mid = (edges[:-1] + edges[1:]) / 2
    for k, tr in runs.items():
        bins = np.clip((tr.t // 10).astype(int), 0, len(mid) - 1)
        count = np.bincount(bins, minlength=len(mid)) * tr.step / 10.0
        i, u = image_score.velocities(tr)
        sp, b = np.linalg.norm(u, axis=1), bins[i]
        med = np.array([np.median(sp[b == j]) if (b == j).any() else np.nan for j in range(len(mid))])
        for ax, y in zip(axes, (count, med)):
            ax.plot(mid, y, color=col[k], lw=2.4 if k == "Video" else 1.8, ls="--" if k == "Video" else "-", label=k)
        numbers[k] = {"vehicles": count.round(1).tolist(), "median_speed": med.round(2).tolist()}
    for ax, lab in zip(axes, ("Số xe trong ảnh", "Tốc độ trung vị trên ảnh (m/s)")):
        ax.set_ylabel(lab)
        ax.set_ylim(0)
        ax.yaxis.grid(True, color=B.GRID, lw=0.8)
        B.comma(ax.yaxis)
    axes[1].set_xlabel("Thời gian (s)")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=1.2)
    B.save(fig, "clip-time")
    numbers["sample_frame"] = {"time_s": a.time, "vehicles": data_sample(a.clip, a.time)}
    (B.OUT / "numbers-images.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(numbers, ensure_ascii=False))


if __name__ == "__main__":
    main()
