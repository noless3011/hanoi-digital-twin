"""Top-down video of a video's tracked vehicles on the road, framed like the C++ viewer.

Each tracked vehicle is drawn at its ground position (`world_position`, the camera projection of its box's
bottom centre, Kalman-smoothed and stitched as in tracks.load_matched) as a box of its kind's size, heading
along its velocity, in the viewer's kind colours. The simulator puts every one of them on the road (see
measure/demand.py); with --simulation (a `traffic_ppo --headless --trajectories` run of the same clip), the ones
it plays back as recorded (off the road, standing, too short to drive) are drawn faded with a light outline, as
the viewer draws them, and the rest are the ones its drivers drive. --show simulation draws that
simulation's vehicles instead, the same way, so the two line up side by side.

The road and the framing are the C++ viewer's (viz/camera.cpp fit: 90% of the window, centred), so the
picture lines up with a `traffic_ppo --record` video of the same size.

    .venv\\Scripts\\python.exe -m twin.measure.topdown_video --layout L.camera-lanes.json `
        --street twin\\street.json --video V.trajectories.json --simulation S.trajectories.json --out V.topdown.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..network import Network
from ..vehicles import DIMENSIONS
from .tracks import load_matched

BACKGROUND = (24, 26, 31)
ROAD = (58, 61, 68)
EDGE = (170, 172, 178)
SPAWN, EXIT = (80, 200, 120), (230, 90, 80)
LABEL = (230, 230, 235)
GREY = (150, 150, 155)
COLOURS = {"car": (90, 160, 230), "van": (90, 160, 230), "motorcycle": (240, 150, 60),
           "bicycle": (240, 150, 60), "bus": (150, 210, 90), "truck": (150, 210, 90)}


class View:
    """World (x, z) -> screen pixels, as the C++ viewer's CameraController::fit."""

    def __init__(self, street, width, height):
        pts = []
        for lane in street["lanes"]:
            pts += [p for p in lane["left"]] + [p for p in lane["right"]]
            pts += [street["nodes"][n] for n in lane["nodes"]]
        pts = np.array([[p[0], -p[-1]] for p in pts], float)   # raylib: (x, -z)
        lo, hi = pts.min(0), pts.max(0)
        size = np.maximum(hi - lo, 1.0)
        self.zoom = 0.9 * min(width / size[0], height / size[1])
        self.target = (lo + hi) / 2
        self.offset = np.array([width / 2, height / 2])

    def __call__(self, xz):
        xz = np.atleast_2d(np.asarray(xz, float))
        q = np.stack([xz[:, 0], -xz[:, 1]], axis=1)
        return self.offset + (q - self.target) * self.zoom


def draw_road(street, view, width, height):
    img = Image.new("RGB", (width, height), BACKGROUND)
    d = ImageDraw.Draw(img)
    for lane in street["lanes"]:
        poly = view([p for p in lane["left"]] + [p for p in reversed(lane["right"])])
        d.polygon([tuple(p) for p in poly], fill=ROAD)
    for lane in street["lanes"]:
        for side in ("left", "right"):
            d.line([tuple(p) for p in view(lane[side])], fill=EDGE, width=1)
    r = street.get("exit_radius", 5) * view.zoom
    for kind, colour in (("spawns", SPAWN), ("exits", EXIT)):
        for n in street.get(kind, []):
            x, y = view(street["nodes"][n])[0]
            if kind == "exits":
                d.ellipse([x - r, y - r, x + r, y + r], outline=(*EXIT,), width=1)
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=colour)
    return img


def headings(tr):
    """Heading per sample from the velocity, held through standstills."""
    v = tr.vel
    moving = np.linalg.norm(v, axis=1) > 0.5
    h = np.arctan2(v[:, 1], v[:, 0])
    if not moving.any():
        return np.zeros(len(h))
    idx = np.where(moving, np.arange(len(h)), 0)
    np.maximum.accumulate(idx, out=idx)
    first = int(np.argmax(moving))
    idx[:first] = first
    return h[idx]


class Item:
    """One vehicle to draw: times, positions, headings, kind, and whether it is played as recorded."""

    def __init__(self, t, xy, heading, kind, recorded):
        self.t, self.xy, self.heading, self.kind, self.recorded = t, xy, heading, kind, recorded


def video_items(tracks, recorded_ids):
    return [Item(tr.t, tr.xy, headings(tr), tr.kind, recorded_ids is not None and tr.id in recorded_ids)
            for tr in tracks]


def simulation_items(sim):
    """A simulation's vehicles (traffic_ppo --trajectories): driven ones and recordings (agent "scripted")."""
    out = []
    for v in sim["vehicles"]:
        obs = v["observations"]
        if len(obs) < 1:
            continue
        t = np.array([o["time_s"] for o in obs])
        xy = np.array([[o["world_position"][0], o["world_position"][2]] for o in obs])
        h = np.array([np.arctan2(o["heading"][1], o["heading"][0]) for o in obs])
        out.append(Item(t, xy, h, v["kind"], v.get("agent") == "scripted"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", type=Path, required=True)
    ap.add_argument("--street", type=Path, required=True, help="the simulator's street.json (road drawn from it)")
    ap.add_argument("--video", type=Path, required=True, help="the video's *.trajectories.json")
    ap.add_argument("--simulation", type=Path,
                    help="a simulation of this clip (its trajectories): mark the vehicles it plays as recorded")
    ap.add_argument("--show", choices=("video", "simulation"), default="video",
                    help="draw the video's tracked vehicles (default) or the simulation's vehicles")
    ap.add_argument("--title", default="", help="text after the time in the corner")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 720])
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args(argv)
    width, height = args.size
    if args.show == "simulation" and not args.simulation:
        ap.error("--show simulation needs --simulation")

    street = json.loads(args.street.read_text(encoding="utf-8-sig"))
    network = Network.from_layout(args.layout)
    tracks, meta = load_matched(args.video, network)
    sim = json.loads(args.simulation.read_text(encoding="utf-8")) if args.simulation else None
    if args.show == "simulation":
        items = simulation_items(sim)
    else:
        recorded = None   # video track ids the simulation plays back as recorded
        if sim is not None:
            recorded = {v["source_track_id"] for v in sim["vehicles"]
                        if v.get("agent") == "scripted" and "source_track_id" in v}
        items = video_items(tracks, recorded)
    view = View(street, width, height)
    road = draw_road(street, view, width, height)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
           "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", str(args.out)]
    ffmpeg = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frames = int(meta["duration_s"] * args.fps)
    for f in range(frames):
        t = f / args.fps
        img = road.copy()
        d = ImageDraw.Draw(img)
        shown = played = 0
        for it in items:
            if not (it.t[0] <= t <= it.t[-1]):
                continue
            x = np.interp(t, it.t, it.xy[:, 0])
            z = np.interp(t, it.t, it.xy[:, 1])
            h = it.heading[min(int(np.searchsorted(it.t, t)), len(it.t) - 1)]
            length, wid = DIMENSIONS.get(it.kind, DIMENSIONS["car"])
            fwd = np.array([np.cos(h), np.sin(h)])
            side = np.array([-fwd[1], fwd[0]])
            centre = np.array([x, z])
            corners = [centre + fwd * length / 2 + side * wid / 2, centre + fwd * length / 2 - side * wid / 2,
                       centre - fwd * length / 2 - side * wid / 2, centre - fwd * length / 2 + side * wid / 2]
            poly = [tuple(p) for p in view(corners)]
            shown += 1
            colour = COLOURS.get(it.kind, GREY)
            if it.recorded:
                played += 1
                faded = tuple(int(a * 0.4 + b * 0.6) for a, b in zip(colour, (120, 122, 128)))
                d.polygon(poly, fill=faded, outline=(205, 207, 212))
            else:
                d.polygon(poly, fill=colour)
        text = f"t = {t:5.1f} s   {args.title + '   ' if args.title else ''}"
        text += "vehicles" if args.show == "simulation" else "tracked"
        text += f" {shown}"
        if sim is not None:
            text += f"   driven {shown - played}   played as recorded {played} (faded)"
        d.text((14, 8), text, fill=LABEL, font=font)
        ffmpeg.stdin.write(img.tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"{frames} frames -> {args.out}")


if __name__ == "__main__":
    main()
