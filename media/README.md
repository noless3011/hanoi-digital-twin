# Media

All images and videos of the project. Tools still write new output into `runs/`; move finished media here.

| Folder | What is in it | Made |
| --- | --- | --- |
| `ngoclam-fit/` | Ngọc Lâm, C++ simulator: video vs simulation and old vs fitted parameters on clip 0021 (top-down) | 23 Nov 2026 |
| `ngoclam-fit/all-vehicles/` | Same, after every video track was put in the simulation (`real-vs-sim-all-vehicles-seg0021.mp4` is the latest comparison) | 24 Nov 2026 |
| `ngoclam-fit/all-vehicles/real-vs-neural-seg0021.mp4` | Same grid with the neural driver cloned from video (docs/twin.md 2c) in place of the fitted choice model; `python -m twin.measure.compare_video` | 27 Nov 2026 |
| `replay-grids/` | Grids of many replays at once, and fitted vs random parameters (Bưởi clip 0108 seg 01, Ngọc Lâm seg 40) | 18 Nov 2026 |
| `figures/` | Charts: average speed, PPO training curves, route matching (`route-match.png`) | 11-18 Nov 2026 |
| `figures/sensitivity/` | Sensitivity analysis of the choice and priority models (score, parts, plane, direction, contacts) | 15 Nov 2026 |
| `figures/simple-model-fit/` | Scores and speed profiles of the early simple-model fits (`day1`, `recovery`) | 14 Nov 2026 |
| `buoi-hht-renders/` | Unity renders of Bưởi – Hoàng Hoa Thám from the camera view, with and without tracking boxes; `frames/` holds still frames | 15 Nov 2026 |
| `detection/` | Detector comparison, a 60 s tracking check of Bưởi seg 0001, and RF-DETR run previews (`rfdetr-runs/`, named by run id) | 6-17 Nov 2026 |
| `misc/headless-test/` | Side-by-side stills from the first headless test | 31 Oct 2026 |
| root, `detector-tracking/`, `three-models/`, `tuned-vs-untuned/` | Model comparison videos on Bưởi, described below | Nov 2026 |

## Model videos

Every version of the behaviour model, simulated on the same traffic and rendered in Unity from the
Bưởi feed camera at the real camera's resolution and frame rate (384 x 216, 25 fps). Each video is
193 s: the arrivals of video clip 6 Nov 2026, segment 0010, replayed. The renders are clean (no frame
holds, no boxes); the videos in `detector-tracking/` show what RF-DETR and the tracker made of two of
them. Numbers are for this clip; lower is better except "left the view".

| Video | Model | Parameters | Left the view | Touching pairs | Time overlapping |
| --- | --- | --- | --- | --- | --- |
| `1-constant-speed.mp4` | Constant speed: each vehicle keeps the speed it was first seen at and ignores everyone | none | 199 of 224 | 237 | 402 s |
| `2-choice-model-untuned.mp4` | Choice model: compares 30 actions each step, takes the cheapest | defaults | 208 | 26 | 8 s |
| `3-choice-model-optimised.mp4` | Choice model | fitted (`runs/twin/fit2`) | 208 | 23 | 8 s |
| `4-priority-model-random.mp4` | Priority model: reacts only to vehicles that entered before it, so it cannot deadlock | random draw | 142 | 66 | 290 s |
| `5-priority-model-optimised.mp4` | Priority model | fitted, touch penalty 0.5 (`runs/twin/priority`) | 205 | 31 | 49 s |
| `6-priority-model-optimised-touch-penalty.mp4` | Priority model | fitted, touch penalty 3.0 (`runs/twin/priority-cw3`) | 208 | 23 | 50 s |
| `7-priority-model-separating-random.mp4` | Priority model with separating, entering with room and looking aside | same random draw as 4 | 144 | 35 | 78 s |
| `8-priority-model-separating-optimised.mp4` | Priority model with separating, entering with room and looking aside | fitted, touch penalty 3.0 (`runs/twin/priority-sep`) | 204 | 7 | 3 s |

`detector-tracking/`: the renders of 1 and 3 with the real camera's irregular frame updates applied
(`feed/emulate_camera.py`) and tracked by RF-DETR + TrackTrack, with boxes, IDs and the diagnostics
panel (684 x 420).

Videos 4, 5 and 6 were made with the priority model before the separating rules were added; the current
code reproduces only 7 and 8. Re-render any version with `python -m twin.run` (`--params` with the
version's `fitted.params.json`, `--model constant` for 1) and Unity's
`TrajectoryVideoRenderer` (`docs/twin.md`).

The `.mp4` files are not in git (`.gitignore`).

## Three models side by side

`three-models-<scene>.mp4`: constant speed, the tuned choice model (`runs/twin/fit2`) and the tuned priority
model (`runs/twin/priority-sep`) replaying the same video clip at the same time, one panel each (2304 x 556,
25 fps). Every panel has exactly the same vehicles, entry times and routes (the priority model's turning-share
shifts are switched off), and the same seed (11). Each header counts touching pairs live, at the moment a pair
first touches.

| Video | Scene and clip | Vehicles | Touching pairs: constant / choice / priority |
| --- | --- | --- | --- |
| `three-models-buoi-hht.mp4` | Bưởi – Hoàng Hoa Thám, 6 Nov, segment 0010 (193 s) | 224 | 237 / 24 / 18 |
| `three-models-caugiay-tranduykien.mp4` | Cầu Giấy – Trần Duy Kiên, 27 Oct, segment 0003 (189 s) | 204 | 576 / 317 / 76 |

Cầu Giấy has only one lane drawn (a 35 m one-way strip) and no tuning of its own: the choice model uses Bưởi's
parameters as they are, the priority model Bưởi's behaviour parameters with a flat 7 m/s speed profile
(`three-models/caugiay-tranduykien/priority.params.json`). Most of the choice model's contacts there start at
entry: the engine places arrivals where the video first saw them, and that slow, packed queue spawns
overlapping.

`three-models/<scene>/` holds each panel's single render, its trajectories file, the contact times and the
priority parameters used.

## Tuned against untuned, per model

`tuned-vs-untuned-<model>-buoi-hht.mp4` (1536 x 584, 25 fps, 193 s): the same model with deliberately extreme
parameters (left) and with its CMA-ES fit (right), on Bưởi segment 0010 with the same vehicles, routes and seed. Every
extreme value is inside the parameter's search bounds. They were picked to look clearly wrong, and they are
**not** where the optimiser started (it started from the defaults). The right-hand panels are the renders in
`three-models/buoi-hht/`.

| Video | Untuned parameters | Left the view | Touching pairs (untuned / tuned) |
| --- | --- | --- | --- |
| `tuned-vs-untuned-choice-buoi-hht.mp4` | over-cautious: v0 4 m/s, T 2.5 s, s0 3 m, clat 1.5 m, w_risk 30, vlat 0.2 m/s, w_pos 2: the junction gridlocks | 53 / 209 of 224 | 1,099 / 24 |
| `tuned-vs-untuned-priority-buoi-hht.mp4` | erratic: speed profiles alternating 1.5 / 13 m/s, keep 1, T 0.2 s, s0 0.2 m, clat 0.05 m | 145 / 202 of 224 | 123 / 18 |

The untuned parameter files, trajectories and renders are in `tuned-vs-untuned/`.

Aggressive settings (top speed, tiny gaps, w_risk 0.3) were tried for the choice model too. They barely collide
(about 30 touching pairs), because the risk cost still keeps drivers apart, so they would not make a visible contrast.
