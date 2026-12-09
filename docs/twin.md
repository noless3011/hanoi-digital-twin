# Twin: simulation (C++), measurement (Python)

`twin/` holds two things:

- **The simulator, in C++** (`twin/src`, CMake project, executable `traffic_ppo`): roads, vehicles,
  drivers (choice model, IDM, neural networks trained with PPO), training, an interactive viewer and
  headless runs that write vehicle trajectories for Unity and for measurement. It came from the separate
  `ppo__manual` project (its commit `384761c` plus a later change to the spawner panel).
- **Measurement, in Python** (`twin/measure`, `twin/network.py`, `twin/vehicles.py`): video tracks,
  demand, tracking error and the image-space score (sections 3 and 4). It reads the simulator's output
  as a file; it does not run the simulator.

The Python simulator it replaced (engine, choice / priority / constant-speed models, model registry,
the PyTorch PPO experiment, `twin.run`, CMA-ES calibration and sensitivity analysis) is in git under the
tag `archive/python-twin-20261123` (`git show archive/python-twin-20261123:twin/<path>`). Older code:
tag `archive/snapshots-20261116`, folders `backup/interaction-model-20261114/` (IDM interaction model,
CMA-ES calibration) and `backup/legacy-20261111/` (Unity C# system).

## 1. The C++ simulator (`twin/src`)

| Folder | Owns |
| --- | --- |
| `src/env/` | Roads from a lane-graph JSON (`json_loader.hpp`, `road.*`: lanes, topology, crossing and merge points), vehicles (kinematic bicycle model), the `World` (spawning anywhere on the network with a target anywhere, scripted vehicles that replay a recorded path, physics, exits, crashes, off-road), demand from video (`demand.*`: every tracked vehicle where and when it was seen), the random spawner of the earlier system as a viewer option (`spawner.*`, section 1b), vehicle types' sizes and limits (`vehicle_specs.*`, `vehicles.json`), what a driver perceives (`perception.hpp`), stuck / timeout removal, and the trajectory recorder (`trajectory_recorder.*`) |
| `src/control/` | Drivers. `choice_controller` is the choice model ported from the Python one (archived `twin/behaviour/choice.py`), parameters in `fitcore.json`; `idm_controller` is IDM; `neural_controller` runs PPO-trained networks; `twolane_controller` runs the TwoLaneSim Unity project's car and motorcycle networks (`--driver twolane`, weights in `twin/models/twolane`, section 2d) |
| `src/ppo/` | PPO: networks and optimiser (Eigen, written by hand), observations, rollouts, training runs (`train.json`), behaviour cloning from the choice model (`pretrain.*`) and from video (`video_clone.*`, section 2c), checkpoints (`policy.bin`) |
| `src/viz/` | raylib + Dear ImGui: the viewer, training charts, the run app (`--run-ui`), video recording |
| `src/main.cpp` | Command line; every option is listed at the top of the file |

`src/env`, `src/control` and `src/ppo` have no graphics dependency.

Roads come from Unity's Lane Editor, exported as a lane graph
(`simulation/Assets/Scripts/RoadNetwork/LaneGraphExport.cs`, e.g.
`StreamingAssets/Traffic/ngoclam.lane-graph.json`). `twin/street.json` is a copy of the ngoclam one and
is the default; pass another file as the first argument. Unlike the Python engine, the `World` enforces
something: a vehicle that hits another crashes, and one that leaves its lane (or, with
`offRoadOnSurface`, the paved surface) is removed; both are reported as events.

Build and run (MinGW-w64 GCC, CMake and Ninja; `build.bat` says where it expects them; the first
build downloads raylib, ImGui, ImPlot, rlImGui, nlohmann/json and Eigen):

```powershell
cd twin
.\build.bat                                     # build\bin\traffic_ppo.exe
.\buildnrun.bat                                 # viewer: demand.json (a video clip), choice drivers
.\buildnrun.bat --demand ..\data\ngoclam-tracks # every *.demand.json of a folder, one after another
.\buildnrun.bat --driver idm --seed 3           # IDM drivers, other driver draws
.\buildnrun.bat --headless 180 --trajectories ..\simulation\Assets\StreamingAssets\Traffic\simulation.trajectories.json
.\buildnrun.bat --run runs\run18\eps\ep1 --headless 180 --trajectories sim.trajectories.json   # a trained policy
.\train.bat train.json                          # PPO training -> runs\baseline\
.\build\bin\traffic_ppo.exe --run-ui runs\run19 # run app: episodes, live charts, reward editing
```

`train.json` documents the training options; its `demand` names the video clips the training worlds replay
(shuffled, in a loop), and `vehicles.json` the vehicle types' sizes and limits. Configs and runs from before
random traffic was removed still load (`traffic` is read for its vehicle sizes, `trafficRate` is ignored);
they need `demand` to train. Training runs go to `twin/runs/` (not in git, like the repository's other `runs/`). The run
app commits uncommitted changes inside `twin/` before each episode ("runN epK: snapshot before
training"), so the code of each episode is known; it commits nothing outside `twin/`. The earlier runs
(`run1`-`run19`, 2.3 GB) are still in `ppo__manual/runs`.

## 1b. Traffic source in the viewer: video demand or random spawner

The viewer has two traffic sources, chosen at the top of its Spawner tab (switching starts the simulation over):

- **Video demand** (default): every vehicle tracked on video enters where and when it was seen (section 2). This is
  what the twin is measured, fitted and trained on; headless runs, `--trajectories`, the fit and training use only it.
  The tab then shows one thing, the video to play: a tracking file (`data\<scene>-tracks\*.trajectories.json`), typed
  in or chosen with Browse..., then Play (or Enter). The viewer turns it into a demand file in the background
  (`python -m twin.measure.demand` with the street's `<scene>.camera-lanes.json`, written to `runs\demand\`) and
  replays it from the start; a ready `*.demand.json` plays directly, and a video of another street is refused.
  How many vehicles, which types and when all come from the video, so there is nothing else to set.
- **Random spawner**: the earlier system, restored from `ppo__manual` on 27 Nov 2026 (`src/env/spawner.*`,
  `src/viz/spawner_panel.*`). Each spawn point of the street sends vehicles as random (Poisson) arrivals to a random
  reachable exit, with a vehicle type drawn from the type mix. An arrival can bring several vehicles at once
  ("Vehicles per arrival", 1 to N): they wait in a queue at the spawn point and enter side by side across the lane,
  as many as its width allows for their widths plus "Side gap" (0.3 m kept from the lane's edges; one placed off
  the centre line is off the road only when it leaves the paved surface). The tab then shows its numbers: rate,
  spawn speed, vehicles per arrival, side gap and type mix, per spawn point too, each point's status (hover a header to see it on the map), "Spawn now", and save /
  reload to `twin/traffic.json` (the settings the old panel had saved for this street).

```powershell
twin\buildnrun.bat                                 # video demand; switch in the Spawner tab
twin\buildnrun.bat --random-traffic                # start with the random spawner
twin\buildnrun.bat --spawner-file my-traffic.json  # the spawner's settings from another file
```

With no video clips loaded the viewer uses the spawner.

## 2. Trajectories for Unity and measurement

`--trajectories FILE` (with `--headless`) writes every vehicle's path in the vehicle-trajectories
schema that video tracking also exports: `world_position` [x, ground y, z] in Unity metres, heading,
speed, `station_m` along the route, `offset_m` from the lane centre, one sample per step (10 Hz), a
`termination` per vehicle (`exited`, `crashed`, `off_road`, `stuck`, `timed_out`, `end_of_run`) and the
route as lane names. `--feed NAME` sets its `feed` (default: the lane graph's scene). Unity's
`TrajectoryPlayer` plays it, and `twin/measure` reads it like a video (`tracks.load`,
`image.from_simulation_file`).

Demand (`src/env/demand.hpp`, the only traffic there is): `--demand PATH` (a clip, a folder of
`*.demand.json`, or a pattern; repeatable) plays video clips one after another; the default is `demand.json`
(clip 0021 of ngoclam). A demand file (version 2, `python -m twin.measure.demand`) holds every stitched,
smoothed track: positions every 0.2 s, the route it was matched to (lane names) and its free speed. The
simulator plays each one in one of two ways:

- driven: a track that travels (3 m or more) and is on the paved road at least half of the time and at
  least 1 s. It enters where it is first seen on the road, at that time, speed and heading, anywhere on
  the network (`World::spawnAt`), and leaves where it is last seen on the road (its target, anywhere);
  between them the driver model drives it along the lanes (the matched route's, else the shortest path).
  If its spot is taken it tries again every step at where the real vehicle is by then (`World::spawnRoom`
  lowers its entry speed if what is ahead is close and refuses only within 2 m), until its track ends. The
  choice driver takes `v0_seen` x its free speed as desired speed and its side of the lane as preferred
  position. Replayed vehicles are off the road only when they leave the paved surface (real riders use
  the centre line and the opposing half); training keeps its own `env.offRoad` rule.
- scripted: everything else (off the road - sidewalks, parking -, standing, too short to drive) is played
  back as recorded (`World::spawnScripted`). Drivers see it and must avoid it; it never crashes. A driven
  vehicle that drives into one crashes; one that is driven into passes through. A recording appears only
  when no driven vehicle would touch it within 0.8 s.

Clip 0021 (523 tracks): 334 driven, 189 played as recorded (100 mostly off the road, 36 standing, 34 too
short, 19 not moving along a lane). With `fitcore.json`, over three seeds: 322-327 driven vehicles entered
(0.2 s late on average), 10-15 never found room, 9-13 crashed (driven into driven, mostly in the junction),
3 left the paved road; about 15 recordings never had room. Image score against the video 0.150 (section 4;
it was 0.59 when only the arrivals at the route starts were replayed). Video kinds are mapped to the three
types (van -> car, truck -> bus, bicycle -> motorcycle). Simulation time is video time. Write the files with

```powershell
$L = "simulation\Assets\StreamingAssets\Traffic\ngoclam.camera-lanes.json"
.\.venv\Scripts\python.exe -m twin.measure.demand --layout $L --video (ls data\ngoclam-tracks\*.trajectories.json)
twin\build\bin\traffic_ppo.exe --headless --demand data\ngoclam-tracks\<clip>.demand.json --trajectories sim.trajectories.json
.\.venv\Scripts\python.exe -m twin.measure.image_score --layout $L --video data\ngoclam-tracks\<clip>.trajectories.json --simulation sim.trajectories.json
```

The viewer shows a Demand panel (clip, driven / recorded counts, how late vehicles got in) and draws
recordings faded with a light outline; R restarts the clips. `--record` records every clip unless
`--record-seconds` is given. `python -m twin.measure.topdown_video` draws a video's tracks (or, with
`--show simulation`, a simulation's vehicles) on the same road and framing, on the CPU. Not yet: signal plans.

The score now includes every track on the video side (`image.from_video`, not only tracks on a drawn
route) and every vehicle on the simulation side. About a third of them are recordings, the same on both
sides, and driven vehicles start where they were seen, so the score is less sensitive to the drivers'
parameters than it was.

Fitting (`python -m twin.calibrate.search`, the C++ successor of the archived Python search in section 5):
CMA-ES over the choice driver's parameters. Each candidate is a parameter file (the starting file, default
`fitcore.json`, with the searched values replaced) that `traffic_ppo --params` loads; each clip's demand
is replayed per seed, projected and scored as in section 4, plus 0.5 x (crashed + off-road) / driven
vehicles entered and 1.0 x the share of driven vehicles that never got in. Seeds rotate per generation; the last
generations' best candidates, the mean and the start are re-scored on separate seeds and the best kept.
Runs go to `--workers` processes at below-normal priority. It writes `fitted.params.json` and `report.json`.
The control panel (section 2b) runs it with clips picked by mouse; by hand:

```powershell
.\.venv\Scripts\python.exe -u -m twin.calibrate.search --layout $L `
    --video (ls data\ngoclam-tracks\ngoclam-20261117-seg-000[1-8]-*.trajectories.json) `
    --holdout (ls data\ngoclam-tracks\ngoclam-20261117-seg-002[1-8]-*.trajectories.json) --out runs\fits\my-fit
twin\build\bin\traffic_ppo.exe --demand runs\fits\my-fit\work\clips\<clip>.demand.json --params runs\fits\my-fit\fitted.params.json
```

On 26 Nov 2026 (every video vehicle in the simulation, the clips above, 25 x 12, 8 workers, 15 min) the fit
improved the held-out objective from 0.282 to 0.192 and the fit clips' score from 0.180 to 0.166, with `T`
near its lower bound (0.18 s) and crashes up from 2.8% to 4.3%. That run was lost with `runs/` (section 2b).

## 2b. Control panel (`ui/`)

`ui.bat` (or `.venv\Scripts\python.exe -m ui.server`) opens a page at http://127.0.0.1:8765 for the whole
loop: (1) track a camera's clips, all or chosen ones; (2) pick fit and held-out clips by clicking and start
a fit (or a one-minute quick test); (3) follow it live and read the result (scores before / after, each
parameter in its range, flagged at a limit), then keep it; (4) compare parameter files and make one the
default. Jobs are separate processes at below-normal priority with logs in `runs/jobs/`; they keep running
when the page or the server is closed, and Stop ends them (tracking keeps finished clips and resumes). It
needs only the standard library. A scene can be fitted only if it has a `<scene>.lane-graph.json`.

Where files go (on 26 Nov 2026 `runs/` was deleted by accident and could not be recovered from the SSD,
including all Ngọc Lâm tracks; hence this split):

| Path | What | Keep? |
| --- | --- | --- |
| `data/<scene>-YYYYMMDD/seg-*.mp4` | camera clips | yes (not in git: too big) |
| `data/<scene>-tracks/` | tracks, one `.trajectories.json` per clip (hours of GPU to remake) | yes (not in git) |
| `twin/params/<name>.params.json` | fits you kept, with `.report.json` and an optional note | yes, in git |
| `twin/params/<name>.policy.bin` | neural drivers you kept (section 2c), with `.policy-report.json` | yes, in git |
| `twin/fitcore.json` | the default parameters | yes, in git |
| `runs/fits/<name>/`, `runs/jobs/` | fit runs and job logs | scratch |
| `runs/clone/` | video-cloning runs and their clips' demand files | scratch |
| `media/` | images and videos | yes (videos not in git) |

## 2c. Neural drivers cloned from video (`traffic_ppo --video-clone`)

The choice model has 13 parameters to fit; a neural driver has about 10,000 weights, too many for CMA-ES. It is
fitted to video by behaviour cloning instead, with the video as the teacher (`src/ppo/video_clone.*`):

1. Each training clip is replayed as `--headless` replays it. Every driven vehicle is steered by a tracking
   controller that follows that vehicle's own video track: pure pursuit on the track for steering, and for
   speed the track's speed at the present clip time plus a catch-up term bounded to ±3 m (a vehicle that fell
   behind is not told to race). Each step stores the network's observation and the teacher's command.
2. The actors (158-64-64-2 per vehicle type, as for PPO) learn those commands (`cloneActor`, shared with
   `--pretrain`). Buses have too few tracks (8); they get a copy of the motorcycle network.
3. DAgger rounds: the clone drives (the teacher on a share of the steps) and the teacher labels every step
   with the command that brings the vehicle back onto its track. Without this the clone drifts: plain
   cloning failed on 43% of held-out vehicles, after 6 rounds 12%.
4. After each round the clone alone drives the held-out clips; `policy.bin` is the round with the lowest
   mean distance to the real vehicle [m] + 10 × the share that crashed at fault, left the road or timed out.

The result is an ordinary policy: `--driver neural --nn-load FILE`, `--run OUT` (viewer), or the `init` of a
PPO training. `twin/clone.json` documents the options. About 6 minutes on one core for 33 clips.

```powershell
$L = "simulation\Assets\StreamingAssets\Traffic\ngoclam.camera-lanes.json"
.\.venv\Scripts\python.exe -m twin.calibrate.compare prepare --layout $L --video (ls data\ngoclam-tracks\*.trajectories.json) --out runs\clone\clips
twin\build\bin\traffic_ppo.exe --video-clone twin\clone.json           # -> runs\clone\ngoclam\policy.bin
.\.venv\Scripts\python.exe -m twin.calibrate.compare score --layout $L `
    --video (ls data\ngoclam-tracks\ngoclam-20261117-seg-002[1-8]-*.trajectories.json) `
    --config choice=params:twin\fitcore.json clone=policy:twin\params\ngoclam-video-clone.policy.bin --out runs\clone\score.json
.\.venv\Scripts\python.exe -m twin.measure.compare_video --layout $L `
    --video data\ngoclam-tracks\ngoclam-20261117-seg-0021-144800.trajectories.json --camera data\ngoclam-20261117\seg-0021-144800.mp4 `
    --b "neural network cloned from video=policy:twin\params\ngoclam-video-clone.policy.bin" `
    --out media\ngoclam-fit\all-vehicles\real-vs-neural-seg0021.mp4
```

`compare score` scores any driver as `twin.calibrate.search` scores a candidate (`params:FILE` = choice
driver, `policy:FILE` = neural driver); `compare_video` writes the 2 × 2 real-vs-simulation grid.

Results (27 Nov 2026, Ngọc Lâm; trained on the 33 clips outside 0021-0028, scored on 0021-0028, 3 seeds; kept as
`twin/params/ngoclam-video-clone.policy.bin`):

| Driver | Objective | Score | Crash + off-road | Motion | Occupancy map | Occupancy time | Spacing | Crossings | Headways |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| choice model, `fitcore.json` | 0.281 | 0.225 | 4.2% | 0.262 | 0.166 | 0.243 | 0.167 | 0.222 | 0.347 |
| neural, cloned from video | **0.247** | **0.155** | 15.1% | 0.209 | 0.080 | 0.152 | 0.064 | 0.222 | 0.319 |

- The clone is closer to the video on every part of the score and has the better objective despite its crashes.
- It crashes about 3.5 times as often. Part of that cannot be copied away: the teacher itself, following the real
  tracks to 0.25 m, fails on 16% of vehicles, because real riders pass closer than the simulator's collision
  boxes allow and tracks jitter. A crashed vehicle is removed at once, which may flatter spacing and occupancy a little.
- Not compared with a fitted choice model: the 26 Nov fit (held-out objective 0.192, section 2) was lost.
- Next: PPO from this policy (`"init"`) with the crash penalty, to cut crashes while staying close to the video.

## 2d. TwoLaneSim networks and street (`--driver twolane`)

The sister Unity project `TwoLaneSim` drives cars and motorcycles with two behaviour-cloned networks (13 inputs ->
96 -> 96 -> 8 driving modes + acceleration and steering), copied to `twin/models/twolane/*.onnx`.
`extract_weights.py` there reads them without the onnx package and writes `*.json`, checked to reproduce the ONNX
graph (to 2e-5); `--driver twolane` runs them (`src/control/twolane_controller.*`, which lists every input and rule).
The 13 inputs are measured from our perception as their `AIFVehicleAgent` defines them (pedestrians are always 0:
there are none). Around the network it applies their agent's rules: target speed 15 m/s x a per-driver hurry
factor, the front "rays" (anything in front of the body; oncoming vehicles only while overtaking or once they are
0.25 m on this side of the centre line), emergency brake, car following within 16 m, setting off on an open road,
lane changes to a free same-direction lane, overtaking on the opposite side and coming back, and their safe band
(0.6 m from the centre line unless overtaking). Buses use the car network.

Their street: `make_scene.py` writes `twolane.street.json` (500 m straight, four 4 m lanes at x = -6, -2, +2, +6, two
each way, no median) and `twolane.demand.json`, their `TrafficSpawner` layout as a demand file (per lane 2 cars and
7 motorcycles 20-50 m in and 18-36 / 6-14 m apart, each entering again at the start every lap, as TwoLaneSim
teleports them back), since the simulator only plays traffic from files.

```powershell
.\.venv\Scripts\python.exe twin\models\twolane\make_scene.py            # street + demand (300 s)
twin\buildnrun.bat models\twolane\twolane.street.json --demand models\twolane\twolane.demand.json --driver twolane
twin\buildnrun.bat --driver twolane                                         # on Ngoc Lam, clip 0021
```

Results (27 Nov 2026, seed 1, headless). Their street, 300 s: 288 vehicles, 285 reached the end, 1 crashed, 1 left
the road; 71 changed lane and 85 overtook on the opposite side; mean speed 13.9 m/s. Ngoc Lam clip 0021: 312 driven,
56 crashed, 3 off the road (choice model: 322, 10, 3): trained on a straight road, the networks and rules see only
what is in front of them and do not handle crossing traffic in a junction.

### Lane borders (World)

Lanes that lie side by side and share a border (`RoadNetwork` `LaneNeighbor`: parallel within 20 deg, edges within
0.5 m) are found when the street loads. A driven vehicle whose centre crosses its lane's border into such a lane is
still on the road. If that lane runs the same way the vehicle changes onto it (`World::changeLane`: its route is
planned again from there, to its target or to the lane beside the target); if it runs the other way it keeps its
lane (overtaking on the opposite side). Before, a vehicle belonged only to its route lanes and crossing a border
was leaving the road (unless replayed from video, which may use any paved surface but kept its original lane).
`Perception::laneLeft / laneRight` describe the lanes beside the vehicle: direction, where their centre is, and the
nearest vehicle on each ahead and behind. `World::setLaneChanges(false)` restores the old rule. On Ngoc Lam nothing
changes (no lanes there run side by side the same way; the scores of section 2c are the same to 4 decimals).

## 3. Measurement (`twin/measure/`)

Same code for video and simulation.

- `tracks.py`: loads `*.trajectories.json` (metres on the road via `world_position`), drops boxes cut by
  the frame edge, Kalman/RTS-smooths each track, stitches broken tracks, and matches tracks to routes.
- `tracking_error.py`: position noise (by distance from the camera), standstill wobble, fragmentation,
  share of tracks off the drawn layout. Every later number inherits these errors.
- `demand.py`: the video's arrivals (time, kind, route, entry offset and speed) for replay.
- `speeds.py`: a figure of each vehicle's average speed in the video, per kind.
- `image.py`, `image_score.py`: the comparison in the camera image (section 4).

```powershell
$L = "simulation\Assets\StreamingAssets\Traffic\buoi-hht.camera-lanes.json"
.\.venv\Scripts\python.exe -m twin.measure.tracking_error --layout $L --video runs\buoi-hht\*.trajectories.json
.\.venv\Scripts\python.exe -m unittest discover -s twin/tests -t . -p "test_*.py"
```

## 4. Image-space score (`twin/measure/image.py`, `image_score.py`)

Video and simulation are compared as boxes in the camera image. Video: the tracker's boxes of tracks
that follow a drawn route. Simulation: each vehicle's box projected through the layout's camera
(`camera.world_to_clip`, the matrix Unity renders with). The search, the sensitivity analysis and the
reported results (section 5b) all use this projection.

A vehicle's position is the bottom centre of its box. Image distances are divided by a fixed map of the picture's scale (pixels per metre of road at each
point, from the camera), which removes perspective the same way on both sides; vehicles where the road
is under 2.5 px/m are left out. Nothing follows a vehicle for more than 0.6 s.

| Part | Compares | Weight |
| --- | --- | --- |
| `occupancy_map` | where vehicles are over the clip (16 px cells, blurred) | 1 |
| `occupancy_time` | how many are in each of 6 x 4 zones in each 10 s | 1 |
| `motion` | image velocity over 0.6 s / scale, per zone and group (two-wheelers, larger) | 1 |
| `spacing` | distance to the nearest other vehicle / scale, per group | 1 |
| `crossings` | cumulative crossings of one counting line per drawn lane | 0.5 |
| `headways` | time between successive crossings of each line | 0.5 |

Each part is 0 (the same) to 1; the total is their weighted mean. Scoring one clip takes about 0.1 s.

Crossings and headways count half because the tracker holds a vehicle across a line less reliably than
it detects it.

Why the simulation is not passed through the detector. Rendering a simulation in Unity and tracking the
render with RF-DETR + TrackTrack, as the video is, would put the detector's errors (missed and merged
vehicles, box jitter, broken tracks) on both sides. It takes about 6 minutes per 3-minute clip on one
GPU (GTX 1650: render 1, detection 5), so a search of hundreds of candidates is out of reach and even
the final evaluation (5 configurations x 12 clips x 3 seeds) would take about 17 hours, against about
3 minutes by projection. That path was tried and removed (17 Nov 2026; the code is in git before that
date: `twin/calibrate/evaluate.py`, `feed/emulate_camera.py`, `TrajectoryVideoRenderer -jobs`).

What projection costs, from the one check that was made: the constant-speed run of segment 0010, rendered
and tracked, scored 0.20 against its own projection (motion 0.11, occupancy 0.19-0.20, spacing 0.21,
crossings 0.27, headways 0.30), 0.26 with the real camera's irregular frame holds; the detector found
74-85% of the projected vehicles in every distance band. So the detector alone accounts for a distance of
the same size as the differences between models, every score has that floor, and the parts the detector
changes most (spacing: it merges overlapping vehicles) favour models that keep vehicles apart. Comparisons
between configurations share the floor; absolute scores do not mean "how far the behaviour is off".

## 5. Fitting the Python models (archived)

Sections 5 and 5b are results of the Python simulator, which is no longer in the tree. Their commands run
from a checkout of the tag `archive/python-twin-20261123` (e.g. `git worktree add ..\twin-python
archive/python-twin-20261123`).

### Method (`python -m twin.calibrate.search`)

CMA-ES (`cmaes`) over a model's parameters in their 0..1 scales (`--model`, section 2c; the choice model by default). Each candidate replays every
clip's arrivals; the objective is the mean image score plus 0.5 x the share of vehicles that touched
another. Clips run in parallel. Within a generation every candidate runs the same seeds (`--seeds`, two
by default), so candidates differ only by their parameters; the next generation adds 1000 to them, so the
search cannot settle on parameters that only suit one draw of the drivers (`--fixed-seeds` keeps them).
The answer is chosen among the best candidate of each of the last six generations and the final
distribution mean, re-scored on `--select-seeds` (21 22), which neither the search nor the reported
check uses. `--sampled-speeds` (also on the evaluation) ignores the speeds vehicles were seen at.

```powershell
.\.venv\Scripts\python.exe -m twin.calibrate.search --layout $L `
    --video (ls runs\buoi-hht\buoi-hht-20261106-*.trajectories.json) `
    --holdout (ls runs\buoi-hht\buoi-hht-20261108-*.trajectories.json) `
    --names v0 T clat vlat w_pos w_risk --generations 25 --popsize 12 --out runs\twin\fit2
```

`--truth FILE` runs the recovery test (the "video" is a simulation under known parameters), `--names`
limits the search to some parameters. It writes `fitted.params.json` and `report.json`.

### Results (15 Nov 2026, Bưởi, 12 clips of 3 minutes)

Score = image distance, objective = score + penalties; lower is closer. Two seeds per clip.

| | Fit clips (six, 6 Nov) | Held-out clips (six, 8 Nov) |
| --- | --- | --- |
| constant speed | score 0.333, objective 0.986 (1.3 touching pairs per vehicle) | 0.315, 0.887 |
| choice model, defaults | 0.247, 0.296 | 0.255, 0.312 |
| choice model, fitted (`runs/twin/fit2`) | 0.232, 0.282 | 0.250, 0.308 |

Fitted: `v0` 8.2 m/s, `T` 1.9 s, `clat` 0.68 m, `vlat` 0.59 m/s, `w_pos` 0.02, `w_risk` 2.4 (from 8.0, 0.8,
0.3, 0.8, 0.05, 3.0). What these numbers do and do not show:

- The model's structure does the work, not the fitting. Moving from constant speed to the choice model
  with default parameters takes the score from 0.33 to 0.25 and removes nine tenths of the contacts.
  Fitting six parameters adds 0.015 on the clips it saw and 0.005 on the ones it did not.
- Noise floor: two runs with the same parameters and different seeds score 0.07-0.10 against each other
  on one clip. A difference smaller than that on a single clip means nothing.
- Recovery test (`runs/twin/recovery`, run before the keep-clear cost was added): fitting to a simulation under known parameters brought the
  score from 0.24 to 0.08, the noise floor, and found `v0`, `T`, `clat`, `vlat`, `w_pos`, `w_risk` to
  within 10% of their ranges. `v0_spread`, `a`, `b`, `s0`, `tau`, `T_imp` were not found (17-40% off):
  this scene does not show them, so they stay at their defaults.
- One-at-a-time scan over all 12 clips (`runs/twin/scan.log`): real video pins down only `v0` (best
  between 6.5 and 8 m/s; 0.06-0.07 worse at 5 and at 11.5). Every other parameter is flat to within 0.01
  except at extremes (`clat` 0.1 m, `vlat` 0.4 m/s, `w_pos` 0.5). The fitted `T` and `clat` are therefore
  not measurements.
- A first fit on three clips (`runs/twin/fit`) made the held-out clips worse (0.343 to 0.450): it had
  pushed `T` and `clat` to their bounds, which gridlocked one held-out clip. Fit on more clips than
  seems necessary.
- Through the real detector the gain is not confirmed. Segment 0010 simulated with the fitted
  parameters, rendered in Unity, given the camera's frame holds and tracked by RF-DETR scores 0.31
  against the video; the constant-speed run through the same path scores 0.28. By projection the same
  two score 0.26 and 0.33. The difference between the paths: the detector does not see vehicles that
  overlap, which is most of what the choice model fixes (spacing 0.32 by projection, 0.10 through the
  detector, for constant speed). One clip, and both differences are inside the noise floor.

### Priority model (15 Nov 2026, `runs/twin/priority`)

`--model priority`, 25 parameters, 80 generations of 20, same clips, score and seeds as above.

| | Fit clips (six, 6 Nov) | Held-out clips (six, 8 Nov) |
| --- | --- | --- |
| start (flat 7 m/s profiles, video's turning shares) | score 0.319, objective 0.445 | 0.297, 0.426 |
| fitted | 0.220, 0.293 | 0.245, 0.331 |
| choice model, fitted (from the table above) | 0.232, 0.282 | 0.250, 0.308 |

- The search works here: the objective falls by a third on the clips it saw and by a fifth on the day it
  did not, and was still falling slowly at generation 80 (0.354 at generation 0, 0.285 at the end).
- No deadlock: the longest any vehicle stood, in 24 checking runs at the fitted values, was 0.0 s. In
  9,600 simulations during the search none jammed after generation 0.
- Where the gain comes from. Line crossings 0.34 to 0.23 and headways 0.36 to 0.25: `turn_1` went to
  +2.2, moving most ambiguous arrivals from the first route to the second, which is the demand fault
  listed under Known limits. Spacing 0.30 to 0.07 and touching pairs per vehicle 0.25 to 0.14: `keep`
  went to 0.08, so drivers do not keep the speed they were first seen at (a vehicle first seen slow no
  longer crawls and gets run into).
- What got worse: motion, 0.28 to 0.32 on the fit clips and 0.30 to 0.39 on the held-out ones. The
  speed profiles ended at values no driver holds (1.9 m/s at the end of route 1 and a third of the way
  along route 3, 12.9 m/s before it): the search used them to put vehicles in the right places at the
  right times, at the cost of their speeds. Do not read the profiles as measured speeds.
- Against the fitted choice model it is level: slightly better by score, slightly worse by objective,
  because it has more contacts (0.14-0.17 touching pairs per vehicle against 0.10-0.12). That is the
  price of never waiting for a junior vehicle.
What holds the score at about 0.25 is not behaviour: the demand's route split (see Known limits), the
detector gap (section 4), and, in the runs above, that the constant-speed baseline was given each
vehicle's own observed speed while the choice model drew desired speeds from one distribution. Giving the
choice model the observed speeds too (`v0_seen`, section 2, 17 Nov) brought its held-out score at default
parameters from 0.262 to 0.243 (motion 0.378 -> 0.273, now below constant speed's 0.283; spacing 0.091 ->
0.115); the fitted parameters of `fit2` were searched with drawn speeds and score 0.249 with observed
ones (`runs/twin/speeds-sampled`, `runs/twin/speeds-observed`). A new fit with observed speeds
(`runs/twin/fit3`: `v0_seen T clat vlat w_pos w_risk`, 25 x 12, two rotating seeds, 48 min) scores 0.229
on the fit clips and 0.237 held out (objective 0.297; longest stop 5.5 s, was 30.5 s at defaults):
spacing improves (0.115 -> 0.070), motion gives some back (0.273 -> 0.307). `v0_seen` 1.19; `T` (2.18 s)
and `clat` (1.02 m) again go far from their defaults along flat directions, so they are not measurements.
Adding `a` to the search (`runs/twin/fit4`, 43 min) gives 0.233 held out, objective 0.283, contacts 0.10
per vehicle, and motion back to 0.283 (constant speed's level); `a` goes to 3.6 m/s2, near its bound of
4, and the longest held-out stop is 26 s.


## 5b. Evaluation of the Python models (archived, `python -m twin.calibrate.evaluate`)

Every reported score. Each configuration (constant speed, a model's defaults, or a fitted parameter file)
replays each clip with each seed and is scored by projection against the video; contacts and jams are
counted in the simulation. Seeds 11-13 are not the search's, so this is a fresh check. About 3 minutes
for 5 configurations x 12 clips x 3 seeds on all cores.

```powershell
.\.venv\Scripts\python.exe -m twin.calibrate.evaluate --layout $L `
    --video (ls runs\buoi-hht\buoi-hht-20261106-*.trajectories.json) --holdout (ls runs\buoi-hht\buoi-hht-20261108-*.trajectories.json) `
    --config constant=constant choice_default=model:choice choice_fitted=runs\twin\fit2\fitted.params.json `
             priority_start=model:priority priority_fitted=runs\twin\priority-sep\fitted.params.json `
    --seeds 11 12 13 --out runs\twin\results
```

Results (17 Nov 2026, `runs/twin/results/report.json`; means over 6 clips x 3 seeds; seed spread = mean
over clips of the standard deviation between seeds):

| | Fit score (6 Nov) | Held-out score (8 Nov) | Held-out contacts per vehicle | Seed spread |
| --- | --- | --- | --- | --- |
| constant speed | 0.333 | 0.315 | 1.14 | 0 (deterministic) |
| choice model, defaults | 0.248 | 0.262 | 0.12 | 0.017 |
| choice model, fitted (`fit2`) | 0.233 | 0.260 | 0.12 | 0.019 |
| priority model, start | 0.323 | 0.303 | 0.16 | 0.006 |
| priority model, fitted (`priority-sep`) | 0.252 | 0.271 | 0.08 | 0.004 |

They differ slightly from the searches' own end-of-run checks (section 5; e.g. choice defaults held out
0.255 there, 0.262 here, same seeds) because the code changed after those searches ran on 15 Nov; these are
the current code's numbers. Fitting the choice model gains 0.015 on the fit clips but only 0.002 on the
held-out ones, well inside the seed spread; fitting the priority model gains 0.07 and 0.03.

## 6. Play back in Unity

Write `simulation/Assets/StreamingAssets/Traffic/simulation.trajectories.json` with the C++ simulator
(section 2), open the scene and enter Play mode; its `TrajectoryPlayer` plays that file. It also plays
video trajectory files.

## Known limits

- The Bưởi layout does not cover every path vehicles use: about 40% of stitched tracks drive off the
  drawn roads or against their direction (contraflow). Widen or add lanes in the Lane Editor; such tracks
  are left out of demand and metrics until then.
- Signal states are not read from video, and the C++ simulator has no signals.
- Demand sends too many vehicles down the first route of the main entry: in segment 0010, 111 of that
  entry's 172 arrivals, where the video's counting lines show about half. Tracks that end before the
  routes split are given a route by the shares of longer tracks, which are skewed. No behaviour
  parameter can make up for this, so it sets a floor under the score.
