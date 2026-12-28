# How RAUM works

RAUM builds a Gaussian map while a simulated vehicle moves through an indoor scene.
[ActiveBench](https://github.com/StevenKuang/ActiveBench) keeps the world and the sensors
running during planning. The two loops below let the vehicle keep making short moves
while the next goal is still being computed. [INSTALL.md](INSTALL.md) walks through a flight.

<p align="center"><img src="assets/raum_pipeline.jpg" width="100%" alt="RAUM: think and act loops"></p>

## Inputs

| Input | Rate | Details |
| --- | --- | --- |
| RGB images | 10 Hz | 640 × 480 pixels |
| IMU | 100 Hz | gyroscope and accelerometer |
| Calibration | once | camera intrinsics, camera–IMU transform, IMU noise densities and random walks |

RAUM uses no ground-truth pose, depth, segmentation or scene bounds. Its sensor intake refuses any packet that
carries a pose, a depth image or another field outside this declaration. RAUM also judges its progress from its own
pose estimates; it never reads the reasons the platform gives for a refused or stopped command.

Two planning assumptions are declared to ActiveBench. The first route may leave from the camera's current cell
before that cell has been observed as free (`current_start_prior`). Planning stays inside a fixed box of
40 × 40 × 8 m in RAUM's own estimated frame (`planning_volume_m`).

## Two loops

| Loop | Think | Act |
| --- | --- | --- |
| Period | about every 5 s | every 0.5 s |
| Steps | visual-inertial SLAM → Gaussian map → view planning | monocular depth → evidence grid → route to the goal |
| Result | a ranked list of goal views | a timed camera trajectory for the next seconds |

Act can work from the most recent goals while Think updates the map. A new
camera frame can change the route before the next goal is ready. The pose
used by Act still depends on the last visual estimate and the IMU samples
that arrived since then.

### Think updates the map and ranks views

1. **Visual-inertial SLAM.** The native estimator (`native/`) runs dense bundle adjustment over learned
   correspondences (the DROID-SLAM network) together with pre-integrated IMU factors. MoGe-2 monocular depth is a
   prior for new keyframes. A per-pixel uncertainty from DINOv2-FiT3D features (as in DROID-W) becomes a static
   weight that reduces the influence of pixels that disagree across views.
   The weight measures feature consistency. It cannot tell whether a person
   is moving. A short vertical take-off motion initializes the visual-inertial estimator.
2. **Gaussian map.** The estimator trains a 3D Gaussian Splatting map of its keyframes online, with a few
   optimization steps per keyframe. The static weight also enters the map's loss, so moving content leaves fewer
   traces. Each new state of the estimator (poses, keyframe depths, map) is published as an immutable revision in
   shared memory.
3. **Planning map.** A separate goal process turns the newest revision into a planning map. A cell is occupied when
   it holds opaque Gaussians, and free where keyframe rays passed through it. R3CON (`third_party/r3con/`) adds how
   well each part of the map is already observed (its renderability) and which voxels no frame has observed yet.
4. **Rooms.** Free space, seen on the floor plan, is split into rooms; walls and narrow passages such as doors
   separate them. A room scheduler keeps a focus room: the current room while it still has enough unobserved voxels,
   otherwise the room with the most remaining need per second of travel.
5. **Goal views.** Candidate views are scored with R3CON's utility: the unobserved voxels in view plus the
   renderability deficit of the visible Gaussians. Views in the focus room gain weight; views in finished rooms lose
   weight. The best goals are ranked again by the gain of the goal view and of the views along the way, divided by
   the route's duration.

### Act updates the route

1. **Pose.** Between two estimator states, the newest pose is carried forward with the IMU.
2. **Monocular depth.** A depth process runs MoGe-2 on the newest frames, up to 5 times per second. It scales each
   depth map to metric with the estimator's bundle-adjusted depth and places it with an IMU odometry chain.
3. **Evidence grid.** A 0.1 m grid stores, per cell, the newest time a depth ray passed through it and the newest
   time a ray ended in it. A cell is occupied while its newest hit is newer than its newest free evidence. A person
   or object that moves away leaves hits that the next ray through that spot clears. A wall keeps collecting hits.
   Keyframe depth refills the grid at every planning-map rebuild, and the monocular depth adds frames as they arrive.
4. **Route.** At each decision, RAUM checks the ranked goals in order, up to 12, and takes the first with a feasible
   route. A route is a shortest path on the planning grid; one Dijkstra search serves all goals. The route is
   feasible when the drone's body (its radius plus a margin), swept along the timed route, meets no occupied cell of
   the evidence grid. The camera's heading along the route balances looking where the drone goes against views of
   unobserved space.
5. **Motion.** Motion is continuous: each command covers the next 6 s, and the next decision takes over before it
   ends. Turns are limited to 30°/s, so the estimator keeps up. While a route runs, every decision checks it against
   the evidence grid; a blocked route is replaced, toward the same goal or a nearby one if possible. Without any
   feasible goal, RAUM turns in place toward a level view.

At the end of a flight, the estimator exports its online Gaussian map with the estimated keyframe poses, and
ActiveBench scores the flight like any other method's. `python -m raum.refinement EPISODE_DIR --out NEW_DIR` can
refine that map afterwards with the poses fixed (4,000 steps by default; it needs gsplat, which the method
environment does not include). Its result is labeled as post-deadline and never replaces the online map.

## Code map

| Path | What it does |
| --- | --- |
| `src/raum/launch.py` | the launcher, `python -m raum`: prepares a flight and starts ActiveBench with the agent `raum` |
| `src/raum/agent.py`, `policy/unified.py` | the factory `build` that ActiveBench calls |
| `src/raum/policy/joint.py` | sensor intake into the estimator, take-off and initialization checks |
| `src/raum/perception/` | the in-process client of the native estimator, current-pose publications, map snapshots |
| `src/raum/policy/goal_process.py` | the goal process: planning map, goal catalogs and route admission |
| `src/raum/planning/gaussian_occupancy.py`, `rooms.py`, `room_planner.py` | occupancy from the Gaussian map, rooms, the room scheduler and R3CON's view utility |
| `src/raum/planning/goal_actions.py`, `grid_paths.py`, `route_rules.py`, `route_headings.py` | goal ranking, route search, the body-sweep rule and camera headings |
| `src/raum/planning/evidence_grid.py`, `evidence_feed.py` | the evidence grid and its two sources of depth |
| `src/raum/reactive/` | the depth process: MoGe-2 stream, metric scale, IMU odometry |
| `src/raum/policy/goal_actions.py`, `rotation_cap.py` | decisions, route execution and monitoring, the turn-rate cap |
| `src/raum/ports/`, `src/raum/integrations/activebench/` | RAUM's value types; the boundary to ActiveBench, viewer decoders and replay |
| `src/activebenchcontrib/raum.py` | the registration with ActiveBench |
| `src/raum/native/` | native records (see [below](#the-native-record)) |
| `native/`, `third_party/r3con/` | the native estimator and the R3CON fork ([below](#the-native-estimator-and-the-r3con-fork)) |

## The native estimator and the R3CON fork

`native/` and `third_party/r3con/` are ordinary directories of this repository, not submodules. Changes to the
estimator and to the planner are made here, and the method does not fall back to sources outside this repository.

| Path | Content |
| --- | --- |
| `native/estimator/` | the estimator in Python: tracking front end and back end, factor graph, IMU, Gaussian mapping, monocular priors |
| `native/src/` | C++ / CUDA kernels: visual-inertial bundle adjustment, correlation and uncertainty |
| `native/native_variants/` | build variants; flights load two of them, `raum_backends_native_profile` and the IMU module `imu_integrator_cpp` |
| `native/native_*.py` | RAUM's worker modules, which connect the estimator to the method |
| `third_party/r3con/` | R3CON's mapping (voxel map, renderability), planning and configuration; its rasterizer build trees are in `third_party/r3con/native/cp312/` |

`configs/raum_native.yaml` inherits a configuration of `native/config/` and sets RAUM's estimator settings. The
recipe names the forks explicitly (`method_options.repo_root`, `native_worker_path`). The estimator is derived from
VIGS-SLAM, with parts from DROID-W and DROID-SLAM; the planner builds on R3CON. [THIRD_PARTY.md](../THIRD_PARTY.md),
`third_party/r3con/SOURCE_MAP.json` and `native/runtime_variants/` record origins, changes and licenses.

### The native record

[Setup](INSTALL.md#install) checks the source inputs, compiled modules and
CUDA targets. It stores one worker record for the installed image. At startup
the guarded worker checks the bound estimator sources and extension files.
The [model catalog](../docker/methods/raum/weights.json) lists the pretrained
weights and ONNX inputs. See [backend checks](BACKENDS.md) for the distinction
between ordinary edits and changes that need a new build.

## Configuration

Copy `configs/raum.yaml` to `configs/my-run.yaml` and pass it with
`--config` as shown in the [installation guide](INSTALL.md#change-the-method).
The launcher selects the episode, interpreters, worker and model paths. These
are some of the method settings you can inspect in the recipe.

| Option | Paper value | Meaning |
| --- | --- | --- |
| `method_options.planning_volume_m` | `[[-20.1, -20.1, -4.1], [19.9, 19.9, 3.9]]` | the planning box in RAUM's own frame (m) |
| `method_options.bootstrap_policy`, `takeoff_fallback` | strokes of 1.0 m and 0.4 m; two smaller profiles | the take-off motion; a smaller profile follows when the platform refuses one, for example under a low ceiling |
| `method_options.rotation_rate_cap_deg_s` | `30` | the fastest turn (°/s) |
| `method_options.admission_candidates` | `12` | ranked goals checked per decision (3 to 16) |
| `method_options.occupancy_resolution_m` | `0.2` | cell size of the planning occupancy (m) |
| `method_options.reactive_stream.max_rate_hz` | `5` | the highest rate of the monocular-depth stream (Hz) |

## How RAUM connects to ActiveBench

[The registration module](../src/activebenchcontrib/raum.py) exposes the
`raum` factory, its record adapters and its checkpoint checks through the
[ActiveBench extension interface](https://github.com/StevenKuang/ActiveBench/blob/main/docs/METHODS.md#add-your-own-method).

The simulator and RAUM run in separate Python processes. RAUM receives
a stream of calibrated sensor packets and answers decision requests with
camera trajectories. The selected [delivery mechanism](INSTALL.md#choose-the-sensor-delivery)
determines how the sensor values cross that boundary.

[Ports](../src/raum/ports) defines the method's own value types. The
[ActiveBench integration](../src/raum/integrations/activebench) converts
them at the boundary. The platform supplies no GT pose, depth or scene
bounds to the RAUM constructor.
