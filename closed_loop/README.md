# closed_loop: CARLA / Bench2Drive closed-loop work

Status (2026-12-09):
- **Smoke test passed** (`/sc-rwx-vol/cbvlam/closed_loop/smoke/20261209_094204_PST/`).
  CARLA runs on a CPU-only node at ~2.2x real time. The concept agent completes
  route 26956 (driving score 60; the one penalty is a junction collision,
  expected while `junction_yield` is held fixed). Runs are deterministic: the
  edited runs match the baseline to 0.000 m until the edit, and the baseline
  repeated a run from five days earlier exactly. Both edits stop the car before
  their point; braking from cruise speed is untested (26956 has no free stretch).
- **Stage 2, PDM-Lite as the reference agent, ran**
  (`/sc-rwx-vol/cbvlam/closed_loop/pdm_lite/20261209_113722_PST/`, 7 routes,
  both agents). PDM-Lite scored DS 100 on all 7, as published. The concept agent
  averaged DS 60.4: it waits behind the parked car (25318), doesn't yield to the
  emergency vehicle (25378), hits cross traffic (26956, 26990), and never moved
  on 27529 because it read the scenario's hidden walkers, parked 100 m under the
  ego, as a VRU at 0 m. `extract.py` now ignores anything off the route's level
  (see below); 27529 needs a rerun to confirm.

The open-loop nuScenes bottleneck wasn't steerable. The concepts were
descriptive, a 128-dim residual bypassed them, and the head stayed near its
initial weights. This folder restarts in closed loop with:
- decision-level concepts;
- no residual;
- intervention tests run as paired simulations.

## The smoke-test agent
Every tick:

```
CARLA state -> perceive.py -> Scene -> extract.py -> raw measurements
-> schema.discretize -> 15 concepts
-> interventions (off unless configured) -> head.speed_head -> target speed
-> BasicAgent's local planner (route following + PID) -> steer, throttle, brake
```

- **The agent is a fully transparent CBM.** Its concepts come from the simulator,
  there is no residual, and a hand-written head reads only concept values.
  BasicAgent's own hazard checks are bypassed, so only the concepts can stop the
  car.
- **Concepts.** `schema.py` holds 15 concepts in four groups (decision,
  geometry, projection, context), encoded into 53 slots:
  - one-hot for categoricals;
  - thermometer for ordinal bins;
  - an explicit n/a slot where a concept can be undefined.

  Twelve are measured with approximate geometry in the smoke test. Three need
  PDM-Lite's decision logic and are held at none or n/a: `lane_change_required`,
  `target_lane_free` and `bypass_required` (plus the `junction_yield` value of
  `binding_constraint`).
- **Measurement.** `extract.py` projects actors and stop points onto the route
  in 2D, and drops anything more than 4 m above or below the route's road
  surface at that point. Without that check, overpasses land on the route, and so
  do the walkers four Bench2Drive scenarios hide 100 m under the ego until their
  trigger fires.
- **Head.** It cruises at the speed-limit class, caps at 20 km/h near
  junctions, and below a binding constraint follows the stopping profile
  `sqrt(2·3·(d − 1))`. Here d is the lower edge of the gap bin, so the speed is
  monotone in the bin and reaches 0 only in the 0–2 m bin.
- **Interventions.** An edit sets a consistent set of values, and a config
  says when it fires (concept values, speed, stop-line distance, route left)
  and for how long. Each fires once.
  - `configs/override_red_light.json` forces red for 10 s on the first
    green-light approach. `red_light` also sets the gap from the stop-line bin.
  - `configs/override_phantom_obstacle.json` places a static obstacle 15 m
    ahead for 10 s, on the first tick at 4 m/s or more with nothing real
    binding within 20 m. Its gap shrinks as the car advances, so it tests
    braking from speed on any route.

## Files
| File | What |
|---|---|
| `schema.py` | concepts, encoding, `discretize`, `encode`, `labels` |
| `head.py` | rule speed head |
| `pdm_label_agent.py` | PDM-Lite, unchanged, logging our concepts next to its decisions every tick (stage 3 labels) |
| `labels.py` | derives the PDM-only concepts and the learned head's targets (speed class, lateral action) from a label log, offline |
| `dataset.py` | a label run -> the learned head's training set: encoded concepts, ego speed, targets, route-level splits, a stop audit (`python -m closed_loop.dataset <run> <out>`) |
| `learned_head.py` | the learned head: linear or MLP over the 53 slots (+ ego speed), speed class + lateral action; save, load, predict |
| `train_head.py` | trains the four variants with route-fold cross-validation and runs concept-edit checks (`python -m closed_loop.train_head <dataset> <out>`) |
| `interventions.py` | edits and the one-shot override schedule |
| `geometry.py` | route projection (numpy only) |
| `scene.py` | the Scene: ego state and history, objects, lights, stop signs, map facts for one tick; its JSONL log (stage 4) |
| `perceive.py` | `TruthPerceiver`: a Scene from CARLA's ground truth, every tick (rung R1) |
| `extract.py` | the 15 concepts' raw measurements from a Scene (`concepts_from_scene`); no CARLA |
| `extract_legacy.py` | the pre-split extractor, frozen; only the M0 label rerun's split check uses it |
| `concept_rule_agent.py` | the Leaderboard agent; per-tick CSV log |
| `run_b2d.py` | Bench2Drive's evaluator, connecting to an already-running server instead of launching one |
| `configs/*.json` | one per run: the agent (`concept`, `pdm_lite` or `pdm_label`) and any intervention |
| `scripts/run_routes.sh` | what the cluster jobs run: routes × runs on the harness |
| `scripts/check_scene_log.py` | after a label run: the live split check, an offline replay of every logged Scene against the CSV, Scene log sizes |
| `scripts/summarize_runs.py` | per route and run: scores, concept coverage, override effect, the paired comparison with the baseline, PDM-Lite's published result |
| `tests/test_offline.py` | CARLA-free checks (`python closed_loop/tests/test_offline.py`) |

## The harness
Bench2Drive as forked in carla_garage (`autonomousvision/carla_garage`, branch
`leaderboard_2`, folder `Bench2Drive/`, pinned in `run_routes.sh`). Against
upstream Bench2Drive (55831bf, which the smoke test used until 2026-12-09) it
adds only:
- the hooks PDM-Lite reads (scenarios register their actors in
  `CarlaDataProvider.active_scenarios`; the agent keeps the dense route);
- `weather.xml` read from `$WORK_DIR`;
- Python 3.9+ fixes (`list(elem)` for `getchildren()`, no `pkg_resources`).

The scoring code is identical. PDM-Lite's published Bench2Drive results
(DS 97.0, success rate 92.3%) come from this fork, and the fork ships them
(`pdm_lite_b2d_traj/`), so the summary can set each route next to them.

## Running
The jobs are CPU only: CARLA runs with `-nullrhi`, the concept agent requests
only a speedometer and PDM-Lite only an IMU. The pod clones this repo, so push
before applying.
- **`naut/closed-loop-smoke.yaml`:** route 26956 (Town05, signalized right
  turn), run three times: baseline, the forced red light, the phantom obstacle.
  The edited runs are compared tick by tick with the baseline.
- **`naut/closed-loop-pdm-lite.yaml`:** both agents on 7 base-town routes that
  PDM-Lite scored 100 on (signalized junction, pedestrian crossing, hard brake,
  parked obstacle, unsignalized left turn, red-light runner, emergency vehicle).
  It checks that PDM-Lite reproduces its published scores here, and shows what
  the concept agent misses with three concepts held fixed.
- **`naut/closed-loop-labels.yaml`:** PDM-Lite with the label log
  (`pdm_label`) on all 44 Bench2Drive routes in the towns the server image has
  (Town01-05, Town10HD). Town06/07/11 need CARLA's AdditionalMaps package and
  Town12/13/15 the large-map downloads; they hold the other 176 routes.
- **Outputs** go to `/sc-rwx-vol/cbvlam/closed_loop/<job>/<timestamp>/`:
  - `summary.txt`, `server_maps.txt` (which towns the server image has);
  - per route and run (`<route>/<run>/`): `results.json`, `record/`, and for
    the concept agent `ticks_*.csv`;
  - `client.log` and `server.log`.

Pass/fail is about the harness, not driving score:
- each edit fires, the car stops before the edit's point and resumes after;
- the edited run matches the baseline until the edit fires.

Bench2Drive records `min_speed_infractions` but never scores them (penalty type
`unused`); the summary lists them apart from the scored infractions.

If the server doesn't start, check `server.log`. The fallback is the same pod
on the smallest GPU, with `-RenderOffScreen` instead of `-nullrhi`.

## Next stages
1. Reference agent: PDM-Lite on the same harness (ran 2026-12-09; reproduces its
   published scores).
2. Instrument PDM-Lite for concept labels, including the three held fixed here
   (ran 2026-12-09 on 44 routes: 27,985 ticks, 42 routes at DS 100;
   PDM-Lite collided on 28087 and 28099). `dataset.py` builds the training
   set from it: 18,592 ticks after dropping the last 5 m of each route and
   from 2 s before a collision; 26 / 9 / 9 routes train / val / test.
   Its stop audit found 953 mid-route red-light stop ticks (routes 26990,
   28035, 28048, 28099) with binding none: the extractor measured to CARLA's
   stop waypoint, PDM-Lite stops up to ~8 m past it nearer the junction, and
   the light was dropped once its stop waypoint was behind the ego. The
   extractor now puts the stop line where Bench2Drive's red-light test does
   (`extract.light_stop_waypoints`). The rerun with it (2026-12-09,
   `labels/20261209_210812_PST`, commit 0846d32): 26,030 ticks, 18,447 kept,
   and stops without a concept reason fell from 1,041 to 86 (stop signs and
   PDM-Lite's forecast-collision brakes, at most 17 ticks on any route).
   The 5 m end trim is still needed: without it 3,561 more stops are
   unexplained, because the routes end before the junction.
3. Ground-truth-concept agent with a learned head. Design (2026-12-09): it
   predicts a target-speed class and a lateral action (keep, change lane
   left/right, shift left/right around an obstacle) from the 53 slots;
   linear and small-MLP heads, each with and without measured ego speed;
   behaviour cloning on PDM-Lite's drives first, DAgger only if closed loop
   drifts. This tests whether the vocabulary is complete and whether edits
   steer. Offline results (2026-12-09, labels `20261209_210812_PST` with the
   speed-limit and bypass fixes below, 5 route folds; pooled over all
   out-of-fold test ticks, fold sd in brackets;
   `outputs/closed_loop/heads/20261209_210812_PST_v2/results.json`):

   | | linear | linear+speed | mlp | mlp+speed |
   |---|---|---|---|---|
   | speed class acc (majority 0.36) | 0.59 (0.07) | 0.60 (0.07) | 0.59 (0.07) | **0.71** (0.08) |
   | speed MAE km/h | 8.5 | 7.9 | 8.6 | 6.7 |
   | stop recall / precision | 0.84 / 0.82 | 0.85 / 0.79 | 0.81 / 0.86 | 0.87 / 0.85 |
   | lateral acc (majority 0.92) | 0.96 | 0.97 | 0.97 | 0.96 |
   | lateral balanced acc | 0.58 | 0.60 | 0.49 | 0.59 |
   | edit: red light at the line -> stop | **0.77** | 0.29 | 0.14 | 0.07 |
   | edit: red turns green -> faster | 0.93 | 0.95 | 0.92 | 0.97 |
   | edit: gap one bin closer -> not faster | 0.65 | 0.70 | 0.75 | 0.84 |
   | edit: limit 50 -> 80 -> faster | 0.93 | 0.90 | 0.95 | 0.86 |
   | edit: bypass, lane blocked -> keep | 0.75 | 0.79 | 0.78 | 0.70 |
   | edit: bypass, free vs blocked -> more left | 1.00 | 1.00 | 1.00 | 1.00 |

   Ego speed buys accuracy and costs steerability. The red-light edit stops
   every head when the ego is already near standstill, but at 5+ m/s the
   MLPs almost never stop. The data has no "red at 0-2 m while moving" ticks
   (PDM-Lite brakes early), so that edit is off-distribution; edit
   augmentation or DAgger would cover it. The linear head, which can't fit
   those interactions, obeys it best.

   Label fixes behind these numbers (2026-12-09):
   - `speed_limit_class` read the ego's `get_speed_limit()`, stuck at
     CARLA's default 30. It now comes from PDM-Lite's per-map files
     (`team_code/speed_limits/<Town>_speed_limits.npy`, 50 / 80 / 100 here,
     120 in Town12/13) with PDM-Lite's 5 m carry-forward
     (`route_speed_limits`, now in `perceive.py`); classes are now 50 / 80 / 100 / 120 and
     the rule head cruises at PDM-Lite's 0.72 x limit. Older logs are
     relabelled from PDM-Lite's logged limit (`labels.derive`).
   - Bypass labels follow how PDM-Lite bypasses: it shifts its route at once
     and, on two-way roads, waits at the shift start until the oncoming lane
     is clear. The lateral target is shift only when committed (route shifted
     at the ego) or moving into a cleared shift; once committed,
     `lane_change_required` is none and `target_lane_free` n/a. With the
     lane not free, keep / shift_left went from 863 / 986 to 1,383 / 224
     (the 224: one-way roads, where PDM-Lite doesn't check).
   Edit checks dropped as not expert behaviour: "free -> shift now" (PDM-Lite
   keeps its lane until ~10 m from the shift) and limit 80 -> 100 (free-road
   targets 51 vs 54 km/h). A Codex adversarial review (2026-12-09) found the
   first results averaged folds instead of ticks and misnamed a lateral
   metric; both fixed.
4. Realistic concept extraction (draft design: [STAGE4_DESIGN.md](STAGE4_DESIGN.md)).
   Concepts computed from what a car could have (sensors, navigation, an SD
   map) instead of sim truth and PDM-Lite internals. Experiment E1 first
   tests whether the small named taxonomy limits the head, against richer
   object-level features, a random-feature control and a ~400-attribute
   bank; then a ladder of perception rungs, from visible truth to learned
   camera and lidar perception.

   M0 (2026-12-10), built and tested offline, not yet run on the cluster:
   extraction now goes CARLA -> `perceive.TruthPerceiver` -> Scene ->
   `extract.concepts_from_scene`. The label agent logs every tick's Scene
   (`scenes_<route>.jsonl`). For the rerun it also computes the concepts
   with the frozen old extractor and records any difference
   (`scene_check_<route>.json`); the CSV keeps the old extractor's values.
   Job: `naut/closed-loop-labels-scenes.yaml`; afterwards run
   `scripts/check_scene_log.py` on the copied run.
5. VLA backbone.
