# closed_loop: CARLA / Bench2Drive closed-loop work

Status (2026-12-09): the smoke test ran on 2026-12-04
(`/sc-rwx-vol/cbvlam/closed_loop/smoke/20261204_214801_PST/`). CARLA runs on a
CPU-only node at ~2.2x real time, and the agent completed route 26956 in both
runs (driving score 60; the one penalty is a junction collision, expected
while `junction_yield` is held fixed). The red-light edit held the car at a
green light, but it fired from a crawl at the line. A third run, a phantom
obstacle, tests braking from speed; it has not run yet.

The open-loop nuScenes bottleneck wasn't steerable. The concepts were
descriptive, a 128-dim residual bypassed them, and the head stayed near its
initial weights. This folder restarts in closed loop with:
- decision-level concepts;
- no residual;
- intervention tests run as paired simulations.

## The smoke-test agent
Every tick:

```
CARLA state -> extract.py -> raw measurements -> schema.discretize -> 15 concepts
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
| `interventions.py` | edits and the one-shot override schedule |
| `geometry.py` | route projection (numpy only) |
| `extract.py` | concept measurements from the CARLA API |
| `concept_rule_agent.py` | the Leaderboard agent; per-tick CSV log |
| `run_b2d.py` | Bench2Drive's evaluator, connecting to an already-running server instead of launching one |
| `scripts/smoke_job.sh` | what the cluster job runs |
| `scripts/summarize_smoke.py` | scores, concept coverage, override effect and the paired comparison with the baseline |
| `tests/test_offline.py` | CARLA-free checks (`python closed_loop/tests/test_offline.py`) |

## Running the smoke test
The job is `naut/closed-loop-smoke.yaml`. It is CPU only: CARLA runs with
`-nullrhi` and the agent requests only a speedometer.
- **Route:** Bench2Drive route 26956 (Town05, signalized right turn), run three
  times: baseline, the forced red light, the phantom obstacle. The edited runs
  are compared tick by tick with the baseline (`summarize_smoke.py` reports
  whether they match before the edit).
- **Code:** the pod clones this repo, so push before applying.
- **Outputs** go to `/sc-rwx-vol/cbvlam/closed_loop/smoke/<timestamp>/`:
  - `summary.txt`;
  - per run: `results.json`, `ticks_*.csv` and `record/`;
  - `client.log` and `server.log`.

Pass/fail is about the harness, not driving score:
- each edit fires, the car stops before the edit's point and resumes after;
- the edited run matches the baseline until the edit fires.

Bench2Drive records `min_speed_infractions` but never scores them (penalty type
`unused`); the summary lists them apart from the scored infractions.

If the server doesn't start, check `server.log`. The fallback is the same pod
on the smallest GPU, with `-RenderOffScreen` instead of `-nullrhi`.

## Next stages
1. Reference agent: PDM-Lite on the same harness.
2. Instrument PDM-Lite for concept labels, including the three held fixed here.
3. Ground-truth-concept agent with a learned head (small MLP over speed
   classes). This tests whether the vocabulary is complete and whether edits
   steer.
4. Camera concept predictor.
5. VLA backbone.
