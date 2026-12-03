# closed_loop: CARLA / Bench2Drive closed-loop work

Status (2026-12-03): the smoke test is written and has passed a server-side dry
run. It has not run yet.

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
- **Interventions.** An edit sets a consistent set of values. For example,
  `red_light` also sets the gap from the stop-line bin.
  `configs/override_red_light.json` forces red for 10 s on the first
  green-light approach.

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
| `scripts/summarize_smoke.py` | scores, concept coverage and override effect for a run directory |
| `tests/test_offline.py` | CARLA-free checks (`python closed_loop/tests/test_offline.py`) |

## Running the smoke test
The job is `naut/closed-loop-smoke.yaml`. It is CPU only: CARLA runs with
`-nullrhi` and the agent requests only a speedometer.
- **Route:** Bench2Drive route 26956 (Town05, signalized right turn), run twice:
  baseline, then the forced red light.
- **Code:** the pod clones this repo, so push before applying.
- **Outputs** go to `/sc-rwx-vol/cbvlam/closed_loop/smoke/<timestamp>/`:
  - `summary.txt`;
  - per run: `results.json`, `ticks_*.csv` and `record/`;
  - `client.log` and `server.log`.

Pass/fail is about infrastructure, not driving score. It answers:
- whether the 0.9.15 server starts with `-nullrhi` on a node with no GPU;
- how long the image pull takes;
- how much CPU and RAM a route uses.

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
