# Stage 4: concepts from sensors (design draft, 2026-12-10)

Status: a draft for discussion. Scene logging is built and run. The offline taxonomy experiment is built (2026-12-10) and its full run finished on 2026-12-11 (`outputs/closed_loop/taxonomy/20261210_154123_PST/runs/full_v1/REPORT.md`). The concept predictor's offline pieces are built (2026-12-11, section 7). The render smoke test ran on 2026-12-11, and the camera label run is built (2026-12-12, SimLingo's front camera; sections 3 and 7) but has not run.
Items marked **(open)** need a decision from Samintha.

Revised 2026-12-10, the same day. The first draft made every concept
"realistic" by computing it from a degraded copy of the truth, one rung at a
time (a perception ladder). This version splits the work into two sides instead:
privileged information is allowed for training and scoring, and only the
car's own sensors are allowed while driving.

## 1. Two sides

| | Privileged side | Deployed side |
|---|---|---|
| When | training and scoring | every tick the car drives |
| May use | CARLA truth, the HD map, PDM-Lite's internals | cameras (perhaps lidar), speedometer and odometry, the navigation route, an SD map **(open)** |
| Produces | concept labels, action targets, test-time scores | predicted concepts → the 53 slots → the head → actions |

```
privileged:  CARLA world --TruthPerceiver--> Scene --taxonomy--> concept labels ----+
             PDM-Lite ---------------------------------------> action targets --+  |
                                                                                |  | train
deployed:    sensors + route + speed --predictor--> predicted concepts --head--> speed class, lateral action
```

A learned **concept predictor** joins the two sides. It reads only what the
deployed side has, and it is trained to output the concepts, with the
privileged side supplying the labels. This is the usual concept-bottleneck
recipe, and driving work calls it learning by cheating (Chen et al., CoRL
2019): a privileged agent or labeller teaches a sensor-only one.

Two questions follow, and the cheaper one comes first.

1. **Is a small, named decision taxonomy enough?** The taxonomy experiment (section 6)
   trains heads on true concept values, so no perception error is involved.
   It compares the 15 concepts against richer object-level features, a
   random-feature control, and a bank of about 400 attributes.
2. **Can each concept be predicted from sensors, and what does driving lose
   when it is?** The concept-predictor experiment (section 7) trains the predictor and drives
   with its outputs.

The literature behind question 1 (notes from 2026-12-10, from the local
CB-LLM clone and papers):
- CB-LLM uses large concept sets (208-476 per dataset) only in its
  classifier. That model has no residual and a sparse head. Its steerable
  generation model uses the 2-14 class labels as concepts, beside a
  768-neuron unsupervised layer. Steering was never tested with a large set.
- Label-free CBM keeps 128-4,505 concepts but allows each class only 25-35
  nonzero weights.
- VLG-CBM shows that random concept sets come close to state-of-the-art
  accuracy unless the number of effective concepts per class (NEC) is small.
  Yan et al. (ICCV 2023) report that large LLM attribute sets perform almost
  like random words.

So high accuracy with a large taxonomy is weak evidence that the concepts
carry the decision. The taxonomy experiment therefore compares accuracy under explicit feature
budgets and adds edit tests.

## 2. The Scene: the privileged side's record

Every concept label is computed from a **Scene**, an object-level description
of one tick:
- the ego state and route geometry;
- objects, each with a role, position and velocity in the route frame, size,
  and lane relation;
- traffic lights and stop signs;
- map facts at the ego;
- the ego history a car keeps from its own odometry: the last 3 s of ego
  position, heading and speed at 5 Hz, whether the ego has already stopped for
  each stop sign ahead, and the distance driven since it left the last
  junction. `stop_sign_pending` and the "exiting" phase of `junction_phase`
  need this history. The object list and the attribute bank get the same derived fields, so no arm has
  history the others lack.

A **taxonomy** is a pure function of a Scene. The 15 concepts, the object
encoding, the attribute bank and the random control are all taxonomies. Logs
store Scenes, so offline experiments and closed-loop runs share code, and a
world edit becomes a Scene edit followed by recomputing every taxonomy.

The Scene stays on the privileged side. The deployed side never builds one,
unless the modular predictor of section 7 is chosen.

**Scene logging (done).** `extract.measure()` went straight from the world to raw
concept values. It is now split into `perceive.TruthPerceiver.perceive()`
(world to Scene) and `extract.concepts_from_scene()` (Scene to raw values).
The route is fixed for a run, so a log stores it once and each Scene stores
the ego's index on it. Three checks guard the split:
- **Offline, random worlds.** `tests/test_offline.py` ran the frozen old
  extractor (`extract_legacy.py`) and the split side by side on 25 random
  stand-in worlds that reach every binding kind and junction phase. Every
  value was identical.
- **Live, every tick of the rerun.** The label agent computed both. The rerun
  (`labels/20261210_154123_PST`, 44 routes) found no difference and no error
  on any tick.
- **Replay.** `scripts/check_scene_log.py` recomputes the concepts from each
  logged Scene and compares them with the CSV. On the rerun (replayed on a
  laptop) every discretized concept matched on all 25,780 ticks of the 44
  routes. 330 ticks differed in the last bits of `lateral_offset_m` (at most
  9e-16 m), because the cluster's numpy and the laptop's round a 2-element dot
  product differently; the check now allows raw floats to differ by 1e-9 and
  counts such ticks. The Scene logs take 276 MB, 10.7 KB per Scene.
  Against the 2026-12-09 run (speed-limit keys left out, since that run
  predates the fix), ticks part from tick 1 on, by about 1e-6 m/s in ego
  speed: CARLA reruns are not bit-identical.

## 3. Three rules

**Rule 1: labels describe what a sensor could see.** A label that says
"pedestrian in the conflict zone" while the pedestrian is hidden behind a
truck trains the predictor to guess. So the predictor learns labels computed
on the **visible Scene**: the Scene with every object, light and sign removed
that no sensor hit. Visibility comes from the rendered sensors of the same
tick:
- semantic lidar, whose points carry the actor id they hit (`object_idx`);
- an instance-segmentation camera, whose pixels carry a 16-bit instance id.
  Whether CARLA 0.9.15's instance id equals the actor id is unchecked (the
  docs that say so are for a newer branch).

**Unknown, not absent (label audit, 2026-12-12).** Computed on the visible
Scene alone, a concept whose evidence is out of view claims its absence: "no
light" while the car waits beside a red one (158 camera ticks, 130 of them on
route 28035, the light last seen a median 16 s earlier), "lane free" with a
car alongside (all 7 of the camera's lane-free flips were a car 2.5-8.4 m
behind or beside the ego). So a visible label that differs from the full
Scene's is unknown: NaN slots for that concept on that tick, and the predictor
skips it there (`predictor_data.unknown_where_hidden`). The camera's
`target_lane_free=True` is always unknown, since the rule checks the passing
lane from 10 m behind the car and the front camera never sees it; the
camera's lane-free labels are therefore only "not free" or n/a. The full
Scene decides which ticks are unknown, which is fine for training labels; it
is never an input. A different visible object standing in for a hidden one is
unknown too, not a valid label for that object: of the camera's 221 unknown
`binding_constraint` ticks, 167 see nothing binding and 54 see a farther
constraint of another kind (mostly a hidden red light), and of 43 unknown
`lead_closing_rate` ticks, 29 see a farther car as the lead. Each label would
name the wrong thing as what binds. The masking is at most 6% of the camera's
ticks for any concept; the predictor's metrics give each concept's scored
count (`n`), so the coverage stays visible. A fold where a concept has no
known labels stops the trainer rather than selecting a head on a loss of 0.

Visibility is per modality, because a camera-only predictor must not be scored
on objects only lidar saw. An object is camera-visible with at least P
instance-segmentation pixels, and lidar-visible with at least N_POINTS semantic-lidar
points **(open thresholds)**. Each predictor learns the labels of its own
inputs: camera-visible labels for a camera-only predictor, lidar-visible for
lidar only, and the union for both. If 0.9.15's instance ids don't match
actor ids, camera visibility falls back to projecting each actor's 3D box into
the image and checking it against a depth camera.

The labels on the full Scene are kept as well, and the number of ticks where
a concept's full and visible labels differ is reported per concept. That
number is how much the car can't know.

**As built (`predictor_data.py`, 2026-12-11).** A Scene with saved frames
carries `visible`: per modality, [actor id, count] pairs (the camera label run
will fill it; nothing does yet). An actor is seen with at least 20 pixels or 3
lidar points (the render smoke test's values, provisional). The predictor sees
a short clip, the tick's frame and the frame 0.5 s earlier, so an actor counts
as visible on a tick if either of those frames shows it. Changed
(2026-12-12, Codex review): an actor counts as visible on a tick only if the
tick's own frame shows it, since an actor seen only 0.5 s earlier brings its
current position and speed, which no frame shows, into the label. The earlier
frame gives motion, not objects. The table stores each
tick's two frames, and the predictor reads exactly those, so a label never
rests on a frame the predictor doesn't get. Lights and stop signs are filtered by the same ids as
actors, but the render smoke test checks only vehicle and pedestrian ids;
whether a traffic light's or stop sign's sensor id equals its Scene id is
unchecked **(open)**. The table build counts, per sensor and kind (objects,
lights, stop signs), the Scene ids a sensor ever saw, and stops if a kind is
in the Scene but never seen on any route, since then its ids can't match. It
lists, without stopping, each route where a kind is present but never seen:
that can be a route whose lights all stay out of view, or ids that match on
some routes and not others. Labels are
named-rules' definitions on the visible Scene, the only ones that can be
recomputed on a changed Scene.

**As built: the camera label run (2026-12-12).** The render smoke test
(2026-12-11, `reports/cluster/2026-12-12.md`) found that semantic-lidar ids are
actor ids (93% of hits; the rest is id 0, not an actor), but the
instance-segmentation camera's ids are not (0%, in both byte orders). So
camera visibility uses the depth fallback (`camera_visibility.py`): a depth
camera sits at the RGB camera's pose, each pixel's depth places the surface it
shows at a point in the world, and the pixel counts for an object if that point
lies inside the object's 3D box. A hidden object gets no pixels, because the
depth there belongs to the nearer surface. The boxes are:
- vehicles, pedestrians and props: the actor's bounding box, grown by 0.1 m,
  without its bottom 0.15 m (the road under it);
- lights: the boxes around the light heads (`TrafficLight.get_light_boxes`),
  only for heads whose lamps face the camera: the camera within 45 degrees of
  the way the lamps point, which is against the lanes the light controls. A
  head seen from its side or back shows no colour;
- stop signs: what the world shows of them. CARLA's OpenDRIVE stop records
  (type 206) say whether a STOP is painted on the road (`Stencil_STOP`; the
  paint has no mesh, so the record is what says it is there). A painted stop
  counts by the road its STOP is on (the stop point's lane, 3 m before and
  after it); a pole sign by its own mesh (`BP_Stop*`, within 4 m of the sign
  actor). A stop's records are those on its own lane
  (`Waypoint.get_landmarks_of_type`, 10 m before to 10 m past the stop point),
  or, where that finds none (6 stops), those within 1.5 m of the sign actor;
  another stop's records are never closer than 3.3 m, so a neighbouring
  approach's paint can't mark it (Codex review, 2026-12-12). Matching by
  distance alone or by OpenDRIVE road failed: a stop's record is often on
  another road and 2-7 m from the sign actor. A stop with neither paint nor a
  mesh has nothing to see: Town05 has two (528, 554), at 58 m in the one frame
  each that faces them, with nothing visible there.

**What the first run showed, and the fix (2026-12-12).** The camera label run
(`labels_camera/20261212_111527_PST`, 43 routes, with route 27529 from the
check run `labels_camera_check/20261212_113030_PST`; frames in
`outputs/closed_loop/camera_check/`) counted lights and stop signs in the
agent. Two rules were wrong:
- a light the car waits beside counted as seen from the side of its housing
  (3,611 pixels at 1.6 m on route 24294) while its lamps were out of view;
  the facing rule above separates that view (59 degrees off the lamps) from the
  approach (9 and 25 degrees);
- stop signs were looked for as sign meshes tagged as traffic signs, and that
  tag holds only speed-limit signs, so none was ever seen. Route 27529's stop
  is a STOP painted on the road with no pole sign, which the painted-area box
  covers exactly. Codex's objection to counting road pixels (rule 1: seeing
  the road isn't seeing the sign) holds for a stop with no paint, so the map's
  stop records decide which stops count by road (CARLA survey,
  `carla_survey/20261212_163217_PST`: painted Town03 22, Town04 10, Town05 23,
  Town10HD 3; pole signs Town05 11, Town10HD 6; Town01/02 none).

Lights and stop signs don't move, so the fix doesn't rerun the GPU job. A
probe of each town (`scripts/probe_static.py`, CARLA without rendering)
records the head boxes, the light's lane direction, each stop's lane and the
meshes near it, and a script (now `frame_visibility.py`) counts their pixels
on every saved frame from its depth image and camera pose. The label agent
now counts only the actors (`naut/closed-loop-camera-static.yaml`).

**SimLingo's rows (2026-12-14).** SimLingo, the predictor's encoder (section
7), cuts the bottom 4.8/16 of the camera image (359 of 512 rows, about 7 m of
road ahead), so what the camera's labels may use is what those rows show.
`frame_visibility.py` recounts every saved frame in them, into
`<route>/pdm_label/frame_visible.json`, which the table build uses in place
of the agent's whole camera record (and stops on a camera route without it):
- lights and stops: their pixels in the rows, from the probe's boxes as above;
- vehicles and pedestrians: the agent's own count minus the pixels their
  box, rebuilt from the Scene log, puts below the rows, where the rebuilt box
  reproduces the agent's count on that frame (it does to the pixel on the
  check run's frames);
- props: the agent's own count, uncut. The log has no bounding-box offset,
  which the agent used, and a mesh prop's box sits off its origin (8 of 25
  seen props on route 24294's check frames don't match), so the bottom strip
  can't be located. The recount's summary gives how many seen props this
  leaves uncut.
The cut mostly removes painted stop markings and low props next to the car.

The ids are the Scene's own by construction (a Scene light is matched to the
probe's by its pole, a stop sign by its stop point), so the id question above
is settled for the camera. The table build's coverage stop stays as a check on
the boxes. The camera run records the camera only (decision 2 below: SimLingo
is camera-only), so its lidar and both labels stay empty. Its GPU averaged
about 19%, under NRP's 40%: two small cameras render too little for a whole
GPU, which a later camera run has to solve.

**Rule 2: a PDM-Lite label is allowed if its evidence is in the sensors.**
Four concepts come from PDM-Lite's internals (section 4). Each also has a
fallback definition computed from the Scene (section 4), and the taxonomy experiment carries both
versions (arms named-PDM and named-rules). Two of the four are at risk:
- `bypass_required` comes from PDM-Lite's scenario list, which may flag a
  bypass before the obstacle is visible;
- `junction_yield` comes from PDM-Lite's collision forecast, which rolls
  other vehicles forward with their steer, throttle and brake, which no
  sensor sees.

PDM-sourced labels can't be recomputed on the visible Scene, so rule 1
doesn't filter them. Accuracy alone isn't enough evidence either: with 44
scripted routes, a predictor could learn which scenario script it is in
rather than what the sensors show. So the concept-predictor experiment keeps a PDM-sourced label only if
both hold:
- **it generalises:** its accuracy on held-out scenario families and towns
  meets a threshold **(open)**;
- **it reads the scene, not the script:** on ticks where the label's evidence
  is invisible (no visible stationary object in the ego lane for
  `bypass_required`; no visible vehicle on a crossing path for
  `junction_yield`), the predictor does no better than the label's base rate
  on those ticks.

Otherwise the fallback definition replaces it, or the concept is dropped.

**As built (2026-12-11): not yet.** The predictor's table keeps named-PDM's
labels, without the route's own lane changes, for this check. Until the check
exists, the predictor isn't trained on them. How to tell that a label's
evidence is invisible is **(open)**. The fallback definitions on the visible
Scene could stand in: no blocking obstacle (`bypass_required`), no forecast
junction conflict (`junction_yield`). The table already has them. But they
are narrower than the wording above. A visible vehicle on a crossing path
that the straight-line forecast misses would count as invisible evidence, and
a predictor that rightly reads it would then look like it reads the script.

**Rule 3: truth reaches the deployed side only as a deliberate intervention.**
At test time the privileged side still runs, but only to:
- score the predictor's concepts and the agent's driving;
- replace a predicted concept with its true value (the standard
  concept-bottleneck test-time intervention);
- apply edits, to slots or to the world.

## 4. Each concept on the two sides

The deployed side gets a concept one of two ways. **Computed**: read
directly from the route, the SD map or the car's own odometry, with no model.
**Learned**: output by the predictor.

| Concept | Label (privileged) | Deployed side |
|---|---|---|
| `speed_limit_class` | PDM-Lite's map files | computed from the SD-map limit (OSM `maxspeed`); sign recognition as a check |
| `junction_phase` | HD-map junction flag, plus history | computed from SD-map junction nodes, GNSS and odometry; learned refinement if that is too coarse |
| `lane_change_required` | route part: the route's commands; bypass side: PDM-Lite's route shift | route part computed from navigation; bypass side learned |
| `dist_to_stop_line` | HD-map stop line, placed as Bench2Drive's red-light test does | learned (stop line, light position); SD-map junction distance as a fallback |
| `lateral_offset_to_route`, `heading_error_to_route` | HD-map lane centre | learned (lane lines) |
| `light_state_ego_lane` | CARLA light state; light-to-lane link from the map | learned |
| `stop_sign_pending` | sign position, plus history | learned sign, combined with odometry |
| `vru_in_conflict_zone` | sim truth | learned |
| `gap_to_binding_object`, `lead_closing_rate`, `time_to_conflict` | sim truth | learned; closing rate and time to conflict need motion, so the predictor sees a short clip |
| `target_lane_free` | sim-truth gaps; PDM-Lite's `path_clear` on two-way roads | learned |
| `bypass_required` | PDM-Lite's scenario list | learned |
| `binding_constraint` | sim truth; `junction_yield` from PDM-Lite's forecast | learned |

**Fallback definitions.** the taxonomy experiment's arm named-rules uses them, and the deployed taxonomy
uses one wherever rule 2 rejects the PDM-sourced label. Each is computed on
the Scene, full or visible:
- `bypass_required`: a stationary object in the ego lane ahead that is not
  queued at a stop line or red light;
- `junction_yield`: a tracked vehicle whose extrapolated path crosses the
  ego's planned path in the junction, with an arrival-time gap under T, while
  the ego has no priority;
- bypass side of `lane_change_required`: the side with free width around the
  obstacle;
- `target_lane_free` on two-way roads: no tracked object, oncoming traffic
  included, in the adjacent lane over a time window.

**As built (`taxonomies.py`, 2026-12-10).** Three refinements came from
looking at where the first versions disagreed with PDM-Lite on the Scene-log rerun:
- `bypass_required`: an obstacle is a prop at least 0.3 m tall (ControlLoss's
  flat road debris is driven over), a cyclist slower than 4 m/s
  (HazardAtSideLane), or a stopped vehicle that is not traffic: not both
  aligned with its lane (within 20 degrees) and centred in it (within
  0.5 m), not inside a junction, and not queued within 20 m before a red
  light or stop line.
- `junction_yield`: straight-line prediction over 4 s; arrival times within
  1.0 s; the ego is assumed to move at 6 m/s or more, so a car waiting at the
  line still yields. A conflict approaching or inside a junction binds even
  when something else is nearer, as `labels.derive` does with PDM-Lite's
  flag. The ego has priority only on a green light without a left turn
  (heading change across the junction). **When the ego must stop for its
  light (red, or a yellow it can still stop for: `extract.light_binds`), the
  light binds, not the yield, in both the rule and `labels.derive` (changed
  2026-12-12).**
  The earlier version let the yield outrank the red, because route 26990
  waits at a red while PDM-Lite flags crossing traffic. On the camera run
  that made the rule say "yield" at a red light on 691 ticks, against
  PDM-Lite's 80, and 691 of the rule's 826 disagreements with PDM-Lite were
  there. With the change, the two disagree on 157 ticks instead of 929. The
  agreement table below predates it, as do stage 3's and the taxonomy
  experiment's labels.
- `target_lane_free`: the passing lane must be free from 10 m behind the ego
  to 10 m past the obstacle, now and over the next 4 s.

The gap and speed constants of `junction_yield` were picked from a small grid
by agreement with PDM-Lite on the same rerun, so named-rules is mildly fitted to named-PDM
there. Agreement on the 18,730 kept ticks (`taxonomy_data.agreement`):

| | PDM-Lite ticks | fallback ticks | precision | recall |
|---|---|---|---|---|
| `bypass_required` | 2,845 | 3,028 | 0.84 | 0.90 |
| `junction_yield` | 705 | 1,480 | 0.40 | 0.85 |

Bypass side: 1,831 ticks agree on left; 48 PDM-only, 250 fallback-only. The
two-way passing lane agrees on 1,115 of 1,294 ticks. A straight-line
forecast can't match PDM-Lite's yield much better, since PDM-Lite rolls other
cars forward with their own steering and throttle.

The route's own lane changes are navigation, not one of the four: every arm
gets them, from the map. Label runs from 2026-12-10 log each route point's
lane (`Route.lanes`), and `taxonomies.route_lane_changes` reads the changes
from it. The Scene-log rerun logged no lanes, and its route has no lane-change
commands (only LANEFOLLOW, LEFT, RIGHT, STRAIGHT). So on that run, only named-PDM,
object list + PDM and object list + PDM internals see the route's lane changes, through their PDM-Lite columns. A
first version took them from PDM-Lite's planner for every arm; the Codex
review found that this is the exact rule `labels.derive` uses for the
`change_left` and `change_right` targets, so it was removed. Those two
targets cover 160 of the 18,730 ticks, on 14 routes. The taxonomy experiment on the Scene-log rerun
therefore can't test route lane changes for the arms without PDM-Lite; a
label rerun that logs `Route.lanes` can.

**Teacher calibration of named-rules.** The three `junction_yield` constants were
picked on the same routes the taxonomy experiment tests on, by eye from agreement with PDM-Lite
(not by head accuracy). `scripts/calibration_check.py` repeats the choice
with a stated criterion (F1 against PDM-Lite over a 36-point grid) on the
training routes of each of the 17 folds: no fold picks the constants in use,
and most pick (go 8 m/s, gap 0.5 s, horizon 3 s), F1 0.65 against 0.55. So
the global choice is not what fold-local calibration would give, and every
gate involving named-rules (the beats-navigation gate, the named-rules vs object-list half of the sufficiency gate, the random-feature control, the attribute-bank gate) is exploratory;
`taxonomy_gates.py` prints this caveat while `RULES_CALIBRATED_ON_TEST_ROUTES` is set.
The named-PDM vs object-list-+-PDM half of the sufficiency gate doesn't involve named-rules. The fix is to calibrate on
Bench2Drive routes outside the taxonomy experiment's 44, for example in the label rerun that adds
`Route.lanes` **(open)**.

## 5. Taxonomy arms (the taxonomy experiment)

All arms are computed from the same logged Scene: every actor within 80 m,
with the HD map. All arms share the same targets and folds.

**Shared inputs.** Every arm, including the random projection, gets the same navigation block
outside its taxonomy:
- the current and next route command;
- the direction of the next lane-change command, and the distance to it;
- the target point in the ego frame.

named-PDM's route part of `lane_change_required` duplicates this block, so it gives
named-PDM no route information the other arms lack. An ablation drops the block from
every arm at once, and the nav-only arm (navigation block only) is the baseline every
taxonomy must beat (the beats-navigation gate).

| Arm | Features | Size | Purpose |
|---|---|---|---|
| nav-only (`nav_only`) | nothing beyond the shared navigation block | 0 | baseline for the beats-navigation gate |
| named-PDM (`named_pdm`) | the 15 concepts, four of them from PDM-Lite | 15 concepts, 53 slots | the small named taxonomy, as labelled today |
| named-rules (`named_rules`) | named-PDM with the four PDM-sourced concepts replaced by their fallback definitions (section 4), so every concept is computed from the Scene | 15, 53 | the same taxonomy with no PDM-Lite access |
| object list (`objects`) | object features: the 16 nearest objects (role, s, d, v_s, v_d, length, width, lane relation, in-junction flag); lights and signs; route curvature at 10, 20 and 40 m; distance to the junction and to the next lane-change command; speed limit; a padding mask | 308 as built | a richer named representation; not a proven ceiling |
| object list + PDM (`objects_pdm`) | object list plus named-PDM's four PDM-sourced concepts | 314 | The object list with the same PDM-Lite access as named-PDM |
| object set | every actor within 80 m; the route polyline to 100 m (20 points); every light and sign with its stop position; 1 s of ego history | variable | the most complete state the logs hold |
| random projection (`random`) | a fixed random projection of the object list with ReLU, down to 53 dimensions; 3 random seeds | 53 scalars | random-feature control |
| attribute bank (`attributes`) | templated attributes from the object list: role (5) × lane relation (5) × distance band (5) × motion (3) = 375, plus 25 light, sign, route and context attributes | 400 | open-vocabulary analogue, the size of CB-LLM's DBpedia set |
| object list + PDM internals (`objects_pdm_internals`), and its object-set version | The object list, or object set, plus PDM-Lite's internal flags: hazard flags, the object that reduced the target speed and its distance, `path_clear`, route shift | 325, variable | how much of the target is explainable at all |

**Matched access.** named-PDM sees four PDM-Lite signals that the object list doesn't, so named-PDM
against the object list alone can't tell whether named-PDM wins by being a good taxonomy or by
seeing the teacher's state. The sufficiency gate therefore compares two matched
pairs: named-PDM against object list + PDM (both with the four PDM signals) and named-rules against the object list
(neither). History is already matched: every arm gets the same derived
history fields (section 2). The first draft's two extra named arms, which split
named-PDM minus named-rules into source and definition effects, are dropped; named-PDM minus named-rules is
reported as one number.

**Heads.** Every fixed-size arm (nav-only, named-PDM, named-rules, object list, object list + PDM, random projection, attribute bank, object list + PDM internals) gets the same heads: linear
(multinomial logistic) and MLP. Each arm gets the same hyperparameter grid
(hidden width, learning rate, weight decay) and the same selection on
validation folds. Each is trained both with and without ego speed and
acceleration as extra inputs. The object set and the object set + PDM internals have a variable number of objects, so
they get a permutation-invariant set encoder (DeepSets). They are reported
beside the gates, never inside them, so a head the other arms lack can't
decide a comparison.

**Budgets.** A concept in named-PDM spans several slots, an attribute-bank attribute spans one, and
a random-projection coordinate is not a concept at all. So no single sparsity number makes the
arms "matched". Sparse linear heads are reported under two named budgets
instead.
- **Group budget k:** the number of named variables each output class may
  read, enforced by group lasso. The groups are:
  - one per named-PDM or named-rules concept (all its slots together);
  - one per attribute;
  - one per object-list field of each object slot (role one-hot as one group);
  - one per remaining object-list scalar, and one per added object list + PDM concept.

  k ∈ {5, 10, 15}. named-PDM and named-rules have 15 groups, so k = 15 is all of them. The
  group-lasso penalty scales each group by the square root of its size (the
  standard normalisation), and every result reports the number of scalar
  slots the selected groups span. One named-PDM concept can span up to 7 slots,
  while an attribute-bank attribute spans one, so equal k is not equal capacity.
- **Scalar budget:** nonzero weights per output class (VLG-CBM's NEC). This is
  the only budget that applies to the random projection, and the one that equalises capacity
  across arms.

Any comparison that decides a gate must hold under both budgets: equal named
variables, and equal nonzero weights.

**As built (`taxonomy_train.py`).** Both budgets use the same recipe. A group-lasso
path, from the penalty that zeroes every group down to 1/1000 of it, orders
each output class's groups by when they enter. The head keeps the first k
groups and is refit on them alone, choosing its weight decay on the validation
fold as the unbudgeted linear head does. Scalar budgets are m ∈ {5, 15, 30}. The
gates use k = 15 and m = 15 **(open)**; the other values are reported. The
navigation block and ego speed sit outside every budget.

## 6. The taxonomy experiment: is the small taxonomy limiting?

**Data.** The Scene-log rerun (`labels/20261210_154123_PST`), which logs the Scene
on every tick. The routes cover 24 scenario types, with 1-4 routes each, in
six towns: Town01-05 and Town10HD. Tick filtering matches stage 3: the 5 m
end trim and the cut 2 s before a collision. Each arm is trained with 3 seeds.
The taxonomy experiment uses the full Scene. Once the concept-predictor experiment's data exist, the beats-navigation gate and the sufficiency gate are repeated on the
camera-visible Scene (rule 1): every arm's features and every label are
recomputed from it, so no arm sees an actor the camera missed (named-PDM's and object list + PDM's
PDM-sourced values can't be filtered, as rule 2 says). A taxonomy goes to the
deployed side only if it passes there too.

**Splits.** Three ways of holding out routes, each a whole route at a time:
- **route folds:** stage 3's five folds, stratified on lateral content. These
  test new routes from familiar scenario scripts.
- **scenario-family folds:** the 24 families in 6 groups of 4, each group held
  out once. These test unseen scenario types.
- **town folds:** leave one of the six towns out.

Every conclusion says which split it comes from. In every split, the fold
after the test fold (cyclically) is the validation set for early stopping and
hyperparameters. The family groups are a seeded random draw **(open)**: a
grouping by kind (all bypass scenarios together) would test harder transfer.

**Metrics.** Pooled out of fold. Arms are compared by paired, route-clustered
bootstrap: resample whole routes 2,000 times, and take each difference
between two arms on the same out-of-fold ticks, after averaging each arm over
its 3 seeds.
- speed: accuracy, within-one-class accuracy, balanced accuracy, MAE in km/h,
  stop recall and precision;
- lateral: balanced accuracy, and non-keep detection;
- each split by situation (binding kind under named-PDM, junction phase, scenario
  family), to show where any gap sits.

**Edit tests.**
- **Slot edits** (named-PDM, named-rules, and the attribute bank through its matching attributes): the
  stage-3 edits.
  - red light at the line;
  - red turns green;
  - gap one band closer;
  - speed limit 50 → 80;
  - bypass with the lane blocked;
  - bypass, lane free vs blocked.
- **World edits** (every arm): edit the Scene, recompute the features, and
  check that the output moves the expected way.
  - put a red light's stop line 1.5 m ahead;
  - move the lead vehicle one gap band closer;
  - insert a stationary obstacle in the ego lane at 15 m;
  - insert a pedestrian on the crossing path;
  - remove the lead vehicle.

  A world edit can't reach named-PDM's PDM-sourced concepts, which aren't computed
  from the Scene. They keep their logged values, and each world-edit result
  says so. named-rules has none, so its world edits reach every concept.
- **Slot-world agreement** (named-rules and the attribute bank): does editing the named concept give the
  same output as the world edit it stands for? Correlated attributes show up
  here. In the attribute bank, a single attribute edited on its own is a combination the world
  never produces. This is the out-of-distribution problem found in the
  nuScenes stage, now measured directly.

**Closed loop,** after the offline gate:
- The best named-PDM, named-rules, object-list and attribute-bank heads drive the concept agent, with features computed
  live from `perceive.TruthPerceiver`.
- Each route-fold head drives that fold's 9 held-out routes.
- Each scenario-family-fold head drives the routes of its held-out families,
  reported separately. This tests unseen scenario types under the head's own
  state distribution, which the offline family folds cannot.
- Report driving score, route completion and infractions.
- Run paired closed-loop world edits on a subset, in the Language2Drive
  style: same route and seed, with and without the edit, both runs scored.

**Decision gates.** These are pre-registered. Every interval is a 90%
two-sided route-clustered bootstrap interval, so each bound is a one-sided 95%
bound. An inconclusive result is never a pass. The next step after one is more
routes (the Scene-log rerun took 40 min for 44 routes on CPU), not a looser rule.

The three accuracy metrics and their margins (first guesses; open decision 6):
- speed-class accuracy, margin m_acc = 3 points;
- speed MAE, margin m_mae = 1 km/h (lower is better);
- lateral balanced accuracy, margin m_lat = 0.03.

For two arms X and Y, the shortfall of Y against X is:
- acc(X) - acc(Y);
- MAE(Y) - MAE(X);
- lat(X) - lat(Y).

"Y is non-inferior to X" means the upper bound of each shortfall is below its
margin. "Y is worse than X" means the lower bound of any shortfall is above
its margin. Anything else is inconclusive.

- **Beats-navigation gate: the taxonomy adds to navigation alone.** A navigation-only arm
  gets just the shared navigation block, with the same heads. nav-only must be worse
  than named-rules by the rule above. Otherwise the route alone explains the targets,
  and the sufficiency gate says nothing about the taxonomy.
- **Sufficiency gate: the named taxonomy non-inferior to object features, at matched
  access.** Two pairs, and both must pass: named-PDM non-inferior to object list + PDM (both see
  the four PDM signals), and named-rules non-inferior to the object list (neither does).
  - Same head family, under both the group and the scalar budget.
  - Must hold on both route folds and scenario-family folds.
  - If a pair fails, the situation breakdown guides new concepts defined on
    the Scene, for at most two rounds.
  - The object set with the set encoder is reported beside this as the best estimate of
    remaining headroom, never as a gate.
  - Passing means "no worse than these richer features", not "sufficient".
- **Random-feature control: named-rules against the random projection, at the same scalar budget** (neither sees PDM-Lite). This one is an equivalence
  test (TOST): each difference must lie within ±margin.
  - If every interval lies inside ±margin, offline accuracy cannot separate
    named from random features, and the case for named concepts rests on the
    edit tests.
  - If the random projection is worse than named-rules, the names add accuracy.
  - Otherwise the random-feature control is inconclusive.
- **Attribute-bank gate: the attribute bank replaces named-rules** (neither sees PDM-Lite). All three must hold:
  - The attribute bank is non-inferior to named-rules under both budgets, with k ≤ 15 for the group
    budget;
  - The attribute bank's world-edit obedience (pass rate over all world edits) has a lower
    bound for the attribute bank minus named-rules above -0.05;
  - The attribute bank's slot-world agreement meets the same rule.
- **named-PDM minus named-rules** is reported with its interval. It is the combined effect
  of the PDM-Lite source and its definitions against the fallback
  definitions; it can't separate the two (a dropped arm did).
- **Object list + PDM internals minus the object list, and the object set + PDM internals minus the object set,** are reported but not gated. They bound what
  the Scene's object features can reach without PDM-Lite's internals.

## 7. The concept-predictor experiment

**Paired data (the camera label run).** A GPU label run: PDM-Lite drives the same 44 routes
with CARLA rendering (`-RenderOffScreen` on a GPU pod, since `-nullrhi`
renders nothing). On each saved tick it logs:
- the Scene, as now;
- the sensor frames: cameras, and lidar if decision 2 keeps it;
- visibility: the actor ids each sensor hit (rule 1).

**As built (2026-12-12, `naut/closed-loop-labels-camera.yaml`).** The camera is
SimLingo's front camera (1024 x 512, 110 degrees, 1.5 m behind the car's centre
and 2 m up, from its `team_code/config_simlingo.py`), so the frames can later
go to SimLingo itself, and visibility is measured with the camera the
predictor reads. A depth camera sits at the same pose. Every 5th tick (4 Hz,
SimLingo's own saving rate) the label agent writes
`<route>/pdm_label/frames/<tick>/` (`simlingo_front.jpg`,
`simlingo_front_depth.png`, `camera.json` with the camera's pose) and fills that
tick's `Scene.visible`. `run_b2d.py` turns rendering on and lets the harness
accept the depth camera, which its sensor check otherwise refuses. A front
camera can't see beside or behind the car, so concepts about those places
(whether the target lane is free) will mostly be "nothing there" in the
visible labels; how many is measured once the run is in. An alternative is Bench2Drive's public dataset, which has camera
frames and per-frame annotations. Whether those annotations can rebuild a
Scene is unchecked, and its expert is not PDM-Lite, so the four PDM-sourced
labels would be missing **(open)**.

**The predictor.** Its inputs are a short clip of camera frames (for
motion) and ego speed and odometry history. The route commands and the SD map
feed only the computed concepts of section 4, never the learned ones, so the
predictor can't recognise a scenario script from its route. Its outputs are
the learned concepts of section 4, in the same encoding as the slots. Two
forms:
- **Direct (proposed first):** a frozen pretrained image encoder, such as
  DINOv2 **(open)**, with a small trained head per concept. Losses follow the
  slot type: cross-entropy for one-hot and categorical concepts, binary
  cross-entropy per thermometer bin, a mask for n/a. This is the simplest form
  and measures each concept's predictability directly.
- **Modular (comparison):** open-vocabulary detection (Grounding DINO, OWLv2
  or SAM 3), tracking, and lane-line perception build an estimated Scene, and
  the same `extract.concepts_from_scene` computes the concepts from it. The
  Scene stays inspectable, and a concept error can be traced to a missed or
  misplaced object.

The two forms differ in where the learned part stops. In the direct form it
runs all the way to the concepts: a learned projection from features to
concept space, the standard concept-bottleneck recipe. In the modular form it
stops at the estimated Scene, and fixed rules derive every concept from there.
The modular form is expected to steer better, for three reasons. Its concepts
stay consistent with each other, because one Scene produces all of them (a
direct predictor can output "red light ahead" with "no light within 50 m").
Edits can be made to the world rather than to slots, and the rules carry
them through to every dependent concept. And it has no side channel: a
learned projection can pack extra, unnamed information into its concept
outputs (concept leakage; Mahinpei et al. 2021, Havasi et al. 2022), which
the head then uses. The direct form is expected to be more accurate where 3D
perception from cameras is weak, avoids the rules' hard thresholds, and costs
far less to build. Both forms share the labels and the head, so the
comparison is on per-concept accuracy, driving score, edit obedience and the
rate of impossible concept combinations. A driving VLA trained in CARLA
could serve as the direct form's encoder: SimLingo, from 2026-12-14 (below;
its license is not checked **(open)**).

**As built: the direct form (2026-12-11; the encoder 2026-12-14).**
- The encoder is SimLingo (RenzKa/simlingo, CVPR 2025: InternVL2-1B
  fine-tuned on PDM-Lite data), which drives Bench2Drive routes in our
  harness from the camera the label runs record (DS mean 74 on the 7 routes
  of `naut/closed-loop-pdm-lite.yaml`, 2026-12-14). `encode_simlingo.py`
  feeds each saved frame through it as its agent would on that tick (the
  cropped image as two 448 tiles, its speed, its two route target points
  rebuilt from the Scene log by `target_points.py`) and caches, per frame,
  the image tokens its language model receives (averaged over the image
  and over a 2 x 4 grid of regions) and the language model's hidden states
  on the prompt's last token, the 20 route queries and the 10 speed queries,
  at layers 6, 12, 18 and 24, with its commentary and predicted waypoints.
  Each cache records what it was made from (SimLingo's commit and
  checkpoint, InternVL2-1B's revision, every frame's name and size, the
  Scene log), and a cache that doesn't match stops the run. It replaced a
  frozen DINOv2 (`encode_frames.py`, never run): SimLingo's features are
  the ones that drive, so a concept read from them is one the driver has.
- The target points follow SimLingo's driving agent but from the car's true
  position. While driving, SimLingo's position comes from noisy GNSS
  through a Kalman filter, random from run to run, so the true position
  (its noise-free value) stands in. SimLingo's training expert
  (`team_code/autopilot.py`) also used the true position, but with a plan
  thinned every 200 m rather than 50, so its points are not these. On the logging run (`simlingo_log_agent.py`,
  RUNS=simlingo_log, 2026-12-14) that estimate was within a few tenths of a
  metre most of the time but up to 3 to 5 m behind the car on about 5% of
  moving ticks, so the true-position points were within 1 m of SimLingo's
  on only 50 to 91% of each route's ticks. `target_points.check`, which the
  encoder's job runs first, tests the rest of the rebuild: from SimLingo's
  own position (recovered from its near point and the true yaw), the
  rebuilt points match SimLingo's within 0.1 m on every tick (they did,
  within 2 mm, on all 7 routes). The
  encoder runs the model in eval mode, so the checkpoint's LoRA dropout
  (0.1), active while SimLingo drives, is off: the features are the ones
  dropout averages over, not one random draw per tick.
- `concept_predictor.py` trains one head per concept, linear or one hidden
  layer, on one named feature set (or none: the odometry-only baseline) of
  the tick's frame and of the frame 0.5 s earlier, and the odometry block
  (ego speed, acceleration, 3 s of speed and heading history). Every feature
  set is scored on the same ticks. Losses follow the slot type as above. Each head keeps the weight
  decay and epoch with its lowest loss on the validation fold. As a second
  head type, VLG-CBM's shared concept layer (Linear to the 53 slots, ReLU,
  Linear 53 to 53) learns every concept at once, with one weight decay and
  epoch chosen by the summed validation loss: the usual concept-bottleneck
  form. It differs from the linear heads in depth and in sharing at once, so
  the two compare architectures; isolating sharing would need per-concept
  hidden layers of matching size **(open)**. Training budget: learning rate 1e-2 and up to 400
  epochs, so early stopping ends training; at the taxonomy experiment's 1e-3
  and 60 epochs, heads on this smaller table stopped far short of what their
  inputs allow (on synthetic data, most on odometry-sized inputs, which would
  have handicapped the odometry-only baseline). That budget was set on
  synthetic data; the kept epoch of every head is recorded (`picked`) to
  check it on the real features.
- It scores every tick out of fold (route, family and town folds, as the
  taxonomy experiment), per concept: accuracy, balanced accuracy, the
  majority share, within one bin for ordinals, split by the distance to the
  concept's referent on the full Scene (the binding object, the stop line,
  the stop sign, the lead, the nearest pedestrian or cyclist in the conflict
  zone, or the obstacle to bypass), against the training labels and against
  the full Scene's. It also reports the share of ticks with impossible
  concept combinations.
- The predictor's labels leave out the route's own lane changes, since
  navigation is not its input: `lane_change_required` is the bypass side
  only, and `target_lane_free` applies only to a bypass. Whether the lane
  the route changes into is free is not learned yet **(open)**.

Checks on the Scene-log rerun, which has no frames:
- The table's full-Scene labels equal named-rules', and its folds and
  targets the taxonomy experiment's, on all 18,730 ticks. Its PDM-Lite
  labels equal named-PDM's except on the 685 ticks where the route's own
  lane change was removed (only `lane_change_required` and
  `target_lane_free` change).
- With the object list standing in for image features, linear heads
  reach 0.96-0.99 accuracy on most concepts when ticks are held out at
  random (neighbouring ticks leak), and far less on held-out routes: the
  heads latch onto route-specific patterns, and validation then prefers so
  much weight decay that sharp thresholds blur (`dist_to_stop_line` swaps
  its 0-2 m and 2-5 m bins). Expect the same with image features; more
  routes is the main remedy (section 8).

A VLM queried at a low rate for rare context (an emergency vehicle, police
directing traffic, a construction zone) is a later extension.

**The head.** Trained on true labels by default (Koh et al. 2020's
"independent" training). The nuScenes stage found that a head trained only on
predicted concepts treats a corrected concept as an out-of-distribution input
(correlation +0.83 between a concept's prediction error and the harm of
correcting it). Two ablations: a head trained on predicted concepts, and a
head trained on true labels with noise matched to the predictor's confusion
matrices.

**Splits.** The same three as the taxonomy experiment: route folds, scenario-family folds and
town folds, whole routes at a time. Rule 2's thresholds use the family and
town folds.

**Measurements.**
1. Per-concept predictor accuracy against its own modality's visible labels, split by
   distance band; and against full-Scene labels, which shows what hiding
   costs.
2. Rule 2's check for the four PDM-sourced concepts.
3. Offline head accuracy with predicted concepts against true ones. The gap is
   the cost of perception.
4. Test-time intervention: replace the k worst-predicted concepts with truth,
   and measure how much accuracy and driving return.
5. Closed loop: the head drives on predicted concepts. Driving score is
   compared with the true-concept agent (the taxonomy experiment's closed loop) and PDM-Lite.
6. Edit obedience in closed loop, with edits applied to the predicted slots.

**Drift.** The predictor and head train on PDM-Lite's drives, but in closed
loop they see the states their own driving produces. Labels are automatic, so
frames from the agent's own drives can be labelled at no cost, in the DAgger
style. This is used only if closed loop drifts.

**Unusual objects.** The scenario families with unusual objects are reported
separately: ConstructionObstacle, Accident, HazardAtSideLane, ParkedObstacle,
VehicleOpensDoor, YieldToEmergencyVehicle and others. The modular form maps
any detector's classes to a few roles (vehicle, VRU, static obstacle,
emergency vehicle, unknown obstacle), and anything in the path that geometry
sees but no class matches becomes an unknown obstacle.

## 8. Threats to validity

- **The 15 concepts were designed by reading PDM-Lite's code.** They suit this
  teacher's decision structure, so the taxonomy experiment favours named-PDM over the expert-agnostic arms
  the object list and the attribute bank. A second teacher with a different structure would test this, such
  as a learned expert or human driving logs (open).
- **The data are small.** There are 44 routes and about 18k usable ticks. The attribute bank
  has about 400 inputs and could overfit; the budgets and the validation
  curves guard against that. The predictor learns from images of only 44
  routes, so more routes is its first remedy too.
- **The intervals may be too wide.** With 44 route clusters, the
  non-inferiority intervals may straddle the margins and leave the sufficiency gate
  inconclusive. More routes is the remedy, so the label job should be ready to
  scale.
- **Some families are thin.** Several scenario families have a single route,
  so a family fold sometimes rests on one route per family.
- **The targets see what the sensors don't.** PDM-Lite reads the truth, so it
  brakes for objects no sensor sees. Visible-Scene labels remove those
  objects from the concepts but not from the targets, which then look
  unexplained. The ticks where a full-Scene binding constraint has no visible
  counterpart are counted.
- **The routes are scripted.** Each scenario family plays out the same way,
  so a predictor can learn the script instead of the scene. Rule 2's checks,
  the family and town folds, and keeping route commands out of the learned
  concepts guard against that.
- **The object list is not proven complete.** No logged representation contains everything
  PDM-Lite uses, which includes forecasts and internal state. Passing the sufficiency gate
  shows that richer realistic features do not help; object list + PDM internals and the object set + PDM internals show how much
  remains out of reach.
- **Offline accuracy is not closed-loop performance.** Every tick comes from
  expert rollouts. The offline gates only decide what goes to closed loop,
  and the claims rest on the closed-loop results.
- **History is thin.** PDM-Lite's decisions carry history, such as stop-sign
  waits and hysteresis. The Scene keeps 3 s of ego history and the derived
  fields every arm gets. Only the object set sees the raw history, and it sits outside
  the gates.
- **Speed classes are discretized targets.** Some confusion at class edges
  can't be removed, which is why within-one-class accuracy is reported.
- **Rendering.** CARLA's rendered images are not real camera images, so the concept-predictor experiment
  measures predictability in simulation only.
- **Towns.** The label routes cover Town01-05 and Town10HD only, so Town12/13
  generalisation is untested. The server image (`carlasim/carla:0.9.15`) has
  only those six towns, which is why every label run uses 44 of Bench2Drive's
  220 routes. More routes need CARLA's additional-maps package in the server,
  new routes in these towns, or Bench2Drive's dataset.

## 9. Build list

**Scene logging (done):**
- `closed_loop/scene.py`, `closed_loop/perceive.py` (`TruthPerceiver`) and
  `extract.concepts_from_scene`, with the checks of section 2.
- `pdm_label_agent.py` logs the Scene every tick, as JSONL beside the CSV.
  The Scene covers every vehicle, pedestrian and prop within 80 m of the ego
  in x and in y, and the lights and stop signs in that range. Each object
  carries:
  - its pose, velocity, yaw rate, acceleration and size;
  - its nearest HD-map lane and whether that lane point is in a junction (the object list's
    lane relation and in-junction flag);
  - for vehicles, steer, throttle and brake, marked SIM ONLY: no car can see
    them, but PDM-Lite's collision forecast uses them.

  PDM-Lite's own ranges fit inside the 80 m box (its `config.py` at the
  pinned commit): 50 m for collision checks, 64 m for lights, and 80 m along
  the route for lead and trailing vehicles.
- The rerun (`naut/closed-loop-labels-scenes.yaml`, 2026-12-10,
  `labels/20261210_154123_PST`, copied to `outputs/closed_loop/labels/`)
  passed the live check and the replay on all 44 routes. `extract_legacy.py`
  and the live check were then deleted (both in git at ed8d1f6); the label
  agent now computes the CSV's concepts from the Scene it logs, and the
  random-world test checks the log round trip instead.

**Taxonomy experiment, offline** (built 2026-12-10; the full grid ran on 2026-12-11):
- Done: the fallback definitions, with their agreement against PDM-Lite
  (section 4); `taxonomies.py` (nav-only, named-PDM, named-rules, object list, object list + PDM, random projection, attribute bank, object list + PDM internals); `taxonomy_data.py`
  (features, targets, route, family and town folds); `taxonomy_train.py` (linear,
  MLP, group- and scalar-budget heads, out-of-fold predictions);
  `taxonomy_gates.py` (paired route bootstrap, the four gates, situation breakdowns);
  `world_edits.py` (world edits, slot edits, slot-world agreement for named-rules
  and the attribute bank on the same ticks, the attribute-bank gate's two edit parts); `tests/test_taxonomy.py`. These live in their own modules,
  not in `train_head.py`, which stays stage 3's trainer.
- The full grid ran on the cluster, one pod per arm
  (`naut/closed-loop-taxonomy.yaml`, 2026-12-11; `REPORT.md` in `runs/full_v1`).
- Not built yet: the set encoder for the object set and the object set + PDM internals.
- The attribute-bank gate's edit parts compare the attribute bank and named-rules on each budgeted head. The two one-sided
  world edits (lead closer: not faster; lead removed: not slower) pass for
  an arm that ignores them, so the attribute bank minus named-rules over the three directional edits
  alone is reported beside the gate. Whether the gate should use only those
  is **open**.
- A Codex adversarial review before any numbers are reported.

**Taxonomy experiment, closed loop:**
- Deploy the learned head in the concept agent, the step stage 3 deferred,
  with live features from `perceive.TruthPerceiver`.
- A route-fold closed-loop job: each fold's head drives its 9 held-out routes,
  with paired world edits on a subset.

**Camera label run, paired sensor data** (can run beside the taxonomy experiment):
- Done (2026-12-11): the GPU smoke run (`naut/closed-loop-render-smoke.yaml`):
  rendering works, the full Bench2Drive-like rig costs about 5x per tick,
  lidar ids are actor ids, instance-camera ids are not.
- Done (2026-12-11): the visibility field (`Scene.visible`) and the
  visible-Scene labels (`predictor_data.py`, section 3).
- Built (2026-12-12), not run: SimLingo's front camera and a depth camera in
  the label agent, depth-based visibility (`camera_visibility.py`), the frame
  layout the encoder reads, camera-only records in the table build,
  a 4-route check job and the 44-route GPU label job
  (`naut/closed-loop-labels-camera-check.yaml`, `naut/closed-loop-labels-camera.yaml`).
  Two Codex passes (2026-12-12) found:
  - stop signs counted from the road around the stop line (fixed: the sign's
    own mesh, matched by name, one per sign);
  - GPU use unmeasured (the check job measures it);
  - visibility from the clip's earlier frame put state no frame shows into the
    labels (fixed: the tick's own frame only);
  - the encoder's revision was a branch name (fixed: pinned to a commit).

**Concept predictor, offline:** done (2026-12-11): the direct predictor
(`concept_predictor.py`, then a DINOv2 encoder) and per-concept accuracy
(measurement 1), with `tests/test_predictor.py`. Two Codex adversarial
passes (2026-12-11) found:
- the PDM-Lite labels carried the route's own lane changes;
- PDM-Lite labels could be trained on without rule 2's check;
- the pedestrian and bypass distance bands used the binding object's distance;
- sensor ids were trusted;
- visible labels used frames the predictor never got;
- encoder caches could be reused when stale.
All six are fixed, except that a partial id mismatch is only listed,
not stopped (section 3). Not built: rule 2's check,
offline head accuracy with predicted concepts, test-time interventions.
Built (2026-12-14), not run: SimLingo as the encoder (section 7), the
camera recount in SimLingo's rows (section 3), and the cluster jobs
(`naut/closed-loop-simlingo-features.yaml`, then
`naut/closed-loop-concept-predictor.yaml`). The target point check's
logging run (`naut/closed-loop-simlingo.yaml` with RUNS=simlingo_log) ran
2026-12-14, `closed_loop/simlingo/20261214_185046_America`; the check
passes on all 7 routes.

**Concept predictor, closed loop:** the predictor and head drive the held-out routes, with
interventions and edits on a subset.

## 10. Open decisions

1. Map tier on the deployed side: an SD map (proposed, with the CARLA
   Leaderboard SENSORS track's sensors), or the HD map of the MAP track as an
   ablation.
2. Sensors: log cameras and lidar in the camera label run (proposed, since logging both
   costs little); train the predictor on cameras first, and add lidar as the
   ablation that shows what range sensing buys. Decided for the first run
   (2026-12-12): SimLingo's front camera only, since the labels should cover
   what the predictor's own camera sees and SimLingo is camera-only. Other
   backbones' cameras (AutoVLA's three front cameras, six surround cameras)
   are added when a backbone that needs them is in use; a rerun costs a few
   hours.
3. Paired data: our own GPU label run (proposed) or Bench2Drive's dataset.
4. Predictor form: direct per-concept heads on a frozen encoder first
   (proposed), the modular form as the comparison. The encoder: SimLingo
   (decided 2026-12-14); which of its features is the predictor's
   measurement.
5. Rule 1's visibility thresholds (pixels for cameras, points for lidar), and
   rule 2's held-out accuracy threshold for keeping a PDM-sourced concept.
6. The taxonomy experiment's non-inferiority margins in section 6.
7. Attribute bank: templated from the Scene now (proposed), and a
   CLIP-scored version once camera frames exist.
8. A second teacher, to test the PDM-Lite-shaped taxonomy.
