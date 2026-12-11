"""The taxonomy experiment's edit tests: change the world (or a concept), recompute, check the head.

STAGE4_DESIGN.md, section 6. A world edit changes a logged Scene, then every
arm's features are recomputed from the edited Scene and fed to the fold head
that never saw the tick's route. The head passes if its output moves the way
the edit says:

    red_at_line      a red light's stop line 1.5 m ahead, on a free road      -> stop class
    lead_closer      the lead vehicle one gap band closer                     -> not faster
    obstacle_15m     a stationary obstacle in the ego lane 15 m ahead,
                     on a free road with no junction before it                -> slower
    pedestrian_12m   a pedestrian 3 m right of the route 12 m ahead, walking
                     toward it at 1.5 m/s, on a free road with no junction
                     before it                                                -> slower
    remove_lead      the lead vehicle removed                                 -> not slower

Inserted objects get the lane fields the perceiver logs (the nearest driving
lane, here the ego's), so arms that read lane relations (objects, attributes)
see them in the ego's lane.

"Slower" and "faster" compare the expected speed (probability-weighted class
speeds) with EDIT_TOL_KMH of slack, as stage 3. Edits reach named_pdm's 4
PDM-sourced concepts only through the logged PDM-Lite state, which an edit
cannot change, so named_pdm keeps their logged values; named_rules has none
of them.

Slot edits (named_pdm, named_rules): stage 3's concept edits
(train_head.EDITS) on the 53 slots, on ticks sampled from the encoded arrays.

Slot-world agreement (named_rules and attributes): on a world-edit tick, edit
only the variable that names the change, and ask whether the head gives the
same speed class as after the world edit. red_at_line pairs with
named_rules' red_at_line slot edit and with the single attribute
light_ahead=red; lead_closer pairs with named_rules' gap_closer and with the
lead vehicle's attribute moved one distance band closer. Only ticks where
both arms' slot edits apply count, so the two are scored on the same ticks.
The world edit also changes correlated variables (the light_within_*
attributes, named_rules' time to conflict); the slot edit doesn't, which is
the out-of-distribution question.

The attribute_bank gate's edit parts, for each head: attributes minus
named_rules in world-edit pass rate (over every world edit) and in
slot-world agreement, each with a 90% route-bootstrap interval; each passes
if its lower bound is above -ATTRIBUTE_BANK_EDIT_MARGIN. lead_closer and
remove_lead only forbid a move, so an arm that ignores them passes; the same
difference over the three DIRECTIONAL edits alone is reported beside it, not
gated.

Writes <run>/edits.json.
"""

import argparse
import copy
import glob
import json
import os

import numpy as np
import torch

from closed_loop import dataset, taxonomy_train, extract, schema, taxonomies, train_head
from closed_loop.learned_head import CLASS_KMH, N_LATERAL, N_SPEED
from closed_loop.scene import Obj, Light, read_scene_log

EDIT_TOL_KMH = 0.5
MAX_PER_EDIT = 200          # ticks per edit per fold, seeded sample
ATTRIBUTE_BANK_EDIT_MARGIN = 0.05
MAX_INVALID = 0.05           # share of bootstrap resamples that may lack edit ticks
GAP_EDGES = [0.0] + list(schema.spec("gap_to_binding_object")["edges"]) + [60.0]
SEED = 1234
WORLD_EDITS = {"red_at_line": "stop", "lead_closer": "not_faster", "obstacle_15m": "slower",
               "pedestrian_12m": "slower", "remove_lead": "not_slower"}
DIRECTIONAL = ("red_at_line", "obstacle_15m", "pedestrian_12m")   # an arm that ignores these fails
AGREEMENT = {"red_at_line": "red_at_line", "lead_closer": "gap_closer"}


# ---- Scene edits -----------------------------------------------------------------
def _route_point(scene, path, s):
    """(x, y, z, unit direction, right normal) of the route s metres ahead."""
    S = path.S
    k = int(min(len(S) - 2, np.searchsorted(S, S[scene.route_index] + s)))
    u = path.xy[k + 1] - path.xy[k]
    u = u / max(np.hypot(u[0], u[1]), 1e-9)
    right = np.array([-u[1], u[0]])
    return path.xy[k, 0], path.xy[k, 1], float(path.z[k]), u, right


def _junction_within(scene, path, s):
    """Does the route pass a junction between the ego and s metres ahead?"""
    i = scene.route_index
    k = int(np.searchsorted(path.S, path.S[i] + s))
    return bool(np.any(path.is_junction[i:k + 1]))


def lead_object(scene, path, raw):
    """The Obj extract.py took as the lead vehicle, or None."""
    if raw["lead_gap_m"] is None:
        return None
    frame = taxonomies.Frame(scene, path)
    for o in scene.objects:
        if o.role not in ("vehicle", "emergency_vehicle"):
            continue
        d, s, _ = frame.rel(o.x, o.y)
        gap = max(0.0, s - scene.ego.half_length_m - o.half_length_m)
        if abs(gap - raw["lead_gap_m"]) < 1e-6 and abs(d) <= 0.5 * scene.lane_width_m + 0.3:
            return o
    return None


def free_road(raw):
    return raw["binding_kind"] == "none" and raw["light_state"] == "none"


def edit_scene(name, scene, path, raw):
    """The edited Scene, or None if the edit does not apply to this tick."""
    sc = copy.deepcopy(scene)
    ego = sc.ego
    if name == "red_at_line":
        if not free_road(raw) or path.is_junction[sc.route_index]:
            return None
        x, y, z, _, _ = _route_point(sc, path, ego.half_length_m + 1.5)
        sc.lights.append(Light(id=-1, state="red", x=x, y=y, z=z, stop_points=[[x, y, z, None, None]]))
        return sc
    if name in ("obstacle_15m", "pedestrian_12m"):
        ahead = ego.half_length_m + (15.0 + 0.5 if name == "obstacle_15m" else 12.0)
        if not free_road(raw) or raw["vru_in_conflict_zone"] or _junction_within(sc, path, ahead):
            return None
        # as the perceiver logs objects: the nearest driving lane, which with
        # no junction in between is the ego's (the pedestrian, 3 m right of
        # the route, is nearest the ego's lane when that is the rightmost)
        lane = dict(road_id=ego.road_id, lane_id=ego.lane_id, in_junction=False)
        x, y, z, _, right = _route_point(sc, path, ahead)
        if name == "obstacle_15m":
            sc.objects.append(Obj(id=-1, type_id="static.prop.edit", role="static_obstacle",
                                  x=x, y=y, z=z, yaw_deg=0.0, vx=0.0, vy=0.0, half_length_m=0.5,
                                  half_width_m=0.5, half_height_m=0.5, lane_dist_m=0.0, **lane))
        else:
            sc.objects.append(Obj(id=-1, type_id="walker.pedestrian.edit", role="pedestrian",
                                  x=x + 3.0 * right[0], y=y + 3.0 * right[1], z=z + 1.0,
                                  yaw_deg=0.0, vx=-1.5 * right[0], vy=-1.5 * right[1],
                                  half_length_m=0.3, half_width_m=0.3, half_height_m=0.9,
                                  lane_dist_m=3.0, **lane))
        return sc
    if name in ("lead_closer", "remove_lead"):
        if raw["binding_kind"] != "lead_vehicle":
            return None
        lead = lead_object(scene, path, raw)
        if lead is None:
            return None
        k = [i for i, o in enumerate(scene.objects) if o is lead][0]
        if name == "remove_lead":
            del sc.objects[k]
            return sc
        band = int(np.searchsorted(GAP_EDGES[1:-1], raw["lead_gap_m"], side="right"))
        if band == 0:
            return None
        target = 0.5 * (GAP_EDGES[band - 1] + GAP_EDGES[band])
        frame = taxonomies.Frame(scene, path)
        _, _, u = frame.rel(lead.x, lead.y)
        o = sc.objects[k]
        o.x -= (raw["lead_gap_m"] - target) * u[0]
        o.y -= (raw["lead_gap_m"] - target) * u[1]
        return sc
    raise ValueError(name)


# ---- heads and predictions ------------------------------------------------------------
TAX_KEYS = ("named_pdm", "named_rules", "objects", "objects_pdm", "attributes", "objects_pdm_internals")


def load_head(path):
    blob = torch.load(path, map_location="cpu")
    cfg = blob["config"]
    d = cfg["n_in"] if cfg["hidden"] is None else cfg["hidden"]
    head = taxonomy_train.Head(cfg["n_in"], np.zeros(cfg["n_in"]), np.ones(cfg["n_in"]), hidden=cfg["hidden"],
                         masks=(torch.ones(N_SPEED, d), torch.ones(N_LATERAL, d)))
    head.load_state_dict(blob["state_dict"])
    head.eval()
    return head


def load_fold_heads(run_dir, arm, split, name):
    """{fold: [(seed, head), ...]} for one arm, split and head name (e.g. "group15+speed")."""
    out = {}
    for f in sorted(glob.glob(os.path.join(run_dir, "heads", arm, split, name + "_seed*_fold*.pt"))):
        seed, fold = os.path.basename(f)[:-3].rsplit("_seed", 1)[1].split("_fold")
        out.setdefault(int(fold), []).append((int(seed), load_head(f)))
    return out


def rows_of(a, idx, feats=None):
    """A dict taxonomy_train.design can read, for ticks idx: their arrays from
    taxonomy.npz, or, given one tick_features dict per tick, those features with
    the ticks' logged ego speed and acceleration."""
    if feats is None:
        d = {k: a[k][idx] for k in ("nav",) + TAX_KEYS if k in a}
    else:
        d = {k: np.asarray([f[k] for f in feats], np.float32) for k in ("nav",) + TAX_KEYS}
    d.update(route=a["route"][idx], ego_speed_mps=a["ego_speed_mps"][idx],
             ego_accel_mps2=a["ego_accel_mps2"][idx])
    return d


def predict(heads, d, arm, variant):
    """Speed (n, 11) and lateral (n, 5) probabilities, averaged over a fold's
    heads: one per seed, and for the random arm each seed has its own projection."""
    ps, pl = [], []
    for seed, h in heads:
        X = taxonomy_train.design(d, arm, seed if arm == "random" else 0, variant == "+speed")[0]
        s, l = taxonomy_train.probs(h, torch.as_tensor(X))
        ps.append(s)
        pl.append(l)
    return np.mean(ps, 0), np.mean(pl, 0)


def obeyed(expect, p0, p1):
    """Per tick: did the output move the way `expect` says? p0, p1 are the
    (speed, lateral) probabilities before and after the edit."""
    e0, e1 = p0[0] @ CLASS_KMH, p1[0] @ CLASS_KMH
    if expect == "stop":
        return p1[0].argmax(1) == 0
    if expect == "keep":
        return p1[1].argmax(1) == train_head.LAT["keep"]
    return {"not_faster": e1 <= e0 + EDIT_TOL_KMH, "not_slower": e1 >= e0 - EDIT_TOL_KMH,
            "faster": e1 > e0 + EDIT_TOL_KMH, "slower": e1 < e0 - EDIT_TOL_KMH}[expect]


# ---- driver ---------------------------------------------------------------------------
def load_run(label_run):
    """route -> (path, commands, lane changes, {tick: Scene}, {tick: PDM row})."""
    out = {}
    for d in sorted(glob.glob(os.path.join(label_run, "*", "pdm_label"))):
        rid = int(os.path.basename(os.path.dirname(d)))
        route, scenes = read_scene_log(glob.glob(os.path.join(d, "scenes_*.jsonl"))[0])
        pdm = {t: p for t, _, p in dataset.tick_rows(glob.glob(os.path.join(d, "ticks_*.csv"))[0])}
        out[rid] = (route.path(), route.commands, taxonomies.route_lane_changes(route),
                    {s.tick: s for s in scenes}, pdm)
    return out


def sample_edits(a, run, split, rng):
    """{edit: [(row, fold, original feats, edited feats)]}: up to MAX_PER_EDIT
    ticks per edit and fold where the edit applies, the same for every arm."""
    folds = a[taxonomy_train.SPLITS[split]]
    out = {e: [] for e in WORLD_EDITS}
    for k in sorted(np.unique(folds)):
        rows = np.flatnonzero(folds == k)
        rng.shuffle(rows)
        for e in WORLD_EDITS:
            n = 0
            for i in rows:
                if n >= MAX_PER_EDIT:
                    break
                path, cmds, changes, scenes, pdm = run[int(a["route"][i])]
                sc = scenes[int(a["tick"][i])]
                raw = extract.concepts_from_scene(sc, path)
                ed = edit_scene(e, sc, path, raw)
                if ed is None:
                    continue
                p = pdm[int(a["tick"][i])]
                f0 = taxonomies.tick_features(sc, path, cmds, changes, raw, p)
                f1 = taxonomies.tick_features(ed, path, cmds, changes,
                                              extract.concepts_from_scene(ed, path), p)
                if e in AGREEMENT:
                    f0["slot"] = {"named_rules": rules_slot_edit(AGREEMENT[e], f0["named_rules"], float(a["ego_speed_mps"][i])),
                                  "attributes": attribute_slot_edit(AGREEMENT[e], sc, path, raw, f0["attributes"])}
                out[e].append((int(i), int(k), f0, f1))
                n += 1
    return out


def by_fold_items(items):
    """{fold: (positions in items, rows)}."""
    out = {}
    for n, it in enumerate(items):
        out.setdefault(it[1], ([], []))
        out[it[1]][0].append(n)
        out[it[1]][1].append(it[0])
    return {k: (np.asarray(j), np.asarray(r)) for k, (j, r) in out.items()}


def world_pass(a, items, heads, arm, variant, expect):
    """Per world-edit tick: did the fold head that never saw it obey?"""
    ok = np.zeros(len(items), bool)
    for k, (j, rows) in by_fold_items(items).items():
        d0 = rows_of(a, rows, [items[n][2] for n in j])
        d1 = rows_of(a, rows, [items[n][3] for n in j])
        ok[j] = obeyed(expect, predict(heads[k], d0, arm, variant), predict(heads[k], d1, arm, variant))
    return ok


def run_edits(run_dir, data_dir, label_run, split="route", heads=("linear", "group15", "scalar15"),
              variant="", arms=taxonomies.ARMS, log=print):
    a = taxonomy_train.load(data_dir)
    edits = sample_edits(a, load_run(label_run), split, np.random.RandomState(SEED))
    log("edit ticks: " + ", ".join("{} {}".format(e, len(v)) for e, v in edits.items()))
    routes = np.unique(a["route"])
    result = {"split": split, "variant": variant, "ticks": {e: len(v) for e, v in edits.items()},
              "world": {}, "slot": {}, "agreement": {}, "per_route": {}}
    for arm in arms:
        for head in heads:
            key = "{} | {}{}".format(arm, head, variant)
            fold_heads = load_fold_heads(run_dir, arm, split, head + variant)
            if not fold_heads:
                continue
            world, per_route_e = {}, {}
            for e, expect in WORLD_EDITS.items():
                ok = world_pass(a, edits[e], fold_heads, arm, variant, expect)
                per_route_e[e] = per_route(a, routes, edits[e], ok).tolist()
                world[e] = {"n": len(ok), "pass": float(ok.mean()) if len(ok) else None}
            result["world"][key] = world
            result["per_route"][key] = per_route_e
            log("{}: {}".format(key, ", ".join("{} {}".format(e, "-" if w["pass"] is None else
                                                              "{:.2f}".format(w["pass"])) for e, w in world.items())))
            if arm in ("named_pdm", "named_rules"):
                result["slot"][key] = slot_edits(a, split, fold_heads, arm, variant)
            if arm in ("named_rules", "attributes"):
                result["agreement"][key] = slot_world_agreement(a, edits, fold_heads, arm, variant, routes)
    result["attribute_bank_edits"] = {h + variant: attribute_bank_edit_parts(result, routes, h + variant) for h in heads}
    with open(os.path.join(run_dir, "edits.json"), "w") as f:
        json.dump(result, f, indent=1)
    return result


def slot_edits(a, split, heads, arm, variant):
    """Stage 3's concept edits on the arm's 53 slots: per edit, up to
    MAX_PER_EDIT ticks per fold where it applies, scored by that fold's head."""
    folds = a[taxonomy_train.SPLITS[split]]
    rng = np.random.RandomState(SEED)
    out = {}
    for name, (fn, expect) in train_head.EDITS.items():
        oks = []
        for k in sorted(heads):
            rows, edited = [], []
            for i in rng.permutation(np.flatnonzero(folds == k)):
                c = fn(schema.decode(a[arm][i]), float(a["ego_speed_mps"][i]))
                if c is not None:
                    rows.append(i)
                    edited.append(schema.encode(c))
                if len(rows) == MAX_PER_EDIT:
                    break
            if not rows:
                continue
            d0 = rows_of(a, np.asarray(rows))
            d1 = dict(d0)
            d1[arm] = np.asarray(edited, np.float32)
            oks += obeyed(expect, predict(heads[k], d0, arm, variant),
                          predict(heads[k], d1, arm, variant)).tolist()
        out[name] = {"n": len(oks), "pass": float(np.mean(oks)) if oks else None}
    return out


def rules_slot_edit(name, concepts, speed):
    """named_rules' 53 slots after stage 3's slot edit `name`, or None if it doesn't apply."""
    c = train_head.EDITS[name][0](schema.decode(np.asarray(concepts)), speed)
    return None if c is None else schema.encode(c)


def attribute_slot_edit(name, scene, path, raw, d):
    """D after the single-attribute counterpart of slot edit `name`, or None."""
    v = np.array(d, np.float32)
    if name == "red_at_line":
        for state in ("red", "yellow", "green"):
            v[taxonomies.ATTRIBUTE_INDEX["light_ahead=" + state]] = float(state == "red")
        return v
    if name != "gap_closer":
        raise ValueError(name)
    lead = lead_object(scene, path, raw)
    if lead is None:
        return None
    records = taxonomies.scene_objects(scene, taxonomies.Frame(scene, path))
    own = [taxonomies.object_attribute(r, scene.ego) for r in records if r["obj"] is lead]
    if not own or own[0] is None:
        return None
    role, lane, band, motion = own[0].split(" ")
    b = taxonomies.DIST_LEVELS.index(band)
    if b == 0:
        return None
    if own[0] not in {taxonomies.object_attribute(r, scene.ego) for r in records if r["obj"] is not lead}:
        v[taxonomies.ATTRIBUTE_INDEX[own[0]]] = 0.0
    v[taxonomies.ATTRIBUTE_INDEX[" ".join((role, lane, taxonomies.DIST_LEVELS[b - 1], motion))]] = 1.0
    return v


def per_route(a, routes, items, ok):
    """(R, 2): per route, passes and ticks."""
    r = np.searchsorted(routes, a["route"][[it[0] for it in items]]).astype(int)
    return np.stack([np.bincount(r, weights=np.asarray(ok, float), minlength=len(routes)),
                     np.bincount(r, minlength=len(routes))], 1)


def slot_world_agreement(a, edits, heads, arm, variant, routes):
    """On world-edit ticks where named_rules' and D's slot edits both apply: the
    share where the arm's slot edit and the world edit give the same speed
    class, with per-route counts."""
    out = {}
    for e, name in AGREEMENT.items():
        keep = [it for it in edits[e] if it[2]["slot"]["named_rules"] is not None and it[2]["slot"]["attributes"] is not None]
        same = np.zeros(len(keep), bool)
        for k, (j, rows) in by_fold_items(keep).items():
            dw = rows_of(a, rows, [keep[n][3] for n in j])
            ds = rows_of(a, rows, [keep[n][2] for n in j])
            ds[arm] = np.asarray([keep[n][2]["slot"][arm] for n in j], np.float32)
            same[j] = (predict(heads[k], dw, arm, variant)[0].argmax(1) ==
                       predict(heads[k], ds, arm, variant)[0].argmax(1))
        out["{} ~ {}".format(e, name)] = {"n": len(keep),
                                         "same_speed_class": float(same.mean()) if len(keep) else None,
                                         "per_route": per_route(a, routes, keep, same).tolist()}
    return out


def attributes_minus_rules(attr, rules, routes, n_boot=2000):
    """attributes minus named_rules pass rate from (R, 2) per-route counts, with a 90% route
    bootstrap interval; passes if the lower bound is above -ATTRIBUTE_BANK_EDIT_MARGIN.
    A resample with no edit ticks for either arm has no rate; if more than
    MAX_INVALID of them are dropped, the result is "inconclusive"."""
    attr, rules = np.asarray(attr, float), np.asarray(rules, float)
    R = len(routes)
    W = np.random.RandomState(SEED).multinomial(R, np.full(R, 1.0 / R), size=n_boot).astype(float)
    W = W[((W @ attr[:, 1]) > 0) & ((W @ rules[:, 1]) > 0)]
    if attr[:, 1].sum() == 0 or rules[:, 1].sum() == 0 or len(W) < (1 - MAX_INVALID) * n_boot:
        return {"n_valid": len(W), "status": "inconclusive"}
    diff = (W @ attr[:, 0]) / (W @ attr[:, 1]) - (W @ rules[:, 0]) / (W @ rules[:, 1])
    lo, hi = np.percentile(diff, [5, 95])
    point = attr[:, 0].sum() / attr[:, 1].sum() - rules[:, 0].sum() / rules[:, 1].sum()
    return {"attributes_minus_rules": float(point), "lo": float(lo), "hi": float(hi), "n_valid": len(W),
            "status": "pass" if lo > -ATTRIBUTE_BANK_EDIT_MARGIN else "fail"}


def attribute_bank_edit_parts(result, routes, head):
    """attribute_bank's two edit parts for one head, plus the directional-only obedience
    (reported, not gated)."""
    key_rulesttr, key_rules = "attributes | " + head, "named_rules | " + head
    if key_rulesttr not in result["per_route"] or key_rules not in result["per_route"]:
        return {"obedience": {"status": "missing"}, "slot_world": {"status": "missing"},
                "obedience_directional": {"status": "missing"}}
    pr_rulesttr, pr_rules = result["per_route"][key_rulesttr], result["per_route"][key_rules]
    ag_rulesttr, ag_rules = result["agreement"][key_rulesttr], result["agreement"][key_rules]
    total = lambda pr, names: sum(np.asarray(pr[n]) for n in names)
    return {"obedience": attributes_minus_rules(total(pr_rulesttr, WORLD_EDITS), total(pr_rules, WORLD_EDITS), routes),
            "slot_world": attributes_minus_rules(sum(np.asarray(v["per_route"]) for v in ag_rulesttr.values()),
                                     sum(np.asarray(v["per_route"]) for v in ag_rules.values()), routes),
            "obedience_directional": dict(attributes_minus_rules(total(pr_rulesttr, DIRECTIONAL), total(pr_rules, DIRECTIONAL),
                                                     routes), status="reported")}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir", help="an taxonomy_train.py output directory (with heads/)")
    p.add_argument("data_dir")
    p.add_argument("label_run", help="the label run with the Scene logs")
    p.add_argument("--split", default="route")
    p.add_argument("--heads", default="linear,group15,scalar15")
    p.add_argument("--variant", default="none", choices=["none", "speed"])
    p.add_argument("--arms", default=",".join(taxonomies.ARMS))
    args = p.parse_args(argv)
    r = run_edits(args.run_dir, args.data_dir, args.label_run, args.split, tuple(args.heads.split(",")),
                  "" if args.variant == "none" else "+speed", tuple(args.arms.split(",")))
    print(json.dumps(r["attribute_bank_edits"], indent=1))


if __name__ == "__main__":
    main()
