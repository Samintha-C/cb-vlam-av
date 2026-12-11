"""The taxonomy experiment's verdicts from taxonomy_train.py's out-of-fold predictions.

STAGE4_DESIGN.md, section 6. For each arm, split and head: three accuracy
metrics on every tick, each predicted by a head that never saw its route,
after averaging the predicted probabilities over seeds:
    speed_acc        speed-class accuracy
    speed_mae_kmh    |class speed - PDM-Lite's target|, km/h (lower is better)
    lateral_bal_acc  lateral balanced accuracy (mean recall over actions)

Two arms are compared with a paired, route-clustered bootstrap: resample the
44 routes with replacement N_BOOT times, recompute both arms' metrics on the
same resampled ticks, and take the 90% interval of each difference. The
shortfall of Y against X is acc(X) - acc(Y), MAE(Y) - MAE(X) and
lat(X) - lat(Y). Against the margins (open decision 6):
    Y non-inferior to X   every shortfall's upper bound is below its margin
    Y worse than X        some shortfall's lower bound is above its margin
    otherwise             inconclusive (never a pass)

Gates (pre-registered; PRIMARY heads: linear, no ego speed, at group budget
k = 15 and scalar budget m = 15):
    beats_navigation  nav_only worse than named_rules, under both budgets
    sufficiency       named_pdm non-inferior to objects_pdm, and named_rules
                      non-inferior to objects, under both budgets
    random_control    named_rules vs random at the scalar budget, an equivalence
                      test (TOST): every difference inside +-margin means accuracy
                      can't tell named from random features; random worse than
                      named_rules means the names add accuracy
    attribute_bank    attributes non-inferior to named_rules under both budgets
                      (k <= 15), and, from world_edits.py's edits.json (run it
                      first; route folds), attributes minus named_rules in
                      world-edit obedience and in slot-world agreement above -0.05
                      at both budgets. Without edits.json it is "missing".
Every gate needs route and family folds. Reported, not gated: named_pdm minus
named_rules (PDM-Lite's source and definitions against the fallback rules) and
objects_pdm_internals minus objects (what PDM-Lite's internals add).

Writes <run>/gates.json and <run>/REPORT.md.
"""

import argparse
import glob
import json
import os

import numpy as np

from closed_loop import taxonomy_train
from closed_loop.learned_head import CLASS_KMH, N_LATERAL

METRICS = ("speed_acc", "speed_mae_kmh", "lateral_bal_acc")
MARGINS = {"speed_acc": 0.03, "speed_mae_kmh": 1.0, "lateral_bal_acc": 0.03}
N_BOOT = 2000
LO, HI = 5.0, 95.0           # percentiles: a 90% two-sided interval
SEED = 1234
BUDGETS = ("group15", "scalar15")      # the gates' two budgets
# taxonomies.py's junction_yield constants were chosen on the Scene-log rerun,
# the taxonomy experiment's own test routes; set False once they are
# calibrated on other routes
RULES_CALIBRATED_ON_TEST_ROUTES = True
GATE_SPLITS = ("route", "family")      # sufficiency must hold on both


# ---- predictions and per-route statistics ----------------------------------------
def expected_seeds(arm, head):
    """The seeds a complete run writes: every seed for the random arm and the MLP, else seed 0."""
    return set(taxonomy_train.SEEDS) if arm == "random" or head.startswith("mlp") else {taxonomy_train.SEEDS[0]}


def load_preds(run_dir, arm, split, head):
    """(speed class, lateral action) predictions, averaged over seed files;
    None unless the seed files are exactly the ones a complete run writes."""
    files = sorted(glob.glob(os.path.join(run_dir, "oof", arm, split, head + "_seed*.npz")))
    seeds = {int(os.path.basename(f)[:-4].rsplit("_seed", 1)[1]) for f in files}
    if seeds != expected_seeds(arm, head):
        return None
    ps = np.mean([np.load(f)["ps"] for f in files], 0)
    pl = np.mean([np.load(f)["pl"] for f in files], 0)
    return ps.argmax(1), pl.argmax(1), len(files)


def route_stats(a, pred, routes):
    """Per-route sums from which every metric is a ratio: (n, correct speed,
    |speed error| km/h, lateral count per action, lateral correct per action)."""
    ps, pl = pred[0], pred[1]
    ys, yl, kmh = a["speed_class"], a["lateral_action"], a["target_speed_kmh"]
    idx = np.searchsorted(routes, a["route"])
    R = len(routes)
    n = np.bincount(idx, minlength=R).astype(float)
    ok = np.bincount(idx, weights=(ps == ys), minlength=R)
    err = np.bincount(idx, weights=np.abs(CLASS_KMH[ps] - kmh), minlength=R)
    lat_n = np.zeros((R, N_LATERAL))
    lat_ok = np.zeros((R, N_LATERAL))
    np.add.at(lat_n, (idx, yl), 1.0)
    np.add.at(lat_ok, (idx, yl), (pl == yl).astype(float))
    return n, ok, err, lat_n, lat_ok


def metrics(stats, w):
    """Metrics for route weights w, shape (R,) or (n_boot, R)."""
    n, ok, err, lat_n, lat_ok = stats
    tot = w @ n
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = (w @ lat_ok) / (w @ lat_n)
    # actions absent from the whole data (shift_right on the Scene-log rerun) are NaN
    # under every weighting; Comparer drops resamples that lose any other
    return {"speed_acc": (w @ ok) / tot, "speed_mae_kmh": (w @ err) / tot,
            "lateral_bal_acc": np.nanmean(rec, axis=-1)}


def shortfall(mx, my):
    """How much worse Y is than X, per metric (positive = Y worse)."""
    return {"speed_acc": mx["speed_acc"] - my["speed_acc"],
            "speed_mae_kmh": my["speed_mae_kmh"] - mx["speed_mae_kmh"],
            "lateral_bal_acc": mx["lateral_bal_acc"] - my["lateral_bal_acc"]}


class Comparer(object):
    """Paired route bootstrap over one fixed set of route resamples.

    Balanced accuracy averages recall over the lateral actions present in
    the data. A resample that leaves one of them out (change_left is on 2
    routes) has no recall for it, so the resample is dropped from every
    interval rather than averaged over fewer actions; n_valid says how many
    were kept.
    """

    def __init__(self, a, n_boot=N_BOOT, seed=SEED):
        self.a = a
        self.routes = np.unique(a["route"])
        R = len(self.routes)
        W = np.random.RandomState(seed).multinomial(R, np.full(R, 1.0 / R), size=n_boot).astype(float)
        idx = np.searchsorted(self.routes, a["route"])
        lat_n = np.zeros((R, N_LATERAL))
        np.add.at(lat_n, (idx, a["lateral_action"]), 1.0)
        present = lat_n.sum(0) > 0
        self.W = W[np.all((W @ lat_n)[:, present] > 0, axis=1)]
        self.n_boot = n_boot
        self.ones = np.ones(R)

    def compare(self, px, py):
        """Y (py) against X (px): point shortfall, its interval, and the verdicts."""
        sx, sy = route_stats(self.a, px, self.routes), route_stats(self.a, py, self.routes)
        point = shortfall(metrics(sx, self.ones), metrics(sy, self.ones))
        boot = shortfall(metrics(sx, self.W), metrics(sy, self.W))
        out = {}
        for m in METRICS:
            lo, hi = np.nanpercentile(boot[m], [LO, HI])
            out[m] = {"shortfall": float(point[m]), "lo": float(lo), "hi": float(hi),
                      "margin": MARGINS[m]}
        non_inf = all(out[m]["hi"] < MARGINS[m] for m in METRICS)
        worse = any(out[m]["lo"] > MARGINS[m] for m in METRICS)
        equiv = all(-MARGINS[m] < out[m]["lo"] and out[m]["hi"] < MARGINS[m] for m in METRICS)
        out["verdict"] = "non-inferior" if non_inf else "worse" if worse else "inconclusive"
        out["equivalent"] = equiv
        out["n_valid"] = len(self.W)
        return out


# ---- gates -------------------------------------------------------------------------
def gate_pair(cmp_, preds, x, y, split, head, want):
    """One comparison under one head; want is the verdict that passes."""
    px, py = preds.get((x, split, head)), preds.get((y, split, head))
    if px is None or py is None:
        return {"x": x, "y": y, "split": split, "head": head, "status": "missing"}
    r = cmp_.compare(px, py)
    if want == "equivalent":
        ok = r["equivalent"]
    else:
        ok = r["verdict"] == want
    return dict(r, x=x, y=y, split=split, head=head, status="pass" if ok else (
        "fail" if r["verdict"] == ("non-inferior" if want == "worse" else "worse") else "inconclusive"))


def overall(results):
    st = [r["status"] for r in results]
    if "missing" in st:
        return "missing"
    if all(s == "pass" for s in st):
        return "pass"
    if any(s == "fail" for s in st):
        return "fail"
    return "inconclusive"


def gates(a, preds, splits, edits=None):
    """Every gate is decided on route and family folds (and on town folds
    too when present); a comparison whose predictions are missing or
    incomplete makes its gate "missing", never a pass."""
    splits = list(GATE_SPLITS) + [s for s in splits if s not in GATE_SPLITS]
    cmp_ = Comparer(a)
    g = {}
    g["beats_navigation"] = [gate_pair(cmp_, preds, "named_rules", "nav_only", s, h, "worse") for s in splits for h in BUDGETS]
    g["sufficiency"] = [gate_pair(cmp_, preds, x, y, s, h, "non-inferior")
               for s in splits for h in BUDGETS
               for x, y in (("objects_pdm", "named_pdm"), ("objects", "named_rules"))]
    g["random_control"] = [gate_pair(cmp_, preds, "named_rules", "random", s, "scalar15", "equivalent") for s in splits]
    for r in g["random_control"]:
        if r["status"] != "missing":
            r["status"] = ("equivalent" if r["equivalent"] else
                           "names add accuracy" if r["verdict"] == "worse" else "inconclusive")
    g["attribute_bank_accuracy"] = [gate_pair(cmp_, preds, "named_rules", "attributes", s, h, "non-inferior")
                        for s in splits for h in BUDGETS]
    if edits is not None and (edits.get("split"), edits.get("variant")) != ("route", ""):
        edits = None              # attribute_bank's edit parts are pre-registered on route folds, no ego speed
    g["attribute_bank_edits"] = []
    for h in BUDGETS:
        parts = (edits or {}).get("attribute_bank_edits", {}).get(h, {})
        for part in ("obedience", "slot_world"):
            g["attribute_bank_edits"].append(dict(parts.get(part, {"status": "missing"}), head=h, part=part))
    # shortfall of named_rules against named_pdm is the named_pdm - named_rules
    # effect; of objects against objects_pdm_internals, what the internals add
    g["reported"] = {"{} against {} | {} | {}".format(y, x, s, h): gate_pair(cmp_, preds, x, y, s, h, "non-inferior")
                     for x, y in (("named_pdm", "named_rules"), ("objects_pdm_internals", "objects")) for s in splits
                     for h in ("linear",) + BUDGETS}
    g["summary"] = {k: overall(g[k]) for k in ("beats_navigation", "sufficiency")}
    g["summary"]["random_control"] = sorted({r["status"] for r in g["random_control"]})
    g["summary"]["attribute_bank"] = overall(g["attribute_bank_accuracy"] + g["attribute_bank_edits"])
    if RULES_CALIBRATED_ON_TEST_ROUTES:
        g["caveat"] = ("named_rules' junction_yield constants were picked on the taxonomy experiment's own routes "
                       "(scripts/calibration_check.py): every gate involving named_rules (beats_navigation, the named_rules-objects "
                       "half of sufficiency, random_control, attribute_bank) is exploratory until they are calibrated elsewhere.")
    return g


# ---- situation breakdowns ------------------------------------------------------------
def breakdown(a, preds, split, head, key):
    """Speed accuracy and lateral balanced accuracy per value of a[key], per arm."""
    out = {}
    for v in np.unique(a[key]):
        m = a[key] == v
        row = {"ticks": int(m.sum())}
        for (arm, s, h), p in preds.items():
            if s != split or h != head:
                continue
            ys, yl = a["speed_class"][m], a["lateral_action"][m]
            rec = [float((p[1][m][yl == c] == c).mean()) for c in np.unique(yl)]
            row[arm] = {"speed_acc": float((p[0][m] == ys).mean()),
                        "lateral_bal_acc": float(np.mean(rec))}
        out[str(v)] = row
    return out


# ---- report ----------------------------------------------------------------------------
def collect(run_dir):
    """{(arm, split, head): (ps, pl, n seeds)} for every complete set of OOF files."""
    preds = {}
    for f in glob.glob(os.path.join(run_dir, "oof", "*", "*", "*_seed*.npz")):
        arm, split = f.split(os.sep)[-3], f.split(os.sep)[-2]
        head = os.path.basename(f).rsplit("_seed", 1)[0]
        if (arm, split, head) not in preds:
            preds[(arm, split, head)] = load_preds(run_dir, arm, split, head)
    return {k: v for k, v in preds.items() if v is not None}


def table(a, preds):
    routes = np.unique(a["route"])
    ones = np.ones(len(routes))
    rows = {}
    for key in sorted(preds):
        m = metrics(route_stats(a, preds[key], routes), ones)
        rows["{} | {} | {}".format(*key)] = {k: float(v) for k, v in m.items()}
        rows["{} | {} | {}".format(*key)]["seeds"] = preds[key][2]
    return rows


def _fmt_cmp(r):
    if r.get("status") == "missing":
        return "missing"
    return "{} ({}): ".format(r["status"], r["verdict"]) + "; ".join(
        "{} {:+.3f} [{:+.3f}, {:+.3f}]".format(m, r[m]["shortfall"], r[m]["lo"], r[m]["hi"])
        for m in METRICS)


def report(run_dir, data_dir):
    a = taxonomy_train.load(data_dir)
    preds = collect(run_dir)
    splits = sorted({k[1] for k in preds})
    edits_path = os.path.join(run_dir, "edits.json")
    edits = None
    if os.path.exists(edits_path):
        with open(edits_path) as f:
            edits = json.load(f)
    g = gates(a, preds, splits, edits)
    tab = table(a, preds)
    br = {s: {key: breakdown(a, preds, s, "linear", key)
              for key in ("binding_pdm", "junction_phase", "family")} for s in splits}
    out = {"run_dir": os.path.abspath(run_dir), "margins": MARGINS, "n_boot": N_BOOT,
           "budgets": BUDGETS, "metrics": tab, "gates": g, "breakdowns": br}
    with open(os.path.join(run_dir, "gates.json"), "w") as f:
        json.dump(out, f, indent=1)
    lines = ["# Taxonomy experiment results: {}".format(os.path.basename(os.path.abspath(run_dir))), "",
             "Pooled out of fold, probabilities averaged over seeds. Shortfall of the second arm "
             "against the first, with its 90% route-bootstrap interval; margins {}.".format(MARGINS), "",
             "## Gates", ""]
    if "caveat" in g:
        lines += ["**Caveat:** " + g["caveat"], ""]
    for k, v in g["summary"].items():
        lines.append("- **{}**: {}".format(k, v))
    for k in ("beats_navigation", "sufficiency", "random_control", "attribute_bank_accuracy"):
        lines += ["", "### " + k, ""]
        for r in g[k]:
            lines.append("- {} vs {}, {}, {}: {}".format(r["x"], r["y"], r["split"], r["head"], _fmt_cmp(r)))
    lines += ["", "### attribute_bank edits (attributes minus named_rules, route folds)", ""]
    for r in g["attribute_bank_edits"]:
        lines.append("- {} {}: {}".format(r["head"], r["part"], r["status"] if "lo" not in r else
                                          "{} {:+.3f} [{:+.3f}, {:+.3f}]".format(
                                              r["status"], r["attributes_minus_rules"], r["lo"], r["hi"])))
    lines += ["", "### Reported, not gated", ""]
    for k, r in g["reported"].items():
        lines.append("- {}: {}".format(k, _fmt_cmp(r)))
    lines += ["", "## Every arm and head", "", "| arm / split / head | speed acc | MAE km/h | lateral bal acc | seeds |",
              "|---|---|---|---|---|"]
    for k, m in tab.items():
        lines.append("| {} | {:.3f} | {:.2f} | {:.3f} | {} |".format(
            k, m["speed_acc"], m["speed_mae_kmh"], m["lateral_bal_acc"], m["seeds"]))
    with open(os.path.join(run_dir, "REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir", help="an taxonomy_train.py output directory")
    p.add_argument("data_dir", help="the taxonomy_data.py build it was trained on")
    args = p.parse_args(argv)
    out = report(args.run_dir, args.data_dir)
    print(json.dumps(out["gates"]["summary"], indent=1))
    print("wrote", os.path.join(args.run_dir, "REPORT.md"))


if __name__ == "__main__":
    main()
