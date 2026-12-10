"""Train and evaluate the learned concept head (stage 3) on a dataset.py build.

Four variants: {linear, mlp} x {concepts only, concepts + ego speed}. Each is
trained by behaviour cloning on PDM-Lite's targets (cross-entropy on the speed
class plus the lateral action) and evaluated by rotating the route folds:
fold k is test, fold k+1 val (early stopping), the rest train. Fold 0 is the
manifest's own split; its head is the one the closed-loop agent loads.

Besides accuracy it runs concept edits on the test ticks, the stage's real
question: does the head do what an edited concept says?

- gap_closer      binding constraint one gap bin closer   -> not faster
- red_at_line     red light at 0-2 m on a free road       -> stop class
- red_to_green    a red that binds turns green            -> faster
- limit_50_to_80  speed limit 50 -> 80 on a free road      -> faster
- bypass_blocked  obstacle ahead, left lane not free      -> keep
- bypass_contrast the same, free vs not free              -> more likely to go
                  left when free (P(shift_left)+P(change_left))

Why these and not stronger ones (2026-12-09 labels): free-road targets
average 32 / 51 / 54 km/h under limits 50 / 80 / 100, so only 50 -> 80 is a
step the data teaches. With the lane free PDM-Lite still keeps its lane until
it is within ~10 m of the shift, and the edit carries no distance, so "free ->
shift now" is not expert behaviour; "free -> more left than blocked" is.

"Faster" compares the expected speed (probability-weighted class speeds), with
EDIT_TOL_KMH of slack. An edit is applied by decoding the slots
(schema.decode), changing the concept values, and re-encoding, so the edited
input is always a valid concept vector. Ego speed, in the speed variants, stays
as measured.

Reporting: the headline number for each metric is pooled out of fold, over
every test tick of every fold (edits: over every edited tick). Folds hold
different numbers of ticks, so the plain mean of fold metrics would weight a
tick in a small fold more; the fold mean and sd are kept as the spread.

Output (out_dir):
    <variant>/fold<k>/head.pt, metrics.json
    results.json   per variant: pooled value, fold mean and fold sd per metric
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from torch import nn

from closed_loop import labels, learned_head, schema
from closed_loop.learned_head import CLASS_KMH, N_LATERAL, N_SPEED, ConceptHead

VARIANTS = {"linear": ("linear", False), "linear+speed": ("linear", True),
            "mlp": ("mlp", False), "mlp+speed": ("mlp", True)}
LR = {"linear": 1e-2, "mlp": 3e-3}
WEIGHT_DECAY = 1e-4
BATCH = 256
MAX_EPOCHS = 200
PATIENCE = 15
LATERAL_WEIGHT = 1.0
EDIT_TOL_KMH = 0.5
SEED = 1234
LAT = {a: i for i, a in enumerate(labels.LATERAL_ACTIONS)}


# ---- data --------------------------------------------------------------------
def load_dataset(ds_dir):
    a = np.load(os.path.join(ds_dir, "dataset.npz"))
    manifest = json.load(open(os.path.join(ds_dir, "manifest.json")))
    if manifest["schema_hash"] != learned_head.schema_hash():
        raise ValueError("dataset schema {} != code schema {}".format(
            manifest["schema_hash"], learned_head.schema_hash()))
    return {k: a[k] for k in a.files}, manifest


def fold_masks(a, k, n_folds):
    test = a["fold"] == k
    val = a["fold"] == (k + 1) % n_folds
    return ~(test | val), val, test


def tensors(a, m):
    return (torch.as_tensor(a["concepts"][m]), torch.as_tensor(a["ego_speed_mps"][m]),
            torch.as_tensor(a["speed_class"][m]), torch.as_tensor(a["lateral_action"][m]))


def class_weights(y, n, mode):
    if mode == "none":
        return None
    counts = np.bincount(y, minlength=n).astype(np.float64)
    w = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0)
    w *= (counts > 0).sum() / w.sum()
    return torch.as_tensor(w, dtype=torch.float32)


# ---- training ----------------------------------------------------------------
def train_one(kind, use_speed, train, val, weight_mode="none", seed=SEED, log=None):
    torch.manual_seed(seed)
    head = ConceptHead(kind, use_speed)
    opt = torch.optim.Adam(head.parameters(), lr=LR[kind], weight_decay=WEIGHT_DECAY)
    x, v, ys, yl = train
    ce_s = nn.CrossEntropyLoss(weight=class_weights(ys.numpy(), N_SPEED, weight_mode))
    ce_l = nn.CrossEntropyLoss(weight=class_weights(yl.numpy(), N_LATERAL, weight_mode))
    g = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, bad = float("inf"), None, 0, 0
    for epoch in range(MAX_EPOCHS):
        head.train()
        for idx in torch.randperm(len(x), generator=g).split(BATCH):
            s, l = head(x[idx], v[idx])
            loss = ce_s(s, ys[idx]) + LATERAL_WEIGHT * ce_l(l, yl[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            s, l = head(val[0], val[1])
            vl = float(ce_s(s, val[2]) + LATERAL_WEIGHT * ce_l(l, val[3]))
        if vl < best - 1e-4:
            best, best_epoch, bad = vl, epoch, 0
            best_state = {k: t.clone() for k, t in head.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    head.load_state_dict(best_state)
    head.eval()
    if log:
        log("    stopped at epoch {} (best {}), val loss {:.4f}".format(epoch, best_epoch, best))
    return head, {"best_epoch": best_epoch, "val_loss": best}


# ---- metrics -----------------------------------------------------------------
def _recalls(y, p, n):
    out = {}
    for k in range(n):
        m = y == k
        if m.any():
            out[k] = float((p[m] == k).mean())
    return out


def _confusion(y, p, n):
    c = np.zeros((n, n), dtype=np.int64)
    np.add.at(c, (y, p), 1)
    return c.tolist()


def predict_arrays(head, data):
    """(predicted speed class, predicted lateral, true speed, true lateral) as numpy."""
    x, v, ys, yl = data
    with torch.no_grad():
        s, l = head(x, v)
    return s.argmax(-1).numpy(), l.argmax(-1).numpy(), ys.numpy(), yl.numpy()


def evaluate(head, data, target_kmh):
    return metrics_from(*predict_arrays(head, data), target_kmh=target_kmh)


def metrics_from(ps, pl, ys, yl, target_kmh):
    rs, rl = _recalls(ys, ps, N_SPEED), _recalls(yl, pl, N_LATERAL)
    stop_pred, stop_true = ps == 0, ys == 0
    moving_l = yl != LAT["keep"]
    return {
        "n": int(len(ys)),
        "speed_acc": float((ps == ys).mean()),
        "speed_within1": float((np.abs(ps - ys) <= 1).mean()),
        "speed_balanced_acc": float(np.mean(list(rs.values()))),
        "speed_mae_kmh": float(np.abs(CLASS_KMH[ps] - target_kmh).mean()),
        "stop_recall": float(stop_pred[stop_true].mean()) if stop_true.any() else None,
        "stop_precision": float(stop_true[stop_pred].mean()) if stop_pred.any() else None,
        "lateral_acc": float((pl == yl).mean()),
        "lateral_balanced_acc": float(np.mean(list(rl.values()))),
        # on ticks whose true action is not keep: the exact action right ...
        "lateral_acc_non_keep": float((pl[moving_l] == yl[moving_l]).mean())
        if moving_l.any() else None,
        # ... and any non-keep action predicted (detection recall)
        "lateral_detect_non_keep": float((pl[moving_l] != LAT["keep"]).mean())
        if moving_l.any() else None,
        "speed_recall_by_class": {str(k): r for k, r in rs.items()},
        "lateral_recall_by_class": {labels.LATERAL_ACTIONS[k]: r for k, r in rl.items()},
        "speed_confusion": _confusion(ys, ps, N_SPEED),
        "lateral_confusion": _confusion(yl, pl, N_LATERAL),
    }


def majority_baseline(train_ys, train_yl, data, target_kmh):
    ys, yl = data[2].numpy(), data[3].numpy()
    ms, ml = np.bincount(train_ys).argmax(), np.bincount(train_yl).argmax()
    return {"speed_acc": float((ys == ms).mean()),
            "speed_mae_kmh": float(np.abs(CLASS_KMH[ms] - target_kmh).mean()),
            "lateral_acc": float((yl == ml).mean()),
            "majority_speed_class": int(ms),
            "majority_lateral": labels.LATERAL_ACTIONS[int(ml)]}


# ---- concept edits -------------------------------------------------------------
def _set_binding(c, kind, gap_bin, ego_mps):
    c["binding_constraint"] = kind
    if kind == "none":
        c["gap_to_binding_object"] = None
        c["time_to_conflict"] = None
        return
    c["gap_to_binding_object"] = gap_bin
    lower = ([0.0] + list(schema.spec("gap_to_binding_object")["edges"]))[gap_bin]
    ttc = lower / ego_mps if ego_mps > 0.1 else float("inf")
    c["time_to_conflict"] = schema.bin_index("time_to_conflict", ttc)


def _edit_gap_closer(c, v):
    if c["binding_constraint"] == "none" or c["gap_to_binding_object"] in (None, 0):
        return None
    _set_binding(c, c["binding_constraint"], c["gap_to_binding_object"] - 1, v)
    return c


def _edit_red_at_line(c, v):
    if c["binding_constraint"] != "none" or c["light_state_ego_lane"] != "none":
        return None
    c["light_state_ego_lane"] = "red"
    c["dist_to_stop_line"] = 0
    _set_binding(c, "red_light", 0, v)
    return c


def _edit_red_to_green(c, v):
    if c["binding_constraint"] != "red_light" or c["light_state_ego_lane"] != "red":
        return None
    c["light_state_ego_lane"] = "green"
    _set_binding(c, "none", None, v)
    return c


def _edit_limit_50_to_80(c, v):
    if c["binding_constraint"] != "none" or c["speed_limit_class"] != "50":
        return None
    c["speed_limit_class"] = "80"
    return c


def _bypass(free):
    def edit(c, v):
        if (c["binding_constraint"] != "none" or c["bypass_required"]
                or c["lane_change_required"] != "none"):
            return None
        c["bypass_required"] = True
        c["lane_change_required"] = "left"
        c["target_lane_free"] = free
        return c
    return edit


EDITS = {
    "gap_closer": (_edit_gap_closer, "not_faster"),
    "red_at_line": (_edit_red_at_line, "stop"),
    "red_to_green": (_edit_red_to_green, "faster"),
    "limit_50_to_80": (_edit_limit_50_to_80, "faster"),
    "bypass_blocked": (_bypass(False), "keep"),
}
# Pairs of edits on the same ticks: (edit expected to go left more, the other)
CONTRASTS = {"bypass_contrast": (_bypass(True), _bypass(False))}
GO_LEFT = [LAT["shift_left"], LAT["change_left"]]


def edit_checks(head, a, m, max_per_edit=2000, seed=SEED):
    """Pass rate of each concept edit on the ticks in mask m."""
    rng = np.random.RandomState(seed)
    idx = np.flatnonzero(m)
    decoded = {i: schema.decode(a["concepts"][i]) for i in idx}
    out = {}
    for name, (fn, expect) in EDITS.items():
        orig, edited, speeds = [], [], []
        for i in idx:
            c = fn(dict(decoded[i]), float(a["ego_speed_mps"][i]))
            if c is None:
                continue
            orig.append(a["concepts"][i])
            edited.append(schema.encode(c))
            speeds.append(a["ego_speed_mps"][i])
        if not orig:
            out[name] = {"n": 0}
            continue
        if len(orig) > max_per_edit:
            keep = rng.choice(len(orig), max_per_edit, replace=False)
            orig = [orig[k] for k in keep]
            edited = [edited[k] for k in keep]
            speeds = [speeds[k] for k in keep]
        v = torch.as_tensor(np.array(speeds, dtype=np.float32))
        with torch.no_grad():
            s0, _ = head(torch.as_tensor(np.stack(orig)), v)
            s1, l1 = head(torch.as_tensor(np.stack(edited)), v)
        e0, e1 = learned_head.expected_kmh(s0).numpy(), learned_head.expected_kmh(s1).numpy()
        if expect == "not_faster":
            ok = e1 <= e0 + EDIT_TOL_KMH
        elif expect == "not_slower":
            ok = e1 >= e0 - EDIT_TOL_KMH
        elif expect == "faster":
            ok = e1 > e0 + EDIT_TOL_KMH
        elif expect == "stop":
            ok = s1.argmax(-1).numpy() == 0
        else:
            ok = l1.argmax(-1).numpy() == LAT["keep"]
        out[name] = {"n": len(orig), "pass": float(ok.mean()),
                     "mean_delta_kmh": float((e1 - e0).mean())}
    for name, (fn_a, fn_b) in CONTRASTS.items():
        xa, xb, speeds = [], [], []
        for i in idx:
            ca = fn_a(dict(decoded[i]), float(a["ego_speed_mps"][i]))
            cb = fn_b(dict(decoded[i]), float(a["ego_speed_mps"][i]))
            if ca is None or cb is None:
                continue
            xa.append(schema.encode(ca))
            xb.append(schema.encode(cb))
            speeds.append(a["ego_speed_mps"][i])
        if not xa:
            out[name] = {"n": 0}
            continue
        if len(xa) > max_per_edit:
            keep = rng.choice(len(xa), max_per_edit, replace=False)
            xa, xb = [xa[k] for k in keep], [xb[k] for k in keep]
            speeds = [speeds[k] for k in keep]
        v = torch.as_tensor(np.array(speeds, dtype=np.float32))
        with torch.no_grad():
            pa = torch.softmax(head(torch.as_tensor(np.stack(xa)), v)[1], -1)[:, GO_LEFT].sum(-1)
            pb = torch.softmax(head(torch.as_tensor(np.stack(xb)), v)[1], -1)[:, GO_LEFT].sum(-1)
        out[name] = {"n": len(xa), "pass": float((pa > pb).float().mean()),
                     "mean_delta_p_left": float((pa - pb).mean())}
    return out


# ---- driver --------------------------------------------------------------------
def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, prefix + k + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[prefix + k] = v
    return out


SUMMARY_KEYS = ["test.speed_acc", "test.speed_within1", "test.speed_balanced_acc",
                "test.speed_mae_kmh", "test.stop_recall", "test.stop_precision",
                "test.lateral_acc", "test.lateral_balanced_acc",
                "test.lateral_acc_non_keep", "test.lateral_detect_non_keep"] + \
               ["edits.{}.pass".format(e) for e in list(EDITS) + list(CONTRASTS)]


def run(ds_dir, out_dir, variants=None, folds=None, weight_mode="none", seed=SEED, log=print):
    a, manifest = load_dataset(ds_dir)
    n_folds = manifest["n_folds"]
    folds = list(range(n_folds)) if folds is None else folds
    variants = variants or list(VARIANTS)
    results = {"dataset": os.path.abspath(ds_dir), "schema_hash": manifest["schema_hash"],
               "class_weight": weight_mode, "seed": seed, "folds": folds, "variants": {}}
    for name in variants:
        kind, use_speed = VARIANTS[name]
        per_fold, pooled = [], {"ps": [], "pl": [], "ys": [], "yl": [], "kmh": [],
                                "base_s": [], "base_l": []}
        edit_tot = {}
        for k in folds:
            t0 = time.time()
            tr, va, te = fold_masks(a, k, n_folds)
            train, val, test = tensors(a, tr), tensors(a, va), tensors(a, te)
            log("{} fold {}: train {} val {} test {} ticks".format(
                name, k, int(tr.sum()), int(va.sum()), int(te.sum())))
            head, info = train_one(kind, use_speed, train, val, weight_mode, seed, log)
            preds = predict_arrays(head, test)
            for key, arr in zip(("ps", "pl", "ys", "yl"), preds):
                pooled[key].append(arr)
            pooled["kmh"].append(a["target_speed_kmh"][te])
            m = {"fold": k, "train": info,
                 "val": evaluate(head, val, a["target_speed_kmh"][va]),
                 "test": metrics_from(*preds, target_kmh=a["target_speed_kmh"][te]),
                 "baseline": majority_baseline(train[2].numpy(), train[3].numpy(), test,
                                               a["target_speed_kmh"][te]),
                 "edits": edit_checks(head, a, te, seed=seed),
                 "test_routes": sorted(int(r) for r in np.unique(a["route"][te]))}
            d = os.path.join(out_dir, name, "fold{}".format(k))
            os.makedirs(d, exist_ok=True)
            learned_head.save(head, os.path.join(d, "head.pt"),
                              {"variant": name, "fold": k, "dataset": os.path.abspath(ds_dir)})
            with open(os.path.join(d, "metrics.json"), "w") as f:
                json.dump(m, f, indent=1)
            log("    test speed acc {:.3f} (majority {:.3f}), lateral acc {:.3f}, {:.0f} s".format(
                m["test"]["speed_acc"], m["baseline"]["speed_acc"], m["test"]["lateral_acc"],
                time.time() - t0))
            per_fold.append(_flatten(m))
            nt = int(te.sum())
            pooled["base_s"].append(m["baseline"]["speed_acc"] * nt)
            pooled["base_l"].append(m["baseline"]["lateral_acc"] * nt)
            for e, r in m["edits"].items():
                if r.get("n"):
                    t = edit_tot.setdefault(e, [0.0, 0])
                    t[0] += r["pass"] * r["n"]
                    t[1] += r["n"]
        cat = {k: np.concatenate(v) for k, v in pooled.items() if k in ("ps", "pl", "ys", "yl", "kmh")}
        pool = _flatten({"test": metrics_from(cat["ps"], cat["pl"], cat["ys"], cat["yl"],
                                              cat["kmh"])})
        n_all = len(cat["ys"])
        pool["baseline.speed_acc"] = sum(pooled["base_s"]) / n_all
        pool["baseline.lateral_acc"] = sum(pooled["base_l"]) / n_all
        for e, (passed, n) in edit_tot.items():
            pool["edits.{}.pass".format(e)] = passed / n
        summary = {}
        for key in SUMMARY_KEYS + ["baseline.speed_acc", "baseline.lateral_acc"]:
            vals = [f[key] for f in per_fold if f.get(key) is not None]
            if vals:
                summary[key] = {"pooled": pool.get(key), "mean": float(np.mean(vals)),
                                "sd": float(np.std(vals)), "n_folds": len(vals)}
        results["variants"][name] = summary
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    return results


def table(results):
    names = list(results["variants"])
    keys = SUMMARY_KEYS + ["baseline.speed_acc", "baseline.lateral_acc"]
    lines = ["{:34s}".format("") + "".join("{:>22s}".format(n) for n in names)]
    for key in keys:
        cells = []
        for n in names:
            s = results["variants"][n].get(key)
            cells.append("{:>22s}".format("-" if s is None else "{:.3f} ({:.2f}±{:.2f})".format(
                s["pooled"], s["mean"], s["sd"])))
        lines.append("{:34s}".format(key) + "".join(cells))
    lines.append("pooled out of fold (fold mean ± sd)")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("dataset_dir", help="a dataset.py output directory")
    p.add_argument("out_dir")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--folds", default="all", help="all, or comma-separated fold ids")
    p.add_argument("--class_weight", choices=["none", "sqrt"], default="none")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)
    folds = None if args.folds == "all" else [int(f) for f in args.folds.split(",")]
    res = run(args.dataset_dir, args.out_dir, args.variants.split(","), folds,
              args.class_weight, args.seed)
    print(table(res))


if __name__ == "__main__":
    main()
