"""The direct concept predictor: a small head per concept on SimLingo's features, scored on held-out routes.

STAGE4_DESIGN.md, section 7 (the direct form). Per tick the heads read:
- one feature set of SimLingo's (encode_simlingo.py; named as feature_set says)
  on each frame of the tick's clip, the frames the table names in
  clip_ticks: the tick's own and one 0.5 s earlier (predictor_data.CLIP,
  CLIP_STEP_S), since closing rate and time to conflict need motion. These
  are the frames the visible labels were computed from. The set "none"
  reads no frame: the no-image baseline, odometry alone;
- the odometry block (predictor_data.odometry): ego speed, acceleration and
  3 s of speed and heading history.
No navigation: the route could tell the predictor which scenario script it is
in (section 7).

They output the 15 concepts in slot layout (53), one head per concept, linear
or one hidden layer, trained on one label set of the table
(predictor_data.py): visible_camera by default (rule 1), visible_lidar,
visible_both or full. Not the table's PDM-Lite labels (pdm) yet: a predictor
could match them by recognising the scenario script, and rule 2's check for
that (section 3) isn't built. Losses follow the slot type:
- categorical: cross-entropy over its values;
- binary and ordinal: binary cross-entropy per slot (an ordinal's thermometer
  slots: slot j is on when the bin is above j);
- n/a: its own binary cross-entropy; the value slots' loss counts only ticks
  that have a value;
- unknown (NaN slots, predictor_data.unknown_where_hidden: what decides the
  concept is out of view): the tick counts for that concept's loss and scores
  not at all, and for the other concepts as usual.
The heads share no parameters, so training them together is training each
alone. Each head keeps the weight decay and epoch with its lowest loss on the
validation fold.

The shared head ("shared") is the usual concept-bottleneck layer instead:
VLG-CBM's concept layer with one hidden layer (its ConceptLayer: Linear to
the slots, ReLU, Linear slots to slots), one layer for every concept. Trained as VLG-CBM
trains it: one loss summed over the concepts, Adam, and the one weight decay
and epoch with the lowest summed validation loss. (LF-CBM's concept layer is
a single linear layer, which as a joint layer is the linear heads above.)
It keeps this file's input standardisation, losses, learning rate, batch and
epochs; VLG-CBM's positive-example weighting isn't used, as the other heads
don't use it. Against the linear heads it differs in two ways at once, a
hidden ReLU layer and sharing across concepts, so the comparison is of two
architectures (per-concept linear probes against the usual concept layer),
not of sharing alone; that would need per-concept hidden layers of matching
size (Codex review, 2026-12-15).

Splits, as the taxonomy experiment's (taxonomy_train.fold_sets): route, family
and town folds; fold k is test, fold k + 1 validation, the rest training.
Every tick is predicted once, by heads that never saw its route.

Metrics, per concept (measurement 1): accuracy; balanced accuracy, the mean
recall over its values, since most concepts are rare (a predictor that always
says "no pedestrian" is right on most ticks); the majority value's share; for
ordinals the share within one bin. Each is split by the distance to the
concept's referent on the full Scene (DISTANCE_OF), and scored against the
training labels and against the full Scene's labels (what hiding costs).
speed_limit_class and junction_phase are computed on the deployed side
(section 4), so they are reported apart. Also the share of ticks whose
predicted concepts break schema.validate (a gap with no binding constraint,
say): a direct predictor can say impossible things, a modular one can't.

Every feature set is scored on the same rows: ticks with labels and every
clip frame encoded, whatever the set reads.

Output (out_dir/<labels>/<features>/<split>/): <head>.npz with the slot
probabilities of every scored tick (N, 53), its route and tick, and what each
fold picked; <head>_metrics.json.
"""

import argparse
import collections
import glob
import json
import os
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from closed_loop import schema
from closed_loop.taxonomy_train import SPLITS, fold_sets, standardise

LABEL_SETS = ("visible_camera", "visible_lidar", "visible_both", "full")
COMPUTED = ("speed_limit_class", "junction_phase")      # read from the SD map and odometry when deployed
# (hidden width, weight decay). Held-out routes want strong decay: with the taxonomy experiment's
# object list standing in for image features, a linear grid ending at 1e-2 had 70 of 75 heads
# (concept x route fold) at its top; this one centres the picks (51 of 75 at 1e-1) and lifted
# route-fold accuracy. The MLP's picks on this grid spread over all four values.
HEAD_CONFIGS = {"linear": [(None, wd) for wd in (1e-3, 1e-2, 1e-1, 1.0)],
                "mlp": [(256, wd) for wd in (1e-4, 1e-3, 1e-2, 1e-1)],
                # the shared layer (SharedConceptLayer): VLG-CBM's weight decay (1e-5) up to the linear heads' strongest
                "shared": [(schema.N_SLOTS, wd) for wd in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)]}
DROPOUT = 0.1
# The budget: this table is small (~3,500 ticks, a few optimizer steps per epoch at this batch), so
# early stopping, not the epoch cap, must end training. At 1e-3 and 60 epochs (the taxonomy experiment's
# 18,730 ticks) heads on few inputs stopped far short: on the test's synthetic table, linear heads on
# label-plus-noise features reached 0.77 mean accuracy, odometry-sized inputs being the slow case, and the
# shared layer fell short on 16k inputs too. 1e-2 with a cap of 400 reached 0.97 (linear) and 0.93 (shared)
# there, and the same accuracy as before on job-sized 16k inputs (2026-12-15).
LR = 1e-2
BATCH = 512
EPOCHS = 400
PATIENCE = 8
BAND_EDGES_M = (10.0, 20.0, 40.0)
BANDS = ("0-10", "10-20", "20-40", "40+", "none")
DISTANCE_OF = {             # the table's distance (full Scene) a concept's accuracy is split by
    "binding_constraint": "binding_gap_m", "gap_to_binding_object": "binding_gap_m",
    "time_to_conflict": "binding_gap_m", "vru_in_conflict_zone": "vru_gap_m",
    "bypass_required": "obstacle_gap_m", "lane_change_required": "obstacle_gap_m",
    "target_lane_free": "obstacle_gap_m",       # the predictor's lane changes are bypasses only
    "light_state_ego_lane": "dist_to_stop_line_m", "dist_to_stop_line": "dist_to_stop_line_m",
    "stop_sign_pending": "stop_sign_gap_m", "lead_closing_rate": "lead_gap_m",
}
WIDTHS = [len(schema._slot_names(c)) for c in schema.CONCEPTS]
OFFSETS = [schema._OFFSETS[c["name"]] for c in schema.CONCEPTS]


# ---- inputs --------------------------------------------------------------------------
def feature_set(cache, name):
    """(M, D) float32: one named feature set from an encode_simlingo cache.
    "none": no features (D = 0); "image": the whole-image average of the image
    tokens; "image_regions": that and the GRID region averages; "<kind>@<layer>"
    with kind prompt_end, route_queries or speed_queries: the language model's
    hidden state at that layer (encode_simlingo.LAYERS). Joined with "+"."""
    parts = []
    for n in name.split("+"):
        if n == "none":
            parts.append(np.zeros((len(cache["tick"]), 0), np.float32))
        elif n == "image":
            parts.append(cache["image"][:, 0])
        elif n == "image_regions":
            parts.append(cache["image"].reshape(len(cache["image"]), -1))
        else:
            kind, layer = n.split("@")
            parts.append(cache[kind][:, list(cache["layers"]).index(int(layer))])
    return np.concatenate(parts, 1).astype(np.float32)


def load_features(features_dir, name):
    """{route: (ticks (M,), features (M, D) float32)}: one feature set
    (feature_set) from every route's cache. Every cache must come from the
    same SimLingo settings."""
    out, settings = {}, None
    for p in sorted(glob.glob(os.path.join(features_dir, "*.npz"))):
        z = np.load(p)
        key = json.loads(str(z["key"]))
        for k in ("frames", "scene_log"):
            key.pop(k)
        if settings is not None and key != settings:
            raise ValueError("{} was encoded with {}, other caches with {}".format(p, key, settings))
        settings = key
        out[int(os.path.basename(p)[:-4])] = (z["tick"], feature_set(z, name))
    return out


def scored_rows(table, feats, y):
    """Table rows that have a label in y (some concept not NaN) and every frame of their clip in feats."""
    ok = ~np.isnan(y).all(1) & (table["clip_ticks"] >= 0).all(1)
    for i in np.flatnonzero(ok):
        r = int(table["route"][i])
        ok[i] = r in feats and np.isin(table["clip_ticks"][i], feats[r][0]).all()
    return np.flatnonzero(ok)


def design(table, feats, rows):
    """X (len(rows), CLIP x D + odometry): the features of the row's clip frames
    (the table's clip_ticks, newest first), then the odometry block."""
    X = None
    for r in np.unique(table["route"][rows]):
        idx = rows[table["route"][rows] == r]
        ticks, f = feats[int(r)]
        clip = table["clip_ticks"][idx]
        parts = [f[np.searchsorted(ticks, clip[:, k])] for k in range(clip.shape[1])]
        parts.append(table["odometry"][idx])
        x = np.concatenate([np.asarray(p, np.float32) for p in parts], 1)
        if X is None:
            X = np.zeros((len(rows), x.shape[1]), np.float32)
        X[np.searchsorted(rows, idx)] = x
    return X


# ---- heads ---------------------------------------------------------------------------
class ConceptHeads(nn.Module):
    """One head per concept on the standardised input: linear (hidden=None) or
    one hidden layer. forward returns each concept's logits, in slot layout."""

    def __init__(self, n_in, mu, sd, hidden=None):
        super(ConceptHeads, self).__init__()
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
        self.heads = nn.ModuleList(
            nn.Linear(n_in, w) if hidden is None else
            nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(hidden, w))
            for w in WIDTHS)

    def forward(self, x):
        h = (x - self.mu) / self.sd
        return [m(h) for m in self.heads]


class SharedConceptLayer(nn.Module):
    """One layer for every concept, on the standardised input: VLG-CBM's
    ConceptLayer with one hidden layer (Linear to the 53 slots, ReLU, Linear
    53 to 53). forward returns each concept's logits, in slot layout, as
    ConceptHeads does."""

    def __init__(self, n_in, mu, sd):
        super(SharedConceptLayer, self).__init__()
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
        self.layer = nn.Sequential(nn.Linear(n_in, schema.N_SLOTS), nn.ReLU(),
                                   nn.Linear(schema.N_SLOTS, schema.N_SLOTS))

    def forward(self, x):
        z = self.layer((x - self.mu) / self.sd)
        return [z[:, o:o + w] for o, w in zip(OFFSETS, WIDTHS)]


def concept_loss(c, z, y):
    """One concept's mean loss: z its logits, y its true slots, both (B, width).
    Rows where the concept is unknown (NaN slots) don't count."""
    known = ~torch.isnan(y).any(1)
    z, y = z[known], y[known]
    loss = z.new_zeros(())
    if not len(y):
        return loss
    if c["na"]:
        loss = F.binary_cross_entropy_with_logits(z[:, -1], y[:, -1])
        has = y[:, -1] < 0.5
        z, y = z[has, :-1], y[has, :-1]
    if len(y):
        if c["type"] == "categorical":
            loss = loss + F.cross_entropy(z, y.argmax(1))
        else:
            loss = loss + F.binary_cross_entropy_with_logits(z, y)
    return loss


def logits(model, x, device):
    """Each concept's logits for every row of x (CPU), in eval mode."""
    model.eval()
    out = [[] for _ in WIDTHS]
    with torch.no_grad():
        for xb in x.split(4096):
            for k, z in enumerate(model(xb.to(device))):
                out[k].append(z.cpu())
    return [torch.cat(z) for z in out]


def slot_probs(zs):
    """Logits -> slot activations (N, 53): a categorical's values by softmax,
    every other slot by sigmoid."""
    out = []
    for c, z in zip(schema.CONCEPTS, zs):
        if c["type"] == "categorical":
            n = len(c["values"])
            out.append(torch.cat([torch.softmax(z[:, :n], 1), torch.sigmoid(z[:, n:])], 1))
        else:
            out.append(torch.sigmoid(z))
    return torch.cat(out, 1).numpy()


def fit(tr, va, mu, sd, configs, seed, device):
    """Train every concept's head under each config; per concept keep the
    config and epoch with the lowest validation loss. tr, va: (x, y) CPU
    tensors. Returns (model, [(hidden, wd, epoch) per concept], [val loss per concept]);
    epoch (from 1) is the kept one: near 1 or at EPOCHS says the budget is off."""
    (x, y), (xv, yv) = tr, va
    for c, o in zip(schema.CONCEPTS, OFFSETS):     # an all-unknown fold would select on a loss of 0
        if torch.isnan(y[:, o]).all() or torch.isnan(yv[:, o]).all():
            raise ValueError("{} has no known labels in the training or validation fold".format(c["name"]))
    n = len(WIDTHS)
    best = [(float("inf"), None, None)] * n         # (val loss, head state, config) per concept
    for hidden, wd in configs:
        torch.manual_seed(seed)
        model = ConceptHeads(x.shape[1], mu, sd, hidden).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=wd)
        g = torch.Generator().manual_seed(seed)
        top = [(float("inf"), None, None)] * n      # this config's best per concept: (val loss, state, epoch)
        bad = 0
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for idx in torch.randperm(len(x), generator=g).split(BATCH):
                xb, yb = x[idx].to(device), y[idx].to(device)
                loss = sum(concept_loss(c, z, yb[:, o:o + w]) for c, z, o, w
                           in zip(schema.CONCEPTS, model(xb), OFFSETS, WIDTHS))
                opt.zero_grad()
                loss.backward()
                opt.step()
            zs = logits(model, xv, device)
            improved = False
            for k, (c, o, w) in enumerate(zip(schema.CONCEPTS, OFFSETS, WIDTHS)):
                v = float(concept_loss(c, zs[k], yv[:, o:o + w]))
                if v < top[k][0] - 1e-4:
                    top[k] = (v, {name: t.detach().cpu().clone() for name, t in model.heads[k].state_dict().items()},
                              epoch)
                    improved = True
            bad = 0 if improved else bad + 1
            if bad >= PATIENCE:
                break
        for k in range(n):
            if top[k][0] < best[k][0]:
                best[k] = (top[k][0], top[k][1], (hidden, wd, top[k][2]))
    model = ConceptHeads(x.shape[1], mu, sd, configs[0][0])
    for k in range(n):
        model.heads[k].load_state_dict(best[k][1])
    return model.to(device), [b[2] for b in best], [b[0] for b in best]


def fit_shared(tr, va, mu, sd, configs, seed, device):
    """Train the shared layer (SharedConceptLayer) under each config; keep the
    one config and epoch with the lowest validation loss summed over the
    concepts, as VLG-CBM keeps its concept layer's best validation epoch.
    Returns what fit returns: every concept gets the same config, and its own
    validation loss at the kept epoch."""
    (x, y), (xv, yv) = tr, va
    for c, o in zip(schema.CONCEPTS, OFFSETS):     # an all-unknown fold would select on a loss of 0
        if torch.isnan(y[:, o]).all() or torch.isnan(yv[:, o]).all():
            raise ValueError("{} has no known labels in the training or validation fold".format(c["name"]))
    best = (float("inf"), None, None, None)         # (summed val loss, state, config, val loss per concept)
    for hidden, wd in configs:
        torch.manual_seed(seed)
        model = SharedConceptLayer(x.shape[1], mu, sd).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=wd)
        g = torch.Generator().manual_seed(seed)
        top, bad = float("inf"), 0                  # this config's best summed val loss
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for idx in torch.randperm(len(x), generator=g).split(BATCH):
                xb, yb = x[idx].to(device), y[idx].to(device)
                loss = sum(concept_loss(c, z, yb[:, o:o + w]) for c, z, o, w
                           in zip(schema.CONCEPTS, model(xb), OFFSETS, WIDTHS))
                opt.zero_grad()
                loss.backward()
                opt.step()
            zs = logits(model, xv, device)
            v = [float(concept_loss(c, z, yv[:, o:o + w]))
                 for c, z, o, w in zip(schema.CONCEPTS, zs, OFFSETS, WIDTHS)]
            if sum(v) < top - 1e-4:
                top, bad = sum(v), 0
                if top < best[0]:
                    best = (top, {name: t.detach().cpu().clone() for name, t in model.state_dict().items()},
                            (hidden, wd, epoch), v)
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    model = SharedConceptLayer(x.shape[1], mu, sd)
    model.load_state_dict(best[1])
    return model.to(device), [best[2]] * len(WIDTHS), best[3]


# ---- metrics -------------------------------------------------------------------------
def values(slots):
    """{concept: [decoded value per row]}."""
    out = {c: [] for c in schema.NAMES}
    for x in slots:
        for c, v in schema.decode(x).items():
            out[c].append(v)
    return out


def scores(true, pred):
    """n, accuracy, balanced accuracy (mean recall over the true values present),
    and the majority value's share."""
    n = len(true)
    if not n:
        return {"n": 0}
    hit = [a == b for a, b in zip(true, pred)]
    by_value = collections.defaultdict(list)
    for a, h in zip(true, hit):
        by_value[a].append(h)
    return {"n": n, "accuracy": float(np.mean(hit)),
            "balanced_accuracy": float(np.mean([np.mean(h) for h in by_value.values()])),
            "majority": max(len(h) for h in by_value.values()) / n}


def band_of(d):
    if np.isnan(d):
        return "none"
    return BANDS[int(np.searchsorted(BAND_EDGES_M, d, side="right"))]


def concept_metrics(true_slots, pred_slots, distances):
    """Per concept: scores overall and by distance band, and for ordinals the
    share within one bin (n/a must match exactly). distances: {table key: (N,)}."""
    t, p = values(np.nan_to_num(true_slots)), values(pred_slots)
    out = {}
    for c, o in zip(schema.CONCEPTS, OFFSETS):
        name = c["name"]
        known = ~np.isnan(true_slots[:, o])          # unknown ticks aren't scored for this concept
        t[name] = [v for v, k in zip(t[name], known) if k]
        p[name] = [v for v, k in zip(p[name], known) if k]
        dist = {key: d[known] for key, d in distances.items()}
        m = dict(scores(t[name], p[name]), computed=name in COMPUTED)
        if c["type"] == "ordinal":
            m["within_one"] = float(np.mean([
                (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= 1)
                for a, b in zip(t[name], p[name])]))
        if name in DISTANCE_OF:
            bands = [band_of(d) for d in dist[DISTANCE_OF[name]]]
            m["bands"] = {b: scores([a for a, bb in zip(t[name], bands) if bb == b],
                                    [a for a, bb in zip(p[name], bands) if bb == b]) for b in BANDS}
        out[name] = m
    return out


def invalid_share(pred_slots):
    """Share of rows whose decoded concepts break schema.validate."""
    bad = 0
    for x in pred_slots:
        try:
            schema.validate(schema.decode(x))
        except ValueError:
            bad += 1
    return bad / max(1, len(pred_slots))


# ---- driver --------------------------------------------------------------------------
def run(table, feats, labels, features, split, head, out_dir, args, device, log=print):
    rows = scored_rows(table, feats, table[labels])
    if not len(rows):
        raise ValueError("no rows with {} labels and frames".format(labels))
    X = torch.as_tensor(design(table, feats, rows))
    Y = torch.as_tensor(table[labels][rows])
    folds = table[SPLITS[split]][rows]
    ids = sorted(int(f) for f in np.unique(folds))
    P = np.zeros((len(rows), schema.N_SLOTS), np.float32)
    picked = {}
    for k in ids:
        t0 = time.time()
        tr, va, te = fold_sets(folds, k, ids)
        mu, sd = standardise(X[tr].numpy())
        fit_heads = fit_shared if head == "shared" else fit
        model, cfgs, losses = fit_heads((X[tr], Y[tr]), (X[va], Y[va]), mu, sd, HEAD_CONFIGS[head], args.seed, device)
        P[te] = slot_probs(logits(model, X[te], device))
        picked[k] = {n: {"hidden": h, "wd": wd, "epoch": ep, "val_loss": v}
                     for n, (h, wd, ep), v in zip(schema.NAMES, cfgs, losses)}
        epochs = [ep for _, _, ep in cfgs]
        log("{} {} {} {} fold {}: {} train, {} val, {} test rows, kept epochs {}-{}, {:.0f} s".format(
            labels, features, split, head, k, int(tr.sum()), int(va.sum()), int(te.sum()),
            min(epochs), max(epochs), time.time() - t0))
    d = os.path.join(out_dir, labels, features, split)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, head + ".npz"), probs=P, route=table["route"][rows],
                        tick=table["tick"][rows], picked=json.dumps({str(k): v for k, v in picked.items()}))
    distances = {k: table[k][rows] for k in set(DISTANCE_OF.values())}
    metrics = {"rows": int(len(rows)), "invalid_share": invalid_share(P),
               "against": {lab: concept_metrics(table[lab][rows], P, distances)
                           for lab in dict.fromkeys([labels, "full"])}}
    with open(os.path.join(d, head + "_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    return metrics


def report(metrics, labels):
    """One line per concept: the ticks it is scored on (known), accuracy, balanced
    accuracy, majority share, against the training labels and against the full
    Scene's."""
    m, full = metrics["against"][labels], metrics["against"]["full"]
    lines = ["{} ticks; {:.1%} of them with impossible concept combinations".format(
        metrics["rows"], metrics["invalid_share"]),
        "{:<26} {:>6} {:>6} {:>8} {:>8} {:>9}  {:>8} {:>8}".format(
            "concept", "", "n", "acc", "bal acc", "majority", "acc full", "bal full")]
    for c in schema.NAMES:
        a, b = m[c], full[c]
        if not a["n"] or not b["n"]:
            lines.append("{:<26} {:>6} {:>6}  no ticks to score".format(c, "", a["n"]))
            continue
        lines.append("{:<26} {:>6} {:>6} {:>8.3f} {:>8.3f} {:>9.3f}  {:>8.3f} {:>8.3f}".format(
            c, "comp" if a["computed"] else "", a["n"], a["accuracy"], a["balanced_accuracy"],
            a["majority"], b["accuracy"], b["balanced_accuracy"]))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("table_dir", help="predictor_data.py output")
    p.add_argument("features_dir", help="encode_simlingo.py output")
    p.add_argument("out_dir")
    p.add_argument("--labels", default="visible_camera", choices=LABEL_SETS)
    p.add_argument("--features", default="none,image",
                   help="comma-separated feature sets (feature_set), one run each")
    p.add_argument("--splits", default=",".join(SPLITS))
    p.add_argument("--heads", default=",".join(HEAD_CONFIGS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="torch threads (0: torch's default)")
    args = p.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(os.path.join(args.table_dir, "table.npz"))
    table = {k: z[k] for k in z.files}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "config_{}.json".format(args.labels)), "w") as f:
        json.dump({"args": vars(args), "head_configs": HEAD_CONFIGS, "lr": LR, "batch": BATCH,
                   "epochs": EPOCHS, "patience": PATIENCE, "dropout": DROPOUT}, f, indent=1)
    for features in args.features.split(","):
        feats = load_features(args.features_dir, features)
        for split in args.splits.split(","):
            for head in args.heads.split(","):
                metrics = run(table, feats, args.labels, features, split, head, args.out_dir, args, device)
                print("\n{} {} {} {}\n{}".format(args.labels, features, split, head,
                                                  report(metrics, args.labels)), flush=True)


if __name__ == "__main__":
    main()
