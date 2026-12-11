"""The taxonomy experiment: train every arm's heads on every split, and save out-of-fold predictions.

STAGE4_DESIGN.md, sections 5 and 6. Input: a taxonomy_data.py build. For each
arm, split and head, the routes of fold k are test, fold k+1 (cyclically)
validation, the rest training; every tick is predicted once, by the head
that never saw its route.

Inputs to every head: the shared navigation block, the arm's features, and
in the "+speed" variants ego speed and acceleration. The navigation block
and ego speed sit outside the taxonomy: no budget counts or penalises them.
Columns are standardised with the training routes' mean and sd.

Heads (each predicts PDM-Lite's speed class and lateral action, with the sum
of the two cross-entropies, as stage 3):
- linear: multinomial logistic, L2 picked from LINEAR_WD on validation;
- mlp: two hidden layers, width and weight decay picked from MLP_GRID on
  validation, early stopping;
- group<k>: a linear head that may read k named variables per output class
  (the group budget). A group-lasso path, from the largest penalty down,
  orders the arm's groups for each class by when they enter; the first k
  are kept and the head is refit on them alone, its L2 picked from
  LINEAR_WD on validation like the linear head's (so group15 on named_pdm or named_rules,
  which keeps all 15 groups, is the linear head);
- scalar<m>: the same with every column its own group: m nonzero weights per
  class (the scalar budget, VLG-CBM's NEC).

Seeds: linear and budgeted heads are deterministic, so only the random arm, whose
random projection depends on the seed, gets one run per seed; the MLP gets
one run per seed for every arm.

Output (out_dir):
    oof/<arm>/<split>/<head><variant>_seed<s>.npz   speed and lateral
        probabilities for every tick (N, 11) and (N, 5), plus for budgeted
        heads the groups each class read, per fold
    heads/<arm>/<split>/<head><variant>_seed<s>_fold<k>.pt   fold heads,
        with their standardisation, for the edit tests (world_edits.py)
    config_<arms>.json
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from closed_loop import taxonomies
from closed_loop.learned_head import N_LATERAL, N_SPEED

SPLITS = {"route": "fold_route", "family": "fold_family", "town": "fold_town"}
HEADS = ("linear", "mlp", "group", "scalar")
VARIANTS = ("", "+speed")
LINEAR_WD = (1e-4, 1e-3, 1e-2)
MLP_GRID = ((64, 1e-4), (64, 1e-3), (256, 1e-4), (256, 1e-3))
MLP_LR = 3e-3
MLP_BATCH = 512
MLP_EPOCHS = 60
MLP_PATIENCE = 8
GROUP_K = (5, 10, 15)
SCALAR_M = (5, 15, 30)
PATH_STEPS = 20              # penalties on the path, log-spaced ...
PATH_RATIO = 1e-3            # ... from the largest down to this fraction of it
PATH_ITERS = 100             # proximal-gradient steps per penalty
SEEDS = (0, 1, 2)
SPEED_SCALE, ACCEL_SCALE = 10.0, 5.0


# ---- data ------------------------------------------------------------------------
def load(data_dir):
    a = np.load(os.path.join(data_dir, "taxonomy.npz"))
    return {k: a[k] for k in a.files}


def arm_features(a, arm, seed):
    """(features (N, p), groups) of an arm's taxonomy part."""
    _, groups = taxonomies.arm_layout(arm)
    if arm == "nav_only":
        return np.zeros((len(a["route"]), 0), np.float32), groups
    if arm == "random":
        return taxonomies.random_features(a["objects"], taxonomies.RANDOM_SEEDS[seed]), groups
    return a[arm], groups


def design(a, arm, seed, use_speed):
    """(X, column names, free columns, groups with columns shifted into X).

    X = [nav | taxonomy | ego speed, accel]; free columns are the nav block
    and ego speed, which budgets neither count nor penalise.
    """
    tax, groups = arm_features(a, arm, seed)
    names = list(taxonomies.NAV_NAMES) + taxonomies.arm_layout(arm)[0]
    parts = [a["nav"], tax]
    n_nav = a["nav"].shape[1]
    free = list(range(n_nav))
    if use_speed:
        parts.append(np.stack([a["ego_speed_mps"] / SPEED_SCALE,
                               a["ego_accel_mps2"] / ACCEL_SCALE], 1))
        free += [n_nav + tax.shape[1], n_nav + tax.shape[1] + 1]
        names += ["ego_speed", "ego_accel"]
    X = np.concatenate(parts, 1).astype(np.float32)
    groups = [(g, [n_nav + c for c in cols]) for g, cols in groups]
    return X, names, free, groups


def fold_sets(folds, k, ids):
    """Masks (train, val, test) for fold k; val is the next fold id, cyclically."""
    nxt = ids[(ids.index(k) + 1) % len(ids)]
    test, val = folds == k, folds == nxt
    return ~(test | val), val, test


# ---- heads -----------------------------------------------------------------------
class Head(nn.Module):
    """Linear (hidden=None) or two-hidden-layer MLP, with speed and lateral outputs.

    mu, sd standardise the input; masks (linear only) zero the weights a
    budgeted head may not use.
    """

    def __init__(self, n_in, mu, sd, hidden=None, masks=None, dropout=0.1):
        super(Head, self).__init__()
        self.config = {"n_in": n_in, "hidden": hidden}
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
        if hidden is None:
            self.trunk, d = nn.Identity(), n_in
        else:
            self.trunk = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                       nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
            d = hidden
        self.speed = nn.Linear(d, N_SPEED)
        self.lateral = nn.Linear(d, N_LATERAL)
        ms, ml = masks if masks is not None else (torch.ones(N_SPEED, d), torch.ones(N_LATERAL, d))
        self.register_buffer("mask_s", torch.as_tensor(ms, dtype=torch.float32))
        self.register_buffer("mask_l", torch.as_tensor(ml, dtype=torch.float32))

    def forward(self, x):
        h = self.trunk((x - self.mu) / self.sd)
        return (F.linear(h, self.speed.weight * self.mask_s, self.speed.bias),
                F.linear(h, self.lateral.weight * self.mask_l, self.lateral.bias))

    def weights(self):
        return [self.speed.weight, self.lateral.weight]


def standardise(X):
    mu = X.mean(0)
    sd = X.std(0)
    return mu, np.where(sd > 1e-6, sd, 1.0)


def loss_of(head, x, ys, yl):
    s, l = head(x)
    return F.cross_entropy(s, ys) + F.cross_entropy(l, yl)


def fit_lbfgs(head, x, ys, yl, wd, max_iter=300):
    """Full-batch L-BFGS on the loss plus wd * squared weights (not biases)."""
    opt = torch.optim.LBFGS(head.parameters(), lr=1.0, max_iter=max_iter,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-6)

    def closure():
        opt.zero_grad()
        loss = loss_of(head, x, ys, yl) + wd * ((head.speed.weight * head.mask_s) ** 2).sum() \
            + wd * ((head.lateral.weight * head.mask_l) ** 2).sum()
        if head.config["hidden"] is not None:
            loss = loss + wd * sum((m.weight ** 2).sum() for m in head.trunk if isinstance(m, nn.Linear))
        loss.backward()
        return loss
    opt.step(closure)
    return head


def val_loss(head, x, ys, yl):
    head.eval()
    with torch.no_grad():
        return float(loss_of(head, x, ys, yl))


def fit_linear(tr, va, mu, sd, masks=None, wds=LINEAR_WD):
    best = None
    for wd in wds:
        torch.manual_seed(0)
        head = fit_lbfgs(Head(tr[0].shape[1], mu, sd, masks=masks), *tr, wd)
        v = val_loss(head, *va)
        if best is None or v < best[1]:
            best = (head, v, {"wd": wd})
    return best


def fit_mlp(tr, va, mu, sd, seed):
    best = None
    x, ys, yl = tr
    for hidden, wd in MLP_GRID:
        torch.manual_seed(seed)
        head = Head(x.shape[1], mu, sd, hidden=hidden)
        opt = torch.optim.Adam(head.parameters(), lr=MLP_LR, weight_decay=wd)
        g = torch.Generator().manual_seed(seed)
        top, state, bad = float("inf"), None, 0
        for _ in range(MLP_EPOCHS):
            head.train()
            for idx in torch.randperm(len(x), generator=g).split(MLP_BATCH):
                opt.zero_grad()
                loss_of(head, x[idx], ys[idx], yl[idx]).backward()
                opt.step()
            v = val_loss(head, *va)
            if v < top - 1e-4:
                top, bad = v, 0
                state = {k: t.clone() for k, t in head.state_dict().items()}
            else:
                bad += 1
                if bad >= MLP_PATIENCE:
                    break
        head.load_state_dict(state)
        if best is None or top < best[1]:
            best = (head, top, {"hidden": hidden, "wd": wd})
    return best


# ---- budgets: group-lasso path, then refit ---------------------------------------
def entry_order(x, ys, yl, groups, mu, sd):
    """For each output class (11 speed, then 5 lateral), the arm's group
    indices in the order they enter a group-lasso path.

    Proximal gradient (FISTA) on the loss plus
    lam * sum over classes c and groups g of sqrt(|g|) * ||W[c, g]||,
    for PATH_STEPS penalties from lam_max (where every group is zero) down
    to PATH_RATIO * lam_max, warm-started. Groups that never enter come last,
    by their weight norm at the end.
    """
    n_in = x.shape[1]
    head = Head(n_in, mu, sd)
    with torch.no_grad():
        for w in head.weights():
            w.zero_()
    # G[g, j] = 1 if column j is in group g; columns in no group are free
    G = torch.zeros(len(groups), n_in)
    for g, (_, c) in enumerate(groups):
        G[g, c] = 1.0
    free = (G.sum(0) == 0).float()
    scale = torch.as_tensor([math.sqrt(len(c)) for _, c in groups])
    xs = (x - head.mu) / head.sd
    lip = float(torch.linalg.matrix_norm(xs, 2)) ** 2 / (2.0 * len(xs))
    step = 1.0 / max(lip, 1e-6)

    def grads():
        head.zero_grad()
        loss_of(head, x, ys, yl).backward()
        return [w.grad for w in head.weights()]

    def norms(ws):            # (classes, groups) weight norms, both outputs stacked
        return torch.sqrt(torch.cat(ws, 0) ** 2 @ G.t())

    def shrink(u, lam):       # group soft-threshold of every class row
        f = torch.clamp(1.0 - step * lam * scale / torch.clamp(norms([u]), min=1e-12), min=0.0)
        return u * (f @ G + free)

    n_cls = N_SPEED + N_LATERAL
    if not len(groups):
        return [[] for _ in range(n_cls)]
    lam_max = float((norms(grads()) / scale).max())
    entered = torch.full((n_cls, len(groups)), PATH_STEPS, dtype=torch.long)
    params = [w.detach().clone() for w in head.weights()]
    for j in range(PATH_STEPS):
        lam = lam_max * PATH_RATIO ** (j / (PATH_STEPS - 1.0))
        z = [p.clone() for p in params]
        t = 1.0
        for _ in range(PATH_ITERS):
            with torch.no_grad():
                for w, zz in zip(head.weights(), z):
                    w.copy_(zz)
            gr = grads()
            with torch.no_grad():
                new = [shrink(zz - step * gg, lam) for zz, gg in zip(z, gr)]
                t_next = (1.0 + math.sqrt(1.0 + 4.0 * t * t)) / 2.0
                z = [nw + ((t - 1.0) / t_next) * (nw - p) for nw, p in zip(new, params)]
                params, t = new, t_next
                # the biases are unpenalised: plain gradient steps
                for bias in (head.speed.bias, head.lateral.bias):
                    bias -= step * bias.grad
        nz = norms(params) > 1e-8
        entered[(entered == PATH_STEPS) & nz] = j
    last = norms(params)
    order = []
    for c in range(n_cls):
        key = [(int(entered[c, g]), -float(last[c, g])) for g in range(len(groups))]
        order.append(sorted(range(len(groups)), key=lambda g: key[g]))
    return order


def budget_masks(order, groups, free, n_in, k):
    """(speed mask (11, n_in), lateral mask (5, n_in)) keeping each class's
    first k groups plus the free columns."""
    m = torch.zeros(N_SPEED + N_LATERAL, n_in)
    m[:, free] = 1.0
    for c, gs in enumerate(order):
        for g in gs[:k]:
            m[c, groups[g][1]] = 1.0
    return m[:N_SPEED], m[N_SPEED:]


# ---- driver ----------------------------------------------------------------------
def probs(head, x):
    head.eval()
    with torch.no_grad():
        s, l = head(x)
    return torch.softmax(s, -1).numpy(), torch.softmax(l, -1).numpy()


def run_arm(a, arm, split, heads, out_dir, seeds=SEEDS, variants=VARIANTS, log=print):
    folds = a[SPLITS[split]]
    ids = sorted(int(f) for f in np.unique(folds))
    ys_all = torch.as_tensor(a["speed_class"])
    yl_all = torch.as_tensor(a["lateral_action"])
    n = len(folds)
    for variant in variants:
        arm_seeds = seeds if arm == "random" else (seeds[0],)
        for seed in seeds:
            X, names, free, groups = design(a, arm, seed if arm == "random" else 0, variant == "+speed")
            x_all = torch.as_tensor(X)
            outs = {}                                   # head name -> (ps, pl, extra)
            for k in ids:
                t0 = time.time()
                tr, va, te = fold_sets(folds, k, ids)
                mu, sd = standardise(X[tr])
                trd = (x_all[tr], ys_all[tr], yl_all[tr])
                vad = (x_all[va], ys_all[va], yl_all[va])
                fitted = {}
                if seed in arm_seeds:
                    if "linear" in heads:
                        fitted["linear"] = fit_linear(trd, vad, mu, sd)
                    budgets = [("group", GROUP_K, groups)] if "group" in heads else []
                    if "scalar" in heads:
                        tax = sorted(c for _, cols in groups for c in cols)
                        budgets.append(("scalar", SCALAR_M, [(names[c], [c]) for c in tax]))
                    for name, ks, gs in budgets:
                        order = entry_order(*trd, gs, torch.as_tensor(mu), torch.as_tensor(sd))
                        for kk in ks:
                            masks = budget_masks(order, gs, free, X.shape[1], kk)
                            h, v, info = fit_linear(trd, vad, mu, sd, masks=masks)
                            info["groups_read"] = [[gs[g][0] for g in o[:kk]] for o in order]
                            info["slots_read"] = [int(m.sum()) - len(free) for m in torch.cat(masks)]
                            fitted["{}{}".format(name, kk)] = (h, v, info)
                if "mlp" in heads:
                    fitted["mlp"] = fit_mlp(trd, vad, mu, sd, seed)
                for name, (h, v, info) in fitted.items():
                    ps, pl = probs(h, x_all[te])
                    o = outs.setdefault(name, {"ps": np.zeros((n, N_SPEED), np.float32),
                                               "pl": np.zeros((n, N_LATERAL), np.float32),
                                               "folds": {}})
                    o["ps"][te], o["pl"][te] = ps, pl
                    o["folds"][k] = dict(info, val_loss=v)
                    d = os.path.join(out_dir, "heads", arm, split)
                    os.makedirs(d, exist_ok=True)
                    torch.save({"config": h.config, "state_dict": h.state_dict(), "info": info,
                                "arm": arm, "split": split, "fold": k, "seed": seed,
                                "variant": variant, "free": free},
                               os.path.join(d, "{}{}_seed{}_fold{}.pt".format(name, variant, seed, k)))
                log("{} {} {}{} seed {} fold {}: {} heads, {:.0f} s".format(
                    arm, split, ",".join(heads), variant, seed, k, len(fitted), time.time() - t0))
            d = os.path.join(out_dir, "oof", arm, split)
            os.makedirs(d, exist_ok=True)
            for name, o in outs.items():
                np.savez_compressed(os.path.join(d, "{}{}_seed{}.npz".format(name, variant, seed)),
                                    ps=o["ps"], pl=o["pl"],
                                    folds=json.dumps({str(k): v for k, v in o["folds"].items()}))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("data_dir")
    p.add_argument("out_dir")
    p.add_argument("--arms", default=",".join(taxonomies.ARMS))
    p.add_argument("--splits", default=",".join(SPLITS))
    p.add_argument("--heads", default=",".join(HEADS))
    p.add_argument("--variants", default="none,speed", help="none, speed, or both")
    p.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    p.add_argument("--threads", type=int, default=0, help="torch threads (0: torch's default)")
    args = p.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    a = load(args.data_dir)
    variants = tuple({"none": "", "speed": "+speed"}[v] for v in args.variants.split(","))
    seeds = tuple(int(s) for s in args.seeds.split(","))
    os.makedirs(args.out_dir, exist_ok=True)
    # one config per arm list, so pods training different arms into one run don't collide
    with open(os.path.join(args.out_dir, "config_{}.json".format(args.arms.replace(",", "-"))), "w") as f:
        json.dump({"data_dir": os.path.abspath(args.data_dir), "args": vars(args),
                   "linear_wd": LINEAR_WD, "mlp_grid": MLP_GRID, "group_k": GROUP_K,
                   "scalar_m": SCALAR_M, "path": [PATH_STEPS, PATH_RATIO, PATH_ITERS]}, f, indent=1)
    for arm in args.arms.split(","):
        for split in args.splits.split(","):
            run_arm(a, arm, split, args.heads.split(","), args.out_dir, seeds, variants)


if __name__ == "__main__":
    main()
