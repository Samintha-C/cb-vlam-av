"""Learned concept head (stage 3): concept slots -> speed class + lateral action.

It reads only the 53 encoded concept slots (schema.encode), plus measured ego
speed in the "speed" variants, which is the ablation: does the head need to
know how fast it is going, or do the concepts carry enough? Two forms:

- linear: one affine map per output, so each slot's weight per class is the
  whole explanation;
- mlp: two hidden layers of HIDDEN units, for interactions the linear head
  can't express (gap bin x binding kind, say).

Outputs are logits over labels.SPEED_EDGES_KMH classes and over
labels.LATERAL_ACTIONS. speed_kmh() turns speed logits into a target speed.

This module is loaded by the closed-loop agent, whose client runs Python 3.7
and torch 1.13: keep it plain.
"""

import numpy as np
import torch
from torch import nn

from closed_loop import labels, schema

N_SPEED = len(labels.SPEED_EDGES_KMH) + 1
N_LATERAL = len(labels.LATERAL_ACTIONS)
SPEED_SCALE_MPS = 10.0       # ego speed is fed as speed / this
HIDDEN = 64
KINDS = ("linear", "mlp")

# Representative speed of each class (km/h): 0 for stop, else the bin middle;
# the top class runs to PDM-Lite's 72 km/h cap.
_EDGES = [0.0] + list(labels.SPEED_EDGES_KMH) + [72.0]
CLASS_KMH = np.array([0.0] + [0.5 * (_EDGES[k] + _EDGES[k + 1]) for k in range(1, N_SPEED)],
                     dtype=np.float32)


def schema_hash():
    from closed_loop.dataset import schema_hash as h
    return h()


class ConceptHead(nn.Module):

    def __init__(self, kind="linear", use_speed=False, hidden=HIDDEN, dropout=0.1):
        super(ConceptHead, self).__init__()
        if kind not in KINDS:
            raise ValueError("kind must be one of {}".format(KINDS))
        self.config = {"kind": kind, "use_speed": bool(use_speed), "hidden": hidden,
                       "dropout": dropout}
        n_in = schema.N_SLOTS + (1 if use_speed else 0)
        if kind == "linear":
            self.trunk = nn.Identity()
            d = n_in
        else:
            self.trunk = nn.Sequential(
                nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
            d = hidden
        self.speed = nn.Linear(d, N_SPEED)
        self.lateral = nn.Linear(d, N_LATERAL)

    @property
    def use_speed(self):
        return self.config["use_speed"]

    def forward(self, concepts, ego_speed_mps=None):
        x = concepts
        if self.use_speed:
            if ego_speed_mps is None:
                raise ValueError("this head was trained with ego speed")
            x = torch.cat([x, (ego_speed_mps / SPEED_SCALE_MPS).unsqueeze(1)], dim=1)
        h = self.trunk(x)
        return self.speed(h), self.lateral(h)


def expected_kmh(speed_logits):
    """Probability-weighted class speed (km/h), smooth in the logits."""
    p = torch.softmax(speed_logits, dim=-1)
    return p @ torch.as_tensor(CLASS_KMH, device=p.device)


def speed_kmh(speed_logits):
    """Target speed for driving: the most likely class's representative speed."""
    return torch.as_tensor(CLASS_KMH, device=speed_logits.device)[speed_logits.argmax(-1)]


def save(head, path, extra=None):
    torch.save({"config": head.config, "state_dict": head.state_dict(),
                "schema_hash": schema_hash(), "slot_names": schema.SLOT_NAMES,
                "speed_edges_kmh": labels.SPEED_EDGES_KMH,
                "lateral_actions": labels.LATERAL_ACTIONS, "extra": extra or {}}, path)


def load(path, map_location="cpu"):
    blob = torch.load(path, map_location=map_location)
    if blob["schema_hash"] != schema_hash():
        raise ValueError("{} was trained on schema {}, this code has {}".format(
            path, blob["schema_hash"], schema_hash()))
    head = ConceptHead(**blob["config"])
    head.load_state_dict(blob["state_dict"])
    head.eval()
    return head


def predict(head, concepts, ego_speed_mps=None):
    """One tick: concept values (schema dict) -> (target km/h, lateral action, probs)."""
    x = torch.as_tensor(schema.encode(concepts)).unsqueeze(0)
    v = None if ego_speed_mps is None else torch.tensor([float(ego_speed_mps)])
    with torch.no_grad():
        s, l = head(x, v)
    return (float(speed_kmh(s)[0]), labels.LATERAL_ACTIONS[int(l.argmax(-1)[0])],
            {"speed": torch.softmax(s, -1)[0].numpy(), "lateral": torch.softmax(l, -1)[0].numpy()})
