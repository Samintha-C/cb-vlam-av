"""A frozen image encoder run once over the camera label run's frames, cached per route for the concept predictor.

STAGE4_DESIGN.md, section 7 (the direct predictor; the encoder is open
decision 4, DINOv2 proposed). The encoder runs once, on a GPU. The predictor's
heads train on the cache (concept_predictor.py), so changing a head never
re-runs the encoder.

Frames: <run>/<route>/pdm_label/frames/<tick>/<camera>.jpg, the layout the
camera label run writes (pdm_label_agent.py). Its camera is SimLingo's front
camera, 1024 x 512.

Per frame and camera the cache keeps DINOv2's class token, a summary of the
whole image, and its patch tokens averaged over a GRID of image regions. The
regions let a head tell where something is (a light at the top centre, a
pedestrian at the right edge) without storing every patch:

    image 1024 x 512 --resize--> 1008 x 504 (72 x 36 patches of 14 px)
          --DINOv2--> class token + 2,592 patch tokens
          --average over 2 x 4 regions--> 8 region tokens

Output <out_dir>/<route>.npz: tick (M,), tokens (M, cameras, 1 + 8, dim)
float16, cameras, token_names ("cls", "r0c0", ..., "r1c3"), and key: what the
cache was made from (cache_key). A route whose cache exists is skipped, so a
stopped job can be rerun, but only if its key matches: a cache from other
frames or settings stops the job instead of being reused.
"""

import argparse
import glob
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MODEL = "facebook/dinov2-base"
IMAGE_WH = (1008, 504)      # multiples of DINOv2's 14 px patches, SimLingo's camera's 2:1
GRID = (2, 4)               # region rows x columns
CAMERAS = ("simlingo_front",)
FRAME_EXT = ".jpg"
MEAN = (0.485, 0.456, 0.406)    # ImageNet's, as DINOv2's own image processor
STD = (0.229, 0.224, 0.225)


def token_names(grid=GRID):
    return ["cls"] + ["r{}c{}".format(i, j) for i in range(grid[0]) for j in range(grid[1])]


def pool_tokens(hidden, patches_hw, grid=GRID):
    """(B, 1 + rows x columns, dim): the class token, then the patch tokens
    averaged over each region of the grid, row by row. hidden: the encoder's
    last hidden state (B, 1 + [register tokens] + h x w, dim), patches last."""
    h, w = patches_hw
    p = hidden[:, -h * w:].reshape(len(hidden), h, w, -1).permute(0, 3, 1, 2)
    regions = F.adaptive_avg_pool2d(p, grid).flatten(2).transpose(1, 2)
    return torch.cat([hidden[:, :1], regions], 1)


def cache_key(route_dir, model, revision, cameras):
    """What a route's cache is made from: the encoder and its revision, the image
    size, the grid, the cameras, and every frame file's name and size (frames
    rendered again come out with other sizes)."""
    files = sorted(glob.glob(os.path.join(route_dir, "pdm_label", "frames", "*", "*" + FRAME_EXT)))
    sizes = [[os.path.relpath(f, route_dir), os.path.getsize(f)] for f in files]
    return {"model": model, "revision": revision, "image_wh": list(IMAGE_WH), "grid": list(GRID),
            "cameras": list(cameras), "frames": hashlib.sha1(json.dumps(sizes).encode()).hexdigest()}


def load_image(path):
    """(3, H, W) float tensor, resized to IMAGE_WH and normalised."""
    img = Image.open(path).convert("RGB").resize(IMAGE_WH, Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


def encode_route(model, route_dir, cameras, batch, device):
    """(ticks (M,), tokens (M, cameras, 1 + regions, dim) float16) for one route."""
    dirs = glob.glob(os.path.join(route_dir, "pdm_label", "frames", "*"))
    ticks = sorted(int(os.path.basename(d)) for d in dirs)
    patch = model.config.patch_size
    hw = (IMAGE_WH[1] // patch, IMAGE_WH[0] // patch)
    out = np.zeros((len(ticks), len(cameras), 1 + GRID[0] * GRID[1], model.config.hidden_size), np.float16)
    items = [(m, c, os.path.join(route_dir, "pdm_label", "frames", str(t), cam + FRAME_EXT))
             for m, t in enumerate(ticks) for c, cam in enumerate(cameras)]
    for k in range(0, len(items), batch):
        chunk = items[k:k + batch]
        x = torch.stack([load_image(p) for _, _, p in chunk]).to(device)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            hidden = model(pixel_values=x).last_hidden_state
        tokens = pool_tokens(hidden.float(), hw).cpu().numpy()
        for (m, c, _), t in zip(chunk, tokens):
            out[m, c] = t
    return np.asarray(ticks, np.int64), out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir", help="the camera label run: <run>/<route>/pdm_label/frames/<tick>/")
    p.add_argument("out_dir")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default="f9e44c814b77203eaa57a6bdbbd535f21ede1415",
                   help="the model's commit on the hub (dinov2-base's latest, 2024-01-17); a branch "
                        "name such as main can move between routes, mixing weights in one dataset")
    p.add_argument("--cameras", default=",".join(CAMERAS))
    p.add_argument("--batch", type=int, default=24)
    args = p.parse_args(argv)
    from transformers import AutoModel      # only this step needs transformers
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(args.model, revision=args.revision).to(device).eval()
    cameras = args.cameras.split(",")
    os.makedirs(args.out_dir, exist_ok=True)
    route_dirs = sorted(d for d in glob.glob(os.path.join(args.run_dir, "*"))
                        if os.path.isdir(os.path.join(d, "pdm_label", "frames")))
    for d in route_dirs:
        path = os.path.join(args.out_dir, os.path.basename(d) + ".npz")
        key = cache_key(d, args.model, args.revision, cameras)
        if os.path.exists(path):
            old = json.loads(str(np.load(path)["key"]))
            if old != key:
                raise ValueError("{} was made from other frames or settings ({}, now {}): "
                                 "delete it or use another out_dir".format(path, old, key))
            continue
        ticks, tokens = encode_route(model, d, cameras, args.batch, device)
        with open(path + ".tmp", "wb") as f:      # renamed when complete: a killed job leaves no cache
            np.savez(f, tick=ticks, tokens=tokens, cameras=np.asarray(cameras),
                     token_names=np.asarray(token_names()), model=args.model, key=json.dumps(key))
        os.replace(path + ".tmp", path)
        print("route {}: {} frames, tokens {}".format(os.path.basename(d), len(ticks), tokens.shape), flush=True)


if __name__ == "__main__":
    main()
