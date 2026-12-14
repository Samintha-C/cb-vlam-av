"""SimLingo's features on every saved frame of a camera label run: the image tokens its language model reads, and the model's hidden states as it drives.

The concept predictor (concept_predictor.py) reads these. Each frame goes
through SimLingo as its agent would see it on that tick (agent_simlingo.py,
LingoAgent.setup and LingoAgent.tick, at simlingo 743b243; load and
driving_input copy those lines):
- the camera image, the bottom 4.8/16 cut off (camera_visibility.simlingo_rows),
  as two 448 x 448 tiles. The label agent saved it as a JPEG at OpenCV's
  default quality; SimLingo's tick passes each image through the same JPEG
  round trip, as its training data was stored;
- the prompt "Current speed: <v> m/s. Target waypoint: <TARGET_POINT><TARGET_POINT>.
  What should the ego do next?" (prompt), the speed rounded to 0.1 m/s, the
  two target points from target_points.py. The speed is the velocity along the
  car's heading, as its speedometer reports it (forward_speed);
- then DrivingModel.forward, unchanged: up to 100 tokens of greedy commentary,
  then one pass over the prompt, the commentary and the 30 driving queries
  (20 route waypoints, then 10 speed waypoints), whose outputs it drives by.
Saved per frame, float32:
- image (9, 896): the 512 image tokens the language model receives (the vision
  encoder's output after its projector, mlp1), laid out as a 16 x 32 grid (two
  tiles of 16 x 16 side by side), averaged over the whole image, then over the
  GRID regions, 2 rows by 4 columns, row by row (pool_image, token_names);
- prompt_end (4, 896): the language model's hidden state on the prompt's last
  token, before it says anything, at each layer in LAYERS;
- route_queries, speed_queries (4, 896): its hidden states on the route and on
  the speed queries, averaged over each, at the same layers;
- commentary (text), route (20, 2) and speed_waypoints (10, 2): what SimLingo
  said and the waypoints it predicted; speed and target_points (2, 2), its inputs.
Two differences from driving:
- the model is in eval mode. The agent never calls eval(), so while it drives
  the checkpoint's LoRA dropout (0.1, printed at the start) is on, and each
  tick's features are one random draw. Dropout is a training regulariser;
  eval mode gives the features it averages over, the same on every run, so a
  concept head reads the scene rather than the draw;
- the target points follow SimLingo's driving agent, but from the car's true
  position, not the GNSS estimate it drives with, which is random from run
  to run (target_points.py, which says how far apart they were; its check,
  on a run of the logging agent, gates this encoder's job).

One cache per route, <out_dir>/<route>.npz, with what it was made from
(settings, cache_key: content digests of the frames, the Scene log, the
checkpoint and this code); a cache made from anything else stops the run,
and a route already encoded is skipped, so a stopped job can be rerun.

    python -m closed_loop.encode_simlingo <run_dir> <out_dir> --checkpoint <.../pytorch_model.pt> \\
        --simlingo-commit <sha>

Runs in SimLingo's environment (naut/closed-loop-simlingo-features.yaml sets
it up): its pins, its repo root on sys.path, and a working directory whose
pretrained/InternVL2-1B holds InternVL2-1B's files.
"""

import argparse
import glob
import hashlib
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image

from closed_loop import camera_visibility, target_points
from closed_loop.scene import read_scene_log

LAYERS = (6, 12, 18, 24)    # of Qwen2-0.5B's 24 (hidden_states[0] is the embeddings)
GRID = (2, 4)               # image regions, rows x columns
TILE = 16                   # image tokens per tile side: 448 / 14 pixel patches, halved by pixel shuffle
CAMERA = "simlingo_front"
SPECIAL_TOKENS = ["<WAYPOINTS>", "<WAYPOINTS_DIFF>", "<ORG_WAYPOINTS_DIFF>", "<ORG_WAYPOINTS>",
                  "<WAYPOINT_LAST>", "<ROUTE>", "<ROUTE_DIFF>", "<TARGET_POINT>"]   # LingoAgent.setup's


def token_names(grid=GRID):
    return ["image"] + ["r{}c{}".format(i, j) for i in range(grid[0]) for j in range(grid[1])]


def pool_image(tokens, grid=GRID):
    """(1 + regions, D): tokens (2 x TILE x TILE, D), each tile's row by row, the
    left tile first, as one TILE x 2 TILE grid: averaged over the whole image,
    then over each region, row by row."""
    t = np.asarray(tokens, dtype=np.float32).reshape(2, TILE, TILE, -1)
    g = np.concatenate([t[0], t[1]], 1)
    rh, cw = g.shape[0] // grid[0], g.shape[1] // grid[1]
    regions = [g[i * rh:(i + 1) * rh, j * cw:(j + 1) * cw].mean((0, 1))
               for i in range(grid[0]) for j in range(grid[1])]
    return np.stack([g.mean((0, 1))] + regions)


def forward_speed(ego):
    """The speed SimLingo's speedometer reports: the velocity along the car's
    heading (the leaderboard's SpeedometerReader._get_forward_speed). The
    Scene log has no pitch or vertical velocity, so this is the horizontal
    part, smaller by cos(pitch) on a slope: on the camera run's moving ticks
    (pitch under 7.2 degrees on 99%) it changes the prompt's speed, rounded to
    0.1 m/s, on 1.4% of them, by 0.1 m/s. The Scene log's speed_mps is the
    velocity's length."""
    a = math.radians(ego.yaw_deg)
    return ego.vx * math.cos(a) + ego.vy * math.sin(a)


def prompt(speed_mps):
    """LingoAgent.tick's prompt, with target points and its chain of thought on."""
    speed = round(speed_mps, 1)
    return "Current speed: {} m/s. Target waypoint: <TARGET_POINT><TARGET_POINT>. What should the ego do next?".format(
        speed)


def load(checkpoint, device):
    """LingoAgent.setup's model, in eval mode, and what driving_input needs."""
    import hydra
    import torch
    from hydra.utils import to_absolute_path
    from omegaconf import OmegaConf
    from transformers import AutoConfig, AutoProcessor

    cfg = OmegaConf.load(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(checkpoint))),
                                      ".hydra", "config.yaml"))
    cfg.model.vision_model.use_global_img = cfg.data_module.use_global_img
    variant = cfg.model.vision_model.variant
    processor = AutoProcessor.from_pretrained(variant, trust_remote_code=True)
    tokenizer = processor.tokenizer if "tokenizer" in processor.__dict__ else processor
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    tokenizer.padding_side = "left"
    cache_dir = "pretrained/{}".format(variant.split("/")[1])
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    model = hydra.utils.instantiate(cfg.model, cfg_data_module=cfg.data_module, processor=processor,
                                    cache_dir=cache_dir, _recursive_=False).to(device)
    torch.set_default_dtype(default_dtype)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    internvl = model.vision_model.image_encoder.model
    if internvl.ps_version != "v2":      # v1 leaves each tile's token grid transposed (pool_image)
        raise ValueError("InternVL's ps_version is {}, pool_image assumes v2".format(internvl.ps_version))

    path = os.path.join(to_absolute_path(cache_dir), "conversation.py")     # the chat template, as tick loads it
    if not os.path.exists(path):
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=variant, local_dir=os.path.dirname(path))
    spec = importlib.util.spec_from_file_location("get_conv_template", path)
    conv = importlib.util.module_from_spec(spec)
    sys.modules["get_conv_template"] = conv
    spec.loader.exec_module(conv)

    c = AutoConfig.from_pretrained(variant, trust_remote_code=True)
    size = c.force_image_size or c.vision_config.image_size
    tokens_per_tile = int((size // c.vision_config.patch_size) ** 2 * (c.downsample_ratio ** 2))
    print("SimLingo: {}, LoRA dropout {} (active while driving, off here), InternVL commit {}".format(
        variant, cfg.model.language_model.get("lora_dropout"), c._commit_hash), flush=True)
    return {"model": model, "tokenizer": tokenizer, "cfg": cfg, "conv": conv,
            "tokens_per_tile": tokens_per_tile, "internvl_commit": c._commit_hash}


def driving_input(sim, rgb, speed_mps, tps, device):
    """LingoAgent.tick's DrivingInput for one frame. rgb (H, W, 3) uint8, the camera
    image; tps (2, 2), the target points in the car's frame."""
    import torch
    from simlingo_training.utils.custom_types import DrivingInput, LanguageLabel
    from simlingo_training.utils.internvl2_utils import build_transform, dynamic_preprocess
    from team_code.simlingo_utils import get_camera_extrinsics, get_camera_intrinsics

    rgb = rgb[:camera_visibility.simlingo_rows(rgb.shape[0])]
    tiles = dynamic_preprocess(Image.fromarray(rgb), image_size=448,
                               use_thumbnail=sim["cfg"].model.vision_model.use_global_img, max_num=2)
    transform = build_transform(input_size=448)
    pixels = torch.stack([torch.stack([transform(t) for t in tiles])])       # (1, tiles, C, H, W)
    _, n_tiles, C, H, W = pixels.shape
    pixels = pixels.view(1, 1, n_tiles, C, H, W)

    tok = sim["tokenizer"]
    template = sim["conv"].get_conv_template("internlm2-chat")
    template.append_message(template.roles[0], "<image>\n" + prompt(speed_mps))
    template.append_message(template.roles[1], None)
    system = template.system_template.replace("{system_message}", template.system_message) + template.sep
    query = template.get_prompt().replace(system, "")
    query = query.replace("<image>", "<img>" + "<IMG_CONTEXT>" * sim["tokens_per_tile"] * 2 + "</img>", 1)
    ids = tok([query], padding=True, return_tensors="pt", add_special_tokens=False)["input_ids"]
    valid = ids != tok.pad_token_id
    label = LanguageLabel(phrase_ids=ids.to(device), phrase_valid=valid.to(device), phrase_mask=valid.to(device),
                          placeholder_values=[{tok.convert_tokens_to_ids("<TARGET_POINT>"): np.asarray(tps)}],
                          language_string=[query], loss_masking=None)
    return DrivingInput(
        camera_images=pixels.to(device).bfloat16(), image_sizes=None,
        # one-element tuples, as tick's trailing commas make them
        camera_intrinsics=(get_camera_intrinsics(W, H, 110).unsqueeze(0).view(1, 3, 3).float().to(device),),
        camera_extrinsics=(get_camera_extrinsics().unsqueeze(0).view(1, 4, 4).float().to(device),),
        vehicle_speed=torch.FloatTensor([round(speed_mps, 1)]).unsqueeze(0).to(device),
        target_point=torch.as_tensor(np.asarray(tps[0])[None], dtype=torch.float32, device=device),
        prompt=label, prompt_inference=label)


def encode_frame(sim, rgb, speed_mps, tps, device):
    """One frame's features (see the module docstring)."""
    import torch
    model = sim["model"]
    seen = {}

    def on_image(module, args, out):
        seen["image"] = out

    def on_llm(module, args, out):       # every call: the commentary's steps, then the driving pass
        seen.setdefault("prompt_len", out.hidden_states[0].shape[1])
        seen["hidden"] = out.hidden_states

    hooks = [model.vision_model.image_encoder.model.mlp1.register_forward_hook(on_image),
             model.language_model.model.register_forward_hook(on_llm)]
    try:
        with torch.inference_mode():
            speed_wps, route, language = model(driving_input(sim, rgb, speed_mps, tps, device))
    finally:
        for h in hooks:
            h.remove()
    hs, P = seen["hidden"], seen["prompt_len"]
    n_route, n_speed = model.adaptors.driving.sizes["route"], model.adaptors.driving.sizes["speed_wps"]
    if len(hs) != LAYERS[-1] + 1 or hs[0].shape[1] <= P + n_route + n_speed:
        raise ValueError("unexpected hidden states: {} layers, {} positions, prompt {}".format(
            len(hs), hs[0].shape[1], P))

    def at(layer_rows):
        return np.stack([layer_rows(hs[l][0]).float().cpu().numpy() for l in LAYERS])

    return {"image": pool_image(seen["image"].float().cpu().numpy().reshape(2 * TILE * TILE, -1)),
            "prompt_end": at(lambda h: h[P - 1]),
            "route_queries": at(lambda h: h[-(n_route + n_speed):-n_speed].mean(0)),
            "speed_queries": at(lambda h: h[-n_speed:].mean(0)),
            "commentary": language[0],
            "route": route[0].float().cpu().numpy(), "speed_waypoints": speed_wps[0].float().cpu().numpy(),
            "speed": round(speed_mps, 1), "target_points": np.asarray(tps, dtype=np.float32)}


def scene_log(route_dir):
    log = glob.glob(os.path.join(route_dir, "pdm_label", "scenes_*.jsonl"))
    if len(log) != 1:
        raise ValueError("{}: expected one Scene log, found {}".format(route_dir, len(log)))
    return log[0]


def digest(path):
    """sha1 of a file's content."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def settings(checkpoint, simlingo_commit, internvl_commit):
    """What every route's cache shares: SimLingo's code, checkpoint and InternVL
    files, the layers and grid, and this encoder's code (with the modules
    that pick its inputs)."""
    code = [os.path.join(os.path.dirname(os.path.abspath(__file__)), f)
            for f in ("encode_simlingo.py", "target_points.py", "camera_visibility.py")]
    return {"simlingo_commit": simlingo_commit, "checkpoint": [checkpoint, digest(checkpoint)],
            "internvl_commit": internvl_commit, "layers": list(LAYERS), "grid": list(GRID),
            "code": hashlib.sha1("".join(digest(f) for f in code).encode()).hexdigest()}


def cache_key(route_dir, shared):
    """What a route's cache is made from: the shared settings, the Scene log
    (speeds, target points) and every frame's name and content."""
    files = sorted(glob.glob(os.path.join(route_dir, "pdm_label", "frames", "*", CAMERA + ".jpg")))
    frames = [[os.path.relpath(f, route_dir), digest(f)] for f in files]
    log = scene_log(route_dir)
    return dict(shared, scene_log=[os.path.basename(log), digest(log)],
                frames=hashlib.sha1(json.dumps(frames).encode()).hexdigest())


def encode_route(sim, route_dir, device):
    """(ticks (M,), {name: (M, ...) array}) for one route's frames."""
    route, scenes = read_scene_log(scene_log(route_dir))
    by_tick = {s.tick: s for s in scenes}
    tps = target_points.for_scenes(route, scenes)
    ticks = sorted(int(os.path.basename(d)) for d in glob.glob(os.path.join(route_dir, "pdm_label", "frames", "*")))
    out = []
    for t in ticks:
        rgb = np.asarray(Image.open(os.path.join(route_dir, "pdm_label", "frames", str(t), CAMERA + ".jpg"))
                         .convert("RGB"))
        out.append(encode_frame(sim, rgb, forward_speed(by_tick[t].ego), tps[t], device))
    return np.asarray(ticks, np.int64), {k: np.asarray([o[k] for o in out]) for k in out[0]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir", help="the camera label run: <run>/<route>/pdm_label/frames/<tick>/")
    p.add_argument("out_dir")
    p.add_argument("--checkpoint", required=True, help="SimLingo's pytorch_model.pt; its .hydra/ three levels up")
    p.add_argument("--simlingo-commit", required=True, help="the simlingo repo commit on sys.path, for the cache key")
    p.add_argument("--routes", default="", help="comma-separated route ids (default: every route with frames)")
    args = p.parse_args(argv)
    import torch
    device = torch.device("cuda")      # SimLingo's own code puts tensors on CUDA
    sim = load(args.checkpoint, device)
    shared = settings(args.checkpoint, args.simlingo_commit, sim["internvl_commit"])
    os.makedirs(args.out_dir, exist_ok=True)
    route_dirs = sorted(d for d in glob.glob(os.path.join(args.run_dir, "*"))
                        if glob.glob(os.path.join(d, "pdm_label", "frames", "*")))
    if args.routes:
        route_dirs = [d for d in route_dirs if os.path.basename(d) in args.routes.split(",")]
    for d in route_dirs:
        path = os.path.join(args.out_dir, os.path.basename(d) + ".npz")
        key = cache_key(d, shared)
        if os.path.exists(path):
            old = json.loads(str(np.load(path)["key"]))
            if old != key:
                raise ValueError("{} was made from other frames or settings ({}, now {}): "
                                 "delete it or use another out_dir".format(path, old, key))
            continue
        t0 = time.time()
        ticks, f = encode_route(sim, d, device)
        with open(path + ".tmp", "wb") as fh:      # renamed when complete: a killed job leaves no cache
            np.savez(fh, tick=ticks, token_names=np.asarray(token_names()), layers=np.asarray(LAYERS),
                     key=json.dumps(key), **f)
        os.replace(path + ".tmp", path)
        print("route {}: {} frames in {:.0f} s; first commentary: {!r}".format(
            os.path.basename(d), len(ticks), time.time() - t0, str(f["commentary"][0])), flush=True)


if __name__ == "__main__":
    main()
