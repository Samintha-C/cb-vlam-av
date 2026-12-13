"""Download SimLingo's checkpoint once and check it holds only tensors, for scripts/run_routes.sh.

Usage: python get_simlingo.py <local dir> <checkpoint path inside it>

Fetches from the Hugging Face repo RenzKa/simlingo only what SimLingo's agent
reads: simlingo/.hydra/config.yaml and
simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt. A file already there is
not fetched again.

The agent unpickles the checkpoint with torch.load's defaults, which run any
code the file names. Loading it here first with weights_only=True fails if the
file holds anything but tensors and plain containers, so the agent's own load
is then just as safe.
"""

import sys

import torch
from huggingface_hub import HfApi, snapshot_download

REPO = "RenzKa/simlingo"
FILES = ["simlingo/.hydra/*", "simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"]


def main():
    local_dir, ckpt = sys.argv[1], sys.argv[2]
    print("{} at commit {}".format(REPO, HfApi().model_info(REPO).sha), flush=True)
    snapshot_download(REPO, local_dir=local_dir, allow_patterns=FILES)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    print("checkpoint ok: {} tensors, {:.2f} B values".format(
        len(sd), sum(v.numel() for v in sd.values()) / 1e9), flush=True)


if __name__ == "__main__":
    main()
