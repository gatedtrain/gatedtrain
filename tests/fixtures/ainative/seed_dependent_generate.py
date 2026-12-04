"""A test batch generator whose predictions depend on the seed (a diffusion-style sampler, AN-39): standard library
only, run as `python -I seed_dependent_generate.py --items ITEMS --sampler SAMPLER --model MODEL_DIR --out OUT_DIR`.
Every prediction is the decimal text of the seed, so a seed outside the registered ones gives other predictions."""

from __future__ import annotations

import argparse
import json
import os
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for name in ("--items", "--sampler", "--model", "--out"):
        ap.add_argument(name, required=True)
    args = ap.parse_args(argv)
    with open(args.sampler, encoding="utf-8") as f:
        seeds = json.load(f)["seeds"]
    with open(args.items, encoding="utf-8") as f:
        items = [json.loads(line) for line in f.read().split("\n") if line]
    lines = [json.dumps({"item_id": item["item_id"], "prediction": str(seed), "seed": seed}, sort_keys=True,
                        separators=(",", ":")) for seed in seeds for item in items]
    fd = os.open(os.path.join(args.out, "predictions.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(("\n".join(lines) + "\n").encode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
