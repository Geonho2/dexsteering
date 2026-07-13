"""Round 3 Stage A-1 -- compute Q1 (force-closure) + max penetration depth for
every stored round1/round2 particle (all pairs/methods/seeds, post-hoc, no
regeneration). Merges into scratch/main/round3/analytic_scores.json, keyed
identically to gt_metrics.json (stage_a0) so Stage A-2 can zip them by
pair/method/seed/sample_idx.

Run in .venv-isaacgym (python 3.8) -- dexter.utils.object_model.ObjectModel
needs a working pytorch3d._C (compiled against cu118), which only the isaacgym
venv has; the main .venv's pytorch3d._C is cu121-built and only supports
pytorch3d.transforms (pure-python), not pytorch3d.ops.

Usage: CUDA_VISIBLE_DEVICES=0 .venv-isaacgym/bin/python scratch/main/round3/stage_a1_analytic_scores.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
ROUND2 = REPO / "scratch/main/round2"
ROUND3 = REPO / "scratch/main/round3"
sys.path.insert(0, str(ROUND3 / "lib"))

from analytic_scores import OBJECT_CODES, compute_pen_batch, compute_q1_batch  # noqa: E402

OUT = ROUND3 / "analytic_scores.json"
DEVICE = "cuda:0"


def discover_methods(pair):
    d = ROUND2 / pair
    return sorted(p.name for p in d.iterdir() if p.is_dir())


def discover_seeds(pair, method):
    d = ROUND2 / pair / method
    return sorted((int(p.name) for p in d.iterdir() if p.is_dir() and (p / "samples.json").exists()))


def main():
    all_out = {}
    t_start = time.time()
    for pair in OBJECT_CODES:
        pair_out = {}
        n_samples_pair = 0
        for method in discover_methods(pair):
            seeds = discover_seeds(pair, method)
            if not seeds:
                continue
            method_out = {}
            for seed in seeds:
                sp = ROUND2 / pair / method / str(seed) / "samples.json"
                samples = json.loads(sp.read_text())
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                q1 = compute_q1_batch(actions, pair, device=DEVICE)
                pen = compute_pen_batch(actions, pair, device=DEVICE)
                method_out[str(seed)] = [
                    {"sample_idx": i, "Q1": float(q1[i]), "pen": float(pen[i])} for i in range(len(actions))
                ]
                n_samples_pair += len(actions)
            pair_out[method] = method_out
        all_out[pair] = pair_out
        print(f"[{time.time()-t_start:7.1f}s] {pair}: {n_samples_pair} samples done", flush=True)

    OUT.write_text(json.dumps(all_out))
    print(f"saved -> {OUT}  (total {time.time()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
