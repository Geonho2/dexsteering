"""Round 3 Stage C aggregation prep -- Q1/pen for the Stage C potential-reparam
pilot samples (same analytic_scores.py machinery as stage_a1, pointed at
scratch/main/round3/{pair}/smc_pred_P*/{seed}/samples.json instead of round2).

Run in .venv-isaacgym (python 3.8), same reason as stage_a1.
Usage: CUDA_VISIBLE_DEVICES=0 .venv-isaacgym/bin/python scratch/main/round3/stage_c1_analytic_scores.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
ROUND3 = REPO / "scratch/main/round3"
sys.path.insert(0, str(ROUND3 / "lib"))

from analytic_scores import OBJECT_CODES, compute_pen_batch, compute_q1_batch  # noqa: E402

OUT = ROUND3 / "analytic_scores_stage_c.json"
DEVICE = "cuda:0"


def discover_methods(pair):
    d = ROUND3 / pair
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir() if p.is_dir() and p.name.startswith("smc_pred_P"))


def discover_seeds(pair, method):
    d = ROUND3 / pair / method
    return sorted((int(p.name) for p in d.iterdir() if p.is_dir() and (p / "samples.json").exists()))


def main():
    all_out = {}
    t_start = time.time()
    for pair in OBJECT_CODES:
        pair_out = {}
        n = 0
        for method in discover_methods(pair):
            seeds = discover_seeds(pair, method)
            if not seeds:
                continue
            method_out = {}
            for seed in seeds:
                sp = ROUND3 / pair / method / str(seed) / "samples.json"
                samples = json.loads(sp.read_text())
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                q1 = compute_q1_batch(actions, pair, device=DEVICE)
                pen = compute_pen_batch(actions, pair, device=DEVICE)
                method_out[str(seed)] = [
                    {"sample_idx": i, "Q1": float(q1[i]), "pen": float(pen[i])} for i in range(len(actions))
                ]
                n += len(actions)
            pair_out[method] = method_out
        all_out[pair] = pair_out
        print(f"[{time.time()-t_start:7.1f}s] {pair}: {n} samples done", flush=True)

    OUT.write_text(json.dumps(all_out))
    print(f"saved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
