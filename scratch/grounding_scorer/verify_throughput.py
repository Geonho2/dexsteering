"""Verification 3: throughput benchmark for prepare()/score().

Usage: CUDA_VISIBLE_DEVICES=0 python scratch/grounding_scorer/verify_throughput.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")
from dexter.models.probe import GroundingScorer  # noqa: E402

DATA_ROOT = Path("/root/data/dexgys_final")
CHECKPOINT_DIR = "checkpoints/grounding_probe_v0"
OBJ_ID = "s20231"
N_WARMUP = 3
N_TIMED = 10


def timeit(fn, n_warmup=N_WARMUP, n_timed=N_TIMED):
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_timed):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_timed


def main():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}")

    scorer = GroundingScorer(CHECKPOINT_DIR, device="cuda")
    xyzc = np.load(DATA_ROOT / "data" / OBJ_ID / "xyzc.npy")
    xyz = xyzc[:, :3].astype(np.float64)

    prepare_latency = timeit(lambda: scorer.prepare(xyz))
    print(f"prepare() latency: {prepare_latency*1000:.2f} ms (N={len(xyz)} points)")

    scorer.prepare(xyz)
    rng = np.random.default_rng(0)
    bbox_min, bbox_max = xyz.min(axis=0), xyz.max(axis=0)

    results = {"gpu": gpu_name, "prepare_ms": prepare_latency * 1000, "score_by_M": {}}
    for m in [100, 10_000, 1_000_000]:
        query_points = rng.uniform(bbox_min, bbox_max, size=(m, 3))
        latency = timeit(lambda: scorer.score(query_points, "knife_blade"), n_warmup=3, n_timed=5 if m < 1_000_000 else 3)
        print(f"score(M={m:>9,}): {latency*1000:.3f} ms  ({m/latency:,.0f} points/sec)")
        results["score_by_M"][m] = {"latency_ms": latency * 1000, "points_per_sec": m / latency}

    Path("scratch/grounding_scorer/throughput_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
