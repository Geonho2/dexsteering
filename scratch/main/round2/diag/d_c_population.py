"""
Track D-c — population joint distribution: pair x {gen_A, gen_C} x 64 samples
(4 round1 seeds pooled) -> {P(clean), P(sim-success), P(clean AND sim-success)}.
No regeneration, reuses stored round1 samples + Isaac results.

Usage: python scratch/main/round2/diag/d_c_population.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from metrics_lib import PAIRS, compute_metrics, load_pair_geometry  # noqa: E402

REPO = Path("/workspace/dexter")
ROUND1 = REPO / "scratch/main"
OUT = REPO / "scratch/main/round2/diag/d_c_population.json"

GT_SANITY = json.loads((ROUND1 / "phase1_2_gt_sanity.json").read_text())
ISAAC = json.loads((ROUND1 / "phase4_isaac_results.json").read_text())
POOLS = ["gen_A", "gen_C"]


def main():
    results = {}
    for pair in PAIRS:
        tau_obj = GT_SANITY[pair]["tau_obj_mm"] / 1000.0
        geom = load_pair_geometry(pair)
        pair_out = {}
        for pool in POOLS:
            clean_all, sim_all = [], []
            for seed_str, entry in ISAAC[pair].get(pool, {}).items():
                sp = ROUND1 / pair / pool / seed_str / "samples.json"
                if not sp.exists():
                    continue
                samples = json.loads(sp.read_text())
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                m = compute_metrics(actions, geom, tau_obj)
                sim = entry["valid"]
                clean_all.extend([mm["avoid"] for mm in m])
                sim_all.extend([bool(s) for s in sim])
            clean_all = np.array(clean_all)
            sim_all = np.array(sim_all)
            n = len(clean_all)
            pair_out[pool] = dict(
                n=n,
                P_clean=float(clean_all.mean()) if n else float("nan"),
                P_sim_success=float(sim_all.mean()) if n else float("nan"),
                P_clean_and_sim=float((clean_all & sim_all).mean()) if n else float("nan"),
            )
        results[pair] = pair_out
        print(f"=== {pair} ===", flush=True)
        for pool, r in pair_out.items():
            print(f"  {pool:8s} n={r['n']:3d}  P(clean)={r['P_clean']:.3f}  "
                  f"P(sim-success)={r['P_sim_success']:.3f}  P(both)={r['P_clean_and_sim']:.3f}", flush=True)

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
