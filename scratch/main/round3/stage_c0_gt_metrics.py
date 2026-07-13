"""Round 3 Stage C aggregation prep -- same GT-based per-particle metrics as
stage_a0_gt_metrics.py, but for the Stage C potential-reparam pilot samples
(scratch/main/round3/{pair}/smc_pred_P{1,2,3}_lam{1,2}/{seed}/samples.json)
instead of the round2 pool. Reuses the pred-mask point sets already computed
by stage_b0_pred_masks.py (no GroundingScorer reload needed).

Usage: python scratch/main/round3/stage_c0_gt_metrics.py
(CPU/light-GPU: FK on cuda:0, cKDTree on CPU -- no model/GroundingScorer)
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path("/workspace/dexter")
ROUND1 = REPO / "scratch/main"
ROUND2 = REPO / "scratch/main/round2"
ROUND3 = REPO / "scratch/main/round3"
sys.path.insert(0, str(ROUND2 / "diag"))
sys.path.insert(0, str(ROUND2 / "lib"))

from metrics_lib import PAIRS, compute_metrics, fk_all, load_pair_geometry, per_link_min  # noqa: E402

GT_SANITY = json.loads((ROUND1 / "phase1_2_gt_sanity.json").read_text())
THRESH = json.loads((ROUND3 / "pred_masks_and_thresholds.json").read_text())
ROUND3_ISAAC = json.loads((ROUND3 / "round3_isaac_results.json").read_text())

OUT = ROUND3 / "gt_metrics_stage_c.json"
DELTA = 0.005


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
    for pair in PAIRS:
        tau_obj = GT_SANITY[pair]["tau_obj_mm"] / 1000.0
        geom = load_pair_geometry(pair)

        F_pred_pts = np.asarray(THRESH[pair]["F_pred_pts"], dtype=np.float64)
        P1_pred_pts = np.asarray(THRESH[pair]["P1_pred_pts"], dtype=np.float64)
        F_delta_pred = F_pred_pts[cKDTree(P1_pred_pts).query(F_pred_pts)[0] > DELTA] if len(F_pred_pts) and len(P1_pred_pts) else F_pred_pts
        Fd_pred_tree = cKDTree(F_delta_pred) if len(F_delta_pred) else None

        pair_out = {}
        for method in discover_methods(pair):
            seeds = discover_seeds(pair, method)
            if not seeds:
                continue
            method_out = {}
            for seed in seeds:
                sp = ROUND3 / pair / method / str(seed) / "samples.json"
                samples = json.loads(sp.read_text())
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                m = compute_metrics(actions, geom, tau_obj)

                if Fd_pred_tree is None:
                    for mm in m:
                        mm["min_dF_pred"], mm["violation_pred"] = float("inf"), False
                else:
                    fk = fk_all(actions)
                    min_dF_pred = np.stack(list(per_link_min(fk, Fd_pred_tree).values())).min(axis=0)
                    for i, mm in enumerate(m):
                        mm["min_dF_pred"] = float(min_dF_pred[i])
                        mm["violation_pred"] = bool(min_dF_pred[i] < tau_obj)

                sim = ROUND3_ISAAC.get(pair, {}).get(method, {}).get(str(seed), {}).get("valid")
                for i, mm in enumerate(m):
                    mm["sample_idx"] = i
                    mm["sim"] = bool(sim[i]) if sim is not None else None
                method_out[str(seed)] = m
            pair_out[method] = method_out
            print(f"{pair}/{method}: {len(seeds)} seeds", flush=True)
        all_out[pair] = pair_out

    OUT.write_text(json.dumps(all_out))
    print(f"saved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
