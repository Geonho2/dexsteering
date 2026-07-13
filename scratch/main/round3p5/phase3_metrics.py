"""Round 3.5 Phase 3b -- GT metrics (compute_metrics + pred-mask min_dF) for
the lambda-sweep cells. Mirrors round3's stage_c0_gt_metrics.py, pointed at
round3p5 cells. Idempotent: skips if output exists and covers all cells.

Run in the MAIN .venv:
  CUDA_VISIBLE_DEVICES=<gpu> python scratch/main/round3p5/phase3_metrics.py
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
R35 = REPO / "scratch/main/round3p5"
sys.path.insert(0, str(ROUND2 / "diag"))
sys.path.insert(0, str(ROUND2 / "lib"))

from metrics_lib import PAIRS, compute_metrics, fk_all, load_pair_geometry, per_link_min  # noqa: E402

GT_SANITY = json.loads((ROUND1 / "phase1_2_gt_sanity.json").read_text())
THRESH = json.loads((ROUND3 / "pred_masks_and_thresholds.json").read_text())
ISAAC = json.loads((R35 / "isaac_results.json").read_text())

OUT = R35 / "gt_metrics.json"
DELTA = 0.005


def discover(pair):
    d = R35 / pair
    if not d.exists():
        return {}
    out = {}
    for method_dir in sorted(d.iterdir()):
        if not method_dir.is_dir() or not method_dir.name.startswith("smc_pred_P1_lam"):
            continue
        seeds = sorted(int(p.name) for p in method_dir.iterdir()
                       if p.is_dir() and (p / "samples.json").exists() and (p / "DONE").exists())
        if seeds:
            out[method_dir.name] = seeds
    return out


def main():
    existing = json.loads(OUT.read_text()) if OUT.exists() else {}
    all_out = existing
    for pair in PAIRS:
        tau_obj = GT_SANITY[pair]["tau_obj_mm"] / 1000.0
        geom = load_pair_geometry(pair)
        F_pred_pts = np.asarray(THRESH[pair]["F_pred_pts"], dtype=np.float64)
        P1_pred_pts = np.asarray(THRESH[pair]["P1_pred_pts"], dtype=np.float64)
        F_delta_pred = F_pred_pts[cKDTree(P1_pred_pts).query(F_pred_pts)[0] > DELTA] \
            if len(F_pred_pts) and len(P1_pred_pts) else F_pred_pts
        Fd_pred_tree = cKDTree(F_delta_pred) if len(F_delta_pred) else None

        pair_out = all_out.setdefault(pair, {})
        for method, seeds in discover(pair).items():
            method_out = pair_out.setdefault(method, {})
            for seed in seeds:
                if str(seed) in method_out:
                    continue
                sp = R35 / pair / method / str(seed) / "samples.json"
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
                sim = ISAAC.get(pair, {}).get(method, {}).get(str(seed), {}).get("valid")
                for i, mm in enumerate(m):
                    mm["sample_idx"] = i
                    mm["sim"] = bool(sim[i]) if sim is not None else None
                method_out[str(seed)] = m
            print(f"{pair}/{method}: {len(seeds)} seeds", flush=True)

    OUT.write_text(json.dumps(all_out))
    print(f"saved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
