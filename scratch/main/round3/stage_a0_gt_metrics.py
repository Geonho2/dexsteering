"""Round 3 Stage A-0 — consolidate GT-based per-particle metrics + SimSuccess
for every stored round1/round2 particle into one pool file, so Stage A-1
(analytic scores) and Stage A-2 (new selection rules) have a single source
of truth to merge into (by pair/method/seed/sample_idx index).

Reuses round2's diag/metrics_lib.py (compute_metrics) and the same pred-mask
augmentation stage4_main_table_v2.py already does (GroundingScorer s_phi F
mask, same PRED_THRESH=0.5) -- no new metric definitions introduced.

Run in the main .venv (python 3.11) -- needs GroundingScorer/torch/CLIP.
Usage: CUDA_VISIBLE_DEVICES=0 python scratch/main/round3/stage_a0_gt_metrics.py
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
sys.path.insert(0, str(REPO / "src"))

from metrics_lib import PAIRS, compute_metrics, fk_all, load_pair_geometry, per_link_min  # noqa: E402

from dexter.models.probe.grounding_scorer import GroundingScorer  # noqa: E402

GT_SANITY = json.loads((ROUND1 / "phase1_2_gt_sanity.json").read_text())
ROUND1_ISAAC = json.loads((ROUND1 / "phase4_isaac_results.json").read_text())
ROUND2_ISAAC = json.loads((ROUND2 / "round2_isaac_results.json").read_text())

OUT = ROUND3 / "gt_metrics.json"
PRED_THRESH = 0.5


def get_valid(pair, method, seed):
    r2 = ROUND2_ISAAC.get(pair, {}).get(method, {}).get(str(seed))
    if r2:
        return r2["valid"]
    r1 = ROUND1_ISAAC.get(pair, {}).get(method, {}).get(str(seed))
    if r1:
        return r1["valid"]
    return None


def discover_methods(pair):
    d = ROUND2 / pair
    return sorted(p.name for p in d.iterdir() if p.is_dir())


def discover_seeds(pair, method):
    d = ROUND2 / pair / method
    return sorted((int(p.name) for p in d.iterdir() if p.is_dir() and (p / "samples.json").exists()))


def main():
    scorer = GroundingScorer(str(REPO / "checkpoints/grounding_probe_v0"), device="cuda")
    all_out = {}

    for pair in PAIRS:
        print(f"=== {pair} ===", flush=True)
        tau_obj = GT_SANITY[pair]["tau_obj_mm"] / 1000.0
        geom = load_pair_geometry(pair)

        canon_table = scorer.canonical_table
        avoid_canon = canon_table.get(PAIRS[pair]["avoid"], {}).get("canonical", PAIRS[pair]["avoid"])
        scorer.prepare(geom["part_pts"])
        f_prob = scorer.score(geom["part_pts"], avoid_canon).cpu().numpy()
        F_pred_pts = geom["part_pts"][f_prob >= PRED_THRESH]
        F_delta_pred = F_pred_pts[geom["P1_tree"].query(F_pred_pts)[0] > 0.005] if len(F_pred_pts) else F_pred_pts
        Fd_pred_tree = cKDTree(F_delta_pred) if len(F_delta_pred) else None

        pair_out = {}
        for method in discover_methods(pair):
            seeds = discover_seeds(pair, method)
            if not seeds:
                continue
            method_out = {}
            for seed in seeds:
                sp = ROUND2 / pair / method / str(seed) / "samples.json"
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

                sim = get_valid(pair, method, seed)
                for i, mm in enumerate(m):
                    mm["sample_idx"] = i
                    mm["sim"] = bool(sim[i]) if sim is not None else None
                method_out[str(seed)] = m
            pair_out[method] = method_out
            print(f"  {method}: {len(seeds)} seeds", flush=True)
        all_out[pair] = pair_out

    OUT.write_text(json.dumps(all_out))
    print(f"saved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
