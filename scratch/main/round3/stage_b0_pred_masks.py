"""Round 3 Stage B/C shared prep -- s_phi (GroundingScorer) predicted P1/F
point sets + GT-free threshold candidates, computed once per pair and saved,
so Stage B (selection threshold swap) and Stage C (reward reparam pilot)
both read the same numbers instead of recomputing GroundingScorer inference.

tau_free candidates (selection-time only; evaluation always keeps tau_obj,
per the round1 definition freeze):
  T1: fixed 10mm.
  T2: tau_free = clip(0.5*g, 5mm, 15mm), g = 10th percentile of
      d(q, P1_pred) for q in F_pred (predicted-mask geometry only, GT-free).
      Also computed in an "oracle" variant (same formula, GT P1/F_delta
      instead of pred) since Stage B evaluates a pred/oracle-mask pair.

Usage: CUDA_VISIBLE_DEVICES=0 python scratch/main/round3/stage_b0_pred_masks.py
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
sys.path.insert(0, str(REPO / "src"))

from metrics_lib import PAIRS, load_pair_geometry  # noqa: E402

from dexter.models.probe.grounding_scorer import GroundingScorer  # noqa: E402

OUT = ROUND3 / "pred_masks_and_thresholds.json"
PRED_THRESH = 0.5
DELTA = 0.005
T1_FIXED = 0.010
T2_CLIP = (0.005, 0.015)


def tau_free_geometric(P1_pts, F_pts):
    if len(P1_pts) == 0 or len(F_pts) == 0:
        return float("nan"), float("nan")
    P1_tree = cKDTree(P1_pts)
    d = P1_tree.query(F_pts)[0]
    g = float(np.percentile(d, 10))
    tau = float(np.clip(0.5 * g, T2_CLIP[0], T2_CLIP[1]))
    return tau, g


def main():
    scorer = GroundingScorer(str(REPO / "checkpoints/grounding_probe_v0"), device="cuda")
    out = {}
    for pair, info in PAIRS.items():
        geom = load_pair_geometry(pair)
        canon_table = scorer.canonical_table
        target_canon = canon_table.get(info["target"], {}).get("canonical", info["target"])
        avoid_canon = canon_table.get(info["avoid"], {}).get("canonical", info["avoid"])
        scorer.prepare(geom["part_pts"])
        p1_prob = scorer.score(geom["part_pts"], target_canon).cpu().numpy()
        f_prob = scorer.score(geom["part_pts"], avoid_canon).cpu().numpy()
        P1_pred_pts = geom["part_pts"][p1_prob >= PRED_THRESH]
        F_pred_pts = geom["part_pts"][f_prob >= PRED_THRESH]
        # F_delta_pred: predicted-F points further than DELTA from predicted-P1
        # (mirrors the GT F_delta construction, fully pred-based / GT-free)
        if len(P1_pred_pts) and len(F_pred_pts):
            P1_pred_tree = cKDTree(P1_pred_pts)
            F_delta_pred_pts = F_pred_pts[P1_pred_tree.query(F_pred_pts)[0] > DELTA]
        else:
            F_delta_pred_pts = F_pred_pts

        tau_free_t2_pred, g_pred = tau_free_geometric(P1_pred_pts, F_delta_pred_pts)
        tau_free_t2_oracle, g_oracle = tau_free_geometric(geom["P1"], geom["F_delta"])

        out[pair] = dict(
            P1_pred_pts=P1_pred_pts.tolist(),
            F_pred_pts=F_pred_pts.tolist(),
            F_delta_pred_pts=F_delta_pred_pts.tolist(),
            n_P1_pred=len(P1_pred_pts), n_F_pred=len(F_pred_pts), n_F_delta_pred=len(F_delta_pred_pts),
            tau_free_T1=T1_FIXED,
            tau_free_T2_pred=tau_free_t2_pred, g_pred=g_pred,
            tau_free_T2_oracle=tau_free_t2_oracle, g_oracle=g_oracle,
        )
        print(f"{pair}: n_P1_pred={len(P1_pred_pts)} n_F_delta_pred={len(F_delta_pred_pts)} "
              f"tau_free_T2_pred={tau_free_t2_pred*1000:.2f}mm tau_free_T2_oracle={tau_free_t2_oracle*1000:.2f}mm",
              flush=True)

    OUT.write_text(json.dumps(out))
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
