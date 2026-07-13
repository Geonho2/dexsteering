"""
Phase 0-c — s_phi (GroundingScorer) validation for the 3 SMC-main objects.

For each object's xyzc point cloud, restrict to points whose OakBase oracle
label (k-NN(k=5) majority vote against the OakBase part_*.ply, per
docs/documents/oakbase-negation-steering.md) is either the target (P1) or
avoid (F) part, then compare against s_phi's argmax(score(target), score(avoid))
prediction:
  - per-part IoU (both on raw F and on F_delta = F eroded by delta=5mm from P1)
  - distribution of distance-to-oracle-boundary for mismatched points (are
    disagreements concentrated at the P1/F boundary, or scattered further in?)

Usage: CUDA_VISIBLE_DEVICES=0 python scratch/smc_main/phase0c_sphi_validation.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

PRIOR_SCRATCHPAD = "/workspace/dexter/scratch/main/lib"
sys.path.insert(0, PRIOR_SCRATCHPAD)
sys.path.insert(0, "/workspace/dexter/scratch/screening/phase1_2_ab_screen")
sys.path.insert(0, "/workspace/dexter/scratch/screening/smoke_abc")
sys.path.insert(0, "/workspace/dexter/src")

from ab_screen import build_xyzc_label_index_knn, label_points_knn  # noqa: E402
from negation_probe import DATA_ROOT, DEVICE  # noqa: E402
from smoke_abc import OBJECTS  # noqa: E402

from dexter.models.probe import GroundingScorer  # noqa: E402

REPO = Path("/workspace/dexter")
OUT_PATH = REPO / "scratch/smc_main/phase0c_sphi_results.json"
CHECKPOINT_DIR = "checkpoints/grounding_probe_v0"
DELTA = 0.005


def iou(pred, oracle, label):
    p = pred == label
    o = oracle == label
    union = np.logical_or(p, o).sum()
    return float(np.logical_and(p, o).sum() / union) if union > 0 else float("nan")


def main():
    scorer = GroundingScorer(CHECKPOINT_DIR, device=DEVICE)
    results = {}

    for obj_name, info in OBJECTS.items():
        xyz, xyzc_labels, xyz_tree = build_xyzc_label_index_knn(
            info["scene"], info["category"], info["name"]
        )
        target, avoid = info["target"], info["avoid"]

        # xyz points are (N,3), xyzc_labels are the k-NN(k=5) oracle labels
        # already computed against OakBase part points for the full xyzc cloud.
        mask = np.isin(xyzc_labels, [target, avoid])
        pts = xyz[mask]
        oracle = xyzc_labels[mask]
        n_total = len(xyzc_labels)

        scorer.prepare(xyz)
        s_target = scorer.score(pts, target).cpu().numpy()
        s_avoid = scorer.score(pts, avoid).cpu().numpy()
        pred = np.where(s_target >= s_avoid, target, avoid)

        iou_target = iou(pred, oracle, target)
        iou_avoid = iou(pred, oracle, avoid)
        acc = float(np.mean(pred == oracle))

        # erosion: keep only F points farther than DELTA from any P1 oracle point
        P1_pts = pts[oracle == target]
        F_pts = pts[oracle == avoid]
        F_pred = pred[oracle == avoid]
        if len(P1_pts) and len(F_pts):
            d_to_p1 = cKDTree(P1_pts).query(F_pts)[0]
            eroded_mask = d_to_p1 > DELTA
            iou_avoid_eroded = iou(
                F_pred[eroded_mask], np.full(eroded_mask.sum(), avoid), avoid
            ) if eroded_mask.any() else float("nan")
            acc_avoid_eroded = float(np.mean(F_pred[eroded_mask] == avoid)) if eroded_mask.any() else float("nan")
        else:
            iou_avoid_eroded, acc_avoid_eroded = float("nan"), float("nan")

        # mismatch -> distance to the nearest point carrying the *other* oracle
        # label (boundary-proximity proxy: small distance == likely boundary
        # ambiguity rather than a true grounding failure)
        mismatch = pred != oracle
        boundary_dists = []
        if mismatch.any():
            target_tree = cKDTree(pts[oracle == target]) if (oracle == target).any() else None
            avoid_tree = cKDTree(pts[oracle == avoid]) if (oracle == avoid).any() else None
            for i in np.where(mismatch)[0]:
                other_tree = avoid_tree if oracle[i] == target else target_tree
                if other_tree is not None:
                    boundary_dists.append(float(other_tree.query(pts[i])[0]))

        results[obj_name] = dict(
            scene=info["scene"], target=target, avoid=avoid,
            n_total_xyzc=n_total, n_target_or_avoid=int(mask.sum()),
            n_target=int((oracle == target).sum()), n_avoid=int((oracle == avoid).sum()),
            accuracy=acc, iou_target=iou_target, iou_avoid=iou_avoid,
            n_mismatch=int(mismatch.sum()),
            iou_avoid_after_erosion_5mm=iou_avoid_eroded,
            acc_avoid_after_erosion_5mm=acc_avoid_eroded,
            mismatch_boundary_dist_mm=dict(
                n=len(boundary_dists),
                q25=float(np.percentile(boundary_dists, 25) * 1000) if boundary_dists else None,
                median=float(np.median(boundary_dists) * 1000) if boundary_dists else None,
                q75=float(np.percentile(boundary_dists, 75) * 1000) if boundary_dists else None,
                max=float(np.max(boundary_dists) * 1000) if boundary_dists else None,
            ),
        )
        print(
            f"[{obj_name}] acc={acc:.3f} IoU(target)={iou_target:.3f} IoU(avoid)={iou_avoid:.3f} "
            f"IoU(avoid,eroded5mm)={iou_avoid_eroded:.3f} n_mismatch={int(mismatch.sum())}/{int(mask.sum())} "
            f"low_IoU_flag={'YES' if min(iou_target, iou_avoid) < 0.6 else 'no'}",
            flush=True,
        )

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
