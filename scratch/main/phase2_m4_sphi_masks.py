"""
Track M / Phase 2 (M-4) — s_phi (GroundingScorer) masks for the confirmed
Phase-3 main-grid targets: wineglass, flashlight, trigger_sprayer,
lotion_pump (staged) + mug (hard-case). One prepare()+score() call per
object (cached, not per-particle). pred vs GT IoU on the object's own
xyzc.npy point cloud, using the grounding_cache's k-NN-joined per-point
labels (same order/length as xyzc, confirmed in Gate 0-1) as GT -- NOT
load_oakbase_part_points, which returns mesh-vertex points in a different
order/count.

Usage: CUDA_VISIBLE_DEVICES=2 python scratch/main/phase2_m4_sphi_masks.py
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
sys.path.insert(0, str(REPO / "scratch/main/lib"))
sys.path.insert(0, str(REPO / "src"))

from negation_probe import DATA_ROOT  # noqa: E402

from dexter.models.probe.grounding_scorer import GroundingScorer  # noqa: E402

OUT_PATH = REPO / "scratch/main/phase2_sphi_masks.json"
REPORT_PATH = REPO / "scratch/main/phase2_sphi_iou.md"
CHECKPOINT_DIR = REPO / "checkpoints/grounding_probe_v0"
GROUNDING_CACHE = Path("/root/data/grounding_cache")
THRESH = 0.5
IOU_FLAG_THRESH = 0.5

PAIRS = {
    "mug": dict(scene="S10001", target="mug_handle", avoid="mug_body"),
    "wineglass": dict(scene="C14001", target="wineglass_stem", avoid="wineglass_bowl"),
    "flashlight": dict(scene="C23001", target="flashlight_handle", avoid="bulb_and_reflector"),
    "trigger_sprayer": dict(scene="s01103", target="bottle_body", avoid="trigger"),
    "lotion_pump": dict(scene="s02101", target="bottle_body", avoid="pump_head"),
}


def iou(pred_mask, gt_mask):
    inter = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    return float(inter / union) if union > 0 else float("nan")


def main():
    scorer = GroundingScorer(str(CHECKPOINT_DIR), device="cuda")

    results = {}
    for name, info in PAIRS.items():
        scene = info["scene"]
        xyzc = np.load(DATA_ROOT / "data" / scene / "xyzc.npy")
        xyz = xyzc[:, :3].astype(np.float64)

        npz = np.load(GROUNDING_CACHE / f"{scene}.npz", allow_pickle=True)
        gt_labels = np.asarray(npz["labels"], dtype=object)
        assert len(gt_labels) == len(xyz), f"{name}: label/xyz length mismatch"
        # canonicalize raw GT labels to compare against scorer's canonical part names
        canon_table = scorer.canonical_table
        gt_labels_canon = np.array([canon_table[l]["canonical"] for l in gt_labels])

        target_canon = canon_table.get(info["target"], {}).get("canonical", info["target"])
        avoid_canon = canon_table.get(info["avoid"], {}).get("canonical", info["avoid"])

        scorer.prepare(xyz)
        p1_pred_prob = scorer.score(xyz, target_canon).cpu().numpy()
        f_pred_prob = scorer.score(xyz, avoid_canon).cpu().numpy()
        p1_pred_mask = p1_pred_prob >= THRESH
        f_pred_mask = f_pred_prob >= THRESH

        p1_gt_mask = gt_labels_canon == target_canon
        f_gt_mask = gt_labels_canon == avoid_canon

        p1_iou = iou(p1_pred_mask, p1_gt_mask)
        f_iou = iou(f_pred_mask, f_gt_mask)

        results[name] = dict(
            scene=scene, target=target_canon, avoid=avoid_canon, n_points=len(xyz),
            p1_gt_frac=float(p1_gt_mask.mean()), f_gt_frac=float(f_gt_mask.mean()),
            p1_pred_frac=float(p1_pred_mask.mean()), f_pred_frac=float(f_pred_mask.mean()),
            p1_iou=p1_iou, f_iou=f_iou,
            p1_iou_flag=(p1_iou < IOU_FLAG_THRESH), f_iou_flag=(f_iou < IOU_FLAG_THRESH),
        )
        print(f"[{name}] P1(target={target_canon}) IoU={p1_iou:.3f}  "
              f"F(avoid={avoid_canon}) IoU={f_iou:.3f}", flush=True)

    OUT_PATH.write_text(json.dumps(results, indent=2))
    with open(REPORT_PATH, "w") as f:
        f.write("# Phase 2 (M-4) — s_phi pred vs GT mask IoU\n\n")
        f.write("쌍당 1회 prepare()+score() 계산(캐시). threshold=0.5(sigmoid). "
                f"IoU<{IOU_FLAG_THRESH}는 플래그(oracle-pred 격차 해석용).\n\n")
        f.write("| pair | target(P1) | P1 IoU | avoid(F) | F IoU | 플래그 |\n")
        f.write("|---|---|---|---|---|---|\n")
        for name, r in results.items():
            flags = []
            if r["p1_iou_flag"]:
                flags.append("P1 IoU<0.5")
            if r["f_iou_flag"]:
                flags.append("F IoU<0.5")
            f.write(f"| {name} | {r['target']} | {r['p1_iou']:.3f} | {r['avoid']} | {r['f_iou']:.3f} | "
                     f"{', '.join(flags) if flags else '—'} |\n")
    print(f"saved -> {OUT_PATH}, {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
