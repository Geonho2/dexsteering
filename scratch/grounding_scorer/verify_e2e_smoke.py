"""Verification 4: end-to-end smoke test.

s20231 (knife) -> prepare() from xyzc -> score real grasp contact points (from
contact_points_info.json) against 'knife_blade'/'knife_handle' -> compare to
the GT part label (k=5 majority-vote against OakBase part points, same
methodology used throughout this project) for every query entry.

Usage: CUDA_VISIBLE_DEVICES=0 python scratch/grounding_scorer/verify_e2e_smoke.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from dexter.data.oakbase_grounding import label_points_knn_with_agreement, load_oakbase_part_points  # noqa: E402
from dexter.models.probe import GroundingScorer  # noqa: E402

DATA_ROOT = Path("/root/data/dexgys_final")
OAKBASE_ROOT = Path("/root/data/OakInk/OakBase")
CHECKPOINT_DIR = "checkpoints/grounding_probe_v0"
OBJ_ID = "s20231"
CATEGORY = "knife"
NAME = "knife_s231"


def main():
    scorer = GroundingScorer(CHECKPOINT_DIR, device="cuda")

    xyzc = np.load(DATA_ROOT / "data" / OBJ_ID / "xyzc.npy")
    xyz = xyzc[:, :3].astype(np.float64)
    scorer.prepare(xyz)

    part_points, part_labels = load_oakbase_part_points(CATEGORY, NAME, OAKBASE_ROOT)

    contact_data = json.loads((DATA_ROOT / "data" / OBJ_ID / "contact_points_info.json").read_text())

    results = []
    n_correct = 0
    n_total = 0
    for entry_idx, entry in enumerate(contact_data):
        for link, pts in entry.items():
            pts = np.asarray(pts, dtype=np.float64)
            gt_labels, gt_agreement = label_points_knn_with_agreement(pts, part_points, part_labels)

            score_blade = scorer.score(pts, "knife_blade").cpu().numpy()
            score_handle = scorer.score(pts, "knife_handle").cpu().numpy()

            for i in range(len(pts)):
                predicted = "knife_blade" if score_blade[i] > score_handle[i] else "knife_handle"
                correct = predicted == gt_labels[i]
                n_total += 1
                n_correct += int(correct)
                results.append(
                    {
                        "entry_idx": entry_idx,
                        "link": link,
                        "gt_label": gt_labels[i],
                        "gt_agreement": float(gt_agreement[i]),
                        "score_blade": float(score_blade[i]),
                        "score_handle": float(score_handle[i]),
                        "predicted": predicted,
                        "correct": bool(correct),
                    }
                )

    accuracy = n_correct / n_total if n_total else float("nan")
    print(f"{OBJ_ID}: {n_total} contact points across {len(contact_data)} grasp entries")
    print(f"argmax(score_blade, score_handle) vs GT k=5-vote label accuracy: {n_correct}/{n_total} = {accuracy:.4f}")
    for r in results:
        print(
            f"  entry={r['entry_idx']} link={r['link']:14s} gt={r['gt_label']:13s} "
            f"(agree={r['gt_agreement']:.2f})  s(blade)={r['score_blade']:.3f} s(handle)={r['score_handle']:.3f} "
            f"pred={r['predicted']:13s} {'OK' if r['correct'] else 'WRONG'}"
        )

    Path("scratch/grounding_scorer/e2e_smoke_results.json").write_text(
        json.dumps({"accuracy": accuracy, "n_total": n_total, "n_correct": n_correct, "detail": results}, indent=2)
    )


if __name__ == "__main__":
    main()
