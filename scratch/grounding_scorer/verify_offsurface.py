"""Verification 2: off-surface score decay behavior.

For a few surface points per part (knife_blade/knife_handle, mug_body/mug_handle),
estimate a local outward normal via PCA of k nearest neighbors within the same
point cloud, then score points offset 5mm/15mm/30mm along that normal.

Usage: CUDA_VISIBLE_DEVICES=0 python scratch/grounding_scorer/verify_offsurface.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, "src")
from dexter.data.oakbase_grounding import (  # noqa: E402
    canonical_name,
    label_points_knn_with_agreement,
    load_canonical_table,
    load_oakbase_part_points,
)
from dexter.models.probe import GroundingScorer  # noqa: E402

DATA_ROOT = Path("/root/data/dexgys_final")
OAKBASE_ROOT = Path("/root/data/OakInk/OakBase")
CHECKPOINT_DIR = "checkpoints/grounding_probe_v0"

OBJECTS = {
    "s20231": {"category": "knife", "name": "knife_s231", "parts": ["knife_blade", "knife_handle"]},
    "s10169": {"category": "mug", "name": "mug_s169", "parts": ["mug_body", "mug_handle"]},
}

OFFSETS_M = [0.005, 0.015, 0.030]
N_SAMPLE_POINTS_PER_PART = 20
K_NORMAL = 20


def estimate_outward_normal(xyz: np.ndarray, idx: int, tree: cKDTree, centroid: np.ndarray) -> np.ndarray:
    _, nn_idx = tree.query(xyz[idx], k=K_NORMAL)
    neighborhood = xyz[nn_idx]
    centered = neighborhood - neighborhood.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]  # smallest-variance direction
    # orient outward (away from object centroid)
    if np.dot(normal, xyz[idx] - centroid) < 0:
        normal = -normal
    return normal / np.linalg.norm(normal)


def main():
    scorer = GroundingScorer(CHECKPOINT_DIR, device="cuda")
    canonical_table = load_canonical_table("assets/grounding/part_name_canonical.json")

    results = {}
    for obj_id, info in OBJECTS.items():
        xyzc = np.load(DATA_ROOT / "data" / obj_id / "xyzc.npy")
        xyz = xyzc[:, :3].astype(np.float64)
        centroid = xyz.mean(axis=0)
        tree = cKDTree(xyz)

        part_points, part_labels = load_oakbase_part_points(info["category"], info["name"], OAKBASE_ROOT)
        labels, agreement = label_points_knn_with_agreement(xyz, part_points, part_labels)

        scorer.prepare(xyz)

        rng = np.random.default_rng(0)
        for part_raw in info["parts"]:
            part = canonical_name(part_raw, canonical_table)
            mask = (labels == part_raw) & (agreement >= 1.0)
            candidate_idx = np.where(mask)[0]
            if len(candidate_idx) == 0:
                continue
            sample_idx = rng.choice(candidate_idx, size=min(N_SAMPLE_POINTS_PER_PART, len(candidate_idx)), replace=False)

            on_surface_scores = scorer.score(xyz[sample_idx], part).cpu().numpy()

            offset_scores = {0.0: float(on_surface_scores.mean())}
            for offset in OFFSETS_M:
                offset_points = np.stack(
                    [xyz[i] + offset * estimate_outward_normal(xyz, i, tree, centroid) for i in sample_idx]
                )
                scores = scorer.score(offset_points, part).cpu().numpy()
                offset_scores[offset] = float(scores.mean())

            key = f"{obj_id}:{part}"
            results[key] = {
                "obj_id": obj_id,
                "category": info["category"],
                "part": part,
                "n_points": len(sample_idx),
                "score_by_offset_m": offset_scores,
            }
            print(f"{key:30s} " + "  ".join(f"{k*1000:.0f}mm={v:.4f}" if isinstance(k, float) and k > 0 else f"0mm={v:.4f}" for k, v in offset_scores.items()))

    Path("scratch/grounding_scorer/offsurface_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
