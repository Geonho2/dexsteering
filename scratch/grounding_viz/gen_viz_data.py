"""Generate compact per-object JSON data for the s_phi vs OakBase GT
interactive visualization artifact.

For each chosen object: raw xyzc points (quantized int16 per-axis), s_phi
score per category part (quantized uint8, 0-255), and OakBase GT label index
(k=5 majority-vote, uint8 index into that object's part list).

Usage: CUDA_VISIBLE_DEVICES=0 python scratch/grounding_viz/gen_viz_data.py
"""

import json
import sys
from pathlib import Path

import numpy as np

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

OBJECTS = [
    {"obj_id": "s10169", "category": "mug", "name": "mug_s169"},
    {"obj_id": "s20231", "category": "knife", "name": "knife_s231"},
    {"obj_id": "o23101", "category": "flashlight", "name": "flashlight_1"},
    {"obj_id": "o42117", "category": "binoculars", "name": "binoculars_17"},
    {"obj_id": "o13100", "category": "teapot", "name": "teapot_0"},
]

N_SUBSAMPLE = 5000  # points per object, for smooth interactive rendering
SEED = 0


def quantize_positions(xyz: np.ndarray) -> tuple[np.ndarray, list, list]:
    bbox_min = xyz.min(axis=0)
    bbox_max = xyz.max(axis=0)
    span = np.maximum(bbox_max - bbox_min, 1e-9)
    normalized = (xyz - bbox_min) / span  # [0,1]
    q = np.clip(np.round(normalized * 32767), 0, 32767).astype(np.int32)
    return q, bbox_min.tolist(), bbox_max.tolist()


def main():
    canonical_table = load_canonical_table("assets/grounding/part_name_canonical.json")
    scorer = GroundingScorer(CHECKPOINT_DIR, device="cuda")
    rng = np.random.default_rng(SEED)

    out_objects = []
    for spec in OBJECTS:
        obj_id, category, name = spec["obj_id"], spec["category"], spec["name"]
        xyzc = np.load(DATA_ROOT / "data" / obj_id / "xyzc.npy")
        xyz_full = xyzc[:, :3].astype(np.float64)

        idx = rng.choice(len(xyz_full), size=min(N_SUBSAMPLE, len(xyz_full)), replace=False)
        xyz = xyz_full[idx]

        part_points, part_labels = load_oakbase_part_points(category, name, OAKBASE_ROOT)
        gt_labels_raw, gt_agreement = label_points_knn_with_agreement(xyz, part_points, part_labels)
        parts = sorted({canonical_name(p, canonical_table) for p in set(part_labels.tolist())})
        part_to_idx = {p: i for i, p in enumerate(parts)}
        gt_labels_canon = np.array([canonical_name(p, canonical_table) for p in gt_labels_raw])
        gt_idx = np.array([part_to_idx[p] for p in gt_labels_canon], dtype=np.int32)

        scorer.prepare(xyz_full)  # triplane built from the object's full 10k points
        scores_by_part = {}
        for part in parts:
            s = scorer.score(xyz, part).cpu().numpy()
            scores_by_part[part] = np.clip(np.round(s * 255), 0, 255).astype(np.int32).tolist()

        q_pos, bbox_min, bbox_max = quantize_positions(xyz)

        out_objects.append(
            {
                "obj_id": obj_id,
                "category": category,
                "name": name,
                "parts": parts,
                "bbox_min": bbox_min,
                "bbox_max": bbox_max,
                "pos": q_pos.tolist(),  # [N,3] int 0-32767
                "gt_idx": gt_idx.tolist(),  # [N] index into parts
                "gt_agreement": np.round(gt_agreement, 2).tolist(),
                "scores": scores_by_part,  # part -> [N] int 0-255
            }
        )
        print(f"{obj_id} ({category}): {len(xyz)} points, parts={parts}")

    out_path = Path("scratch/grounding_viz/viz_data.json")
    out_path.write_text(json.dumps(out_objects))
    print(f"saved -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
