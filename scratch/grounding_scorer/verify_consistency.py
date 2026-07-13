"""Verification 1: cache-path vs live-path (GroundingScorer) consistency.

For a spread of test-split objects, compares:
  (a) cached features_norm (built by scripts/build_grounding_cache.py) -> g_phi -> score
  (b) GroundingScorer.prepare(raw xyzc) -> score() (live PartField forward + triplane query)
for the SAME points (the object's own 10k xyzc points) and the SAME part names.

If prepare()'s affine + PartField preprocessing exactly replicates the cache
builder's, these should match to float32 precision (~1e-5-1e-6), not just
<1e-3. Reports max/mean abs diff per object/part.

Usage: CUDA_VISIBLE_DEVICES=0 python scratch/grounding_scorer/verify_consistency.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")
from dexter.data.oakbase_grounding import canonical_name, load_canonical_table  # noqa: E402
from dexter.models.probe import GroundingScorer  # noqa: E402

CACHE_DIR = Path("/root/data/grounding_cache")
DATA_ROOT = Path("/root/data/dexgys_final")
CHECKPOINT_DIR = "checkpoints/grounding_probe_v0"

N_OBJECTS = 20


def pick_objects(manifest, n):
    ok = {oid: info for oid, info in manifest.items() if info["status"] == "ok" and info["split"] == "test"}
    by_cat = {}
    for oid, info in ok.items():
        by_cat.setdefault(info["category"], []).append(oid)
    cats = sorted(by_cat)
    chosen = []
    i = 0
    while len(chosen) < n and cats:
        cat = cats[i % len(cats)]
        if by_cat[cat]:
            chosen.append(by_cat[cat].pop())
        else:
            cats.remove(cat)
            continue
        i += 1
    return chosen


def main():
    manifest = json.loads((CACHE_DIR / "manifest.json").read_text())["objects"]
    canonical_table = load_canonical_table("assets/grounding/part_name_canonical.json")
    objects = pick_objects(manifest, N_OBJECTS)
    print(f"testing {len(objects)} objects: {objects}")

    scorer = GroundingScorer(CHECKPOINT_DIR, device="cuda")

    results = []
    for obj_id in objects:
        info = manifest[obj_id]
        npz = np.load(CACHE_DIR / f"{obj_id}.npz", allow_pickle=True)
        cached_features = npz["features_norm"].astype(np.float32)  # [N, 448]
        xyzc = np.load(DATA_ROOT / "data" / obj_id / "xyzc.npy")
        xyz = xyzc[:, :3].astype(np.float64)

        # (a) cache path
        with torch.no_grad():
            g_cached = scorer.model(torch.from_numpy(cached_features).to("cuda"))

        # (b) live path
        scorer.prepare(xyz)

        for raw_part in info["part_vocab"]:
            part = canonical_name(raw_part, canonical_table)
            text_emb = scorer.text_embeddings[part]

            with torch.no_grad():
                logits_cached = (g_cached * text_emb).sum(-1) / scorer.tau
                score_cached = torch.sigmoid(logits_cached).cpu().numpy()

            score_live = scorer.score(xyz, part).cpu().numpy()

            diff = np.abs(score_cached - score_live)
            results.append(
                {
                    "obj_id": obj_id,
                    "category": info["category"],
                    "part": part,
                    "max_abs_diff": float(diff.max()),
                    "mean_abs_diff": float(diff.mean()),
                }
            )
            print(
                f"{obj_id:10s} {info['category']:16s} {part:30s} "
                f"max_diff={diff.max():.2e} mean_diff={diff.mean():.2e}"
            )

    all_max = max(r["max_abs_diff"] for r in results)
    all_mean = float(np.mean([r["mean_abs_diff"] for r in results]))
    print(f"\n=== overall: max_abs_diff={all_max:.2e}, mean_abs_diff={all_mean:.2e} over {len(results)} (obj,part) pairs ===")

    out_dir = Path("scratch/grounding_scorer")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "consistency_results.json").write_text(
        json.dumps({"per_pair": results, "overall_max_abs_diff": all_max, "overall_mean_abs_diff": all_mean}, indent=2)
    )


if __name__ == "__main__":
    main()
