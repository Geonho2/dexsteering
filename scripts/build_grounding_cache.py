#!/usr/bin/env python3
"""Build the OakBase-part-labeled PartField feature cache for the s_phi
grounding probe.

For every scene (obj_id) that appears in train.json/test.json and joins to an
OakBase instance (see dexter.data.oakbase_grounding), this:
  1. loads xyzc.npy's point cloud (raw, model-frame coordinates),
  2. k-NN(k=5) majority-vote labels each point against that instance's OakBase
     part_*.ply points, keeping the per-point agreement ratio,
  3. computes a per-object bbox-centering affine and runs the frozen PartField
     encoder on both the raw and the per-object-normalized point cloud,
  4. saves one {obj_id}.npz cache file with everything above.

A manifest.json is written at the end mapping every candidate obj_id to its
resolution status (ok / no_xyzc / join_failed) and split (train/test, with
train+test overlaps assigned to test — logged separately).

Usage:
    CUDA_VISIBLE_DEVICES=0 python scripts/build_grounding_cache.py \
        --data-root /root/data/dexgys_final \
        --oakbase-root /root/data/OakInk/OakBase \
        --cache-dir /root/data/grounding_cache

    # Smoke test on a handful of objects first:
    CUDA_VISIBLE_DEVICES=0 python scripts/build_grounding_cache.py --limit 10
"""

import argparse
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm

from dexter.data.oakbase_grounding import (
    GroundingFeatureCacheBuilder,
    assign_splits,
    load_object_id_maps,
)
from dexter.models.dexter.configuration_dexter import EncoderConfig
from dexter.models.encoders.partfield import PartField
from dexter.utils.logger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=False)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="/root/data/dexgys_final")
    p.add_argument("--oakbase-root", default="/root/data/OakInk/OakBase")
    p.add_argument("--cache-dir", default="/root/data/grounding_cache")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=None, help="only process the first N obj_ids (smoke test)")
    p.add_argument("--force", action="store_true", help="rebuild .npz even if it already exists")
    return p.parse_args()


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    oakbase_root = Path(args.oakbase_root)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading split/cate_id assignment from train.json/test.json ...")
    split_and_cate, overlap = assign_splits(data_root / "train.json", data_root / "test.json")
    if overlap:
        log.warning(f"{len(overlap)} obj_id(s) appear in both train.json and test.json, assigned to test: {overlap}")
    obj_ids = sorted(split_and_cate)
    if args.limit is not None:
        obj_ids = obj_ids[: args.limit]
    log.info(f"{len(obj_ids)} candidate obj_id(s) to process")

    log.info("Loading frozen PartField encoder ...")
    encoder_cfg = EncoderConfig(
        type="partfield",
        variant="base",
        normalize_point_cloud=True,
        downsample_patch_embeddings=True,
        freeze=True,
    )
    model = PartField.from_pretrained(encoder_cfg).to(args.device).eval()
    for param in model.parameters():
        param.requires_grad = False

    object_id_maps = load_object_id_maps(data_root)
    builder = GroundingFeatureCacheBuilder(model, data_root, oakbase_root, device=args.device)

    manifest = {}
    n_ok = n_no_xyzc = n_join_failed = n_skipped_existing = 0
    t0 = time.time()

    for obj_id in tqdm(obj_ids, desc="building grounding cache"):
        split, cate_id = split_and_cate[obj_id]
        out_path = cache_dir / f"{obj_id}.npz"

        if out_path.exists() and not args.force:
            # Still need category/name/part_vocab for the manifest; cheap re-derivation.
            try:
                npz = __import__("numpy").load(out_path, allow_pickle=True)
                manifest[obj_id] = {
                    "status": "ok",
                    "split": split,
                    "cate_id": cate_id,
                    "category": str(npz["category"]),
                    "name": str(npz["name"]),
                    "n_points": int(npz["labels"].shape[0]),
                    "part_vocab": [str(x) for x in npz["part_vocab"]],
                }
                n_skipped_existing += 1
                continue
            except Exception as e:  # corrupt cache file -> rebuild
                log.warning(f"[{obj_id}] existing cache unreadable ({e}), rebuilding")

        scene_dir = data_root / "data" / obj_id
        if not (scene_dir / "xyzc.npy").exists():
            manifest[obj_id] = {"status": "no_xyzc", "split": split, "cate_id": cate_id}
            n_no_xyzc += 1
            continue

        record = builder.build_for_object(obj_id, cate_id, object_id_maps)
        if record is None:
            manifest[obj_id] = {"status": "join_failed", "split": split, "cate_id": cate_id}
            n_join_failed += 1
            continue

        builder.save(cache_dir, obj_id, record)
        manifest[obj_id] = {
            "status": "ok",
            "split": split,
            "cate_id": cate_id,
            "category": record["category"],
            "name": record["name"],
            "n_points": int(record["labels"].shape[0]),
            "part_vocab": list(record["part_vocab"]),
        }
        n_ok += 1

    elapsed = time.time() - t0
    manifest_path = cache_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "objects": manifest,
                "overlap_train_test_obj_ids": overlap,
                "counts": {
                    "ok": n_ok,
                    "no_xyzc": n_no_xyzc,
                    "join_failed": n_join_failed,
                    "skipped_existing": n_skipped_existing,
                    "total": len(obj_ids),
                },
                "elapsed_seconds": elapsed,
            },
            indent=2,
        )
    )
    log.info(
        f"Done in {elapsed:.1f}s — ok={n_ok} no_xyzc={n_no_xyzc} join_failed={n_join_failed} "
        f"skipped_existing={n_skipped_existing} / total={len(obj_ids)}"
    )
    log.info(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
