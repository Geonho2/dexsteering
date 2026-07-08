#!/usr/bin/env python3
"""Train the s_phi grounding probe: g_phi(f(p)) . e_CLIP(y) / tau -> sigmoid.

Both f (frozen PartField, cached) and e_CLIP (frozen CLIP text encoder) are
fixed; only g_phi (a small MLP) and tau are trained. See
docs/documents/grounding-probe-training.md for the full spec this implements,
and docs/documents/grounding-cache-and-gate.md for the cache this reads from.

Does NOT use the HF Trainer (single small model, simple loop is sufficient per
task spec) — plain PyTorch training loop with early stopping on a held-out
subset of the test split (monitor only; the final eval script in
scripts/eval_grounding_probe.py evaluates the full test split separately).

Usage:
    CUDA_VISIBLE_DEVICES=0 python scripts/train_grounding_probe.py \
        --config configs/probe/grounding_probe.yaml
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from sklearn.metrics import average_precision_score

from dexter.data.oakbase_grounding import (
    GroundingPairBatcher,
    PooledSplit,
    canonical_name,
    load_canonical_table,
    load_pooled_split,
)
from dexter.models.probe import GroundingMLP, load_clip_text_encoder, precompute_text_embeddings
from dexter.models.probe.clip_text import TEMPLATES, mean_embedding_per_name
from dexter.utils.logger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=False)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/probe/grounding_probe.yaml")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def carve_out_val_split(test_split_full: PooledSplit, val_frac: float, seed: int) -> tuple[PooledSplit, set]:
    rng = np.random.default_rng(seed)
    all_ids = sorted(test_split_full.objects)
    n_val = max(1, int(round(len(all_ids) * val_frac)))
    val_ids = set(rng.choice(all_ids, size=n_val, replace=False).tolist())

    val_objects = {oid: obj for oid, obj in test_split_full.objects.items() if oid in val_ids}
    val_category_to_obj_ids: dict[str, list] = {}
    for oid, obj in val_objects.items():
        val_category_to_obj_ids.setdefault(obj.category, []).append(oid)

    val_split = PooledSplit(
        objects=val_objects,
        category_to_obj_ids=val_category_to_obj_ids,
        category_vocab=test_split_full.category_vocab,
    )
    return val_split, val_ids


@torch.no_grad()
def compute_macro_ap(model, pooled_split: PooledSplit, mean_embs: dict, canonical_table: dict, device: str) -> float:
    """Per-part AP (this-part vs. other-parts-within-the-same-category-pool),
    macro-averaged over parts with both classes present. See
    docs/documents/grounding-probe-training.md eval methodology."""
    model.eval()
    aps = []
    for category, obj_ids in pooled_split.category_to_obj_ids.items():
        if not obj_ids:
            continue
        feats = np.concatenate([pooled_split.objects[o].features for o in obj_ids], axis=0).astype(np.float32)
        raw_labels = np.concatenate([pooled_split.objects[o].labels for o in obj_ids], axis=0)
        canon_labels = np.array([canonical_name(l, canonical_table) for l in raw_labels])

        g = model(torch.from_numpy(feats).to(device))  # [N, 512]
        for part in sorted(set(canon_labels.tolist())):
            y_true = (canon_labels == part).astype(np.float32)
            if y_true.sum() == 0 or y_true.sum() == len(y_true):
                continue
            text_emb = mean_embs[part].to(device)
            logits = (g * text_emb).sum(-1) / model.tau
            scores = torch.sigmoid(logits).cpu().numpy()
            aps.append(float(average_precision_score(y_true, scores)))
    model.train()
    return float(np.mean(aps)) if aps else float("nan")


def main():
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    device = args.device

    canonical_table = load_canonical_table(cfg.canonical_table_path)
    excluded = json.loads(Path(cfg.excluded_objects_path).read_text())["excluded"]
    exclude_ids = set(excluded.keys())
    if exclude_ids:
        log.info(f"excluding {len(exclude_ids)} object(s): {sorted(exclude_ids)}")

    log.info("Loading pooled train split into RAM ...")
    train_split = load_pooled_split(
        cfg.cache_dir,
        split="train",
        agreement_thresh=cfg.agreement_thresh,
        exclude_obj_ids=exclude_ids,
        feature_key=cfg.feature_key,
    )
    log.info(f"train objects: {len(train_split.objects)}")

    log.info("Loading pooled test split into RAM (val carve-out for early stopping only) ...")
    test_split_full = load_pooled_split(
        cfg.cache_dir,
        split="test",
        agreement_thresh=cfg.agreement_thresh,
        exclude_obj_ids=exclude_ids,
        feature_key=cfg.feature_key,
    )
    val_split, val_ids = carve_out_val_split(test_split_full, cfg.training.val_frac, cfg.training.seed)
    log.info(
        f"val monitor subset: {len(val_ids)} / {len(test_split_full.objects)} test objects "
        f"(final eval script evaluates all {len(test_split_full.objects)})"
    )
    del test_split_full  # only needed val_split + val_ids; free the rest

    log.info("Loading frozen CLIP text encoder + precomputing text embeddings ...")
    clip_model, clip_tok = load_clip_text_encoder(device)
    text_emb_cache = precompute_text_embeddings(cfg.canonical_table_path, clip_model, clip_tok, device)
    mean_embs = mean_embedding_per_name(text_emb_cache)
    log.info(f"cached {len(text_emb_cache)} (part, template) text embeddings")
    del clip_model, clip_tok
    torch.cuda.empty_cache()

    batcher = GroundingPairBatcher(train_split, canonical_table, seed=cfg.training.seed)

    model = GroundingMLP(
        in_dim=cfg.model.in_dim,
        hidden_dim=cfg.model.hidden_dim,
        out_dim=cfg.model.out_dim,
        init_tau=cfg.model.init_tau,
        min_tau=cfg.model.min_tau,
        max_tau=cfg.model.max_tau,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    total_steps = cfg.training.max_epochs * cfg.training.steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    checkpoint_dir = Path(cfg.output.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, checkpoint_dir / "config.yaml")
    (checkpoint_dir / "val_obj_ids.json").write_text(json.dumps(sorted(val_ids), indent=2))

    template_rng = np.random.default_rng(cfg.training.seed + 1)

    best_val_ap = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    history = []

    for epoch in range(cfg.training.max_epochs):
        model.train()
        epoch_losses = []
        for _ in range(cfg.training.steps_per_epoch):
            feats, names, ys = batcher.sample_batch(cfg.training.batch_size, cfg.training.cross_category_frac)
            template_idx = template_rng.integers(len(TEMPLATES), size=len(names))
            text_embs = torch.stack(
                [text_emb_cache[(n, int(t))] for n, t in zip(names, template_idx)]
            ).to(device)
            feats_t = torch.from_numpy(feats).to(device)
            ys_t = torch.from_numpy(ys).to(device)

            logits = model.score_logits(feats_t, text_embs)
            loss = F.binary_cross_entropy_with_logits(logits, ys_t)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_losses.append(loss.item())

        val_ap = compute_macro_ap(model, val_split, mean_embs, canonical_table, device)
        mean_loss = float(np.mean(epoch_losses))
        log.info(
            f"epoch {epoch}: train_loss={mean_loss:.4f} val_macro_ap={val_ap:.4f} "
            f"tau={model.tau.item():.4f} lr={scheduler.get_last_lr()[0]:.2e}"
        )
        history.append(
            {"epoch": epoch, "train_loss": mean_loss, "val_macro_ap": val_ap, "tau": model.tau.item()}
        )

        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint_dir / "model_best.pt")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= cfg.training.early_stopping_patience:
            log.info(f"early stopping at epoch {epoch} (best epoch {best_epoch}, val_macro_ap={best_val_ap:.4f})")
            break

    torch.save(model.state_dict(), checkpoint_dir / "model_final.pt")
    (checkpoint_dir / "history.json").write_text(
        json.dumps(
            {"history": history, "best_epoch": best_epoch, "best_val_macro_ap": best_val_ap},
            indent=2,
        )
    )
    log.info(f"done. best checkpoint: {checkpoint_dir / 'model_best.pt'} (val_macro_ap={best_val_ap:.4f})")


if __name__ == "__main__":
    main()
