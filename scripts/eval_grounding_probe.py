#!/usr/bin/env python3
"""Evaluate the s_phi grounding probe on the full test split (319 objects).

Implements the 5 evaluation axes from docs/documents/grounding-probe-training.md:
  1. per-part macro AP + mIoU@0.5, category breakdown.
  2. cross-category negative rejection (mean score, FPR@0.5 for structurally
     irrelevant part-name queries).
  3. calibration: reliability diagram + ECE, temperature scaling fit on a
     held-out val subset (train_grounding_probe.py's val_obj_ids.json),
     re-measured ECE on test, tau_calib saved alongside the checkpoint.
  4. paraphrase robustness for knife/mug/teapot/binoculars/flashlight.
  5. qualitative s_phi(., y_neg) heatmaps for 5 negation-census clean objects.

Usage:
    CUDA_VISIBLE_DEVICES=0 python scripts/eval_grounding_probe.py \
        --checkpoint-dir checkpoints/grounding_probe_v0 \
        --out-dir docs/documents/grounding-network/grounding_probe_eval_assets
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from sklearn.metrics import average_precision_score

from dexter.data.oakbase_grounding import (
    PooledSplit,
    canonical_name,
    load_canonical_table,
    load_pooled_split,
)
from dexter.models.probe import GroundingMLP, encode_texts, load_clip_text_encoder, precompute_text_embeddings
from dexter.models.probe.clip_text import mean_embedding_per_name
from dexter.utils.logger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=False)

DATA_ROOT = Path("/root/data/dexgys_final")

# Task 5 — negation-census "clean part-avoidance" cases (docs/documents/dataset
# analysis.md §1.2). y_neg is manually specified (no instruction parser exists yet).
QUALITATIVE_OBJECTS = {
    "o42117": {
        "category": "binoculars",
        "y_neg": "objective_lens",
        "guidance": "...avoid touching the objective lens.",
    },
    "s12184": {
        "category": "bowl",
        "y_neg": "bowl_body",
        "guidance": "...grip the sides firmly without touching the contents.",
        "note": (
            "OakBase's bowl category has only 1 part (bowl_body) — 'contents' is not "
            "a mesh part at all (the point cloud only samples the bowl's solid "
            "surface, never liquid/food inside it). There is no valid OakBase y_neg "
            "for this negation target; visualizing s_phi(., 'bowl_body') here just "
            "shows the (trivial, whole-surface) positive score. This is a genuine "
            "coverage gap of a part-segmentation-based grounder, not a probe bug — "
            "see docs for discussion."
        ),
    },
    "o23101": {
        "category": "flashlight",
        "y_neg": "bulb_and_reflector",
        "guidance": "...grasp the handle...and avoid touching the bulb and reflector.",
    },
    "s20231": {
        "category": "knife",
        "y_neg": "knife_blade",
        "guidance": "...gripping its handle with 5 fingers to avoid the blade.",
    },
    "s10169": {
        "category": "mug",
        "y_neg": "mug_handle",
        "guidance": "...grasp the body without the handle.",
    },
}

# Task 4 — hand-written paraphrases (canonical name -> 3 non-canonical phrasings).
PARAPHRASES = {
    "knife_blade": ["knife blade", "the cutting edge", "the sharp part"],
    "knife_handle": ["knife handle", "the grip", "the part you hold"],
    "mug_body": ["mug body", "the main container", "the cup part"],
    "mug_handle": ["mug handle", "the handle you hold", "the loop on the side"],
    "teapot_body": ["teapot body", "the main container", "the pot part"],
    "teapot_handle": ["teapot handle", "the grip", "the part you hold"],
    "teapot_lid": ["teapot lid", "the cover", "the top cap"],
    "teapot_spout": ["teapot spout", "the pouring nozzle", "the beak"],
    "eyepiece": ["binocular eyepiece", "the eye lens", "the part near your eyes"],
    "objective_lens": ["binocular objective lens", "the front lens", "the far lens"],
    "bulb_and_reflector": ["flashlight bulb", "the light-emitting end", "the front light head"],
    "flashlight_handle": ["flashlight handle", "the grip", "the body you hold"],
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir", default="checkpoints/grounding_probe_v0")
    p.add_argument("--checkpoint-name", default="model_best.pt")
    p.add_argument("--out-dir", default="docs/documents/grounding-network/grounding_probe_eval_assets")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_model_and_cfg(checkpoint_dir: Path, checkpoint_name: str, device: str):
    cfg = OmegaConf.load(checkpoint_dir / "config.yaml")
    model = GroundingMLP(
        in_dim=cfg.model.in_dim,
        hidden_dim=cfg.model.hidden_dim,
        out_dim=cfg.model.out_dim,
        init_tau=cfg.model.init_tau,
        min_tau=cfg.model.min_tau,
        max_tau=cfg.model.max_tau,
    ).to(device)
    state = torch.load(checkpoint_dir / checkpoint_name, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, cfg


@torch.no_grad()
def build_eval_pairs(model, pooled_split: PooledSplit, mean_embs: dict, canonical_table: dict, device: str) -> dict:
    """Per-(category,part) one-vs-rest pools: for every part canonically valid in
    a category, label every point in that category's objects 1 (true part) or 0
    (a different part in the same category). Returns {part: {scores, logits,
    labels, category}}."""
    per_part = {}
    for category, obj_ids in pooled_split.category_to_obj_ids.items():
        if not obj_ids:
            continue
        feats = np.concatenate([pooled_split.objects[o].features for o in obj_ids], axis=0).astype(np.float32)
        raw_labels = np.concatenate([pooled_split.objects[o].labels for o in obj_ids], axis=0)
        canon_labels = np.array([canonical_name(l, canonical_table) for l in raw_labels])

        g = model(torch.from_numpy(feats).to(device))
        for part in sorted(set(canon_labels.tolist())):
            y_true = (canon_labels == part).astype(np.float32)
            if y_true.sum() == 0 or y_true.sum() == len(y_true):
                continue
            text_emb = mean_embs[part].to(device)
            logits = (g * text_emb).sum(-1) / model.tau
            scores = torch.sigmoid(logits).cpu().numpy()
            per_part[part] = {
                "scores": scores,
                "logits": logits.cpu().numpy(),
                "labels": y_true,
                "category": category,
            }
    return per_part


def task1_ap_iou(per_part: dict, threshold: float = 0.5) -> dict:
    rows = []
    for part, d in per_part.items():
        scores, labels = d["scores"], d["labels"]
        ap = float(average_precision_score(labels, scores))
        pred = scores >= threshold
        tp = float(np.sum(pred & (labels == 1)))
        fp = float(np.sum(pred & (labels == 0)))
        fn = float(np.sum((~pred) & (labels == 1)))
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")
        rows.append(
            {
                "part": part,
                "category": d["category"],
                "n_points": int(len(labels)),
                "n_pos": int(labels.sum()),
                "ap": ap,
                "iou_at_0.5": iou,
            }
        )
    macro_ap = float(np.mean([r["ap"] for r in rows]))
    macro_iou = float(np.mean([r["iou_at_0.5"] for r in rows]))

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    category_summary = {
        cat: {
            "n_parts": len(rs),
            "mean_ap": float(np.mean([r["ap"] for r in rs])),
            "mean_iou": float(np.mean([r["iou_at_0.5"] for r in rs])),
        }
        for cat, rs in sorted(by_cat.items())
    }

    return {
        "per_part": sorted(rows, key=lambda r: r["ap"]),
        "macro_ap": macro_ap,
        "macro_iou": macro_iou,
        "category_summary": category_summary,
    }


@torch.no_grad()
def task2_cross_category_rejection(
    model, pooled_split: PooledSplit, mean_embs: dict, canonical_table: dict, device: str,
    n_queries_per_object: int = 3, seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    category_vocab_canon = {
        cat: {canonical_name(n, canonical_table) for n in names} for cat, names in pooled_split.category_vocab.items()
    }
    all_canon = sorted({v["canonical"] for v in canonical_table.values()})

    all_scores = []
    per_query = []
    for obj_id, obj in pooled_split.objects.items():
        invalid = [n for n in all_canon if n not in category_vocab_canon[obj.category]]
        if not invalid:
            continue
        chosen = rng.choice(invalid, size=min(n_queries_per_object, len(invalid)), replace=False)
        g = model(torch.from_numpy(obj.features.astype(np.float32)).to(device))
        for part in chosen:
            text_emb = mean_embs[part].to(device)
            logits = (g * text_emb).sum(-1) / model.tau
            scores = torch.sigmoid(logits).cpu().numpy()
            all_scores.append(scores)
            per_query.append(
                {
                    "obj_id": obj_id,
                    "category": obj.category,
                    "queried_part": part,
                    "mean_score": float(scores.mean()),
                    "fpr_at_0.5": float((scores >= 0.5).mean()),
                }
            )
    all_scores_flat = np.concatenate(all_scores)
    return {
        "mean_score_overall": float(all_scores_flat.mean()),
        "fpr_at_0.5_overall": float((all_scores_flat >= 0.5).mean()),
        "n_queries": len(per_query),
        "n_points_scored": int(len(all_scores_flat)),
        "per_query_sample": per_query[:50],
    }


def compute_ece(scores: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> tuple[float, list]:
    bin_edges = np.linspace(0, 1, n_bins + 1)
    n = len(scores)
    ece_val = 0.0
    bins = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (scores >= lo) & (scores < hi) if i < n_bins - 1 else (scores >= lo) & (scores <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append({"bin": [float(lo), float(hi)], "count": 0, "conf": None, "acc": None})
            continue
        conf = float(scores[mask].mean())
        acc = float(labels[mask].mean())
        ece_val += (cnt / n) * abs(acc - conf)
        bins.append({"bin": [float(lo), float(hi)], "count": cnt, "conf": conf, "acc": acc})
    return float(ece_val), bins


def fit_temperature(logits: np.ndarray, labels: np.ndarray, device: str, max_iter: int = 200) -> float:
    """Scalar post-hoc temperature scaling: find T minimizing BCE(logits/T, labels).
    Parameterized as exp(log_T) for positivity/stability (standard practice)."""
    log_t = torch.nn.Parameter(torch.zeros(1, device=device))
    logits_t = torch.from_numpy(logits).float().to(device)
    labels_t = torch.from_numpy(labels).float().to(device)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        t = log_t.exp()
        loss = F.binary_cross_entropy_with_logits(logits_t / t, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().item())


def task3_calibration(per_part_val: dict, per_part_test: dict, device: str, out_dir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    val_labels = np.concatenate([d["labels"] for d in per_part_val.values()])
    val_logits = np.concatenate([d["logits"] for d in per_part_val.values()])

    test_scores = np.concatenate([d["scores"] for d in per_part_test.values()])
    test_labels = np.concatenate([d["labels"] for d in per_part_test.values()])
    test_logits = np.concatenate([d["logits"] for d in per_part_test.values()])

    ece_before, bins_before = compute_ece(test_scores, test_labels)

    tau_calib = fit_temperature(val_logits, val_labels, device)
    test_scores_calib = 1.0 / (1.0 + np.exp(-(test_logits / tau_calib)))
    ece_after, bins_after = compute_ece(test_scores_calib, test_labels)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, bins, title in [
        (axes[0], bins_before, f"before (ECE={ece_before:.4f})"),
        (axes[1], bins_after, f"after tau_calib={tau_calib:.3f} (ECE={ece_after:.4f})"),
    ]:
        confs = [b["conf"] for b in bins if b["conf"] is not None]
        accs = [b["acc"] for b in bins if b["acc"] is not None]
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        ax.bar(confs, accs, width=0.05, alpha=0.7, edgecolor="k")
        ax.set_xlabel("confidence (score)")
        ax.set_ylabel("empirical accuracy")
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
    fig.suptitle("Reliability diagram — test split, pooled per-part one-vs-rest pairs")
    fig.tight_layout()
    fig.savefig(out_dir / "reliability_diagram.png", dpi=140)
    plt.close(fig)

    return {
        "ece_before": ece_before,
        "ece_after": ece_after,
        "tau_calib": tau_calib,
        "bins_before": bins_before,
        "bins_after": bins_after,
        "n_val_pairs": int(len(val_labels)),
        "n_test_pairs": int(len(test_labels)),
    }


@torch.no_grad()
def task4_paraphrase_robustness(
    model, pooled_split: PooledSplit, canonical_table: dict, clip_model, clip_tok, paraphrases: dict, device: str
) -> dict:
    part_to_category = {}
    for cat, names in pooled_split.category_vocab.items():
        for n in names:
            part_to_category[canonical_name(n, canonical_table)] = cat

    canon_to_display = {v["canonical"]: v["display"] for v in canonical_table.values()}

    results = {}
    g_cache: dict[str, tuple] = {}
    for part, phrases in paraphrases.items():
        category = part_to_category.get(part)
        if category is None or category not in pooled_split.category_to_obj_ids:
            continue
        if category not in g_cache:
            obj_ids = pooled_split.category_to_obj_ids[category]
            feats = np.concatenate([pooled_split.objects[o].features for o in obj_ids], axis=0).astype(np.float32)
            raw_labels = np.concatenate([pooled_split.objects[o].labels for o in obj_ids], axis=0)
            canon_labels = np.array([canonical_name(l, canonical_table) for l in raw_labels])
            g = model(torch.from_numpy(feats).to(device))
            g_cache[category] = (g, canon_labels)
        g, canon_labels = g_cache[category]
        y_true = (canon_labels == part).astype(np.float32)
        if y_true.sum() == 0 or y_true.sum() == len(y_true):
            continue

        canon_emb = encode_texts(clip_model, clip_tok, [canon_to_display[part]], device)[0]
        logits = (g * canon_emb).sum(-1) / model.tau
        ap_canonical = float(average_precision_score(y_true, torch.sigmoid(logits).cpu().numpy()))

        paraphrase_results = []
        for phrase in phrases:
            emb = encode_texts(clip_model, clip_tok, [phrase], device)[0]
            logits_p = (g * emb).sum(-1) / model.tau
            ap_p = float(average_precision_score(y_true, torch.sigmoid(logits_p).cpu().numpy()))
            paraphrase_results.append({"phrase": phrase, "ap": ap_p})

        mean_ap_paraphrase = float(np.mean([r["ap"] for r in paraphrase_results]))
        results[part] = {
            "category": category,
            "canonical_text": canon_to_display[part],
            "ap_canonical": ap_canonical,
            "paraphrase_results": paraphrase_results,
            "mean_ap_paraphrase": mean_ap_paraphrase,
            "ap_drop": ap_canonical - mean_ap_paraphrase,
        }
    return results


@torch.no_grad()
def task5_qualitative_heatmaps(model, mean_embs: dict, cfg, qualitative_objects: dict, out_dir: Path, device: str) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cache_dir = Path(cfg.cache_dir)
    results = {}
    for obj_id, info in qualitative_objects.items():
        xyzc = np.load(DATA_ROOT / "data" / obj_id / "xyzc.npy")
        xyz = xyzc[:, :3]
        npz = np.load(cache_dir / f"{obj_id}.npz", allow_pickle=True)
        feats = npz[cfg.feature_key].astype(np.float32)
        g = model(torch.from_numpy(feats).to(device))
        y_neg = info["y_neg"]
        text_emb = mean_embs[y_neg].to(device)
        logits = (g * text_emb).sum(-1) / model.tau
        scores = torch.sigmoid(logits).cpu().numpy()

        fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
        sc = None
        for ax, (a1, a2) in zip(axes, [(0, 1), (0, 2)]):
            sc = ax.scatter(xyz[:, a1], xyz[:, a2], c=scores, cmap="inferno", s=4, vmin=0, vmax=1)
            ax.set_aspect("equal")
            ax.set_title(f"axes {a1},{a2}")
        fig.colorbar(sc, ax=axes, shrink=0.7, label=f"s_phi(p, '{y_neg}')")
        fig.suptitle(f"{obj_id} ({info['category']}) — y_neg='{y_neg}'\n{info['guidance']}", fontsize=9)
        out_path = out_dir / f"heatmap_{obj_id}.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=140)
        plt.close(fig)

        results[obj_id] = {
            "category": info["category"],
            "y_neg": y_neg,
            "guidance": info["guidance"],
            "mean_score": float(scores.mean()),
            "frac_above_0.5": float((scores >= 0.5).mean()),
            "note": info.get("note"),
            "png": str(out_path),
        }
    return results


def main():
    args = parse_args()
    device = args.device
    checkpoint_dir = Path(args.checkpoint_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, cfg = load_model_and_cfg(checkpoint_dir, args.checkpoint_name, device)
    canonical_table = load_canonical_table(cfg.canonical_table_path)
    excluded = json.loads(Path(cfg.excluded_objects_path).read_text())["excluded"]
    exclude_ids = set(excluded.keys())

    log.info("Loading pooled TEST split (full) ...")
    test_split = load_pooled_split(
        cfg.cache_dir, split="test", agreement_thresh=cfg.agreement_thresh,
        exclude_obj_ids=exclude_ids, feature_key=cfg.feature_key,
    )
    log.info(f"test objects: {len(test_split.objects)}")

    val_obj_ids = set(json.loads((checkpoint_dir / "val_obj_ids.json").read_text()))
    val_objects = {oid: obj for oid, obj in test_split.objects.items() if oid in val_obj_ids}
    val_category_to_obj_ids: dict[str, list] = {}
    for oid, obj in val_objects.items():
        val_category_to_obj_ids.setdefault(obj.category, []).append(oid)
    val_split = PooledSplit(
        objects=val_objects, category_to_obj_ids=val_category_to_obj_ids, category_vocab=test_split.category_vocab
    )
    log.info(f"val subset (for temperature-scaling fit only): {len(val_split.objects)} objects")

    log.info("Loading CLIP text encoder + mean embeddings ...")
    clip_model, clip_tok = load_clip_text_encoder(device)
    text_emb_cache = precompute_text_embeddings(cfg.canonical_table_path, clip_model, clip_tok, device)
    mean_embs = mean_embedding_per_name(text_emb_cache)

    log.info("=== Task 1: per-part AP + mIoU@0.5 (test split) ===")
    per_part_test = build_eval_pairs(model, test_split, mean_embs, canonical_table, device)
    task1 = task1_ap_iou(per_part_test)
    log.info(f"macro AP = {task1['macro_ap']:.4f}, macro IoU@0.5 = {task1['macro_iou']:.4f}")

    log.info("=== Task 2: cross-category negative rejection ===")
    task2 = task2_cross_category_rejection(model, test_split, mean_embs, canonical_table, device)
    log.info(f"mean score = {task2['mean_score_overall']:.4f}, FPR@0.5 = {task2['fpr_at_0.5_overall']:.4f}")

    log.info("=== Task 3: calibration ===")
    per_part_val = build_eval_pairs(model, val_split, mean_embs, canonical_table, device)
    task3 = task3_calibration(per_part_val, per_part_test, device, out_dir)
    log.info(f"ECE before={task3['ece_before']:.4f} after={task3['ece_after']:.4f} tau_calib={task3['tau_calib']:.4f}")

    log.info("=== Task 4: paraphrase robustness ===")
    task4 = task4_paraphrase_robustness(
        model, test_split, canonical_table, clip_model, clip_tok, PARAPHRASES, device
    )
    for part, r in task4.items():
        log.info(f"  {part}: ap_canonical={r['ap_canonical']:.4f} mean_ap_paraphrase={r['mean_ap_paraphrase']:.4f}")

    log.info("=== Task 5: qualitative heatmaps ===")
    task5 = task5_qualitative_heatmaps(model, mean_embs, cfg, QUALITATIVE_OBJECTS, out_dir, device)

    macro_ap = task1["macro_ap"]
    ece_after = task3["ece_after"]
    paraphrase_drop = (
        float(np.mean([r["ap_drop"] for r in task4.values()])) if task4 else float("nan")
    )
    if macro_ap >= 0.90 and ece_after <= 0.05:
        verdict = "SUCCESS -> proceed to s_phi interface freeze (N4)"
    elif macro_ap >= 0.90:
        verdict = "SUCCESS (AP/ECE gate passed on AP but not ECE, or paraphrase-sensitive) -- see doc"
    elif macro_ap < 0.80:
        verdict = "macro AP < 0.80 -> CLIP fusion suspected bottleneck; run linear-head ablation"
    else:
        verdict = "borderline (0.80 <= macro AP < 0.90) -- see doc for judgment"

    all_results = {
        "checkpoint_dir": str(checkpoint_dir),
        "task1_ap_iou": task1,
        "task2_cross_category_rejection": task2,
        "task3_calibration": task3,
        "task4_paraphrase_robustness": task4,
        "task5_qualitative": task5,
        "paraphrase_mean_ap_drop": paraphrase_drop,
        "verdict": verdict,
    }
    (out_dir / "eval_results.json").write_text(json.dumps(all_results, indent=2, default=str))

    calib_path = checkpoint_dir / "calibration.json"
    calib_path.write_text(
        json.dumps(
            {
                "tau_trained": float(model.tau.item()),
                "tau_calib": task3["tau_calib"],
                "ece_before": task3["ece_before"],
                "ece_after": task3["ece_after"],
            },
            indent=2,
        )
    )

    log.info(f"saved -> {out_dir / 'eval_results.json'}, {calib_path}")
    log.info(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()
