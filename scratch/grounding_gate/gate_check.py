"""
Task 2 — go/no-go gate check for the s_phi grounding probe (probe v0 gate,
before committing to full probe training).

Reads the cache built by scripts/build_grounding_cache.py
(src/dexter/data/oakbase_grounding.py:GroundingDataset) and runs:

  (a) per-object linear probe: for every "ok" test-split object, filter points
      to agreement >= 0.8, 80/20 split within the object, LogisticRegression,
      normalized frame vs raw frame. Category-level + overall accuracy.
  (b) cross-object generalization (knife): pool 20 train-split knife objects'
      (agreement-filtered) points -> fit one LogisticRegression -> evaluate per
      held-out test-split knife object. Cheap proxy for probe-training
      performance (see task doc).
  (c) boundary analysis: for 2 knife test objects, look at points with
      agreement < 1.0 (k=5 vote not unanimous) and check which same-object
      part-centroid (in feature space) they're closer to, vs their assigned
      majority-vote label. Saves a PCA scatter PNG per object.

Writes scratch/grounding_gate/gate_results.json (all numbers) and
scratch/grounding_gate/boundary_{obj_id}.png (task c figures). Does not modify
src/ or the cache; read/derive only.

Usage: CACHE_DIR=/root/data/grounding_cache python scratch/grounding_gate/gate_check.py
"""

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path("/workspace/dexter/src")))
from dexter.data.oakbase_grounding import GroundingDataset  # noqa: E402

CACHE_DIR = Path(os.environ.get("CACHE_DIR", "/root/data/grounding_cache"))
OUT_DIR = Path("/workspace/dexter/scratch/grounding_gate")
AGREEMENT_THRESH = 0.8
SEED = 0
N_TRAIN_KNIFE_OBJECTS = 20
MIN_POINTS_FOR_PROBE = 20  # skip objects with fewer usable points than this


def load_object(cache_dir: Path, obj_id: str) -> dict:
    npz = np.load(cache_dir / f"{obj_id}.npz", allow_pickle=True)
    return {
        "features_norm": npz["features_norm"].astype(np.float32),
        "features_raw": npz["features_raw"].astype(np.float32),
        "labels": np.asarray(npz["labels"], dtype=object),
        "agreement": npz["agreement"].astype(np.float32),
    }


def filter_by_agreement(item: dict, thresh: float = AGREEMENT_THRESH) -> dict:
    mask = item["agreement"] >= thresh
    return {
        "features_norm": item["features_norm"][mask],
        "features_raw": item["features_raw"][mask],
        "labels": item["labels"][mask],
        "agreement": item["agreement"][mask],
    }


def train_test_accuracy(features: np.ndarray, labels: np.ndarray, seed: int = SEED, test_size: float = 0.2):
    """80/20 split within one object's points. Returns accuracy or None if <2
    classes remain in the training split (can't fit a classifier)."""
    n = len(labels)
    if n < MIN_POINTS_FOR_PROBE:
        return None
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_test = max(1, int(round(n * test_size)))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    y_train, y_test = labels[train_idx], labels[test_idx]
    if len(set(y_train.tolist())) < 2:
        return None
    scaler = StandardScaler()
    x_train = scaler.fit_transform(features[train_idx])
    x_test = scaler.transform(features[test_idx])
    clf = LogisticRegression(max_iter=2000)
    clf.fit(x_train, y_train)
    return float(clf.score(x_test, y_test))


def task_a(manifest: dict) -> dict:
    """Per-object linear probe over every 'ok' test-split object."""
    per_object = []
    skipped = []
    test_obj_ids = [oid for oid, info in manifest.items() if info["status"] == "ok" and info["split"] == "test"]

    for obj_id in test_obj_ids:
        info = manifest[obj_id]
        item = filter_by_agreement(load_object(CACHE_DIR, obj_id))
        n_classes = len(set(item["labels"].tolist()))
        if n_classes < 2:
            skipped.append({"obj_id": obj_id, "category": info["category"], "reason": f"single-part after filtering (part_vocab={info['part_vocab']})"})
            continue
        if len(item["labels"]) < MIN_POINTS_FOR_PROBE:
            skipped.append({"obj_id": obj_id, "category": info["category"], "reason": f"too few points after filtering ({len(item['labels'])})"})
            continue

        acc_norm = train_test_accuracy(item["features_norm"], item["labels"])
        acc_raw = train_test_accuracy(item["features_raw"], item["labels"])
        if acc_norm is None or acc_raw is None:
            skipped.append({"obj_id": obj_id, "category": info["category"], "reason": "train split ended up single-class"})
            continue
        per_object.append(
            {
                "obj_id": obj_id,
                "category": info["category"],
                "n_points_used": int(len(item["labels"])),
                "n_parts": n_classes,
                "acc_norm": acc_norm,
                "acc_raw": acc_raw,
            }
        )

    by_category = defaultdict(lambda: {"norm": [], "raw": []})
    for r in per_object:
        by_category[r["category"]]["norm"].append(r["acc_norm"])
        by_category[r["category"]]["raw"].append(r["acc_raw"])

    category_summary = {
        cat: {
            "n_objects": len(v["norm"]),
            "mean_acc_norm": float(np.mean(v["norm"])),
            "mean_acc_raw": float(np.mean(v["raw"])),
        }
        for cat, v in sorted(by_category.items())
    }

    macro_mean_norm = float(np.mean([c["mean_acc_norm"] for c in category_summary.values()])) if category_summary else float("nan")
    macro_mean_raw = float(np.mean([c["mean_acc_raw"] for c in category_summary.values()])) if category_summary else float("nan")
    micro_mean_norm = float(np.mean([r["acc_norm"] for r in per_object])) if per_object else float("nan")
    micro_mean_raw = float(np.mean([r["acc_raw"] for r in per_object])) if per_object else float("nan")

    return {
        "per_object": per_object,
        "skipped": skipped,
        "category_summary": category_summary,
        "macro_mean_acc_norm": macro_mean_norm,
        "macro_mean_acc_raw": macro_mean_raw,
        "micro_mean_acc_norm": micro_mean_norm,
        "micro_mean_acc_raw": micro_mean_raw,
        "n_objects_evaluated": len(per_object),
        "n_objects_skipped": len(skipped),
    }


def task_b(manifest: dict) -> dict:
    """Cross-object generalization: train on pooled knife train objects, eval
    per held-out knife test object."""
    train_knife_ids = sorted(
        oid for oid, info in manifest.items() if info["status"] == "ok" and info["split"] == "train" and info["category"] == "knife"
    )[:N_TRAIN_KNIFE_OBJECTS]
    test_knife_ids = sorted(
        oid for oid, info in manifest.items() if info["status"] == "ok" and info["split"] == "test" and info["category"] == "knife"
    )

    pooled = {"features_norm": [], "features_raw": [], "labels": []}
    for obj_id in train_knife_ids:
        item = filter_by_agreement(load_object(CACHE_DIR, obj_id))
        pooled["features_norm"].append(item["features_norm"])
        pooled["features_raw"].append(item["features_raw"])
        pooled["labels"].append(item["labels"])
    pooled = {k: np.concatenate(v, axis=0) for k, v in pooled.items()}

    results = {}
    for frame in ["norm", "raw"]:
        scaler = StandardScaler()
        x_train = scaler.fit_transform(pooled[f"features_{frame}"])
        clf = LogisticRegression(max_iter=2000)
        clf.fit(x_train, pooled["labels"])

        per_object_acc = []
        for obj_id in test_knife_ids:
            item = filter_by_agreement(load_object(CACHE_DIR, obj_id))
            if len(item["labels"]) < MIN_POINTS_FOR_PROBE:
                continue
            x_test = scaler.transform(item[f"features_{frame}"])
            acc = clf.score(x_test, item["labels"])
            per_object_acc.append({"obj_id": obj_id, "acc": float(acc)})
        results[frame] = {
            "per_object": per_object_acc,
            "mean_acc": float(np.mean([r["acc"] for r in per_object_acc])) if per_object_acc else float("nan"),
        }

    return {
        "train_knife_objects": train_knife_ids,
        "n_train_objects": len(train_knife_ids),
        "test_knife_objects": [r["obj_id"] for r in results["norm"]["per_object"]],
        "n_test_objects": len(results["norm"]["per_object"]),
        "norm": results["norm"],
        "raw": results["raw"],
    }


def task_c(manifest: dict, n_objects: int = 2) -> dict:
    """Boundary analysis for a couple of knife objects: same-object per-part
    centroid nearest-neighbor check for agreement<1.0 points, + PCA scatter."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    knife_ids = sorted(
        oid
        for oid, info in manifest.items()
        if info["status"] == "ok" and info["category"] == "knife" and len(info["part_vocab"]) >= 2
    )

    results = []
    chosen = []
    for obj_id in knife_ids:
        item = load_object(CACHE_DIR, obj_id)
        n_boundary = int((item["agreement"] < 1.0).sum())
        if n_boundary >= 5:
            chosen.append(obj_id)
        if len(chosen) >= n_objects:
            break

    for obj_id in chosen:
        item = load_object(CACHE_DIR, obj_id)
        feats = item["features_norm"]
        labels = item["labels"]
        agreement = item["agreement"]

        unanimous_mask = agreement >= 1.0
        boundary_mask = ~unanimous_mask

        centroids = {}
        for part in sorted(set(labels[unanimous_mask].tolist())):
            centroids[part] = feats[unanimous_mask & (labels == part)].mean(axis=0)
        part_names = sorted(centroids)

        boundary_feats = feats[boundary_mask]
        boundary_labels = labels[boundary_mask]  # k-NN majority vote label
        boundary_agreement = agreement[boundary_mask]

        def cos_sim(a, b):
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

        n_match = 0
        detail = []
        for f, lab, agr in zip(boundary_feats, boundary_labels, boundary_agreement):
            sims = {p: cos_sim(f, c) for p, c in centroids.items()}
            nearest = max(sims, key=sims.get)
            match = nearest == lab
            n_match += int(match)
            detail.append({"knn_vote_label": lab, "nearest_centroid": nearest, "agreement": float(agr), "match": match})

        results.append(
            {
                "obj_id": obj_id,
                "n_boundary_points": int(boundary_mask.sum()),
                "n_unanimous_points": int(unanimous_mask.sum()),
                "n_centroid_matches_knn_vote": n_match,
                "frac_centroid_matches_knn_vote": n_match / max(1, len(detail)),
                "part_names": part_names,
                "detail_sample": detail[:20],
            }
        )

        # PCA scatter viz
        pca = PCA(n_components=2, random_state=SEED)
        xy = pca.fit_transform(feats)
        fig, ax = plt.subplots(figsize=(6, 6))
        colors = {p: c for p, c in zip(part_names, plt.cm.tab10.colors)}
        for part in part_names:
            m = unanimous_mask & (labels == part)
            ax.scatter(xy[m, 0], xy[m, 1], s=6, alpha=0.5, color=colors[part], label=f"{part} (unanimous)")
        for part in part_names:
            m = boundary_mask & (labels == part)
            ax.scatter(
                xy[m, 0], xy[m, 1], s=30, marker="x", color=colors[part],
                label=f"{part} (boundary, agreement<1.0)",
            )
        ax.set_title(f"PartField feature PCA — {obj_id} (knife)")
        ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        out_path = OUT_DIR / f"boundary_{obj_id}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    return {"objects": results, "n_candidates_considered": len(knife_ids), "n_objects_visualized": len(chosen)}


def main():
    manifest = json.loads((CACHE_DIR / "manifest.json").read_text())["objects"]
    print(f"manifest: {len(manifest)} candidate obj_ids", flush=True)
    n_ok = sum(1 for v in manifest.values() if v["status"] == "ok")
    print(f"n_ok (cache built): {n_ok}", flush=True)

    t0 = time.time()
    print("=== Task (a): per-object linear probe (test split) ===", flush=True)
    a_results = task_a(manifest)
    print(f"  evaluated {a_results['n_objects_evaluated']} objects, skipped {a_results['n_objects_skipped']}", flush=True)
    print(f"  macro mean acc — norm: {a_results['macro_mean_acc_norm']:.4f}  raw: {a_results['macro_mean_acc_raw']:.4f}", flush=True)
    print(f"  micro mean acc — norm: {a_results['micro_mean_acc_norm']:.4f}  raw: {a_results['micro_mean_acc_raw']:.4f}", flush=True)
    print(f"  ({time.time() - t0:.1f}s)", flush=True)

    t0 = time.time()
    print("=== Task (b): cross-object generalization (knife) ===", flush=True)
    b_results = task_b(manifest)
    print(f"  train objects: {b_results['n_train_objects']}, test objects: {b_results['n_test_objects']}", flush=True)
    print(f"  norm mean acc: {b_results['norm']['mean_acc']:.4f}  raw mean acc: {b_results['raw']['mean_acc']:.4f}", flush=True)
    print(f"  ({time.time() - t0:.1f}s)", flush=True)

    t0 = time.time()
    print("=== Task (c): boundary analysis (knife) ===", flush=True)
    c_results = task_c(manifest)
    for obj in c_results["objects"]:
        print(
            f"  {obj['obj_id']}: {obj['n_boundary_points']} boundary pts, "
            f"centroid-vs-knnvote match frac = {obj['frac_centroid_matches_knn_vote']:.3f}",
            flush=True,
        )
    print(f"  ({time.time() - t0:.1f}s)", flush=True)

    # GO/NO-GO verdict, per task doc's stated criteria
    a_pass = a_results["macro_mean_acc_norm"] >= 0.95
    b_pass = b_results["norm"]["mean_acc"] >= 0.85
    if a_pass and b_pass:
        verdict = "GO"
    elif a_pass and not b_pass:
        verdict = "GO (일반화 취약 신호, 본학습 조건이 다르므로 기록 후 진행)"
    else:
        verdict = "NO-GO"

    all_results = {
        "task_a": a_results,
        "task_b": b_results,
        "task_c": c_results,
        "verdict": {
            "a_pass_ge_95pct": a_pass,
            "b_pass_ge_85pct": b_pass,
            "verdict": verdict,
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate_results.json").write_text(json.dumps(all_results, indent=2, default=str))
    print(f"\n=== VERDICT: {verdict} ===")
    print(f"saved -> {OUT_DIR / 'gate_results.json'}")


if __name__ == "__main__":
    main()
