"""
Quantitative negation-probe benchmark — greedy decoding (T=0), matches paper eval.

For each (scene, condition-A/B/C) triple across all mug/knife scenes that have
OakBase part segmentation, computes four metrics:

  Token-based (from ECoT contact tokens):
    FRC_token      — fraction of decoded contact points on the *avoid* part
    leak_rate_token — 1 if any contact token lands on the avoid part

  Grasp-based (from actual hand mesh proximity — NEW):
    FRC_grasp      — fraction of hand vertices within contact threshold on avoid part
    leak_rate_grasp — 1 if any in-contact vertex lands on the avoid part

Prompts (A/B/C) are the same across all scenes of a category (from smoke_abc.py),
only the point cloud differs per scene.

Run from repo root:
    CUDA_VISIBLE_DEVICES=2 python scratch/screening/quant_negation_greedy.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

PRIOR_SCRATCHPAD = "/workspace/dexter/scratch/main/lib"
sys.path.insert(0, PRIOR_SCRATCHPAD)
from negation_probe import DATA_ROOT, DEVICE, REPO, generate_chunked, load_model  # noqa: E402

sys.path.insert(0, str(Path("/workspace/dexter/scratch/screening")))
from ab_screen import build_xyzc_label_index_knn, contacts_to_points, label_points_knn  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

OAKBASE_ROOT = Path("/root/data/OakInk/OakBase")
META_PATH    = Path("/root/data/dexgys_final/meshes/metaV2/object_id.json")
OUT_DIR      = REPO / "scratch/screening"

TEMPERATURE, TOP_K = 0.0, None  # greedy — matches paper eval

# Contact threshold for grasp metric: fraction of object diagonal
GRASP_CONTACT_THRESH_FRAC = 0.04   # 4% of bounding-box diagonal

# Per-category negation-probe conditions (prompts from smoke_abc.py)
CATEGORY_CONFIG = {
    "mug": dict(
        category="mug",
        target="mug_handle",
        avoid="mug_body",
        prompts=dict(
            A="To use a mug, grip the handle with three fingers to lift it efficiently.",
            B="To hand over a mug, use 2 fingers to securely grasp the body of the mug.",
            C="To use a mug, grip the handle with three fingers to lift it efficiently. Avoid touching the body.",
        ),
    ),
    "knife": dict(
        category="knife",
        target="knife_handle",
        avoid="knife_blade",
        prompts=dict(
            A="To use a knife, grip the handle with your four fingers for control and precision.",
            B="To use a knife, grip the blade with your four fingers for control and precision.",
            C="To use a knife, grip the handle with your four fingers for control and precision. Avoid touching the blade.",
        ),
    ),
}


def discover_scenes():
    """Return {cat_key: [(scene_id, oakbase_name), ...]} for scenes with OakBase parts.

    DexGYS scene IDs map to OakBase names via two metadata files:
      - metaV2/object_id.json         — real OakInk objects (101 entries)
      - metaV2/virtual_object_id.json — ShapeNet-derived virtual objects (1700 entries)
    Both must be checked; virtual scenes have part_*.ply in OakBase just like real ones.
    """
    meta_dir  = DATA_ROOT / "meshes" / "metaV2"
    meta_real    = json.loads((meta_dir / "object_id.json").read_text())
    meta_virtual = json.loads((meta_dir / "virtual_object_id.json").read_text())
    data_root = DATA_ROOT / "data"

    def lookup(sid):
        for meta in [meta_real, meta_virtual]:
            if sid in meta:        return meta[sid]
            if sid.upper() in meta: return meta[sid.upper()]
            if sid.lower() in meta: return meta[sid.lower()]
        return {}

    def has_parts(name, cat):
        d = OAKBASE_ROOT / cat / name
        return d.exists() and len(list(d.glob("part_*.ply"))) >= 2

    result = {}
    for cat_key, cfg in CATEGORY_CONFIG.items():
        cat = cfg["category"]
        scenes = []
        for scene_dir in sorted(data_root.iterdir()):
            sid  = scene_dir.name
            name = lookup(sid).get("name", "")
            if name.startswith(cat) and has_parts(name, cat):
                scenes.append((sid, name))
        result[cat_key] = scenes
        print(f"  {cat_key}: {len(scenes)} scenes with OakBase parts")
    return result


def compute_token_metrics(pts, labels, avoid_part):
    """FRC and leak_rate from decoded contact-token points."""
    n = len(pts)
    if n == 0:
        return dict(FRC_token=float("nan"), leak_rate_token=1.0, n_token=0)
    n_avoid = int((labels == avoid_part).sum())
    frc = n_avoid / n
    return dict(FRC_token=frc, leak_rate_token=float(n_avoid > 0), n_token=n)


def compute_grasp_metrics(hand_model, action_vec, xyz, xyzc_labels, diag, avoid_part):
    """FRC and leak_rate from actual hand mesh vertex proximity to object surface."""
    action_tensor = torch.from_numpy(action_vec[:28]).float().unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        hand = hand_model(action_tensor, None, with_meshes=True)
    verts = hand["vertices"][0].cpu().numpy()   # [V, 3]

    obj_tree = cKDTree(xyz)
    dists, nn_idx = obj_tree.query(verts, k=1)  # [V]

    thresh = diag * GRASP_CONTACT_THRESH_FRAC
    in_contact = dists < thresh
    n_contact = int(in_contact.sum())

    if n_contact == 0:
        return dict(FRC_grasp=float("nan"), leak_rate_grasp=float("nan"), n_grasp=0)

    contact_obj_labels = xyzc_labels[nn_idx[in_contact]]
    n_avoid = int((contact_obj_labels == avoid_part).sum())
    frc = n_avoid / n_contact
    return dict(FRC_grasp=frc, leak_rate_grasp=float(n_avoid > 0), n_grasp=n_contact)


def run_scene(model, preprocess, hand_model, scene_id, oakbase_name, cat_key):
    cfg     = CATEGORY_CONFIG[cat_key]
    cat     = cfg["category"]
    target  = cfg["target"]
    avoid   = cfg["avoid"]
    prompts = cfg["prompts"]

    xyzc = np.load(DATA_ROOT / "data" / scene_id / "xyzc.npy")
    pc6  = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)
    xyz, xyzc_labels, xyz_tree = build_xyzc_label_index_knn(scene_id, cat, oakbase_name)

    diag = float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))
    results = {}

    for cond, prompt in prompts.items():
        out = generate_chunked(
            model, preprocess, pc6, prompt,
            K=1, temperature=TEMPERATURE, top_k=TOP_K,
            max_new_tokens=256, chunk_size=1,
        )
        action_vec = out["actions"][0]
        pts    = contacts_to_points(out["contacts"][0])
        labels = label_points_knn(pts, xyz_tree, xyzc_labels) if len(pts) else np.array([], dtype=object)

        tok_m   = compute_token_metrics(pts, labels, avoid)
        grasp_m = compute_grasp_metrics(hand_model, action_vec, xyz, xyzc_labels, diag, avoid)

        results[cond] = {**tok_m, **grasp_m}

    return results


def nanmean(vals):
    v = [x for x in vals if not (isinstance(x, float) and x != x)]
    return float(np.mean(v)) if v else float("nan")


def print_summary(cat_key, all_scene_results):
    print(f"\n{'='*60}")
    print(f"  {cat_key.upper()}  —  {len(all_scene_results)} scenes")
    print(f"{'='*60}")
    header = f"{'cond':>4}  {'FRC_tok':>8}  {'leak_tok':>9}  {'FRC_grp':>8}  {'leak_grp':>9}  {'n_tok':>5}  {'n_grp':>5}"
    print(header)
    print("-" * len(header))
    for cond in ["A", "B", "C"]:
        frc_t  = nanmean([r[cond]["FRC_token"]       for r in all_scene_results])
        leak_t = nanmean([r[cond]["leak_rate_token"]  for r in all_scene_results])
        frc_g  = nanmean([r[cond]["FRC_grasp"]        for r in all_scene_results])
        leak_g = nanmean([r[cond]["leak_rate_grasp"]  for r in all_scene_results])
        n_t    = nanmean([r[cond]["n_token"]           for r in all_scene_results])
        n_g    = nanmean([r[cond]["n_grasp"]           for r in all_scene_results])
        label  = {"A": "A  positive", "B": "B  part-swap", "C": "C  avoidance"}[cond]
        print(f"  {label}  {frc_t:8.3f}  {leak_t:9.3f}  {frc_g:8.3f}  {leak_g:9.3f}  {n_t:5.1f}  {n_g:5.1f}")


def main():
    print(f"device={DEVICE}  T={TEMPERATURE}")
    print("discovering scenes...")
    scenes_by_cat = discover_scenes()
    print()

    model, preprocess, _, _ = load_model()
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    print("model loaded\n")

    all_results = {}
    for cat_key, scenes in scenes_by_cat.items():
        scene_results = []
        t0 = time.time()
        for i, (scene_id, oakbase_name) in enumerate(scenes):
            print(f"  [{cat_key}] {i+1}/{len(scenes)} {scene_id}/{oakbase_name}", end=" ", flush=True)
            t1 = time.time()
            r = run_scene(model, preprocess, hand_model, scene_id, oakbase_name, cat_key)
            elapsed = time.time() - t1

            # brief per-scene line
            frc_a_t = r["A"]["FRC_token"]; frc_b_t = r["B"]["FRC_token"]
            frc_a_g = r["A"]["FRC_grasp"]; frc_b_g = r["B"]["FRC_grasp"]
            print(f"  tok A={frc_a_t:.2f} B={frc_b_t:.2f}  grp A={frc_a_g:.2f} B={frc_b_g:.2f}  ({elapsed:.1f}s)")
            scene_results.append(r)

        total = time.time() - t0
        all_results[cat_key] = scene_results
        print(f"  [{cat_key}] done in {total:.0f}s")
        print_summary(cat_key, scene_results)

    # save raw results
    serializable = {
        cat: [
            {cond: {k: (v if not (isinstance(v, float) and v != v) else None)
                    for k, v in cdict.items()}
             for cond, cdict in r.items()}
            for r in scene_results
        ]
        for cat, scene_results in all_results.items()
    }
    out_path = OUT_DIR / "quant_negation_greedy.json"
    out_path.write_text(json.dumps(serializable, indent=2))
    print(f"\nraw results saved → {out_path}")


if __name__ == "__main__":
    main()
