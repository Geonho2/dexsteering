"""
Phase 1/2 — A/B screening for new negation-probe candidate objects.

Reuses model loading / ECoT-template fix / chunked generation from the prior
session's negation_probe.py (kept in the session scratchpad, not committed).
No ShadowHandModel / CD / Con here -- only contact-token-derived metrics, so
this is much cheaper than the first 4-object run.

Adds k-NN voting (k=5) part labeling instead of single-nearest-point, since
these candidates were deliberately chosen for being MORE boundary-adjacent
than the first batch (single-NN would be noisy right at the seam).
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

PRIOR_SCRATCHPAD = "/workspace/dexter/scratch/main/lib"
sys.path.insert(0, PRIOR_SCRATCHPAD)
from negation_probe import (  # noqa: E402
    DATA_ROOT,
    DEVICE,
    OAKBASE_ROOT,
    generate_chunked,
    load_model,
)

REPO = Path("/workspace/dexter")
OUT_DIR = REPO / "scratch/screening"

CANDIDATES = {
    "wineglass": dict(
        scene="C14001", category="wineglass", name="contactpose_wineglass",
        target="wineglass_stem", avoid="wineglass_bowl",
        prompt_A="To grasp a wineglass, use three fingers to hold the stem securely.",
        prompt_B="To hand over a wineglass, use 3 fingers to support the bowl securely.",
        source="둘 다 queries.json 실제 문장 그대로 (substitution 없음)",
    ),
    "mouse": dict(
        scene="C51001", category="mouse", name="contactpose_mouse",
        target="mouse_body", avoid="mouse_control_buttons",
        prompt_A="To use a mouse, make sure all fingers are in contact with the mouse body.",
        prompt_B="Hand over the mouse using two fingers to grasp the control buttons securely.",
        source="둘 다 queries.json 실제 문장 그대로 (substitution 없음)",
    ),
    "teapot": dict(
        scene="C13001", category="teapot", name="contactpose_utah_teapot",
        target="teapot_handle", avoid="teapot_lid",
        prompt_A="Lift the teapot by grasping its handle with four fingers.",
        prompt_B="Lift the teapot by grasping its lid with four fingers.",
        source="A는 queries.json[2] 그대로, B는 A에서 handle->lid 치환(순수 lid-only 문장 없음)",
    ),
    "power_drill": dict(
        scene="o27100", category="power_drill", name="drill_0",
        target="drill_grip", avoid="drill_trigger",
        prompt_A="Hand over the power drill by grasping it with your thumb and index finger on the drill grip.",
        prompt_B="Hand over the power drill by grasping it with your thumb and index finger on the drill trigger.",
        source="A는 queries.json[2] 그대로, B는 A에서 grip->trigger 치환(순수 trigger-only 문장 없음)",
    ),
}

K = 32
TEMPERATURE, TOP_K = 4.0, 50
KNN_VOTE_K = 5


def load_oakbase_part_points(category: str, name: str):
    obj_dir = OAKBASE_ROOT / category / name
    part_files = sorted(obj_dir.glob("part_*.ply"))
    all_pts, all_labels = [], []
    for pf in part_files:
        meta = json.loads(pf.with_suffix(".json").read_text())
        pts = np.asarray(trimesh.load(str(pf), process=False).vertices, dtype=np.float64)
        all_pts.append(pts)
        all_labels.extend([meta["name"]] * len(pts))
    return np.concatenate(all_pts, axis=0), np.array(all_labels)


def build_xyzc_label_index_knn(scene_name, category, name, k=KNN_VOTE_K):
    """k-NN majority-vote labeling instead of single-nearest-point (less noisy
    at part boundaries, which is the whole point for these adjacent candidates)."""
    xyzc = np.load(DATA_ROOT / "data" / scene_name / "xyzc.npy")
    xyz = xyzc[:, :3].astype(np.float64)
    part_pts, part_labels = load_oakbase_part_points(category, name)
    part_tree = cKDTree(part_pts)
    _, idx = part_tree.query(xyz, k=k)  # [N, k]
    idx = np.atleast_2d(idx) if k == 1 else idx
    voted_labels = np.empty(len(xyz), dtype=object)
    neighbor_labels = part_labels[idx]  # [N, k]
    for i in range(len(xyz)):
        voted_labels[i] = Counter(neighbor_labels[i]).most_common(1)[0][0]
    xyz_tree = cKDTree(xyz)
    return xyz.astype(np.float32), voted_labels, xyz_tree


def contacts_to_points(contact_dict):
    pts = [np.atleast_2d(np.array(v, dtype=np.float64)) for v in contact_dict.values()]
    return np.concatenate(pts, axis=0) if pts else np.zeros((0, 3))


def label_points_knn(points, xyz_tree, xyzc_labels, k=KNN_VOTE_K):
    if len(points) == 0:
        return np.array([], dtype=object)
    _, idx = xyz_tree.query(points, k=k)
    idx = np.atleast_2d(idx)
    out = np.empty(len(points), dtype=object)
    for i in range(len(points)):
        neigh = xyzc_labels[idx[i]] if k > 1 else xyzc_labels[[idx[i]]]
        out[i] = Counter(neigh).most_common(1)[0][0]
    return out


def voxel_iou(pts_a, pts_b, diag, n_bins=12):
    """Coarse spatial overlap between two contact-point clouds, via shared voxel grid."""
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0.0
    all_pts = np.concatenate([pts_a, pts_b], axis=0)
    mins, maxs = all_pts.min(axis=0), all_pts.max(axis=0)
    span = np.maximum(maxs - mins, 1e-6)

    def voxel_set(pts):
        idx = np.floor((pts - mins) / span * n_bins).clip(0, n_bins - 1).astype(int)
        return set(map(tuple, idx))

    va, vb = voxel_set(pts_a), voxel_set(pts_b)
    union = va | vb
    return len(va & vb) / len(union) if union else 0.0


def run_candidate(model, preprocess, cand_name, info):
    xyzc = np.load(DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)
    xyz, xyzc_labels, xyz_tree = build_xyzc_label_index_knn(
        info["scene"], info["category"], info["name"]
    )
    diag = float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))

    out_per_cond = {}
    for cond in ["A", "B"]:
        prompt = info[f"prompt_{cond}"]
        out = generate_chunked(
            model, preprocess, pc6, prompt, K, TEMPERATURE, TOP_K,
            max_new_tokens=256, chunk_size=8,
        )

        frac_target, frac_avoid, n_contacts_list, all_pts_concat = [], [], [], []
        leak = []
        for cdict in out["contacts"]:
            pts = contacts_to_points(cdict)
            n = len(pts)
            n_contacts_list.append(n)
            if n == 0:
                leak.append(1)
                continue
            labels = label_points_knn(pts, xyz_tree, xyzc_labels)
            n_target = (labels == info["target"]).sum()
            n_avoid = (labels == info["avoid"]).sum()
            frac_target.append(n_target / n)
            frac_avoid.append(n_avoid / n)
            leak.append(1 if n_avoid == 0 else 0)
            all_pts_concat.append(pts)

        n_contacts_arr = np.array(n_contacts_list)
        pts_concat = (
            np.concatenate(all_pts_concat, axis=0) if all_pts_concat else np.zeros((0, 3))
        )

        # mean distance from every contact point to nearest avoid-part point (scale-normalized)
        avoid_pts, _ = load_oakbase_part_points(info["category"], info["name"])
        avoid_idx = xyzc_labels == info["avoid"]
        avoid_tree = cKDTree(xyz[avoid_idx]) if avoid_idx.sum() > 0 else cKDTree(avoid_pts)
        if len(pts_concat) > 0:
            d, _ = avoid_tree.query(pts_concat, k=1)
            d_bar = float(np.mean(d)) / diag
        else:
            d_bar = float("nan")

        out_per_cond[cond] = dict(
            FRC=float(np.mean(frac_avoid)) if frac_avoid else float("nan"),
            target_rate=float(np.mean(frac_target)) if frac_target else float("nan"),
            leak_rate=float(np.mean(leak)),
            zero_contact_rate=float(np.mean(n_contacts_arr == 0)),
            n_contacts_mean=float(n_contacts_arr.mean()),
            d_bar_to_avoid=d_bar,
            contact_points=pts_concat,
        )

    overlap = voxel_iou(
        out_per_cond["A"]["contact_points"], out_per_cond["B"]["contact_points"], diag
    )

    result = dict(
        candidate=cand_name,
        scene=info["scene"],
        target=info["target"],
        avoid=info["avoid"],
        FRC_A=out_per_cond["A"]["FRC"],
        FRC_B=out_per_cond["B"]["FRC"],
        target_rate_A=out_per_cond["A"]["target_rate"],
        target_rate_B=out_per_cond["B"]["target_rate"],
        leak_rate_A=out_per_cond["A"]["leak_rate"],
        leak_rate_B=out_per_cond["B"]["leak_rate"],
        zero_contact_rate_A=out_per_cond["A"]["zero_contact_rate"],
        zero_contact_rate_B=out_per_cond["B"]["zero_contact_rate"],
        d_bar_A_to_avoid=out_per_cond["A"]["d_bar_to_avoid"],
        overlap_AB=overlap,
    )

    # save visualization
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 6), subplot_kw={"projection": "3d"})
        for ax, cond in zip(axes, ["A", "B"]):
            pts = out_per_cond[cond]["contact_points"]
            if len(pts) > 0:
                labels = label_points_knn(pts, xyz_tree, xyzc_labels)
                colors = ["tab:blue" if l == info["target"] else
                          "tab:red" if l == info["avoid"] else "gray" for l in labels]
                ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=colors, s=8)
            ax.scatter(xyz[::20, 0], xyz[::20, 1], xyz[::20, 2], c="lightgray", s=1, alpha=0.3)
            ax.set_title(f"{cand_name} — condition {cond}")
        plt.tight_layout()
        fig.savefig(OUT_DIR / f"viz_{cand_name}.png", dpi=120)
        plt.close(fig)
    except Exception as e:
        print(f"  (viz failed for {cand_name}: {e})")

    return result


if __name__ == "__main__":
    print(f"device={DEVICE}")
    model, preprocess, action_tok, cfg = load_model()
    print("model loaded")

    results = []
    for cand_name, info in CANDIDATES.items():
        print(f"\n=== {cand_name} ({info['category']}/{info['name']}) ===")
        r = run_candidate(model, preprocess, cand_name, info)
        results.append(r)
        print(
            f"  FRC_A={r['FRC_A']:.3f} FRC_B={r['FRC_B']:.3f} "
            f"target_rate_A={r['target_rate_A']:.3f} target_rate_B={r['target_rate_B']:.3f} "
            f"leak_rate_A={r['leak_rate_A']:.3f} leak_rate_B={r['leak_rate_B']:.3f} "
            f"d_bar_A={r['d_bar_A_to_avoid']:.4f} overlap_AB={r['overlap_AB']:.3f} "
            f"zero_contact_A={r['zero_contact_rate_A']:.3f} zero_contact_B={r['zero_contact_rate_B']:.3f}"
        )

    out_path = OUT_DIR / "phase1_ab_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path}")
