"""
Diagnostic: does the model's CoT contact-reasoning (<|joint_start|>...) agree
with where its OWN generated action (28-dim hand pose) actually ends up
touching the object?

User observation: for mug, CoT contact tokens often say "body" but the
generated hand pose visually looks like it's grasping the handle; some CoT
contact points also land suspiciously far from the object. Need to determine:
(a) is this a real model inconsistency (CoT and action heads disagree), or
(b) a bug in our viz/labeling script (index misalignment, wrong frame, etc).

Method: for each sample, run ShadowHandModel with the object's point cloud
passed in -- this returns `distances`, the per-object-point signed distance to
the nearest hand surface (already used internally for penetration loss). Object
points with very small |distance| are the ones the hand ACTUALLY touches,
independent of anything the model said in its CoT block. Label those points via
the same k-NN OakBase voting and compare against the CoT contact dict's labels.
"""

import sys
from pathlib import Path

import numpy as np
import torch

PRIOR_SCRATCHPAD = "/workspace/dexter/scratch/main/lib"
sys.path.insert(0, PRIOR_SCRATCHPAD)
from negation_probe import DATA_ROOT, DEVICE, REPO, generate_chunked, load_model  # noqa: E402

sys.path.insert(0, str(Path("/workspace/dexter/scratch/screening")))
from ab_screen import build_xyzc_label_index_knn, contacts_to_points, label_points_knn  # noqa: E402
from smoke_abc import OBJECTS  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

K = 16
TEMPERATURE, TOP_K = 4.0, 50
THRESH = 0.005  # 5mm "actually touching" threshold


def diagnose(model, preprocess, hand_model, obj_name, info, cond="A"):
    xyzc = np.load(DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)
    xyz, xyzc_labels, xyz_tree = build_xyzc_label_index_knn(
        info["scene"], info["category"], info["name"]
    )
    obj_pc_tensor = torch.from_numpy(xyz[:, :3]).float().to(DEVICE)
    diag = float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))

    out = generate_chunked(
        model, preprocess, pc6, info[f"prompt_{cond}"], K, TEMPERATURE, TOP_K,
        max_new_tokens=256, chunk_size=8,
    )

    print(f"\n=== {obj_name} condition {cond} (diag={diag*100:.1f}cm, thresh={THRESH*1000:.0f}mm) ===")
    n_agree, n_total, n_outlier_pts, n_total_pts = 0, 0, 0, 0
    for i in range(K):
        action = out["actions"][i]
        cot_pts = contacts_to_points(out["contacts"][i])
        if len(cot_pts) == 0:
            print(f"  sample {i}: no CoT contact generated (skip)")
            continue

        # CoT side
        cot_labels = label_points_knn(cot_pts, xyz_tree, xyzc_labels)
        cot_target_frac = float(np.mean(cot_labels == info["target"]))
        cot_avoid_frac = float(np.mean(cot_labels == info["avoid"]))
        # distance of each CoT contact point to the nearest actual object point
        d_to_obj, _ = xyz_tree.query(cot_pts, k=1)
        outliers = d_to_obj > diag * 0.5  # more than half the object's own size away -> suspicious
        n_outlier_pts += int(outliers.sum())
        n_total_pts += len(cot_pts)

        # actual physical contact side: object points within THRESH of the hand surface
        action_tensor = torch.from_numpy(action[:28]).float().unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            hand = hand_model(action_tensor, obj_pc_tensor)
        dist = hand["distances"][0].cpu().numpy()  # [N] per-object-point distance to hand surface
        touch_mask = np.abs(dist) < THRESH
        n_touch = int(touch_mask.sum())
        if n_touch > 0:
            actual_labels = xyzc_labels[touch_mask]
            actual_target_frac = float(np.mean(actual_labels == info["target"]))
            actual_avoid_frac = float(np.mean(actual_labels == info["avoid"]))
        else:
            actual_target_frac = actual_avoid_frac = float("nan")

        cot_primary = "target" if cot_target_frac >= cot_avoid_frac else "avoid"
        actual_primary = (
            "target" if actual_target_frac >= actual_avoid_frac else "avoid"
        ) if n_touch > 0 else "NONE(no actual contact within thresh)"
        agree = cot_primary == actual_primary
        n_agree += int(agree)
        n_total += 1

        print(
            f"  sample {i}: CoT(target={cot_target_frac:.2f},avoid={cot_avoid_frac:.2f},"
            f"primary={cot_primary}, n_outlier_pts={int(outliers.sum())}/{len(cot_pts)}) | "
            f"ACTUAL(n_touch_pts={n_touch}, target={actual_target_frac:.2f},avoid={actual_avoid_frac:.2f},"
            f"primary={actual_primary}) | {'AGREE' if agree else 'DISAGREE'}"
        )

    print(
        f"  -> CoT/action primary-part agreement: {n_agree}/{n_total} "
        f"({100*n_agree/max(n_total,1):.0f}%) | "
        f"CoT contact points >{0.5*100:.0f}% of object size away from object: "
        f"{n_outlier_pts}/{n_total_pts} ({100*n_outlier_pts/max(n_total_pts,1):.1f}%)"
    )


if __name__ == "__main__":
    print(f"device={DEVICE}")
    model, preprocess, action_tok, cfg = load_model()
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    print("model loaded")

    for obj_name in ["knife", "mug", "wineglass"]:
        info = OBJECTS[obj_name]
        for cond in ["A", "C"]:
            diagnose(model, preprocess, hand_model, obj_name, info, cond)

    print("\ndone")
