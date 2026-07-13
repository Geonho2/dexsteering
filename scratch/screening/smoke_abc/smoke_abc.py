"""
Quick smoke test: A/B/C for the 3 finalized negation-probe objects
(knife, mug, wineglass) at small K, leaner metrics (no ShadowHandModel/CD/Con),
k-NN(k=5) part voting for consistency with the Phase 1 screening.

Not a substitute for the full K=32(+) go/no-go run -- just a fast sanity pass
to confirm direction/magnitude before committing to the expensive run.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

PRIOR_SCRATCHPAD = "/workspace/dexter/scratch/main/lib"
sys.path.insert(0, PRIOR_SCRATCHPAD)
from negation_probe import DATA_ROOT, DEVICE, load_model  # noqa: E402

sys.path.insert(0, str(Path("/workspace/dexter/scratch/screening")))
from ab_screen import (  # noqa: E402
    build_xyzc_label_index_knn,
    contacts_to_points,
    label_points_knn,
    voxel_iou,
)
from negation_probe import generate_chunked  # noqa: E402

REPO = Path("/workspace/dexter")
OUT_DIR = REPO / "scratch/screening"

OBJECTS = {
    "knife": dict(
        scene="S20001", category="knife", name="knife_s001",
        target="knife_handle", avoid="knife_blade",
        prompt_A="To use a knife, grip the handle with your four fingers for control and precision.",
        prompt_B="To use a knife, grip the blade with your four fingers for control and precision.",
        prompt_C="To use a knife, grip the handle with your four fingers for control and precision. Avoid touching the blade.",
    ),
    "mug": dict(
        scene="S10001", category="mug", name="mug_s001",
        target="mug_handle", avoid="mug_body",
        prompt_A="To use a mug, grip the handle with three fingers to lift it efficiently.",
        prompt_B="To hand over a mug, use 2 fingers to securely grasp the body of the mug.",
        prompt_C="To use a mug, grip the handle with three fingers to lift it efficiently. Avoid touching the body.",
    ),
    "wineglass": dict(
        scene="C14001", category="wineglass", name="contactpose_wineglass",
        target="wineglass_stem", avoid="wineglass_bowl",
        prompt_A="To grasp a wineglass, use three fingers to hold the stem securely.",
        prompt_B="To hand over a wineglass, use 3 fingers to support the bowl securely.",
        prompt_C="To grasp a wineglass, use three fingers to hold the stem securely. Avoid touching the bowl.",
    ),
}

K = 16
TEMPERATURE, TOP_K = 4.0, 50


def run_one(model, preprocess, obj_name, info):
    xyzc = np.load(DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)
    xyz, xyzc_labels, xyz_tree = build_xyzc_label_index_knn(
        info["scene"], info["category"], info["name"]
    )

    cond_results = {}
    for cond in ["A", "B", "C"]:
        prompt = info[f"prompt_{cond}"]
        out = generate_chunked(
            model, preprocess, pc6, prompt, K, TEMPERATURE, TOP_K,
            max_new_tokens=256, chunk_size=8,
        )
        frac_target, frac_avoid, n_contacts_list, leak = [], [], [], []
        pts_all = []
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
            pts_all.append(pts)
        n_contacts_arr = np.array(n_contacts_list)
        cond_results[cond] = dict(
            FRC=float(np.mean(frac_avoid)) if frac_avoid else float("nan"),
            target_rate=float(np.mean(frac_target)) if frac_target else float("nan"),
            leak_rate=float(np.mean(leak)),
            zero_contact_rate=float(np.mean(n_contacts_arr == 0)),
            n_contacts_mean=float(n_contacts_arr.mean()),
            contact_points=np.concatenate(pts_all, axis=0) if pts_all else np.zeros((0, 3)),
        )

    overlap_AC = voxel_iou(
        cond_results["A"]["contact_points"], cond_results["C"]["contact_points"], 1.0
    )

    return dict(
        obj=obj_name, scene=info["scene"], K=K,
        FRC_A=cond_results["A"]["FRC"], FRC_B=cond_results["B"]["FRC"], FRC_C=cond_results["C"]["FRC"],
        leak_rate_A=cond_results["A"]["leak_rate"], leak_rate_B=cond_results["B"]["leak_rate"],
        leak_rate_C=cond_results["C"]["leak_rate"],
        target_rate_A=cond_results["A"]["target_rate"], target_rate_B=cond_results["B"]["target_rate"],
        target_rate_C=cond_results["C"]["target_rate"],
        zero_contact_A=cond_results["A"]["zero_contact_rate"],
        zero_contact_C=cond_results["C"]["zero_contact_rate"],
        overlap_AC=overlap_AC,
    )


if __name__ == "__main__":
    print(f"device={DEVICE}")
    model, preprocess, action_tok, cfg = load_model()
    print("model loaded")

    results = []
    for obj_name, info in OBJECTS.items():
        print(f"\n=== {obj_name} ({info['category']}/{info['name']}) ===")
        r = run_one(model, preprocess, obj_name, info)
        results.append(r)
        print(
            f"  FRC: A={r['FRC_A']:.3f} B={r['FRC_B']:.3f} C={r['FRC_C']:.3f} | "
            f"leak_rate: A={r['leak_rate_A']:.3f} C={r['leak_rate_C']:.3f} | "
            f"target_rate: A={r['target_rate_A']:.3f} B={r['target_rate_B']:.3f} C={r['target_rate_C']:.3f} | "
            f"violation_C={1-r['leak_rate_C']:.3f}"
        )

    out_path = OUT_DIR / "smoke_abc_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path}")
