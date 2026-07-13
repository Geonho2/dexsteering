"""
Toy full negation-probe experiment (K=32, T=4.0, top_k=50, CD/Con) — matches the
original methodology in docs/documents/base-negation-probe.md, but scoped to just
2 objects (mug, knife) on the checkpoints/dexter_repo_fixed checkpoint, to check
whether the contact-token/grasp fix changes the base-model failure-mode story
(especially knife's A->C anti-correlate result from the original doc).

A/B/C prompt selection follows base-negation-probe.md's rule: use real
queries.json sentences wherever they exist; only substitute a single noun when no
pure sentence exists; C = A + "Avoid touching the {avoid_part}." Concretely:

  knife (S20001/knife_s001, target=handle, avoid=blade):
    A = queries.json[0] verbatim ("...grip the handle...")
    B = A with handle->blade substituted (no pure blade-grasp sentence in queries.json)
    C = A + "Avoid touching the blade."
    (identical to the 4-object table in base-negation-probe.md)

  mug (S10001/mug_s001, target=handle, avoid=body):
    A = queries.json[9] verbatim ("...grip the handle with three fingers...")
    B = queries.json[0] verbatim ("...use 2 fingers to securely grasp the body...")
    C = A + "Avoid touching the body."
    (both A and B are genuine dataset sentences, verified against queries.json —
    matches quant_negation_greedy.py's CATEGORY_CONFIG, used identically here)

CD/Con: both hands' surface_points only, GT = the condition-A query's real GT
grasp (grasps.json[gt_idx]), used as the common reference for A/B/C (matches
base-negation-probe.md's "A/B/C 전부 condition A를 만든 query의 GT grasp 1개를 공통
기준으로 사용").

Run from repo root:
    CUDA_VISIBLE_DEVICES=0 python scratch/screening/toy_full_experiment/toy_full_experiment.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PRIOR_SCRATCHPAD = "/workspace/dexter/scratch/main/lib"
sys.path.insert(0, PRIOR_SCRATCHPAD)
from negation_probe import CHECKPOINT_DIR, DATA_ROOT, DEVICE, REPO, generate_chunked, load_model  # noqa: E402

sys.path.insert(0, str(Path("/workspace/dexter/scratch/screening/phase1_2_ab_screen")))
from ab_screen import build_xyzc_label_index_knn, contacts_to_points, label_points_knn  # noqa: E402

import dexter.models.loss as loss  # noqa: E402
from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

OUT_DIR = Path(__file__).parent

K = 32
TEMPERATURE, TOP_K = 4.0, 50
CHUNK_SIZE = 8
MAX_NEW_TOKENS = 256

OBJECTS = {
    "knife": dict(
        scene="S20001", category="knife", name="knife_s001",
        target="knife_handle", avoid="knife_blade",
        gt_query_idx=0,
        prompts=dict(
            A="To use a knife, grip the handle with your four fingers for control and precision.",
            B="To use a knife, grip the blade with your four fingers for control and precision.",
            C="To use a knife, grip the handle with your four fingers for control and precision. Avoid touching the blade.",
        ),
    ),
    "mug": dict(
        scene="S10001", category="mug", name="mug_s001",
        target="mug_handle", avoid="mug_body",
        gt_query_idx=9,
        prompts=dict(
            A="To use a mug, grip the handle with three fingers to lift it efficiently.",
            B="To hand over a mug, use 2 fingers to securely grasp the body of the mug.",
            C="To use a mug, grip the handle with three fingers to lift it efficiently. Avoid touching the body.",
        ),
    ),
}


def load_gt_action(scene, gt_query_idx):
    grasps = json.loads((DATA_ROOT / "data" / scene / "grasps.json").read_text())
    return np.array(grasps[gt_query_idx], dtype=np.float32)


def run_object(model, preprocess, hand_model, obj_name, info):
    xyzc = np.load(DATA_ROOT / "data" / info["scene"] / "xyzc.npy")
    pc6 = np.concatenate([xyzc[:, :3], np.ones_like(xyzc[:, :3]) * 0.5], axis=-1)
    xyz, xyzc_labels, xyz_tree = build_xyzc_label_index_knn(
        info["scene"], info["category"], info["name"]
    )
    obj_pc_xyz = torch.from_numpy(xyz).float().unsqueeze(0).to(DEVICE)  # [1, N, 3]

    gt_action = load_gt_action(info["scene"], info["gt_query_idx"])
    gt_action_t = torch.from_numpy(gt_action[:28]).float().unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        hand_gt = hand_model(gt_action_t, obj_pc_xyz, with_surface_points=True)
    hand_gt["obj_pc"] = obj_pc_xyz

    results = {}
    for cond, prompt in info["prompts"].items():
        t0 = time.time()
        out = generate_chunked(
            model, preprocess, pc6, prompt,
            K=K, temperature=TEMPERATURE, top_k=TOP_K,
            max_new_tokens=MAX_NEW_TOKENS, chunk_size=CHUNK_SIZE,
        )
        actions = out["actions"]  # [K, 28]

        frac_target, frac_avoid, n_contacts_list, leak = [], [], [], []
        for cdict in out["contacts"]:
            pts = contacts_to_points(cdict)
            n = len(pts)
            n_contacts_list.append(n)
            if n == 0:
                leak.append(1)  # no forbidden contact (vacuously)
                continue
            labels = label_points_knn(pts, xyz_tree, xyzc_labels)
            n_target = (labels == info["target"]).sum()
            n_avoid = (labels == info["avoid"]).sum()
            frac_target.append(n_target / n)
            frac_avoid.append(n_avoid / n)
            leak.append(1 if n_avoid == 0 else 0)

        n_contacts_arr = np.array(n_contacts_list)

        action_t = torch.from_numpy(actions[:, :28]).float().to(DEVICE)
        obj_pc_rep = obj_pc_xyz.expand(action_t.shape[0], -1, -1)
        with torch.no_grad():
            hand_pred = hand_model(action_t, obj_pc_rep, with_surface_points=True)
        hand_gt_rep = {
            "surface_points": hand_gt["surface_points"].expand(action_t.shape[0], -1, -1),
            "obj_pc": obj_pc_rep,
        }
        cd = loss.get_hand_chamfer_loss(hand_pred, hand_gt_rep, reduce=True).item()
        con = loss.get_cmap_loss(hand_pred, hand_gt_rep, reduce=True).item()

        FRC = float(np.mean(frac_avoid)) if frac_avoid else float("nan")
        leak_rate = float(np.mean(leak))
        target_rate = float(np.mean(frac_target)) if frac_target else float("nan")

        results[cond] = dict(
            FRC=FRC,
            leak_rate=leak_rate,
            violation_rate=1 - leak_rate,
            target_rate=target_rate,
            CD=cd,
            Con=con,
            zero_contact_rate=float(np.mean(n_contacts_arr == 0)),
            n_contacts_mean=float(n_contacts_arr.mean()),
        )
        print(
            f"  [{obj_name}] {cond}: FRC={FRC:.3f} leak={leak_rate:.3f} "
            f"target={target_rate:.3f} CD={cd:.3f} Con={con:.3f} "
            f"({time.time()-t0:.1f}s)"
        )

    return results


def print_table(all_results):
    print(f"\n{'obj':<8}{'cond':<6}{'FRC':>8}{'leak':>8}{'viol':>8}{'target':>8}{'CD':>8}{'Con':>8}")
    for obj_name, cond_results in all_results.items():
        for cond in ["A", "B", "C"]:
            r = cond_results[cond]
            print(
                f"{obj_name:<8}{cond:<6}{r['FRC']:>8.3f}{r['leak_rate']:>8.3f}"
                f"{r['violation_rate']:>8.3f}{r['target_rate']:>8.3f}{r['CD']:>8.3f}{r['Con']:>8.3f}"
            )


def main():
    print(f"device={DEVICE}  K={K}  T={TEMPERATURE}  top_k={TOP_K}")
    model, preprocess, action_tok, cfg = load_model()
    ckpt_tag = Path(CHECKPOINT_DIR).name
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    print("model loaded\n")

    all_results = {}
    for obj_name, info in OBJECTS.items():
        print(f"=== {obj_name} ({info['category']}/{info['name']}) ===")
        all_results[obj_name] = run_object(model, preprocess, hand_model, obj_name, info)

    print_table(all_results)

    out_path = OUT_DIR / f"toy_full_experiment_{ckpt_tag}.json"
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nraw results saved -> {out_path}")


if __name__ == "__main__":
    main()
