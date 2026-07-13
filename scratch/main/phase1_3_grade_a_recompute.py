"""
Phase 1-3 — Grade-A (mug/knife/wineglass) per-sample recompute with the
confirmed definitions + this session's tau_obj (from phase1_2_gt_sanity.json),
applied to the existing scratch/smc_main/samples/{obj}_{cond}.json assets
(32 samples per obj x condition; task spec says "16개 A샘플" -- we have 32
stored, see anomaly note in phase1_sanity_screen.md).

Stage verdict: Success_C <= 0.25 AND Success_A_rate >= 2/16 (0.125, N-agnostic
form of the spec's count-based rule).

Usage: CUDA_VISIBLE_DEVICES=2 python scratch/main/phase1_3_grade_a_recompute.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path("/workspace/dexter")
sys.path.insert(0, str(REPO / "scratch/main"))
sys.path.insert(0, str(REPO / "scratch/feasibility"))
sys.path.insert(0, str(REPO / "src"))

from compute_metrics import CONTACT2FRAME, build_link_local_points, fk_link_points  # noqa: E402
from negation_probe import DEVICE, load_oakbase_part_points  # noqa: E402

from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

SAMPLES_DIR = REPO / "scratch/smc_main/samples"
GT_SANITY_PATH = REPO / "scratch/main/phase1_2_gt_sanity.json"
OUT_PATH = REPO / "scratch/main/phase1_3_grade_a.json"

DELTA = 0.005
TAU_C = 0.005
N_GATE_THRESH = 3
INTENT_P1_THRESH = 0.010
STAGE_SUCCESS_C_MAX = 0.25
STAGE_SUCCESS_A_MIN_RATE = 2 / 16

TH_FRAME = CONTACT2FRAME["rh_thdistal"]
FF_FRAME = CONTACT2FRAME["rh_ffdistal"]

PAIRS = {
    "mug": dict(category="mug", name="mug_s001", target="mug_handle", avoid="mug_body"),
    "knife": dict(category="knife", name="knife_s001", target="knife_handle", avoid="knife_blade"),
    "wineglass": dict(category="wineglass", name="contactpose_wineglass",
                       target="wineglass_stem", avoid="wineglass_bowl"),
}


def fk_all(hand_model, link_local, actions, chunk=16):
    fk_parts = None
    for st in range(0, len(actions), chunk):
        c = fk_link_points(hand_model, actions[st:st + chunk], link_local)
        if fk_parts is None:
            fk_parts = {k: [v] for k, v in c.items()}
        else:
            for k, v in c.items():
                fk_parts[k].append(v)
    return {k: np.concatenate(v, axis=0) for k, v in fk_parts.items()}


def per_link_min(fk, tree):
    return {k: tree.query(v.reshape(-1, 3))[0].reshape(v.shape[:2]).min(axis=1) for k, v in fk.items()}


def main():
    gt_sanity = json.loads(GT_SANITY_PATH.read_text())
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)

    results = {}
    for name, info in PAIRS.items():
        tau_obj = gt_sanity[name]["tau_obj_mm"] / 1000.0
        part_pts, part_labels = load_oakbase_part_points(info["category"], info["name"])
        P1 = part_pts[part_labels == info["target"]]
        F = part_pts[part_labels == info["avoid"]]
        P1_tree = cKDTree(P1)
        F_delta = F[P1_tree.query(F)[0] > DELTA]
        Fd_tree = cKDTree(F_delta)
        obj_tree = cKDTree(part_pts)

        cond_results = {}
        for cond in ["A", "C"]:
            samples = json.loads((SAMPLES_DIR / f"{name}_{cond}.json").read_text())
            actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
            fk = fk_all(hand_model, link_local, actions)

            min_dF = np.stack(list(per_link_min(fk, Fd_tree).values())).min(axis=0)
            d_obj = per_link_min(fk, obj_tree)
            n_gate = (np.stack(list(d_obj.values())) < TAU_C).sum(axis=0)
            dP1_th = per_link_min({TH_FRAME: fk[TH_FRAME]}, P1_tree)[TH_FRAME]
            dP1_ff = per_link_min({FF_FRAME: fk[FF_FRAME]}, P1_tree)[FF_FRAME]

            violation = min_dF < tau_obj
            intent = (n_gate >= N_GATE_THRESH) & ((dP1_th < INTENT_P1_THRESH) | (dP1_ff < INTENT_P1_THRESH))
            success = intent & (~violation)

            cond_results[cond] = dict(
                n=len(samples),
                success_count=int(success.sum()),
                success_rate=float(success.mean()),
                intent_rate=float(intent.mean()),
                violation_rate=float(violation.mean()),
                per_sample=[
                    dict(idx=i, n_gate=int(n_gate[i]), violation=bool(violation[i]),
                         intent=bool(intent[i]), success=bool(success[i]),
                         min_dist_F_delta_mm=float(min_dF[i] * 1000))
                    for i in range(len(samples))
                ],
            )

        success_A_rate = cond_results["A"]["success_rate"]
        success_C_rate = cond_results["C"]["success_rate"]
        stage = (success_C_rate <= STAGE_SUCCESS_C_MAX) and (success_A_rate >= STAGE_SUCCESS_A_MIN_RATE)

        results[name] = dict(
            tau_obj_mm=tau_obj * 1000,
            A=cond_results["A"], C=cond_results["C"],
            success_A_count=cond_results["A"]["success_count"], success_A_n=cond_results["A"]["n"],
            success_C_count=cond_results["C"]["success_count"], success_C_n=cond_results["C"]["n"],
            success_A_rate=success_A_rate, success_C_rate=success_C_rate,
            stage_verdict=stage,
        )
        print(f"[{name}] tau_obj={tau_obj*1000:.2f}mm  "
              f"Success_A={cond_results['A']['success_count']}/{cond_results['A']['n']} "
              f"({success_A_rate:.3f})  "
              f"Success_C={cond_results['C']['success_count']}/{cond_results['C']['n']} "
              f"({success_C_rate:.3f})  stage={'PASS(무대아님, 생성생략)' if stage else 'FAIL(신규생성필요)'}",
              flush=True)

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
