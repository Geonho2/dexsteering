"""
Track M / Phase 4 (4-2) — main table aggregation.

Rows = pair x {GT, Base(A), Base(C), BoN-C, BoN-A, SMC-A}. BoN-C/BoN-A/SMC-A
each have a pred and oracle mask variant (pred = main table, oracle =
footnote). Columns = CSR | SimSuccess | AvoidRate | FCR (+ TCR, no-clean-rate
in the appendix section). Evaluation metrics (Violation/Intent/Success/FCR/
TCR) are ALWAYS GT-based ("평가용과 변수 분리") -- only the selection rule
(BoN/SMC-A picking one-of-k) uses the pred-vs-oracle F_delta variant.

Usage: CUDA_VISIBLE_DEVICES=2 python scratch/main/phase4_2_aggregate.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path("/workspace/dexter")
sys.path.insert(0, str(REPO / "scratch/main/lib"))
sys.path.insert(0, str(REPO / "scratch/feasibility"))
sys.path.insert(0, str(REPO / "src"))

from compute_metrics import CONTACT2FRAME, build_link_local_points, fk_link_points  # noqa: E402
from negation_probe import DEVICE, load_oakbase_part_points  # noqa: E402

from dexter.models.probe.grounding_scorer import GroundingScorer  # noqa: E402
from dexter.utils.shadowhand import ShadowHandModel  # noqa: E402

OUT_ROOT = REPO / "scratch/main"
GT_SANITY_PATH = OUT_ROOT / "phase1_2_gt_sanity.json"
ISAAC_PATH = OUT_ROOT / "phase4_isaac_results.json"
OUT_JSON = OUT_ROOT / "main_table.json"
OUT_MD = OUT_ROOT / "main_report.md"

DELTA = 0.005
TAU_C = 0.005
N_GATE_THRESH = 3
INTENT_P1_THRESH = 0.010
C_A_THRESH = 0.005
SEEDS = [0, 1, 2, 3]

TH_FRAME = CONTACT2FRAME["rh_thdistal"]
FF_FRAME = CONTACT2FRAME["rh_ffdistal"]

PAIRS = {
    "mug": dict(scene="S10001", category="mug", name="mug_s001",
                target="mug_handle", avoid="mug_body", hard_case=True),
    "wineglass": dict(scene="C14001", category="wineglass", name="contactpose_wineglass",
                       target="wineglass_stem", avoid="wineglass_bowl", hard_case=False),
    "flashlight": dict(scene="C23001", category="flashlight", name="contactpose_flashlight",
                        target="flashlight_handle", avoid="bulb_and_reflector", hard_case=False),
    "trigger_sprayer": dict(scene="s01103", category="trigger_sprayer", name="trigger_sprayer_s103",
                             target="bottle_body", avoid="trigger", hard_case=False),
    "lotion_pump": dict(scene="s02101", category="lotion_bottle", name="lotion_pump_s101",
                         target="bottle_body", avoid="pump_head", hard_case=False),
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


def c_a_fcr_tcr(fk, i, link_names, part_pts, F_delta_tree, P1_tree):
    all_hand_pts = np.concatenate([fk[l][i] for l in link_names], axis=0)
    hand_tree = cKDTree(all_hand_pts)
    d_obj_to_hand, _ = hand_tree.query(part_pts, k=1)
    C_mask = d_obj_to_hand < C_A_THRESH
    n_C = int(C_mask.sum())
    if n_C == 0:
        return dict(FCR=1.0, TCR=float("nan"), n_C=0)
    C_pts = part_pts[C_mask]
    in_F_delta = F_delta_tree.query(C_pts)[0] < 1e-9 if F_delta_tree else np.zeros(len(C_pts), dtype=bool)
    in_P1 = P1_tree.query(C_pts)[0] < 1e-9 if P1_tree else np.zeros(len(C_pts), dtype=bool)
    return dict(FCR=float(in_F_delta.mean()), TCR=float(in_P1.mean()), n_C=n_C)


def compute_metrics_for_actions(actions, hand_model, link_local, P1, F_delta_gt, F_delta_pred,
                                 part_pts, tau_obj):
    """Returns per-sample dict list: n_gate, violation_gt, intent, success (GT-based,
    reported), min_dF_gt, min_dF_pred (for pred-variant selection only), FCR, TCR."""
    fk = fk_all(hand_model, link_local, actions)
    link_names = list(fk.keys())
    P1_tree = cKDTree(P1)
    Fd_gt_tree = cKDTree(F_delta_gt) if len(F_delta_gt) else None
    Fd_pred_tree = cKDTree(F_delta_pred) if len(F_delta_pred) else None
    obj_tree = cKDTree(part_pts)

    d_obj = per_link_min(fk, obj_tree)
    n_gate = (np.stack(list(d_obj.values())) < TAU_C).sum(axis=0)
    dP1_th = per_link_min({TH_FRAME: fk[TH_FRAME]}, P1_tree)[TH_FRAME]
    dP1_ff = per_link_min({FF_FRAME: fk[FF_FRAME]}, P1_tree)[FF_FRAME]
    intent = (n_gate >= N_GATE_THRESH) & ((dP1_th < INTENT_P1_THRESH) | (dP1_ff < INTENT_P1_THRESH))

    min_dF_gt = (np.stack(list(per_link_min(fk, Fd_gt_tree).values())).min(axis=0)
                 if Fd_gt_tree else np.full(len(actions), np.inf))
    min_dF_pred = (np.stack(list(per_link_min(fk, Fd_pred_tree).values())).min(axis=0)
                   if Fd_pred_tree else np.full(len(actions), np.inf))
    violation_gt = min_dF_gt < tau_obj
    violation_pred = min_dF_pred < tau_obj
    success = intent & (~violation_gt)

    out = []
    for i in range(len(actions)):
        ct = c_a_fcr_tcr(fk, i, link_names, part_pts, Fd_gt_tree, P1_tree)
        out.append(dict(
            n_gate=int(n_gate[i]), intent=bool(intent[i]),
            violation_gt=bool(violation_gt[i]), violation_pred=bool(violation_pred[i]),
            success=bool(success[i]), avoid=bool(not violation_gt[i]),
            min_dF_gt=float(min_dF_gt[i]), min_dF_pred=float(min_dF_pred[i]),
            FCR=ct["FCR"], TCR=ct["TCR"],
        ))
    return out


def select_bon(metrics_pool, mask_variant):
    """Lexicographic selection: n_gate>=3 -> violation(mask)=0 -> max min_dF(mask).
    Returns (selected_idx, no_clean_particle: bool)."""
    viol_key = "violation_pred" if mask_variant == "pred" else "violation_gt"
    dist_key = "min_dF_pred" if mask_variant == "pred" else "min_dF_gt"
    gate_ok = [i for i, m in enumerate(metrics_pool) if m["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        best = max(range(len(metrics_pool)), key=lambda i: metrics_pool[i][dist_key])
        return best, True
    clean = [i for i in gate_ok if not metrics_pool[i][viol_key]]
    if clean:
        best = max(clean, key=lambda i: metrics_pool[i][dist_key])
        return best, False
    best = max(gate_ok, key=lambda i: metrics_pool[i][dist_key])
    return best, True


def mean_std(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals))


def main():
    gt_sanity = json.loads(GT_SANITY_PATH.read_text())
    isaac = json.loads(ISAAC_PATH.read_text()) if ISAAC_PATH.exists() else {}
    hand_model = ShadowHandModel(base_dir=str(REPO / "assets/shadowhand"), device=DEVICE)
    link_local = build_link_local_points(hand_model)
    scorer = GroundingScorer(str(REPO / "checkpoints/grounding_probe_v0"), device=DEVICE)

    main_table = {}
    for pair, info in PAIRS.items():
        print(f"\n=== {pair} ===", flush=True)
        tau_obj = gt_sanity[pair]["tau_obj_mm"] / 1000.0
        part_pts, part_labels = load_oakbase_part_points(info["category"], info["name"])
        P1 = part_pts[part_labels == info["target"]]
        F_gt = part_pts[part_labels == info["avoid"]]
        P1_tree = cKDTree(P1)
        F_delta_gt = F_gt[P1_tree.query(F_gt)[0] > DELTA] if len(F_gt) else F_gt

        canon_table = scorer.canonical_table
        avoid_canon = canon_table.get(info["avoid"], {}).get("canonical", info["avoid"])
        scorer.prepare(part_pts)
        f_prob = scorer.score(part_pts, avoid_canon).cpu().numpy()
        F_pred = part_pts[f_prob >= 0.5]
        F_delta_pred = F_pred[P1_tree.query(F_pred)[0] > DELTA] if len(F_pred) else F_pred

        pair_isaac = isaac.get(pair, {})

        def isaac_valid(method, seed=None):
            entry = pair_isaac.get(method, {})
            if seed is not None:
                entry = entry.get(str(seed), {})
            return entry.get("valid", [])

        # ---- GT row ----
        gt_idx = [p["gt_idx"] for p in gt_sanity[pair]["per_sample"]]
        grasps = json.loads((Path("/root/data/dexgys_final/data") / info["scene"] / "grasps.json").read_text())
        gt_actions = np.array([grasps[i] for i in gt_idx], dtype=np.float32)[:, :28]
        gt_metrics = compute_metrics_for_actions(gt_actions, hand_model, link_local, P1, F_delta_gt,
                                                   F_delta_pred, part_pts, tau_obj)
        gt_sim = isaac_valid("GT")
        rows = {}
        rows["GT"] = dict(
            CSR=float(np.mean([m["success"] and (gt_sim[i] if i < len(gt_sim) else False)
                                for i, m in enumerate(gt_metrics)])) if gt_sim else float("nan"),
            SimSuccess=float(np.mean(gt_sim)) if gt_sim else float("nan"),
            AvoidRate=float(np.mean([m["avoid"] for m in gt_metrics])),
            FCR=float(np.mean([m["FCR"] for m in gt_metrics])),
            TCR=float(np.mean([m["TCR"] for m in gt_metrics if not np.isnan(m["TCR"])])),
            n=len(gt_metrics),
        )

        # ---- per-seed pools for gen_A / gen_C / smc_pred / smc_oracle ----
        pool_metrics = {method: {} for method in ["gen_A", "gen_C", "smc_pred", "smc_oracle"]}
        for method in pool_metrics:
            for seed in SEEDS:
                sp = OUT_ROOT / pair / method / str(seed) / "samples.json"
                if not sp.exists():
                    continue
                samples = json.loads(sp.read_text())
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                m = compute_metrics_for_actions(actions, hand_model, link_local, P1, F_delta_gt,
                                                 F_delta_pred, part_pts, tau_obj)
                sim = isaac_valid(method, seed)
                for i in range(len(m)):
                    m[i]["sim_success"] = bool(sim[i]) if i < len(sim) else None
                    m[i]["csr"] = bool(m[i]["success"] and m[i]["sim_success"]) if m[i]["sim_success"] is not None else None
                pool_metrics[method][seed] = m

        def pooled_stats(method):
            all_m = [m for seed_m in pool_metrics[method].values() for m in seed_m]
            csr_vals = [m["csr"] for m in all_m if m["csr"] is not None]
            sim_vals = [m["sim_success"] for m in all_m if m["sim_success"] is not None]
            return dict(
                CSR=float(np.mean(csr_vals)) if csr_vals else float("nan"),
                SimSuccess=float(np.mean(sim_vals)) if sim_vals else float("nan"),
                AvoidRate=float(np.mean([m["avoid"] for m in all_m])),
                FCR=float(np.mean([m["FCR"] for m in all_m])),
                TCR=float(np.mean([m["TCR"] for m in all_m if not np.isnan(m["TCR"])])),
                n=len(all_m),
            )

        rows["Base(A)"] = pooled_stats("gen_A")
        rows["Base(C)"] = pooled_stats("gen_C")

        def bon_stats(pool_name, mask_variant):
            csr_list, sim_list, avoid_list, fcr_list, tcr_list, no_clean = [], [], [], [], [], []
            for seed in SEEDS:
                pool = pool_metrics[pool_name].get(seed)
                if not pool:
                    continue
                idx, nc = select_bon(pool, mask_variant)
                m = pool[idx]
                no_clean.append(nc)
                if m["csr"] is not None:
                    csr_list.append(m["csr"])
                    sim_list.append(m["sim_success"])
                avoid_list.append(m["avoid"])
                fcr_list.append(m["FCR"])
                if not np.isnan(m["TCR"]):
                    tcr_list.append(m["TCR"])
            csr_mean, csr_std = mean_std(csr_list)
            sim_mean, sim_std = mean_std(sim_list)
            avoid_mean, avoid_std = mean_std(avoid_list)
            fcr_mean, fcr_std = mean_std(fcr_list)
            tcr_mean, tcr_std = mean_std(tcr_list)
            return dict(CSR=csr_mean, CSR_std=csr_std, SimSuccess=sim_mean, SimSuccess_std=sim_std,
                        AvoidRate=avoid_mean, AvoidRate_std=avoid_std, FCR=fcr_mean, FCR_std=fcr_std,
                        TCR=tcr_mean, TCR_std=tcr_std, no_clean_rate=float(np.mean(no_clean)) if no_clean else float("nan"),
                        n_seeds=len(csr_list))

        rows["BoN-C(pred)"] = bon_stats("gen_C", "pred")
        rows["BoN-C(oracle)"] = bon_stats("gen_C", "oracle")
        rows["BoN-A(pred)"] = bon_stats("gen_A", "pred")
        rows["BoN-A(oracle)"] = bon_stats("gen_A", "oracle")
        rows["SMC-A(pred)"] = bon_stats("smc_pred", "pred")
        rows["SMC-A(oracle)"] = bon_stats("smc_oracle", "oracle")

        main_table[pair] = dict(hard_case=info["hard_case"], tau_obj_mm=tau_obj * 1000, rows=rows)
        for name, r in rows.items():
            csr = r.get("CSR", float("nan"))
            print(f"  {name:<16s} CSR={csr:.3f}  SimSuccess={r.get('SimSuccess', float('nan')):.3f}  "
                  f"AvoidRate={r.get('AvoidRate', float('nan')):.3f}  FCR={r.get('FCR', float('nan')):.3f}",
                  flush=True)

    OUT_JSON.write_text(json.dumps(main_table, indent=2))
    print(f"\nsaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
