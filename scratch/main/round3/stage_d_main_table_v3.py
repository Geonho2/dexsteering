"""Round 3 Stage D -- main table v3 preview (R4 teaser). Applies the round3
adoption [R3a selection + T1 (10mm) GT-free threshold + P1_lam2 potential]
to already-generated data only (no new SMC generation): round1/round2 pools
for Base(A)/Base(C)/BoN-A/BoN-C/SMC(decompose-C,P0), and the round3 pilot
(smc_pred_P1_lam2) for the adopted-potential row. Every row uses the same
selection recipe so this isolates rule+threshold+potential effects from
round1/round2's main table (which used R0 + tau_obj throughout).

Usage: python scratch/main/round3/stage_d_main_table_v3.py
"""

import json
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
ROUND3 = REPO / "scratch/main/round3"

GT_METRICS_R2 = json.loads((ROUND3 / "gt_metrics.json").read_text())
SCORES_R2 = json.loads((ROUND3 / "analytic_scores.json").read_text())
GT_METRICS_C = json.loads((ROUND3 / "gt_metrics_stage_c.json").read_text())
SCORES_C = json.loads((ROUND3 / "analytic_scores_stage_c.json").read_text())

OUT = ROUND3 / "main_table_v3.json"
PAIRS = ["mug", "wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]
SEEDS16 = [str(s) for s in range(16)]
SEEDS8 = [str(s) for s in range(8)]
N_GATE_THRESH = 3


def merged(gt_src, sc_src, pair, method, seeds):
    gt_by_seed = gt_src.get(pair, {}).get(method, {})
    sc_by_seed = sc_src.get(pair, {}).get(method, {})
    out = {}
    for seed in seeds:
        gt_list = gt_by_seed.get(seed)
        sc_list = sc_by_seed.get(seed)
        if gt_list is None or sc_list is None:
            continue
        sc_by_idx = {d["sample_idx"]: d for d in sc_list}
        merged_list = []
        for gt in gt_list:
            sc = sc_by_idx.get(gt["sample_idx"])
            if sc is None or gt.get("sim") is None:
                continue
            m = dict(gt)
            m["Q1"] = sc["Q1"]
            m["pen"] = sc["pen"]
            merged_list.append(m)
        if merged_list:
            out[seed] = merged_list
    return out


def select_r3a_t1(m):
    gate_ok = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return max(range(len(m)), key=lambda i: m[i]["min_dF_pred"]), True
    clean = [i for i in gate_ok if m[i]["min_dF_pred"] >= 0.010]
    if not clean:
        return max(gate_ok, key=lambda i: m[i]["min_dF_pred"]), True
    return max(clean, key=lambda i: m[i]["Q1"]), False


def base_row(pool_by_seed):
    per_seed_csr = [np.mean([bool(mm["avoid"] and mm["sim"]) for mm in m]) for m in pool_by_seed.values()]
    return float(np.mean(per_seed_csr)) if per_seed_csr else float("nan"), len(per_seed_csr)


def selection_row(pool_by_seed):
    vals = []
    for seed, m in pool_by_seed.items():
        idx, _ = select_r3a_t1(m)
        vals.append(bool(m[idx]["avoid"] and m[idx]["sim"]))
    return float(np.mean(vals)) if vals else float("nan"), len(vals)


def main():
    results = {}
    for pair in PAIRS:
        row = {}
        gen_A = merged(GT_METRICS_R2, SCORES_R2, pair, "gen_A", SEEDS16)
        gen_C = merged(GT_METRICS_R2, SCORES_R2, pair, "gen_C", SEEDS16)
        smc_pred = merged(GT_METRICS_R2, SCORES_R2, pair, "smc_pred", SEEDS8)  # match N=8 with pilot
        p1lam2 = merged(GT_METRICS_C, SCORES_C, pair, "smc_pred_P1_lam2", SEEDS8)

        row["Base(A)"], row["n_Base(A)"] = base_row(gen_A)
        row["Base(C)"], row["n_Base(C)"] = base_row(gen_C)
        row["BoN-A(R3a+T1)"], row["n_BoN-A"] = selection_row(gen_A)
        row["BoN-C(R3a+T1)"], row["n_BoN-C"] = selection_row(gen_C)
        row["SMC(decompose-C, P0-legacy, R3a+T1)"], row["n_SMC_P0"] = selection_row(smc_pred)
        row["SMC(decompose-C, P1_lam2-adopted, R3a+T1)"], row["n_SMC_P1"] = selection_row(p1lam2)
        results[pair] = row
        print(f"{pair:16s} " + "  ".join(f"{k}={v:.3f}" for k, v in row.items() if not k.startswith("n_")))

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
