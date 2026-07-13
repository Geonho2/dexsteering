"""Round 3 Stage B -- fix the GT-leak in the selection threshold.

Current selection (round1/round2, and Stage A's R3 candidates) gates/cleans
particles using `violation = min_dF < tau_obj`, where tau_obj is calibrated
from the TEST object's own GT part-label distribution (phase1_2_gt_sanity.json)
-- a leak, since real inference never has test-object GT. Evaluation keeps
tau_obj (that's legitimate, scoring is allowed to see GT); only the
*selection*-time threshold is swapped here, combined with whichever rule
Stage A adopted (falls back to R0 if Stage A adopted nothing, flagged).

Candidates (pred-mask distance, GT-free threshold):
  T1: tau_free = 10mm fixed.
  T2: tau_free = clip(0.5*g, 5mm, 15mm), g = 10th pct of d(q,P1_pred) for
      q in F_pred (scratch/main/round3/stage_b0_pred_masks.py).
Baseline for comparison: existing pred-mask + tau_obj selection (leaky).
Evaluation (CSR/avoid) always uses the oracle mask + tau_obj -- unchanged.

Usage: python scratch/main/round3/stage_b1_gt_free_eval.py
(CPU-only: reads gt_metrics.json + analytic_scores.json + thresholds json)
"""

import json
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
ROUND3 = REPO / "scratch/main/round3"

GT_METRICS = json.loads((ROUND3 / "gt_metrics.json").read_text())
SCORES = json.loads((ROUND3 / "analytic_scores.json").read_text())
THRESH = json.loads((ROUND3 / "pred_masks_and_thresholds.json").read_text())
SEL_RESULTS_PATH = ROUND3 / "stage_a_selection_results.json"

OUT = ROUND3 / "stage_b_results.json"
POOLS = ["gen_A", "gen_C", "smc_pred", "smc_oracle", "smcC_pred"]
N_GATE_THRESH = 3
PEN_THRESH = 0.005
CSR_DROP_STOP = 0.10  # if best candidate's avg CSR drop vs tau_obj exceeds this -> stop-and-report


def merged_pool(pair, method):
    gt_by_seed = GT_METRICS.get(pair, {}).get(method, {})
    sc_by_seed = SCORES.get(pair, {}).get(method, {})
    out = {}
    for seed, gt_list in gt_by_seed.items():
        sc_list = sc_by_seed.get(seed)
        if sc_list is None:
            continue
        sc_by_idx = {d["sample_idx"]: d for d in sc_list}
        merged = []
        for gt in gt_list:
            sc = sc_by_idx.get(gt["sample_idx"])
            if sc is None or gt.get("sim") is None:
                continue
            m = dict(gt)
            m["Q1"] = sc["Q1"]
            m["pen"] = sc["pen"]
            merged.append(m)
        if merged:
            out[seed] = merged
    return out


def add_free_violation(m, pair):
    t1 = THRESH[pair]["tau_free_T1"]
    t2 = THRESH[pair]["tau_free_T2_pred"]
    for x in m:
        x["violation_free_T1"] = x["min_dF_pred"] < t1
        x["violation_free_T2"] = x["min_dF_pred"] < t2 if not np.isnan(t2) else x["violation_pred"]


def _gate(m, viol_key):
    gate_ok = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return gate_ok, None
    clean = [i for i in gate_ok if not m[i][viol_key]]
    if not clean:
        return gate_ok, None
    return gate_ok, clean


def select(m, rule, viol_key, dist_key="min_dF_pred"):
    gate_ok, clean = _gate(m, viol_key)
    if clean is None:
        base = gate_ok if gate_ok else list(range(len(m)))
        return max(base, key=lambda i: m[i][dist_key]), True
    if rule == "R0":
        return max(clean, key=lambda i: m[i][dist_key]), False
    if rule == "R1":
        return max(clean, key=lambda i: (m[i]["n_gate"], m[i][dist_key])), False
    if rule == "R2":
        return max(clean, key=lambda i: (m[i]["n_gate"], -m[i]["FCR"])), False
    if rule == "R3a":
        return max(clean, key=lambda i: m[i]["Q1"]), False
    if rule == "R3b":
        pen_ok = [i for i in clean if m[i]["pen"] < PEN_THRESH]
        if not pen_ok:
            return max(clean, key=lambda i: m[i]["Q1"]), False
        return max(pen_ok, key=lambda i: m[i]["Q1"]), False
    if rule == "R3c":
        return max(clean, key=lambda i: (m[i]["Q1"], m[i][dist_key])), False
    raise ValueError(rule)


def csr_for(pool_by_seed, rule, viol_key):
    vals = []
    for seed, m in pool_by_seed.items():
        idx, _ = select(m, rule, viol_key)
        vals.append(bool(m[idx]["avoid"] and m[idx]["sim"]))
    return float(np.mean(vals)) if vals else float("nan")


def main():
    adopted = None
    if SEL_RESULTS_PATH.exists():
        adopted = json.loads(SEL_RESULTS_PATH.read_text()).get("adopted")
    rule = adopted or "R0"
    print(f"Using rule = {rule} (Stage A adopted: {adopted})")

    pairs = sorted(GT_METRICS.keys())
    results = {}
    deltas_t1, deltas_t2 = [], []
    for pair in pairs:
        results[pair] = {}
        for pool in POOLS:
            pool_by_seed = merged_pool(pair, pool)
            if not pool_by_seed:
                continue
            for m in pool_by_seed.values():
                add_free_violation(m, pair)
            csr_baseline = csr_for(pool_by_seed, rule, "violation_pred")
            csr_t1 = csr_for(pool_by_seed, rule, "violation_free_T1")
            csr_t2 = csr_for(pool_by_seed, rule, "violation_free_T2")
            results[pair][pool] = dict(CSR_tau_obj=csr_baseline, CSR_T1=csr_t1, CSR_T2=csr_t2)
            if not np.isnan(csr_baseline):
                deltas_t1.append(csr_t1 - csr_baseline)
                deltas_t2.append(csr_t2 - csr_baseline)
            print(f"{pair:16s} {pool:12s} tau_obj={csr_baseline:.3f}  T1={csr_t1:.3f}  T2={csr_t2:.3f}")

    avg_drop_t1 = -float(np.mean(deltas_t1))
    avg_drop_t2 = -float(np.mean(deltas_t2))
    print(f"\navg CSR drop vs tau_obj:  T1={avg_drop_t1:.4f}   T2={avg_drop_t2:.4f}")
    winner = "T1" if avg_drop_t1 <= avg_drop_t2 else "T2"
    winner_drop = min(avg_drop_t1, avg_drop_t2)
    print(f"winner (smaller drop): {winner} (drop={winner_drop:.4f})")
    stop = winner_drop > CSR_DROP_STOP
    if stop:
        print(f">>> drop {winner_drop:.4f} > {CSR_DROP_STOP} -- stop condition triggered, report only.")

    out = dict(rule_used=rule, adopted_from_stage_a=adopted, cells=results,
               avg_drop_T1=avg_drop_t1, avg_drop_T2=avg_drop_t2,
               winner=winner, winner_drop=winner_drop, stop=stop)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
