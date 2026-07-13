"""Round 3 Stage A-2/A-3 -- new selection-rule candidates (R3a/R3b/R3c) using
the analytic stability scores (Q1, pen) from Stage A-1, compared against
R0/R1/R2 (round2's rules) and oracle_upper (selection headroom), per
(pair, pool). All rules here use the GT/oracle mask + tau_obj (same
convention stage4_headroom_v2.py used for its R0/oracle_upper comparison) --
Stage B swaps tau_obj for a GT-free threshold afterward, on top of whichever
rule this stage adopts.

Selection rules (post-hoc only; the actual generation/steering was frozen in
round2 -- no regeneration):
  R0: gate(n_gate>=3) -> clean(not violation) -> max min_dF
  R1: gate -> clean -> max n_gate, tie-break min_dF
  R2: gate -> clean -> max n_gate, tie-break -FCR
  R3a: gate -> clean -> max Q1
  R3b: gate -> clean -> pen<5mm filter -> max Q1 (no survivor -> Q1-max
       fallback over `clean`, flagged pen_fallback)
  R3c: gate -> clean -> max Q1, tie-break by min_dF
Fallback when `clean` itself is empty (no gate-passing non-violating
particle): max min_dF over gate_ok (or over all particles if gate_ok empty
too) -- identical convention to R0/R1/R2's no-clean fallback.

Pre-registered adoption criterion (A-3): among {R3a, R3b, R3c}, adopt the
rule with the highest pair-averaged gap-recovery rate
  recovery = (rule_CSR - R0_CSR) / (oracle_upper_CSR - R0_CSR)
(cells with oracle_upper == R0_CSR, i.e. zero headroom, excluded from the
average) provided no single (pair, pool) cell regresses more than 0.15 CSR
below R0. If no R3 candidate satisfies the regression guard, stop and report
the Q1-vs-SimSuccess correlation table instead of picking a winner.

Usage: python scratch/main/round3/stage_a2_selection_rules.py
(CPU-only: reads gt_metrics.json + analytic_scores.json, no GPU/model needed)
"""

import json
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
ROUND3 = REPO / "scratch/main/round3"

GT_METRICS = json.loads((ROUND3 / "gt_metrics.json").read_text())
SCORES = json.loads((ROUND3 / "analytic_scores.json").read_text())

OUT_JSON = ROUND3 / "stage_a_selection_results.json"
POOLS = ["gen_A", "gen_C", "smc_pred", "smc_oracle", "smcC_pred"]
N_GATE_THRESH = 3
PEN_THRESH = 0.005  # 5mm, matches benchmark/dexgys/q1.py DEFAULT_Q1_CFG["thres_pen"]
REGRESSION_GUARD = -0.15


def merged_pool(pair, method):
    """Zip gt_metrics + analytic_scores by sample_idx -> {seed: [merged dicts]}."""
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


def select_r0(m):
    gate_ok = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return max(range(len(m)), key=lambda i: m[i]["min_dF"]), True
    clean = [i for i in gate_ok if not x_viol(m, i)]
    if not clean:
        return max(gate_ok, key=lambda i: m[i]["min_dF"]), True
    return max(clean, key=lambda i: m[i]["min_dF"]), False


def x_viol(m, i):
    return m[i]["violation"]


def select_r1(m):
    gate_ok = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return max(range(len(m)), key=lambda i: m[i]["min_dF"]), True
    clean = [i for i in gate_ok if not x_viol(m, i)]
    if not clean:
        return max(gate_ok, key=lambda i: m[i]["min_dF"]), True
    return max(clean, key=lambda i: (m[i]["n_gate"], m[i]["min_dF"])), False


def select_r2(m):
    gate_ok = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return max(range(len(m)), key=lambda i: m[i]["min_dF"]), True
    clean = [i for i in gate_ok if not x_viol(m, i)]
    if not clean:
        return max(gate_ok, key=lambda i: m[i]["min_dF"]), True
    return max(clean, key=lambda i: (m[i]["n_gate"], -m[i]["FCR"])), False


def _gate_clean(m):
    gate_ok = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return gate_ok, None
    clean = [i for i in gate_ok if not x_viol(m, i)]
    if not clean:
        return gate_ok, None
    return gate_ok, clean


def select_r3a(m):
    gate_ok, clean = _gate_clean(m)
    if clean is None:
        base = gate_ok if gate_ok else list(range(len(m)))
        return max(base, key=lambda i: m[i]["min_dF"]), True, False
    return max(clean, key=lambda i: m[i]["Q1"]), False, False


def select_r3b(m):
    gate_ok, clean = _gate_clean(m)
    if clean is None:
        base = gate_ok if gate_ok else list(range(len(m)))
        return max(base, key=lambda i: m[i]["min_dF"]), True, False
    pen_ok = [i for i in clean if m[i]["pen"] < PEN_THRESH]
    if not pen_ok:
        return max(clean, key=lambda i: m[i]["Q1"]), False, True
    return max(pen_ok, key=lambda i: m[i]["Q1"]), False, False


def select_r3c(m):
    gate_ok, clean = _gate_clean(m)
    if clean is None:
        base = gate_ok if gate_ok else list(range(len(m)))
        return max(base, key=lambda i: m[i]["min_dF"]), True, False
    return max(clean, key=lambda i: (m[i]["Q1"], m[i]["min_dF"])), False, False


RULES_2 = {"R0": select_r0, "R1": select_r1, "R2": select_r2}
RULES_3 = {"R3a": select_r3a, "R3b": select_r3b, "R3c": select_r3c}


def csr_for_rule(pool_by_seed, rule_name):
    per_seed = []
    flags = []
    for seed, m in pool_by_seed.items():
        if rule_name in RULES_2:
            idx, no_clean = RULES_2[rule_name](m)
            flags.append(no_clean)
        else:
            idx, no_clean, pen_fallback = RULES_3[rule_name](m)
            flags.append(no_clean or pen_fallback)
        per_seed.append(bool(m[idx]["avoid"] and m[idx]["sim"]))
    return float(np.mean(per_seed)) if per_seed else float("nan"), float(np.mean(flags)) if flags else float("nan"), len(per_seed)


def oracle_upper(pool_by_seed):
    per_seed = []
    for seed, m in pool_by_seed.items():
        per_seed.append(float(max(bool(x["avoid"] and x["sim"]) for x in m)))
    return float(np.mean(per_seed)) if per_seed else float("nan")


def q1_sim_correlation(pool_by_seed):
    q1s, sims = [], []
    for seed, m in pool_by_seed.items():
        for x in m:
            q1s.append(x["Q1"])
            sims.append(float(x["sim"]))
    if len(q1s) < 2:
        return float("nan")
    return float(np.corrcoef(q1s, sims)[0, 1])


def main():
    pairs = sorted(GT_METRICS.keys())
    results = {}
    all_cells = []  # (pair, pool, rule) -> csr, for gap-recovery aggregation

    for pair in pairs:
        results[pair] = {}
        for pool in POOLS:
            pool_by_seed = merged_pool(pair, pool)
            if not pool_by_seed:
                continue
            oracle = oracle_upper(pool_by_seed)
            cell = {"oracle_upper": oracle, "n_seeds": len(pool_by_seed)}
            for rname in list(RULES_2) + list(RULES_3):
                csr, flag_rate, n = csr_for_rule(pool_by_seed, rname)
                cell[rname] = dict(CSR=csr, fallback_rate=flag_rate)
            cell["q1_sim_corr"] = q1_sim_correlation(pool_by_seed)
            results[pair][pool] = cell
            all_cells.append((pair, pool, cell))

    # gap-recovery aggregation for R3a/b/c vs R0
    recovery = {r: [] for r in RULES_3}
    regressions = {r: [] for r in RULES_3}
    for pair, pool, cell in all_cells:
        gap0 = cell["oracle_upper"] - cell["R0"]["CSR"]
        for r in RULES_3:
            reg = cell[r]["CSR"] - cell["R0"]["CSR"]
            regressions[r].append((pair, pool, reg))
            if gap0 > 1e-9:
                recovery[r].append(cell[r]["CSR"] - cell["R0"]["CSR"])
                recovery[r][-1] /= gap0

    print("\n=== Stage A-2/A-3: gap-recovery summary ===")
    verdicts = {}
    for r in RULES_3:
        avg_rec = float(np.mean(recovery[r])) if recovery[r] else float("nan")
        worst = min(regressions[r], key=lambda t: t[2])
        passes_guard = worst[2] > REGRESSION_GUARD
        verdicts[r] = dict(
            avg_recovery=avg_rec, n_cells_with_headroom=len(recovery[r]),
            worst_regression=dict(pair=worst[0], pool=worst[1], delta=worst[2]),
            passes_regression_guard=passes_guard,
        )
        print(f"  {r}: avg_recovery={avg_rec:.3f}  worst_regression={worst[2]:.3f} "
              f"({worst[0]}/{worst[1]})  guard_pass={passes_guard}")

    eligible = {r: v for r, v in verdicts.items() if v["passes_regression_guard"]}
    if eligible:
        adopted = max(eligible, key=lambda r: eligible[r]["avg_recovery"])
        print(f"\n>>> ADOPTED (A-3 criterion satisfied): {adopted}")
    else:
        adopted = None
        print("\n>>> NO R3 CANDIDATE PASSES THE REGRESSION GUARD -- stop condition triggered.")
        print(">>> Q1-vs-SimSuccess correlation per (pair,pool):")
        for pair, pool, cell in all_cells:
            print(f"    {pair:16s} {pool:12s} corr(Q1,sim)={cell['q1_sim_corr']:.3f}")

    OUT_JSON.write_text(json.dumps(dict(cells=results, verdicts=verdicts, adopted=adopted), indent=2))
    print(f"\nsaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
