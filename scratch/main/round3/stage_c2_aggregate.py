"""Round 3 Stage C -- aggregate the potential-reparam pilot.

Selection convention for every candidate below: Stage A/B's adopted recipe
(R3a: gate->clean->max Q1; T1: fixed-10mm GT-free threshold on pred-mask
distance) -- both P0 (control) and P1/P2/P3 are scored with the *same*
selection rule so the comparison isolates the potential reparameterization,
not a selection-rule confound. Evaluation (CSR) always uses oracle mask +
tau_obj, as always.

N is capped at seeds 0-7 for every candidate (including P0) so the
comparison uses matched sample sizes.

P0 "per-object best lambda": among round2's smc_pred (lam_plus=2, default)
/ smc_pred_lam1 / smc_pred_lam4 (lambda sweep only exists for wineglass and
flashlight in round2 -- the other 3 pairs only have the lam=2 default,
flagged explicitly since "best of 1 option" isn't really a sweep).

Miss rate = P(final violation | zero mid-generation penalty events) pooled
over every particle in the P1/P2/P3 pilot (same EPS_TOK=10mm definition
smc_engine.py already used for round2's 44.1% baseline -- unchanged
constant, directly comparable).

Usage: python scratch/main/round3/stage_c2_aggregate.py
"""

import json
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
ROUND2 = REPO / "scratch/main/round2"
ROUND3 = REPO / "scratch/main/round3"

GT_METRICS_R2 = json.loads((ROUND3 / "gt_metrics.json").read_text())
SCORES_R2 = json.loads((ROUND3 / "analytic_scores.json").read_text())
GT_METRICS_C = json.loads((ROUND3 / "gt_metrics_stage_c.json").read_text())
SCORES_C = json.loads((ROUND3 / "analytic_scores_stage_c.json").read_text())
THRESH = json.loads((ROUND3 / "pred_masks_and_thresholds.json").read_text())

OUT = ROUND3 / "stage_c_results.json"
PAIRS = ["mug", "wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]
SEEDS_COMPARE = [str(s) for s in range(8)]
N_GATE_THRESH = 3
CSR_MATCH_TOL = 0.05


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
    """Adopted recipe: gate(n_gate>=3) -> clean(min_dF_pred >= 10mm) -> max Q1.
    Fallback (no gate/clean survivor): max min_dF_pred, flagged."""
    gate_ok = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return max(range(len(m)), key=lambda i: m[i]["min_dF_pred"]), True
    clean = [i for i in gate_ok if m[i]["min_dF_pred"] >= 0.010]
    if not clean:
        return max(gate_ok, key=lambda i: m[i]["min_dF_pred"]), True
    return max(clean, key=lambda i: m[i]["Q1"]), False


def csr_for_pool(pool_by_seed):
    vals = []
    for seed, m in pool_by_seed.items():
        idx, _ = select_r3a_t1(m)
        vals.append(bool(m[idx]["avoid"] and m[idx]["sim"]))
    return float(np.mean(vals)) if vals else float("nan"), len(vals)


def miss_rate_for_pilot():
    """Pool every particle's (n_penalty, violation) across the whole P1/P2/P3
    pilot, same definition as round2's diagnostics_v2.json 44.1% baseline."""
    n_zero_pen, n_zero_pen_violated = 0, 0
    for pair in PAIRS:
        for method, seeds in GT_METRICS_C.get(pair, {}).items():
            for seed, m in seeds.items():
                sp = ROUND3 / pair / method / seed / "samples.json"
                samples = json.loads(sp.read_text())
                for i, s in enumerate(samples):
                    n_pen = sum(1 for e in s.get("penalty_events", []) if e["is_penalty"])
                    if n_pen == 0:
                        n_zero_pen += 1
                        if m[i]["violation"]:
                            n_zero_pen_violated += 1
    rate = n_zero_pen_violated / n_zero_pen if n_zero_pen else float("nan")
    return rate, n_zero_pen, n_zero_pen_violated


def main():
    results = {"per_pair": {}, "pooled": {}}

    # ---- P0 (control, round2 reuse) ----
    p0_lambda_options = {
        "mug": ["smc_pred"], "trigger_sprayer": ["smc_pred"], "lotion_pump": ["smc_pred"],
        "wineglass": ["smc_pred_lam1", "smc_pred", "smc_pred_lam4"],
        "flashlight": ["smc_pred_lam1", "smc_pred", "smc_pred_lam4"],
    }
    p0_best = {}
    for pair in PAIRS:
        best_csr, best_method, best_n = -1, None, 0
        for method in p0_lambda_options[pair]:
            seeds = [s for s in SEEDS_COMPARE if s in GT_METRICS_R2.get(pair, {}).get(method, {})]
            pool = merged(GT_METRICS_R2, SCORES_R2, pair, method, seeds)
            csr, n = csr_for_pool(pool)
            if not np.isnan(csr) and csr > best_csr:
                best_csr, best_method, best_n = csr, method, n
        p0_best[pair] = dict(csr=best_csr, method=best_method, n_seeds=best_n,
                              swept="lam1" in "".join(p0_lambda_options[pair]) + "".join(p0_lambda_options[pair]))
    avg_p0_best = float(np.mean([v["csr"] for v in p0_best.values()]))

    # ---- P1/P2/P3 x lambda (single global setting swept over {1,2}) ----
    variant_results = {}
    for variant in ["P1", "P2", "P3"]:
        for lam in [1, 2]:
            method = f"smc_pred_{variant}_lam{lam}"
            per_pair_csr = {}
            for pair in PAIRS:
                pool = merged(GT_METRICS_C, SCORES_C, pair, method, SEEDS_COMPARE)
                csr, n = csr_for_pool(pool)
                per_pair_csr[pair] = dict(csr=csr, n_seeds=n)
            avg = float(np.nanmean([v["csr"] for v in per_pair_csr.values()]))
            variant_results[f"{variant}_lam{lam}"] = dict(per_pair=per_pair_csr, avg_csr=avg)

    miss_rate, n_zero, n_zero_viol = miss_rate_for_pilot()

    # ---- verdict ----
    candidates = {}
    for key, v in variant_results.items():
        delta = v["avg_csr"] - avg_p0_best
        candidates[key] = dict(avg_csr=v["avg_csr"], delta_vs_p0_best=delta,
                                meets_criterion=bool(delta >= -CSR_MATCH_TOL))
    eligible = {k: v for k, v in candidates.items() if v["meets_criterion"]}
    adopted = max(eligible, key=lambda k: eligible[k]["avg_csr"]) if eligible else None

    results["p0_best_per_pair"] = p0_best
    results["p0_best_avg_csr"] = avg_p0_best
    results["variants"] = variant_results
    results["candidates_vs_p0"] = candidates
    results["adopted"] = adopted
    results["miss_rate_pilot"] = dict(rate=miss_rate, n_zero_penalty=n_zero, n_zero_penalty_violated=n_zero_viol)
    results["miss_rate_round2_baseline"] = 0.441

    print("=== P0 (control) best-per-object lambda ===")
    for pair, v in p0_best.items():
        print(f"  {pair:16s} best_method={v['method']:16s} CSR={v['csr']:.3f} (n={v['n_seeds']})")
    print(f"  avg P0-best CSR = {avg_p0_best:.3f}")
    print("\n=== P1/P2/P3 x lambda (single global setting) ===")
    for key, v in candidates.items():
        print(f"  {key:10s} avg_csr={variant_results[key]['avg_csr']:.3f}  "
              f"delta_vs_p0_best={v['delta_vs_p0_best']:+.3f}  meets_criterion={v['meets_criterion']}")
    print(f"\nadopted: {adopted}")
    print(f"\nmiss rate (pilot, P1/P2/P3 pooled): {miss_rate:.3f} (n_zero_pen={n_zero}, n_zero_pen_violated={n_zero_viol})")
    print(f"miss rate (round2 baseline, legacy reward): 0.441")

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
