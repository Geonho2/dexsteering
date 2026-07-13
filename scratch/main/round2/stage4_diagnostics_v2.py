"""
Round 2 Stage 4 — diagnostics v2.
- [중간 페널티 횟수 x 최종 Violation] 교차표 (pooled across smc_pred/smc_oracle/
  smcC_pred, all pairs+seeds) using round2's newly-logged penalty_events.
- "contact 무위반인데 FK 위반" 비율: among particles with zero intermediate
  penalty events, fraction whose final FK-based Violation is still True.
- no-clean-particle 비율: pulled from main_table_v2.json's selection rows.
- lambda sweep comparison (wineglass/flashlight): smc_pred (lam=2, default)
  vs smc_pred_lam1 vs smc_pred_lam4, R0/pred, seeds 0-7 only (lam sweep range).

Usage: CUDA_VISIBLE_DEVICES=<free gpu> python scratch/main/round2/stage4_diagnostics_v2.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "diag"))
from metrics_lib import PAIRS, compute_metrics, load_pair_geometry  # noqa: E402

REPO = Path("/workspace/dexter")
ROUND1 = REPO / "scratch/main"
ROUND2 = REPO / "scratch/main/round2"

GT_SANITY = json.loads((ROUND1 / "phase1_2_gt_sanity.json").read_text())
MAIN_TABLE_V2 = json.loads((ROUND2 / "main_table_v2.json").read_text()) if (ROUND2 / "main_table_v2.json").exists() else {}

OUT_JSON = ROUND2 / "diagnostics_v2.json"
SEEDS = list(range(16))
SMC_METHODS = ["smc_pred", "smc_oracle", "smcC_pred"]
LAM_SWEEP_PAIRS = ["wineglass", "flashlight"]
LAM_SWEEP_SEEDS = list(range(8))


def load_samples(pair, method, seed):
    sp = ROUND2 / pair / method / str(seed) / "samples.json"
    if not sp.exists():
        return None
    return json.loads(sp.read_text())


def penalty_violation_crosstab():
    """Pooled [n_penalty_bucket x final_violation] counts, across all pairs/
    seeds/methods that have penalty_events (round2-only field)."""
    buckets = {"0": 0, "1": 0, "2": 0, "3+": 0}
    table = {b: {"violated": 0, "clean": 0} for b in buckets}
    zero_penalty_but_violated = 0
    zero_penalty_total = 0

    for pair in PAIRS:
        tau_obj = GT_SANITY[pair]["tau_obj_mm"] / 1000.0
        geom = load_pair_geometry(pair)
        for method in SMC_METHODS:
            for seed in SEEDS:
                samples = load_samples(pair, method, seed)
                if samples is None or "penalty_events" not in samples[0]:
                    continue
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                m = compute_metrics(actions, geom, tau_obj)
                for i, s in enumerate(samples):
                    n_pen = sum(1 for e in s["penalty_events"] if e["is_penalty"])
                    bucket = str(n_pen) if n_pen < 3 else "3+"
                    if m[i]["violation"]:
                        table[bucket]["violated"] += 1
                    else:
                        table[bucket]["clean"] += 1
                    if n_pen == 0:
                        zero_penalty_total += 1
                        if m[i]["violation"]:
                            zero_penalty_but_violated += 1

    rate = (zero_penalty_but_violated / zero_penalty_total) if zero_penalty_total else float("nan")
    return dict(crosstab=table, zero_penalty_total=zero_penalty_total,
                zero_penalty_but_final_violation=zero_penalty_but_violated,
                zero_penalty_violation_rate=rate)


def lambda_sweep():
    from scipy.spatial import cKDTree
    from metrics_lib import fk_all, per_link_min

    out = {}
    for pair in LAM_SWEEP_PAIRS:
        tau_obj = GT_SANITY[pair]["tau_obj_mm"] / 1000.0
        geom = load_pair_geometry(pair)
        pair_out = {}
        for method in ["smc_pred", "smc_pred_lam1", "smc_pred_lam4"]:
            csr_list, sim_list, avoid_list = [], [], []
            for seed in LAM_SWEEP_SEEDS:
                samples = load_samples(pair, method, str(seed) if False else seed)
                if samples is None:
                    continue
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                m = compute_metrics(actions, geom, tau_obj)
                r2_isaac = json.loads((ROUND2 / "round2_isaac_results.json").read_text())
                sim = r2_isaac.get(pair, {}).get(method, {}).get(str(seed))
                if sim is None:
                    continue
                sim = sim["valid"]
                # R0 selection, pred mask == oracle mask here (using GT F_delta
                # min_dF as the tie-break distance; lam only affects generation-
                # time steering, not this post-hoc selection metric)
                gate_ok = [i for i, mm in enumerate(m) if mm["n_gate"] >= 3]
                if gate_ok:
                    clean = [i for i in gate_ok if not m[i]["violation"]]
                    idx = max(clean, key=lambda i: m[i]["min_dF"]) if clean else max(gate_ok, key=lambda i: m[i]["min_dF"])
                else:
                    idx = max(range(len(m)), key=lambda i: m[i]["min_dF"])
                csr_list.append(bool(m[idx]["avoid"] and sim[idx]))
                sim_list.append(bool(sim[idx]))
                avoid_list.append(m[idx]["avoid"])
            pair_out[method] = dict(
                CSR=float(np.mean(csr_list)) if csr_list else float("nan"),
                SimSuccess=float(np.mean(sim_list)) if sim_list else float("nan"),
                AvoidRate=float(np.mean(avoid_list)) if avoid_list else float("nan"),
                n_seeds=len(csr_list),
            )
        out[pair] = pair_out
    return out


def no_clean_summary():
    if not MAIN_TABLE_V2:
        return {}
    out = {}
    for pair, rows in MAIN_TABLE_V2.items():
        pair_out = {}
        for row_name, r in rows.items():
            if isinstance(r, dict) and "no_clean_rate" in r:
                pair_out[row_name] = r["no_clean_rate"]
        out[pair] = pair_out
    return out


def main():
    print("computing penalty x violation crosstab ...", flush=True)
    ct = penalty_violation_crosstab()
    print(json.dumps(ct, indent=2), flush=True)

    print("\ncomputing lambda sweep ...", flush=True)
    lam = lambda_sweep()
    for pair, methods in lam.items():
        print(f"=== {pair} ===", flush=True)
        for method, r in methods.items():
            print(f"  {method:16s} CSR={r['CSR']:.3f} SimSuccess={r['SimSuccess']:.3f} "
                  f"AvoidRate={r['AvoidRate']:.3f} (n={r['n_seeds']})", flush=True)

    nc = no_clean_summary()

    result = dict(penalty_violation_crosstab=ct, lambda_sweep=lam, no_clean_rates=nc)
    OUT_JSON.write_text(json.dumps(result, indent=2))
    print(f"\nsaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
