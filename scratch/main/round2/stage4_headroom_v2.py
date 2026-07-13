"""
Round 2 Stage 4 — headroom v2. Same oracle-selection-CSR-upper-bound vs
actual-rule-CSR analysis as round1's Track D-a, but over round2's full
16-seed pools (gen_A, gen_C, smc_pred, smc_oracle, smcC_pred) instead of
round1's 4 seeds. Uses R0 (current/default) rule as "actual" for the
headroom comparison, matching D-a's original framing.

Usage: CUDA_VISIBLE_DEVICES=<free gpu> python scratch/main/round2/stage4_headroom_v2.py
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
ROUND1_ISAAC = json.loads((ROUND1 / "phase4_isaac_results.json").read_text())
ROUND2_ISAAC = json.loads((ROUND2 / "round2_isaac_results.json").read_text())
MAIN_TABLE_V2_PATH = ROUND2 / "main_table_v2.json"

OUT = ROUND2 / "headroom_v2.json"
SEEDS = list(range(16))
POOLS = ["gen_A", "gen_C", "smc_pred", "smc_oracle", "smcC_pred"]
N_GATE_THRESH = 3


def get_valid(pair, method, seed):
    r2 = ROUND2_ISAAC.get(pair, {}).get(method, {}).get(str(seed))
    if r2:
        return r2["valid"]
    r1 = ROUND1_ISAAC.get(pair, {}).get(method, {}).get(str(seed))
    if r1:
        return r1["valid"]
    return None


def load_samples(pair, method, seed):
    sp = ROUND2 / pair / method / str(seed) / "samples.json"
    if not sp.exists():
        return None
    return json.loads(sp.read_text())


def select_r0(metrics):
    gate_ok = [i for i, m in enumerate(metrics) if m["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return max(range(len(metrics)), key=lambda i: metrics[i]["min_dF"])
    clean = [i for i in gate_ok if not metrics[i]["violation"]]
    if not clean:
        return max(gate_ok, key=lambda i: metrics[i]["min_dF"])
    return max(clean, key=lambda i: metrics[i]["min_dF"])


def main():
    main_table_v2 = json.loads(MAIN_TABLE_V2_PATH.read_text()) if MAIN_TABLE_V2_PATH.exists() else {}
    results = {}
    for pair in PAIRS:
        tau_obj = GT_SANITY[pair]["tau_obj_mm"] / 1000.0
        geom = load_pair_geometry(pair)
        pair_out = {}
        for pool in POOLS:
            oracle_csr, rule_csr = [], []
            for seed in SEEDS:
                samples = load_samples(pair, pool, seed)
                if samples is None:
                    continue
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                m = compute_metrics(actions, geom, tau_obj)
                sim = get_valid(pair, pool, seed)
                if sim is None:
                    continue
                per_sample_csr = [bool(m[i]["avoid"] and sim[i]) for i in range(len(m))]
                oracle_csr.append(float(max(per_sample_csr)))
                idx = select_r0(m)
                rule_csr.append(float(m[idx]["avoid"] and sim[idx]))
            oracle_mean = float(np.mean(oracle_csr)) if oracle_csr else float("nan")
            rule_mean = float(np.mean(rule_csr)) if rule_csr else float("nan")
            pair_out[pool] = dict(oracle_upper_CSR=oracle_mean, rule_CSR_R0=rule_mean,
                                   gap=oracle_mean - rule_mean if not (np.isnan(oracle_mean) or np.isnan(rule_mean)) else float("nan"),
                                   n_seeds=len(oracle_csr))
        results[pair] = pair_out
        print(f"=== {pair} ===", flush=True)
        for pool, r in pair_out.items():
            print(f"  {pool:12s} oracle_upper={r['oracle_upper_CSR']:.3f}  rule_R0={r['rule_CSR_R0']:.3f}  "
                  f"gap={r['gap']:.3f}  (n={r['n_seeds']})", flush=True)

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
