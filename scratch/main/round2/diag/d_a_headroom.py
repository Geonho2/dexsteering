"""
Track D-a — selection headroom: for each (pair, pool, seed), oracle-selection
CSR = max over particles of [SimSuccess AND Avoid] (Avoid = NOT Violation,
approved redefinition), using ALREADY-COMPUTED round1 samples + Isaac
results. No regeneration. Compares against the actual R0-rule CSR already
reported in round1's main_table.json.

Usage: python scratch/main/round2/diag/d_a_headroom.py  (CPU only)
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from metrics_lib import PAIRS, compute_metrics, load_pair_geometry  # noqa: E402

REPO = Path("/workspace/dexter")
ROUND1 = REPO / "scratch/main"
OUT = REPO / "scratch/main/round2/diag/d_a_headroom.json"

GT_SANITY = json.loads((ROUND1 / "phase1_2_gt_sanity.json").read_text())
ISAAC = json.loads((ROUND1 / "phase4_isaac_results.json").read_text())
MAIN_TABLE = json.loads((ROUND1 / "main_table.json").read_text())

POOLS = ["gen_A", "gen_C", "smc_pred", "smc_oracle"]
RULE_ROW_FOR_POOL = {
    # which main_table.json row reflects the R0-rule CSR actually achieved
    # from this pool (pred mask variant, matches how the pool's own mask was
    # used at selection time)
    "gen_A": "BoN-A(pred)", "gen_C": "BoN-C(pred)",
    "smc_pred": "SMC(decompose-C)(pred)", "smc_oracle": "SMC(decompose-C)(oracle)",
}


def main():
    results = {}
    for pair in PAIRS:
        tau_obj = GT_SANITY[pair]["tau_obj_mm"] / 1000.0
        geom = load_pair_geometry(pair)
        pair_out = {}
        for pool in POOLS:
            seed_oracle_csr = []
            seed_rule_csr_check = []
            for seed_str, entry in ISAAC[pair].get(pool, {}).items():
                seed = int(seed_str)
                sp = ROUND1 / pair / pool / seed_str / "samples.json"
                if not sp.exists():
                    continue
                samples = json.loads(sp.read_text())
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                m = compute_metrics(actions, geom, tau_obj)
                sim = entry["valid"]
                per_sample_csr = [bool(m[i]["avoid"] and sim[i]) for i in range(len(m))]
                seed_oracle_csr.append(float(max(per_sample_csr)) if per_sample_csr else float("nan"))

            oracle_mean = float(np.mean(seed_oracle_csr)) if seed_oracle_csr else float("nan")
            rule_row = MAIN_TABLE.get(pair, {}).get("rows", {}).get(RULE_ROW_FOR_POOL[pool], {})
            rule_csr = rule_row.get("CSR", float("nan"))
            pair_out[pool] = dict(
                oracle_upper_CSR=oracle_mean, rule_CSR=rule_csr,
                gap=(oracle_mean - rule_csr) if not (np.isnan(oracle_mean) or np.isnan(rule_csr)) else float("nan"),
                n_seeds=len(seed_oracle_csr),
            )
        results[pair] = pair_out
        print(f"=== {pair} ===", flush=True)
        for pool, r in pair_out.items():
            print(f"  {pool:12s} oracle_upper={r['oracle_upper_CSR']:.3f}  rule={r['rule_CSR']:.3f}  "
                  f"gap={r['gap']:.3f}  (n_seeds={r['n_seeds']})", flush=True)

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
