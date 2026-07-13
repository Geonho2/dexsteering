"""
Track D-b — selection rule variants, post-hoc over round1 pools (no
regeneration, reuses stored Isaac results):
  R0 (current): gate(n_gate>=3) -> clean(violation=0) -> max min-dist-to-F_delta
  R1: gate -> clean -> max n_gate (tie: max min-dist)
  R2: gate -> clean -> max n_gate (tie: min FCR)
Fallback (no clean particles): same as R0's fallback (max min-dist among
gated particles), consistently applied across variants since Stage/round1
never redefined the fallback branch.

Usage: python scratch/main/round2/diag/d_b_rule_variants.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from metrics_lib import PAIRS, compute_metrics, load_pair_geometry  # noqa: E402

REPO = Path("/workspace/dexter")
ROUND1 = REPO / "scratch/main"
OUT = REPO / "scratch/main/round2/diag/d_b_rule_variants.json"

GT_SANITY = json.loads((ROUND1 / "phase1_2_gt_sanity.json").read_text())
ISAAC = json.loads((ROUND1 / "phase4_isaac_results.json").read_text())
POOLS = ["gen_A", "gen_C", "smc_pred", "smc_oracle"]
N_GATE_THRESH = 3


def select(metrics, rule):
    gate_ok = [i for i, m in enumerate(metrics) if m["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return max(range(len(metrics)), key=lambda i: metrics[i]["min_dF"]), True
    clean = [i for i in gate_ok if not metrics[i]["violation"]]
    if not clean:
        return max(gate_ok, key=lambda i: metrics[i]["min_dF"]), True
    if rule == "R0":
        best = max(clean, key=lambda i: metrics[i]["min_dF"])
    elif rule == "R1":
        best = max(clean, key=lambda i: (metrics[i]["n_gate"], metrics[i]["min_dF"]))
    elif rule == "R2":
        best = max(clean, key=lambda i: (metrics[i]["n_gate"], -metrics[i]["FCR"]))
    else:
        raise ValueError(rule)
    return best, False


def main():
    results = {}
    for pair in PAIRS:
        tau_obj = GT_SANITY[pair]["tau_obj_mm"] / 1000.0
        geom = load_pair_geometry(pair)
        pair_out = {}
        for pool in POOLS:
            per_rule = {r: dict(csr=[], sim=[], avoid=[], fcr=[], no_clean=[]) for r in ["R0", "R1", "R2"]}
            for seed_str, entry in ISAAC[pair].get(pool, {}).items():
                sp = ROUND1 / pair / pool / seed_str / "samples.json"
                if not sp.exists():
                    continue
                samples = json.loads(sp.read_text())
                actions = np.array([s["action"] for s in samples], dtype=np.float32)[:, :28]
                m = compute_metrics(actions, geom, tau_obj)
                sim = entry["valid"]
                for rule in ["R0", "R1", "R2"]:
                    idx, no_clean = select(m, rule)
                    csr = bool(m[idx]["avoid"] and sim[idx])
                    per_rule[rule]["csr"].append(csr)
                    per_rule[rule]["sim"].append(bool(sim[idx]))
                    per_rule[rule]["avoid"].append(m[idx]["avoid"])
                    per_rule[rule]["fcr"].append(m[idx]["FCR"])
                    per_rule[rule]["no_clean"].append(no_clean)
            pair_out[pool] = {
                rule: dict(
                    CSR=float(np.mean(v["csr"])) if v["csr"] else float("nan"),
                    SimSuccess=float(np.mean(v["sim"])) if v["sim"] else float("nan"),
                    AvoidRate=float(np.mean(v["avoid"])) if v["avoid"] else float("nan"),
                    FCR=float(np.mean(v["fcr"])) if v["fcr"] else float("nan"),
                    no_clean_rate=float(np.mean(v["no_clean"])) if v["no_clean"] else float("nan"),
                    n_seeds=len(v["csr"]),
                ) for rule, v in per_rule.items()
            }
        results[pair] = pair_out
        print(f"=== {pair} ===", flush=True)
        for pool, rules in pair_out.items():
            for rule, r in rules.items():
                print(f"  {pool:12s} {rule}  CSR={r['CSR']:.3f}  SimSuccess={r['SimSuccess']:.3f}  "
                      f"AvoidRate={r['AvoidRate']:.3f}  FCR={r['FCR']:.3f}  no_clean={r['no_clean_rate']:.3f}",
                      flush=True)

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
