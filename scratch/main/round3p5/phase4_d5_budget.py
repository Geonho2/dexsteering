"""Round 3.5 Phase 4 D5 -- BoN@k budget curve from STORED gen_A pools only
(round2 seeds 0-15, via round3's gt_metrics.json + analytic_scores.json).
No generation. Selection = R3a + T1 (adopted recipe) inside each subsample;
evaluation = GT + tau_obj (frozen).

- k in {2,4,8,16}: per (pair, seed), bootstrap subsamples of size k from the
  16 in-seed particles (>=200 draws; k=16 has a single possible subset, 1
  draw). CSR = mean over draws, then over seeds.
- pseudo BoN@32: pool two distinct seeds (random pairing without
  replacement, >=100 pairings), select among the 32.

The SMC crossing point uses round3's stored pilot SMC(P1, lam=2) @ k=16
(the round3-adopted potential) since this round's lambda sweep is BLOCKED
(see BLOCKED_phase0.md) -- clearly labeled as lam=2, not a new lam*.

Usage: python scratch/main/round3p5/phase4_d5_budget.py   (CPU only)
"""

import json
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
ROUND3 = REPO / "scratch/main/round3"
R35 = REPO / "scratch/main/round3p5"

GT_R2 = json.loads((ROUND3 / "gt_metrics.json").read_text())
SC_R2 = json.loads((ROUND3 / "analytic_scores.json").read_text())
GT_C = json.loads((ROUND3 / "gt_metrics_stage_c.json").read_text())
SC_C = json.loads((ROUND3 / "analytic_scores_stage_c.json").read_text())

OUT = R35 / "bon_budget_curve.json"
PAIRS = ["mug", "wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]
SEEDS16 = [str(s) for s in range(16)]
SEEDS8 = [str(s) for s in range(8)]
KS = [2, 4, 8, 16]
N_DRAWS = 200
N_PAIRINGS = 100
N_GATE_THRESH = 3
RNG = np.random.default_rng(0)


def merged(gt_src, sc_src, pair, method, seeds):
    gt_by_seed = gt_src.get(pair, {}).get(method, {})
    sc_by_seed = sc_src.get(pair, {}).get(method, {})
    out = {}
    for seed in seeds:
        gt_list, sc_list = gt_by_seed.get(seed), sc_by_seed.get(seed)
        if gt_list is None or sc_list is None:
            continue
        sc_by_idx = {d["sample_idx"]: d for d in sc_list}
        ms = []
        for gt in gt_list:
            sc = sc_by_idx.get(gt["sample_idx"])
            if sc is None or gt.get("sim") is None:
                continue
            m = dict(gt)
            m["Q1"] = sc["Q1"]
            ms.append(m)
        if ms:
            out[seed] = ms
    return out


def select_r3a_t1(m, idxs):
    gate_ok = [i for i in idxs if m[i]["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return max(idxs, key=lambda i: m[i]["min_dF_pred"])
    clean = [i for i in gate_ok if m[i]["min_dF_pred"] >= 0.010]
    if not clean:
        return max(gate_ok, key=lambda i: m[i]["min_dF_pred"])
    return max(clean, key=lambda i: m[i]["Q1"])


def csr_of(m, i):
    return float(bool(m[i]["avoid"] and m[i]["sim"]))


def main():
    curve = {}
    for pair in PAIRS:
        pool = merged(GT_R2, SC_R2, pair, "gen_A", SEEDS16)
        pair_curve = {}
        for k in KS:
            per_seed = []
            for seed, m in pool.items():
                n = len(m)
                if k >= n:
                    per_seed.append(csr_of(m, select_r3a_t1(m, list(range(n)))))
                    continue
                draws = []
                for _ in range(N_DRAWS):
                    idxs = RNG.choice(n, size=k, replace=False).tolist()
                    draws.append(csr_of(m, select_r3a_t1(m, idxs)))
                per_seed.append(float(np.mean(draws)))
            pair_curve[f"BoN@{k}"] = float(np.mean(per_seed))
        # pseudo BoN@32: pool two distinct seeds
        seeds = list(pool.keys())
        vals = []
        for _ in range(N_PAIRINGS):
            s1, s2 = RNG.choice(len(seeds), size=2, replace=False)
            m = pool[seeds[s1]] + pool[seeds[s2]]
            vals.append(csr_of(m, select_r3a_t1(m, list(range(len(m))))))
        pair_curve["BoN@32(pseudo)"] = float(np.mean(vals))

        # SMC reference (round3 pilot, lam=2, k=16, seeds 0-7) -- stored data
        smc_pool = merged(GT_C, SC_C, pair, "smc_pred_P1_lam2", SEEDS8)
        smc_vals = [csr_of(m, select_r3a_t1(m, list(range(len(m))))) for m in smc_pool.values()]
        pair_curve["SMC(P1lam2)@16"] = float(np.mean(smc_vals)) if smc_vals else float("nan")
        curve[pair] = pair_curve
        print(f"{pair:16s} " + "  ".join(f"{k}={v:.3f}" for k, v in pair_curve.items()))

    # averages: 5-pair and 4-pair (mug excluded, hard-case)
    def avg(rows, key):
        return float(np.mean([curve[p][key] for p in rows]))
    keys = [f"BoN@{k}" for k in KS] + ["BoN@32(pseudo)", "SMC(P1lam2)@16"]
    curve["_avg_5pair"] = {k: avg(PAIRS, k) for k in keys}
    curve["_avg_4pair_no_mug"] = {k: avg([p for p in PAIRS if p != "mug"], k) for k in keys}
    print("avg(5pair):     " + "  ".join(f"{k}={v:.3f}" for k, v in curve["_avg_5pair"].items()))
    print("avg(4pair,-mug):" + "  ".join(f"{k}={v:.3f}" for k, v in curve["_avg_4pair_no_mug"].items()))

    OUT.write_text(json.dumps(curve, indent=2))
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
