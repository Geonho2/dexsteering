"""Round 3.6 Phase 5 -- pre-registered judgments D1-D5 (D6 handled by the
orchestrator conditionally re-running this at --stage n16).

Baseline: BoN-A(R3a+T1, k=16, seeds 0-7) from round3's gen_A pool (recomputed
here with the identical R3a+T1 selection for an apples-to-apples N-match).
mug = separate row (hard-case); averages reported 4-pair and 5-pair. N=8
per-cell SE ~0.16 noted.

D1 activation: per candidate, actual median n_resample, frac cells with any
ESS<k/2, and replay-vs-actual first-trigger agreement (from replay_gate.json
predictions where the proposal cell exists).
D2 competitiveness: among ACTIVATING candidates (median n_resample>=1) NOT
excluded by D3, the single global setting S* with best 4-pair CSR:
  vs BoN-A: >=+0.05 "SMC advantage" / >=-0.05 "non-inferior" / else "reframe".
D3 diversity: candidates with median n_unique_ancestors<=4 excluded from D2
(point-mass degeneration); final-particle action std reported.
D4 miss rate: F-penalty-event (d_F>10mm 0 times) AND final violation, per
candidate; vs round2 legacy 0.441 and round3 P1lam2 0.360.
D5 budget: SMC(S*)@k crossing on round3p5's BoN@k curve.

Usage: python scratch/main/round3p6/phase5_judge.py --stage n8   (seeds 0-7)
       python scratch/main/round3p6/phase5_judge.py --stage n16  (seeds 0-15, winner only)
Prints a machine-readable line "D6_DECISION winner=<key|NONE> reason=<...>".
"""

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
ROUND3 = REPO / "scratch/main/round3"
ROUND3P5 = REPO / "scratch/main/round3p5"
R36 = REPO / "scratch/main/round3p6"

GT_R3 = json.loads((ROUND3 / "gt_metrics.json").read_text())
SC_R3 = json.loads((ROUND3 / "analytic_scores.json").read_text())
GT_C = json.loads((R36 / "gt_metrics.json").read_text()) if (R36 / "gt_metrics.json").exists() else {}
SC_C = json.loads((R36 / "analytic_scores.json").read_text()) if (R36 / "analytic_scores.json").exists() else {}
REPLAY = json.loads((R36 / "replay_gate.json").read_text())
BUDGET = json.loads((ROUND3P5 / "bon_budget_curve.json").read_text()) if (ROUND3P5 / "bon_budget_curve.json").exists() else {}

PAIRS = ["mug", "wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]
PAIRS_4 = ["wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]
N_GATE_THRESH = 3
EPS = 0.010


def merged(gt_src, sc_src, pair, method, seeds):
    gt_by = gt_src.get(pair, {}).get(method, {})
    sc_by = sc_src.get(pair, {}).get(method, {})
    out = {}
    for seed in seeds:
        gl, sl = gt_by.get(seed), sc_by.get(seed)
        if gl is None or sl is None:
            continue
        sidx = {d["sample_idx"]: d for d in sl}
        ms = []
        for gt in gl:
            sc = sidx.get(gt["sample_idx"])
            if sc is None or gt.get("sim") is None:
                continue
            m = dict(gt); m["Q1"] = sc["Q1"]; ms.append(m)
        if ms:
            out[seed] = ms
    return out


def select_r3a_t1(m):
    gate = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE_THRESH]
    if not gate:
        return max(range(len(m)), key=lambda i: m[i]["min_dF_pred"]), True
    clean = [i for i in gate if m[i]["min_dF_pred"] >= EPS]
    if not clean:
        return max(gate, key=lambda i: m[i]["min_dF_pred"]), True
    return max(clean, key=lambda i: m[i]["Q1"]), False


def csr_pool(pool):
    vals = [bool(m[select_r3a_t1(m)[0]]["avoid"] and m[select_r3a_t1(m)[0]]["sim"]) for m in pool.values()]
    return float(np.mean(vals)) if vals else float("nan"), len(vals)


def action_std(pair, method, seed):
    sp = R36 / pair / method / str(seed) / "samples.json"
    if not sp.exists():
        return float("nan")
    acts = np.array([s["action"] for s in json.loads(sp.read_text())], dtype=np.float64)
    return float(acts.std(axis=0).mean())


def miss_rate(methods, seeds):
    nz, nzv = 0, 0
    for pair in PAIRS:
        for method in methods:
            for seed in seeds:
                sp = R36 / pair / method / str(seed) / "samples.json"
                gt = GT_C.get(pair, {}).get(method, {}).get(str(seed))
                if not sp.exists() or gt is None:
                    continue
                samples = json.loads(sp.read_text())
                gtmap = {g["sample_idx"]: g for g in gt}
                for i, s in enumerate(samples):
                    g = gtmap.get(i)
                    if g is None or g.get("sim") is None:
                        continue
                    npen = sum(1 for e in s.get("penalty_events", []) if e["is_penalty"])
                    if npen == 0:
                        nz += 1
                        if g["violation"]:
                            nzv += 1
    return (nzv / nz if nz else float("nan")), nz, nzv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="n8")
    args = ap.parse_args()
    seeds = [str(s) for s in (range(8) if args.stage == "n8" else range(16))]

    candidates = sorted({m for pair in GT_C for m in GT_C[pair] if m.startswith("smc_pred_hingebi")})
    out = {"stage": args.stage, "seeds": seeds, "candidates": {}}

    # baseline BoN-A(R3a+T1) on round3 gen_A pool, matched N
    bon_a = {}
    for pair in PAIRS:
        pool = merged(GT_R3, SC_R3, pair, "gen_A", seeds)
        bon_a[pair], _ = csr_pool(pool)
    bon_a_avg4 = float(np.mean([bon_a[p] for p in PAIRS_4]))
    bon_a_avg5 = float(np.mean([bon_a[p] for p in PAIRS]))
    out["baseline_BoN_A"] = dict(per_pair=bon_a, avg_4pair=bon_a_avg4, avg_5pair=bon_a_avg5)

    for method in candidates:
        key = method.replace("smc_pred_hingebi_", "")
        per_pair_csr, nres_all, nuniq_all, astd_all = {}, [], [], []
        for pair in PAIRS:
            pool = merged(GT_C, SC_C, pair, method, seeds)
            per_pair_csr[pair], _ = csr_pool(pool)
            for seed in seeds:
                mp = R36 / pair / method / str(seed) / "meta.json"
                if mp.exists():
                    meta = json.loads(mp.read_text())
                    nres_all.append(meta["n_resample"])
                    nuniq_all.append(meta["n_unique_ancestors"])
                    astd_all.append(action_std(pair, method, seed))
        avg4 = float(np.nanmean([per_pair_csr[p] for p in PAIRS_4]))
        avg5 = float(np.nanmean([per_pair_csr[p] for p in PAIRS]))
        med_nres = float(np.median(nres_all)) if nres_all else float("nan")
        med_nuniq = float(np.median(nuniq_all)) if nuniq_all else float("nan")
        mr, nz, nzv = miss_rate([method], seeds)
        out["candidates"][key] = dict(
            per_pair_csr=per_pair_csr, csr_avg_4pair=avg4, csr_avg_5pair=avg5,
            median_n_resample=med_nres, frac_activating=float(np.mean([n >= 1 for n in nres_all])) if nres_all else 0.0,
            median_n_unique_ancestors=med_nuniq, mean_action_std=float(np.nanmean(astd_all)) if astd_all else float("nan"),
            miss_rate=mr, miss_rate_n=nz,
            delta_vs_BoN_A_4pair=avg4 - bon_a_avg4,
            d3_excluded=bool(med_nuniq <= 4),
        )

    # D2: pick S* among activating & non-degenerate
    elig = {k: v for k, v in out["candidates"].items()
            if v["median_n_resample"] >= 1 and not v["d3_excluded"]}
    if elig:
        star = max(elig, key=lambda k: elig[k]["csr_avg_4pair"])
        delta = out["candidates"][star]["delta_vs_BoN_A_4pair"]
        verdict = ("SMC advantage" if delta >= 0.05 else "non-inferior" if delta >= -0.05 else "reframe")
    else:
        star, verdict = None, "reframe (all candidates degenerate or non-activating)"
    out["D2"] = dict(S_star=star, verdict=verdict,
                     note="all activating candidates excluded by D3 (median n_unique_ancestors<=4)"
                     if not elig and out["candidates"] else "")

    # D5 budget crossing (use round3p5 4-pair curve)
    if star and BUDGET:
        curve = BUDGET.get("_avg_4pair_no_mug", {})
        smc_csr = out["candidates"][star]["csr_avg_4pair"]
        ks = [("BoN@2", 2), ("BoN@4", 4), ("BoN@8", 8), ("BoN@16", 16), ("BoN@32(pseudo)", 32)]
        cross = None
        for i, (name, k) in enumerate(ks):
            if curve.get(name, -1) >= smc_csr:
                cross = k
                break
        out["D5"] = dict(smc_star_csr_4pair=smc_csr, budget_curve_4pair={n: curve.get(n) for n, _ in ks},
                         crossing_k=cross, note="smallest BoN@k whose CSR >= SMC(S*)@16")

    out_path = R36 / f"judge_{args.stage}.json"
    out_path.write_text(json.dumps(out, indent=2))

    print(f"=== Phase 5 judge ({args.stage}) ===")
    print(f"baseline BoN-A(R3a+T1) 4pair={bon_a_avg4:.3f} 5pair={bon_a_avg5:.3f}")
    for key, v in out["candidates"].items():
        print(f"  {key}: CSR 4pair={v['csr_avg_4pair']:.3f} (dBoN={v['delta_vs_BoN_A_4pair']:+.3f})  "
              f"med_nres={v['median_n_resample']:.0f} med_nuniq={v['median_n_unique_ancestors']:.0f} "
              f"d3_excl={v['d3_excluded']} miss={v['miss_rate']:.3f} astd={v['mean_action_std']:.3f}")
    print(f"D2: S*={out['D2']['S_star']} verdict={out['D2']['verdict']}")
    # machine-readable decision for the orchestrator (D6 runs only if non-inferior or better AND stage n8)
    if args.stage == "n8" and out["D2"]["verdict"] in ("SMC advantage", "non-inferior") and star:
        print(f"D6_DECISION winner={star} reason={out['D2']['verdict']}")
    else:
        print(f"D6_DECISION winner=NONE reason={out['D2']['verdict']}")
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
