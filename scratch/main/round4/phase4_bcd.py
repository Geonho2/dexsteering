"""Round 4 Phase 4 B/C/D -- analysis materials from stored data (no GPU).

B. miss-rate 2x2 crosstab per potential, UNIFORM event def: a particle is
   "penalty-flagged" if it has >=1 contact tuple with d_F<10mm (is_penalty);
   "violated" = final GT violation. Rows: legacy(round2 smc_pred) /
   P1(round3 smc_pred_P1_lam1,2) / hinge_bi(round3p6). miss rate = P(violated |
   no penalty flag).
C. diversity-steering tradeoff: per potential-family median n_resample,
   median n_unique_ancestors, mean action std, and CSR(R3a+T1).
D. budget curve reused from round3p5 + round3p6 SMC(S*) crossing.

Usage: python scratch/main/round4/phase4_bcd.py
"""
import json
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
ROUND2 = REPO / "scratch/main/round2"
ROUND3 = REPO / "scratch/main/round3"
ROUND3P5 = REPO / "scratch/main/round3p5"
ROUND3P6 = REPO / "scratch/main/round3p6"
R4 = REPO / "scratch/main/round4"

GT_R3 = json.loads((ROUND3 / "gt_metrics.json").read_text())          # gen_A/C + smc_pred (legacy) seeds 0-15
GT_C = json.loads((ROUND3 / "gt_metrics_stage_c.json").read_text())   # P1/P2/P3 pilot
GT_P6 = json.loads((ROUND3P6 / "gt_metrics.json").read_text())        # hinge_bi
SC_R3 = json.loads((ROUND3 / "analytic_scores.json").read_text())
BUDGET = json.loads((ROUND3P5 / "bon_budget_curve.json").read_text())
JUDGE6 = json.loads((ROUND3P6 / "judge_n8.json").read_text())

PAIRS = ["mug", "wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]
N_GATE = 3
T1 = 0.010


def crosstab(gt_src, samples_root, methods):
    """2x2: (penalty flag y/n) x (violated y/n), pooled over pairs/methods/seeds."""
    ct = {"pen0_viol0": 0, "pen0_viol1": 0, "pen1_viol0": 0, "pen1_viol1": 0}
    for pair in PAIRS:
        for method in methods:
            seeds = gt_src.get(pair, {}).get(method, {})
            for seed, gl in seeds.items():
                sp = samples_root / pair / method / str(seed) / "samples.json"
                if not sp.exists():
                    continue
                samples = json.loads(sp.read_text())
                gtmap = {g["sample_idx"]: g for g in gl}
                for i, s in enumerate(samples):
                    g = gtmap.get(i)
                    if g is None:
                        continue
                    npen = sum(1 for e in s.get("penalty_events", []) if e["is_penalty"])
                    pen = npen >= 1
                    viol = bool(g["violation"])
                    ct[f"pen{int(pen)}_viol{int(viol)}"] += 1
    n_pen0 = ct["pen0_viol0"] + ct["pen0_viol1"]
    miss = ct["pen0_viol1"] / n_pen0 if n_pen0 else float("nan")
    return ct, miss, n_pen0


def diversity_row(metas_root, methods):
    nres, nuniq, astd = [], [], []
    for pair in PAIRS:
        for method in methods:
            md = metas_root / pair / method
            if not md.exists():
                continue
            for sd in md.iterdir():
                if not sd.name.isdigit():
                    continue
                mp = sd / "meta.json"
                if mp.exists():
                    m = json.loads(mp.read_text())
                    nres.append(m["n_resample"]); nuniq.append(m["n_unique_ancestors"])
                    acts = np.array([x["action"] for x in json.loads((sd / "samples.json").read_text())])
                    astd.append(float(acts.std(axis=0).mean()))
    return dict(median_n_resample=float(np.median(nres)) if nres else float("nan"),
                median_n_unique_ancestors=float(np.median(nuniq)) if nuniq else float("nan"),
                mean_action_std=float(np.mean(astd)) if astd else float("nan"), n_cells=len(nres))


def sel_csr(gt_src, sc_src, methods, seeds_max):
    """R3a+T1 CSR pooled over the given potential's cells."""
    vals = []
    for pair in PAIRS:
        for method in methods:
            gt = gt_src.get(pair, {}).get(method, {}); sc = sc_src.get(pair, {}).get(method, {})
            for seed in [str(s) for s in range(seeds_max)]:
                gl, sl = gt.get(seed), sc.get(seed)
                if gl is None or sl is None:
                    continue
                sidx = {d["sample_idx"]: d for d in sl}
                m = []
                for g in gl:
                    s = sidx.get(g["sample_idx"])
                    if s is None or g.get("sim") is None:
                        continue
                    mm = dict(g); mm["Q1"] = s["Q1"]; m.append(mm)
                if not m:
                    continue
                gate = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE]
                if not gate:
                    i = max(range(len(m)), key=lambda i: m[i]["min_dF_pred"])
                else:
                    clean = [i for i in gate if m[i]["min_dF_pred"] >= T1]
                    i = max(clean or gate, key=lambda i: m[i]["Q1"])
                vals.append(float(m[i]["avoid"] and m[i]["sim"]))
    return float(np.mean(vals)) if vals else float("nan")


def main():
    out = {}
    # B: crosstabs
    b = {}
    ct_l, miss_l, n_l = crosstab(GT_R3, ROUND2, ["smc_pred"])
    ct_p1, miss_p1, n_p1 = crosstab(GT_C, ROUND3, ["smc_pred_P1_lam1", "smc_pred_P1_lam2"])
    hb_methods = sorted({m for p in GT_P6 for m in GT_P6[p]})
    ct_hb, miss_hb, n_hb = crosstab(GT_P6, ROUND3P6, hb_methods)
    b["legacy"] = dict(crosstab=ct_l, miss_rate=miss_l, n_penalty_free=n_l)
    b["P1_hinge"] = dict(crosstab=ct_p1, miss_rate=miss_p1, n_penalty_free=n_p1)
    b["hinge_bi"] = dict(crosstab=ct_hb, miss_rate=miss_hb, n_penalty_free=n_hb)
    out["B_miss_rate_crosstab"] = b

    # C: diversity-steering tradeoff
    c = {}
    c["P1_hinge (lam1,2)"] = diversity_row(ROUND3, ["smc_pred_P1_lam1", "smc_pred_P1_lam2"])
    c["P1_hinge (lam1,2)"]["CSR_R3a_T1"] = sel_csr(GT_C, SC_R3 if False else json.loads((ROUND3/"analytic_scores_stage_c.json").read_text()), ["smc_pred_P1_lam1", "smc_pred_P1_lam2"], 8)
    c["hinge_bi"] = diversity_row(ROUND3P6, hb_methods)
    SC_P6 = json.loads((ROUND3P6 / "analytic_scores.json").read_text())
    c["hinge_bi"]["CSR_R3a_T1"] = sel_csr(GT_P6, SC_P6, hb_methods, 8)
    out["C_diversity_steering"] = c

    # D: budget curve
    out["D_budget_curve"] = dict(
        bon_at_k_4pair=BUDGET["_avg_4pair_no_mug"],
        smc_star_csr_4pair=JUDGE6["D2"] and JUDGE6["candidates"].get(JUDGE6["D2"]["S_star"], {}).get("csr_avg_4pair"),
        smc_star=JUDGE6["D2"]["S_star"],
        crossing_note="SMC(S*)@16 ~ BoN@2 (round3p6 D5); BoN saturates by k=8 (0.475->0.469->0.455)",
    )

    (R4 / "analysis_bcd.json").write_text(json.dumps(out, indent=2))
    print("=== B: miss-rate crosstab (uniform d_F>10mm event) ===")
    for k, v in b.items():
        print(f"  {k}: miss_rate={v['miss_rate']:.3f} (n_penalty_free={v['n_penalty_free']})  crosstab={v['crosstab']}")
    print("=== C: diversity-steering tradeoff ===")
    for k, v in c.items():
        print(f"  {k}: med_nres={v['median_n_resample']:.0f} med_nuniq={v['median_n_unique_ancestors']:.0f} "
              f"astd={v['mean_action_std']:.3f} CSR={v['CSR_R3a_T1']:.3f}")
    print("=== D: budget ===")
    print(f"  {out['D_budget_curve']['crossing_note']}")
    print(f"saved -> {R4/'analysis_bcd.json'}")


if __name__ == "__main__":
    main()
