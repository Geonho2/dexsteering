"""Round 3.5 Phase 1 -- post-hoc cross grid: selection rule x selection
threshold, to test the order-dependence of round3's adoption (Stage A picked
R3a under the leaky tau_obj threshold BEFORE Stage B swapped to T1).

Grid: rules {R0, R3a, R3b, R3c} x thresholds {tau_obj, T1, T2} = 12 cells.
Selection always uses pred-mask distance (min_dF_pred) -- the deployable
GT-free geometry -- with the column's threshold defining `violation` at
selection time. Evaluation is always GT mask + tau_obj (frozen).
Data: round3's gt_metrics.json + analytic_scores.json (round2 pools,
5 pairs x 5 pools x 16 seeds). No generation.

Verdict (pre-registered): in the T1 column, is R3a still the best rule (or
tied-best while being simplest)? If yes -> crosscheck_summary.md concludes
"no order dependence". If flipped -> CROSSCHECK_FLIP.md with numbers; later
phases still proceed with R3a+T1 (adoption changes need user approval).

Usage: python scratch/main/round3p5/phase1_crosscheck.py   (CPU only)
"""

import json
import time
from pathlib import Path

import numpy as np

REPO = Path("/workspace/dexter")
ROUND3 = REPO / "scratch/main/round3"
R35 = REPO / "scratch/main/round3p5"

GT_METRICS = json.loads((ROUND3 / "gt_metrics.json").read_text())
SCORES = json.loads((ROUND3 / "analytic_scores.json").read_text())
THRESH = json.loads((ROUND3 / "pred_masks_and_thresholds.json").read_text())

OUT_JSON = R35 / "crosscheck_grid.json"
OUT_MD = R35 / "crosscheck_summary.md"
FLIP_MD = R35 / "CROSSCHECK_FLIP.md"

POOLS = ["gen_A", "gen_C", "smc_pred", "smc_oracle", "smcC_pred"]
PAIRS = ["mug", "wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]
RULES = ["R0", "R3a", "R3b", "R3c"]
THRESHOLDS = ["tau_obj", "T1", "T2"]
N_GATE_THRESH = 3
PEN_THRESH = 0.005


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


def viol(m_i, pair, thr, tau_obj_m):
    d = m_i["min_dF_pred"]
    if thr == "tau_obj":
        return d < tau_obj_m
    if thr == "T1":
        return d < 0.010
    if thr == "T2":
        t2 = THRESH[pair]["tau_free_T2_pred"]
        return d < (t2 if not np.isnan(t2) else tau_obj_m)
    raise ValueError(thr)


def select(m, rule, pair, thr, tau_obj_m):
    gate_ok = [i for i, x in enumerate(m) if x["n_gate"] >= N_GATE_THRESH]
    if not gate_ok:
        return max(range(len(m)), key=lambda i: m[i]["min_dF_pred"])
    clean = [i for i in gate_ok if not viol(m[i], pair, thr, tau_obj_m)]
    if not clean:
        return max(gate_ok, key=lambda i: m[i]["min_dF_pred"])
    if rule == "R0":
        return max(clean, key=lambda i: m[i]["min_dF_pred"])
    if rule == "R3a":
        return max(clean, key=lambda i: m[i]["Q1"])
    if rule == "R3b":
        pen_ok = [i for i in clean if m[i]["pen"] < PEN_THRESH]
        return max(pen_ok or clean, key=lambda i: m[i]["Q1"])
    if rule == "R3c":
        return max(clean, key=lambda i: (m[i]["Q1"], m[i]["min_dF_pred"]))
    raise ValueError(rule)


def main():
    # tau_obj values (meters) from round1 GT sanity
    gt_sanity = json.loads((REPO / "scratch/main/phase1_2_gt_sanity.json").read_text())
    tau_obj_m = {p: gt_sanity[p]["tau_obj_mm"] / 1000.0 for p in PAIRS}

    # per (pair, pool): oracle_upper (threshold/rule independent) + per-grid-cell CSR
    grid = {}          # grid[thr][rule] = list of (pair, pool, csr)
    oracle = {}        # oracle[(pair, pool)] = oracle_upper
    for thr in THRESHOLDS:
        grid[thr] = {rule: [] for rule in RULES}

    for pair in PAIRS:
        for pool in POOLS:
            pbs = merged_pool(pair, pool)
            if not pbs:
                continue
            oracle[(pair, pool)] = float(np.mean([
                max(bool(x["avoid"] and x["sim"]) for x in m) for m in pbs.values()
            ]))
            for thr in THRESHOLDS:
                for rule in RULES:
                    vals = []
                    for seed, m in pbs.items():
                        idx = select(m, rule, pair, thr, tau_obj_m[pair])
                        vals.append(bool(m[idx]["avoid"] and m[idx]["sim"]))
                    grid[thr][rule].append((pair, pool, float(np.mean(vals))))

    # summaries: per grid cell -> avg CSR and avg gap-recovery vs same-column R0
    summary = {}
    for thr in THRESHOLDS:
        r0_by_cell = {(p, pl): c for p, pl, c in grid[thr]["R0"]}
        summary[thr] = {}
        for rule in RULES:
            csrs = [c for _, _, c in grid[thr][rule]]
            recs = []
            for p, pl, c in grid[thr][rule]:
                r0 = r0_by_cell[(p, pl)]
                gap = oracle[(p, pl)] - r0
                if gap > 1e-9:
                    recs.append((c - r0) / gap)
            summary[thr][rule] = dict(
                avg_CSR=float(np.mean(csrs)),
                avg_gap_recovery_vs_R0=float(np.mean(recs)) if recs else float("nan"),
                n_cells=len(csrs),
            )

    # verdict: is R3a best (or tied-best) in the T1 column, by avg CSR?
    t1 = summary["T1"]
    best_csr = max(v["avg_CSR"] for v in t1.values())
    best_rules = [r for r, v in t1.items() if abs(v["avg_CSR"] - best_csr) < 1e-9]
    r3a_best = "R3a" in best_rules

    out = dict(grid={thr: {rule: [dict(pair=p, pool=pl, CSR=c) for p, pl, c in cells]
                            for rule, cells in rules.items()} for thr, rules in grid.items()},
               oracle_upper={f"{p}/{pl}": v for (p, pl), v in oracle.items()},
               summary=summary, T1_best_rules=best_rules, r3a_holds_under_T1=r3a_best)
    OUT_JSON.write_text(json.dumps(out, indent=2))

    lines = ["# Round 3.5 Phase 1 -- rule x threshold cross grid\n",
             f"_generated {time.strftime('%Y-%m-%d %H:%M:%S')}_\n",
             "Selection: pred-mask distance + column threshold. Evaluation: GT + tau_obj (frozen).",
             "Data: round2 pools (5 pairs x 5 pools x 16 seeds), post-hoc only.\n",
             "| threshold | rule | avg CSR (25 cells) | avg gap-recovery vs R0 |",
             "|---|---|---|---|"]
    for thr in THRESHOLDS:
        for rule in RULES:
            s = summary[thr][rule]
            lines.append(f"| {thr} | {rule} | {s['avg_CSR']:.3f} | {s['avg_gap_recovery_vs_R0']:.3f} |")
    lines.append("")
    if r3a_best:
        lines.append(f"**결론: 순서 의존성 없음.** T1 열에서도 R3a가 평균 CSR 최고"
                     f"({t1['R3a']['avg_CSR']:.3f}, 동률 규칙: {best_rules}). "
                     "round3의 [R3a 채택 -> T1 채택] 순서가 결론을 왜곡하지 않았다.")
    else:
        lines.append(f"**플립 발생**: T1 열 최고 규칙 = {best_rules} "
                     f"(R3a={t1['R3a']['avg_CSR']:.3f} vs 최고={best_csr:.3f}). "
                     "상세는 CROSSCHECK_FLIP.md. 이후 Phase는 지시대로 R3a+T1 유지.")
        flip_lines = ["# CROSSCHECK FLIP -- T1 하에서 R3a가 최고가 아님\n",
                      f"T1 열 요약: " + ", ".join(f"{r}={t1[r]['avg_CSR']:.3f}" for r in RULES),
                      f"\n최고 규칙: {best_rules} (avg CSR {best_csr:.3f})",
                      f"R3a: {t1['R3a']['avg_CSR']:.3f} (차이 {best_csr - t1['R3a']['avg_CSR']:+.3f})",
                      "\n채택 갱신은 사용자 승인 사안 -- 이후 Phase는 R3a+T1로 계속 진행했고,",
                      "Phase 4 집계에 이 플립 경고가 병기된다.",
                      "\n셀 단위 수치는 crosscheck_grid.json 참조."]
        FLIP_MD.write_text("\n".join(flip_lines) + "\n")
    OUT_MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved -> {OUT_JSON}, {OUT_MD}" + ("" if r3a_best else f", {FLIP_MD}"))


if __name__ == "__main__":
    main()
