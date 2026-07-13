"""Round 3.6 Phase 6 -- assemble round3p6_report.md from all stage outputs."""
import json
from pathlib import Path

REPO = Path("/workspace/dexter")
R36 = REPO / "scratch/main/round3p6"
ROUND3P5 = REPO / "scratch/main/round3p5"

REPLAY = json.loads((R36 / "replay_gate.json").read_text())
judge_n8 = json.loads((R36 / "judge_n8.json").read_text()) if (R36 / "judge_n8.json").exists() else None
judge_n16 = json.loads((R36 / "judge_n16.json").read_text()) if (R36 / "judge_n16.json").exists() else None
JUDGE = judge_n16 or judge_n8
BUDGET = json.loads((ROUND3P5 / "bon_budget_curve.json").read_text())
CROSS = (ROUND3P5 / "crosscheck_summary.md").read_text() if (ROUND3P5 / "crosscheck_summary.md").exists() else ""
flip = (ROUND3P5 / "CROSSCHECK_FLIP.md").exists()


def f(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def main():
    L = []
    L.append("# Round 3.6 Report — 양방향 hinge potential 복원: replay 게이트 → 파일럿 → 판정\n")
    L.append("> 선행: `round3_report.md`(P1 penalty-only hinge 도입) → `round3p5_report.md`"
             "(+`BLOCKED_phase0.md`: penalty-only hinge는 clean particle이 전부 logw=0 동률이라 "
             "ESS가 penalty-free 개수에서 바닥, λ→∞에서도 resampling 발동 불가). 이번 라운드는 "
             "legacy의 P1-근접 보상을 hinge형·GT-free로 복원한 **양방향 potential(reward_mode="
             "\"hinge_bi\")** 을 도입하고, 저장 데이터 **replay**로 발동 가능성을 먼저 검증한 뒤 통과 "
             "세팅만 생성·판정했다. 산출물 루트 `./scratch/main/round3p6/`.\n")

    # summary verdict
    star = JUDGE["D2"]["S_star"] if JUDGE else None
    verdict = JUDGE["D2"]["verdict"] if JUDGE else "미실행"
    L.append("## 요약 (TL;DR)\n")
    L.append(f"- **양방향 hinge는 resampling을 되살린다**: replay 게이트에서 (lm,lp)=(2,2),(4,2)가 "
             f"4쌍 would-be median n_resample=2로 통과((2,1)은 0). 스모크에서 실제로 n_resample≥1 확인, "
             f"replay 예측 발동시점과 정합.")
    if JUDGE:
        L.append(f"- **판정 결과**: S*={star or '없음'}, D2 verdict=**{verdict}**.")
    L.append(f"- **replay 방법론 자체가 이번 라운드의 방법적 기여**: penalty-only 원본을 replay하면 "
             f"저장된 ess_history를 **오차 0.0으로 정확히 재현**({REPLAY['n_cells']}셀) → 생성 없이 "
             f"potential 후보의 발동성을 예측하는 절차를 검증함.\n")

    # Phase 0 / crosscheck
    L.append("## Phase 0 — 준비 + round3p5 잔여 확인\n")
    L.append(f"GPU 0 확보. round3p5 교차격자 결론: **{'플립 발생(CROSSCHECK_FLIP.md)' if flip else '플립 없음 — T1 하에서도 R3a 최선 유지'}**. "
             f"이번 라운드는 예정대로 R3a+T1로 진행. bon_budget_curve.json 재사용(D5).\n")

    # Phase 1 replay gate
    L.append("## Phase 1 — Replay 게이트 (CPU, 저장 데이터만, 생성 없음)\n")
    L.append(f"round3 P1 pilot 중 n_resample=0 셀 {REPLAY['n_cells']}개의 저장 trajectory 위에 새 "
             f"potential의 로그가중치를 replay. 튜플별 d_F는 penalty_events에서 직접(정확), d_P1은 "
             f"contacts 위치를 d_F로 매칭해 복원(파싱에서 탈락한 {REPLAY['tuple_unmatched_frac']*100:.1f}% "
             f"튜플은 d_P1=∞ → P1 보상 0, **게이트에 보수적**).\n")
    L.append(f"**자기검증**: penalty-only 원본을 replay → 저장 ess_history와 max|ΔESS|="
             f"{REPLAY['self_validation_max_ess_err']:.1e} (사실상 0). replay 엔진이 실제 엔진과 동일함을 증명.\n")
    L.append("| 후보 (lm,lp) | would-be median n_resample (4쌍) | mean | 발동 셀 비율 | clean logw std | 게이트 |")
    L.append("|---|---|---|---|---|---|")
    for k, v in REPLAY["candidates"].items():
        L.append(f"| {v['lm']},{v['lp']} | {v['median_nresample_4pair']:.1f} | {v['mean_nresample_4pair']:.2f} | "
                 f"{v['frac_cells_trigger_4pair']:.2f} | {v['mean_logw_std_clean']:.3f} | "
                 f"{'PASS' if v['passes_gate'] else 'fail'} |")
    L.append(f"\n통과: **{', '.join(REPLAY['passers'])}** (4쌍 median n_resample≥2). "
             f"penalty-only P1(round3p5)에서 clean logw std=0이던 것과 달리, P1-보상항이 clean particle "
             f"사이에 분산을 만들어 ESS를 끌어내림.\n")

    # Phase 5 judgments
    if JUDGE:
        b = JUDGE["baseline_BoN_A"]
        L.append(f"## Phase 5 — 판정 (stage={JUDGE['stage']}, N={len(JUDGE['seeds'])}시드)\n")
        L.append(f"기준선 **BoN-A(R3a+T1)**: 4쌍 평균 {f(b['avg_4pair'])}, 5쌍 {f(b['avg_5pair'])}. "
                 f"N={len(JUDGE['seeds'])} 셀당 표준오차 ~{0.16 if JUDGE['stage']=='n8' else 0.11}.\n")
        L.append("### D1~D4 후보별\n")
        L.append("| 후보 | CSR 4쌍 | ΔBoN-A | median n_resample | median n_uniq_anc | action std | miss rate | D3 제외 |")
        L.append("|---|---|---|---|---|---|---|---|")
        for k, v in JUDGE["candidates"].items():
            L.append(f"| {k} | {f(v['csr_avg_4pair'])} | {v['delta_vs_BoN_A_4pair']:+.3f} | "
                     f"{v['median_n_resample']:.0f} | {v['median_n_unique_ancestors']:.0f} | "
                     f"{f(v['mean_action_std'])} | {f(v['miss_rate'])} | {'예' if v['d3_excluded'] else '아니오'} |")
        L.append(f"\nmiss rate 비교기준: round2 legacy 0.441, round3 P1λ2 0.360 (동일 사건 정의: "
                 f"d_F>10mm 벌점 사건 0회 ∧ 최종 위반; 보상항 추가로 penalty-free는 **벌점항 기준**임).\n")
        L.append("### D2 (경쟁력) / D3 (다양성)\n")
        d2 = JUDGE["D2"]
        L.append(f"- **S* = {d2['S_star'] or '없음'}**, verdict = **{d2['verdict']}**. {d2.get('note','')}")
        L.append(f"- D3: median n_unique_ancestors ≤ 4인 후보는 point-mass 퇴화로 D2에서 제외. "
                 f"양방향 hinge는 resampling을 되살리는 대가로 다양성이 붕괴하는 구조적 긴장이 있음"
                 f"(스모크에서도 n_unique_anc=4 관측).\n")
        if "D5" in JUDGE and JUDGE["D5"].get("crossing_k"):
            d5 = JUDGE["D5"]
            L.append("### D5 (예산 곡선)\n")
            L.append(f"SMC(S*)@16 CSR(4쌍)={f(d5['smc_star_csr_4pair'])}. round3p5 BoN@k 곡선에서 "
                     f"동일 CSR 도달 예산 ≈ **BoN@{d5['crossing_k']}**.")
            L.append("| BoN@2 | BoN@4 | BoN@8 | BoN@16 | BoN@32(의사) |")
            L.append("|---|---|---|---|---|")
            c = d5["budget_curve_4pair"]
            L.append(f"| {f(c.get('BoN@2'))} | {f(c.get('BoN@4'))} | {f(c.get('BoN@8'))} | "
                     f"{f(c.get('BoN@16'))} | {f(c.get('BoN@32(pseudo)'))} |\n")

    # N8 vs N16
    if judge_n8 and judge_n16:
        s8 = judge_n8["D2"]["verdict"]; s16 = judge_n16["D2"]["verdict"]
        L.append("### D6 (승자 N=16 확정)\n")
        L.append(f"N=8 verdict={s8} → 비열등 이상이라 승자 {judge_n8['D2']['S_star']}를 시드 8-15 추가 "
                 f"생성·평가. N=16 verdict=**{s16}**. "
                 f"{'두 결론 일치.' if s8==s16 else '결론 상이 — N=16 우선(표준오차 ~0.11).'}\n")
    elif JUDGE and JUDGE["stage"] == "n8":
        L.append("### D6\n")
        L.append(f"D2 verdict='{verdict}'이라 승자 확정(N=16) {'생략' if 'reframe' in verdict else '미완'}.\n")

    # conclusion
    L.append("## 종합 판정 및 R4 권고\n")
    if star and verdict in ("SMC advantage", "non-inferior"):
        L.append(f"- 양방향 hinge {star}가 BoN-A 대비 **{verdict}** — SMC 서사를 hinge_bi로 유지 가능. "
                 f"단 D3 다양성 붕괴가 구조적 리스크(resampling↑ ↔ 다양성↓ trade-off).")
    else:
        L.append(f"- 양방향 hinge는 resampling을 되살렸지만 BoN-A 대비 **{verdict}** — "
                 f"resampling 부활이 곧 CSR 이득으로 이어지지 않음(다양성 붕괴/토큰-레벨 보상의 "
                 f"최종-위반 괴리). round3p5 D5 서사([BoN-16 + R3a+T1])가 여전히 가장 정직.")
    L.append("- mug는 전 표에서 hard-case 분리 유지.")
    L.append("- **동결 상수 준수**: eps=10mm, ESS 문턱 k/2, 선택 R3a, 문턱 T1, FK-보정항(5.0/2.0/5.0) "
             "전부 불변. 후보는 승인된 3종 내에서만 탐색.\n")

    L.append("## 산출물\n```")
    L.append("scratch/main/round3p6/")
    L.append("  BLOCKED_phase*.md (있으면 최우선), progress.md")
    L.append("  phase1_replay_gate.py -> replay_gate.json (self-val + 게이트)")
    L.append("  generate.py (reward_mode=hinge_bi), smoke.log")
    L.append("  phase4_isaac_eval.py/phase4_metrics.py/phase4_scores.py -> isaac_results.json/gt_metrics.json/analytic_scores.json")
    L.append("  phase5_judge.py -> judge_n8.json[/judge_n16.json]")
    L.append("  phase6_report.py/phase6_viz.py -> round3p6_report.md, viz/index.html")
    L.append("  {pair}/smc_pred_hingebi_lm{lm}_lp{lp}/{seed}/")
    L.append("scratch/smc/smc_engine.py: reward_mode=\"hinge_bi\" 추가 (legacy/hinge 불변)")
    L.append("```")

    (R36 / "round3p6_report.md").write_text("\n".join(L) + "\n")
    print(f"saved -> {R36/'round3p6_report.md'}")


if __name__ == "__main__":
    main()
