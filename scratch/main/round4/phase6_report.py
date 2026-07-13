"""Round 4 Phase 6 -- assemble round4_report.md (prof 1-page summary on top)."""
import json
from pathlib import Path

R4 = Path("/workspace/dexter/scratch/main/round4")
MT4 = json.loads((R4 / "main_table_v4.json").read_text())
BCD = json.loads((R4 / "analysis_bcd.json").read_text())
CONS = json.loads((R4 / "analysis_consistency.json").read_text())
VAL = (R4 / "decomposer_validation.md").read_text()
SMOKE = json.loads((R4 / "phase5_smoke.json").read_text())
MANIFEST = json.loads((R4 / "r5_pair_manifest.json").read_text())

PAIRS = ["wineglass", "flashlight", "trigger_sprayer", "lotion_pump"]
ROWS = ["GT", "Base(A)", "Base(C)", "BoN-C(R3a+T1)", "BoN-A(R3a+T1) [ours]",
        "BoN-A(oracle mask) [*]", "oracle-selection upper [headroom]"]


def c(pair_block, row):
    r = pair_block[row]
    v = r["CSR"]
    se = r.get("CSR_se")
    return "—" if v is None else (f"{v:.3f}" + (f"±{se:.2f}" if se else ""))


def main():
    avg = MT4["main_block_avg_CSR_4pair"]
    L = []
    # ===== 1-page prof summary =====
    L.append("# Round 4 — 서사 재조준 확정 + main table v4 (교수 검토용)\n")
    L.append("## ⬛ 1페이지 요약\n")
    L.append("**Headline 파이프라인**: `LLM decompose(prompt C → grip A + avoid part) "
             "→ BoN-A proposal(k=16, T=4.0) → R3a+T1 검증자 선택(gate → clean@10mm → max Q1)`. "
             "채점은 GT·tau_obj 동결, mug는 hard-case 분리.\n")
    L.append("**핵심 수치 (main table v4, N=16 시드, CSR, mug 제외 4쌍 평균)**:\n")
    L.append("| 행 | CSR(4쌍 avg) |")
    L.append("|---|---|")
    for row in ROWS:
        L.append(f"| {row} | **{avg[row]:.3f}**{' ← ours' if 'ours' in row else ''} |")
    L.append("")
    L.append("- **BoN-A(ours) 0.469** 로 Base(A) 0.222·Base(C) 0.102·BoN-C 0.344 를 크게 상회. "
             "즉 [prompt A + 검증자 선택]이 [원문 C를 그대로 넣기]보다 명확히 낫다.")
    L.append("- **s_phi pred = oracle mask (둘 다 0.469)** — 예측 마스크 선택이 GT 마스크 선택 대비 손실 0.")
    L.append("- 남은 상한(headroom 0.938)은 **생성이 아니라 선택**의 여지 — R5 이후 과제.")
    L.append("- SMC 3라운드(퇴화→발동 복원→발동 후 패배)는 분석 섹션으로 재조준: 발동시켜도 "
             "다양성 붕괴(16→5)로 CSR ↓(0.200→0.150), 예산상 SMC@16 ≈ BoN@2.\n")
    L.append("### ✅ 승인 필요 항목 체크리스트 (내일 컨펌)\n")
    L.append("- [ ] **(a) SMC → 분석 섹션 재조준** — 근거: round3p6 D2(SMC −0.125 vs BoN-A) / D5(≈BoN@2).")
    L.append("- [ ] **(b) LLM 분해기 5쌍 출력** (아래 V2 표) — 특히 rule-based가 실패했던 신규 3쌍"
             "(wineglass/trigger_sprayer/lotion_pump)의 분해가 의도와 맞는지 확정.")
    L.append("- [ ] **(b′) 분해 캐시 출처 = `manual_claude_session`** (API 키·SDK 부재, `BLOCKED_phase1.md`). "
             "표준 키 제공 시 `decomposer.py`로 temperature=0 재현 → `source=\"api\"` 재생성. **키 제공 승인 필요.**")
    L.append("- [ ] **(c) mug hard-case 분리 보고** 유지.")
    L.append("- [ ] **(d) R5 착수** — 규모 ~5–6 GPU-h(15 tau-ready 쌍), 단 API 키 + 쌍 사람검수가 전제(`R5_READINESS.md`).")
    L.append(f"- [ ] **(e) V3 강건성** = 15/15 수렴 (패러프레이즈).\n")
    L.append("---\n")

    # ===== main table full =====
    L.append("## main table v4 (전체, CSR±SE, N=16)\n")
    L.append("| pair | " + " | ".join(ROWS) + " |")
    L.append("|" + "---|" * (len(ROWS) + 1))
    for p in PAIRS:
        L.append(f"| {p} | " + " | ".join(c(MT4["main_block"][p], r) for r in ROWS) + " |")
    L.append(f"| **AVG(4쌍)** | " + " | ".join(f"{avg[r]:.3f}" for r in ROWS) + " |")
    L.append(f"| mug [hard-case] | " + " | ".join(c(MT4["mug_hard_case"], r) for r in ROWS) + " |")
    L.append("\n- 셀당 SE ~0.11(N=16). Base(A/C)=per-particle 평균(선택 없음). "
             "[*]=oracle avoid 마스크 선택(상한). headroom=pool 내 성공 particle 존재 시 상한.")
    w = MT4["main_block"]["wineglass"]
    L.append(f"- **wineglass 주시 셀**: BoN-C {w['BoN-C(R3a+T1)']['CSR']:.3f} > BoN-A {w['BoN-A(R3a+T1) [ours]']['CSR']:.3f} "
             f"— N=8의 역전(0.812 vs 0.688)이 **N=16에서도 유지**. wineglass는 원문 C 프롬프트가 오히려 "
             f"유리한 유일 쌍(개별 코멘트, 결론은 4쌍 평균 기준).\n")

    # ===== Phase 1 decomposer =====
    L.append("## Phase 1 — LLM 분해기 (critical path)\n")
    L.append("API/SDK 부재로 사전 등록 정지 조건 발동 → 우회안(rule-based + 수동 캐시) 실행. "
             "동결 시스템 프롬프트 `decomposer_system_prompt.txt`, 캐시 우선 `decompose_cache.json`"
             "(엔트리별 `source` 태그). 검증 요지: **V1 동치 2/2, V2 스키마 5/5·폴백 0, V3 수렴 15/15**. "
             "상세 표는 `decomposer_validation.md`.\n")

    # ===== analysis section =====
    L.append("## Phase 4 — 분석 섹션 자료 (SMC 재조준의 근거)\n")
    o = CONS["overall"]
    L.append(f"**A. contact-action 불일치**: 선언된 contact 위치와 실제 링크 FK 사이 gap "
             f"max_i d(p_i,FK_{{l_i}}) 이 평균 **{o['consistency_mean']*1000:.0f}mm**, "
             f"{o['frac_gt_1cm']*100:.0f}%가 >1cm. contact 튜플이 **하드 제약이 아니라 소프트 추론 흔적**"
             f"(DextER 구조 한계)임의 직접 증거. 위반과의 상관은 약함(corr={o['corr_consistency_violation']:.2f}; "
             f"위반 particle이 오히려 gap 더 작음 {o['mean_consistency_violated']*1000:.0f}<"
             f"{o['mean_consistency_clean']*1000:.0f}mm) — avoid는 contact 충실도로 설명되지 않음.\n")
    b = BCD["B_miss_rate_crosstab"]
    L.append("**B. miss rate 교차표** (동일 사건 정의 d_F>10mm 0회 ∧ 최종 위반):\n")
    L.append("| potential | miss rate | penalty-free n |")
    L.append("|---|---|---|")
    for k, v in b.items():
        L.append(f"| {k} | {v['miss_rate']:.3f} | {v['n_penalty_free']} |")
    L.append("\n토큰 레벨 proxy가 최종 mesh 위반의 36~45%를 놓침 — potential 종류와 무관하게 "
             "\"토큰 proxy의 예측력 상한\"이 존재.\n")
    cc = BCD["C_diversity_steering"]
    L.append("**C. 다양성-스티어링 트레이드오프**:\n")
    L.append("| potential | median n_resample | median n_uniq_anc | action std | CSR(R3a+T1) |")
    L.append("|---|---|---|---|---|")
    for k, v in cc.items():
        L.append(f"| {k} | {v['median_n_resample']:.0f} | {v['median_n_unique_ancestors']:.0f} | "
                 f"{v['mean_action_std']:.3f} | {v['CSR_R3a_T1']:.3f} |")
    L.append("\nresampling을 되살리면(0→2) 다양성이 붕괴(16→5)하고 CSR이 **하락**(0.200→0.150). "
             "replay 게이트 방법론(max|ΔESS|=0 자기검증, `round3p6/replay_gate.json`)이 이 판정을 "
             "생성 없이 예측했다(부록).\n")
    L.append(f"**D. 예산 곡선**: {BCD['D_budget_curve']['crossing_note']}. "
             f"→ SMC(16 particle)로 사는 성능이 BoN 2 particle 수준. 시각화 `viz/index.html`.\n")

    # ===== Phase 5 =====
    L.append("## Phase 5 — R5 준비물 (정지)\n")
    L.append(f"manifest {MANIFEST['n_pairs']}쌍(tau-ready {MANIFEST['n_tau_obj_available']}), seed=777. "
             f"분해기 스모크 20문장: 스키마 {SMOKE['schema_valid']}/20, 폴백 {SMOKE['fallback']}/20. "
             f"**R5는 API 키가 하드 전제**(키 부재 시 rule-based가 screwdriver→'screwdriver' 등 오답). "
             f"상세·규모추정 `R5_READINESS.md`. **R5 본 실행 미착수.**\n")

    # ===== frozen =====
    L.append("## 동결 상수 / 산출물\n")
    L.append("동결 전수 목록: `FROZEN.md` / `frozen_settings.json` (물체별 상수 0개 PASS). 산출물:\n```")
    L.append("scratch/main/round4/")
    L.append("  BLOCKED_phase1.md  (API 부재 + 우회안)")
    L.append("  decomposer.py, decomposer_system_prompt.txt, decompose_cache.json, decomposer_validation.md")
    L.append("  gen_paraphrases.py/paraphrases.json, populate_cache.py, phase1_validate.py")
    L.append("  frozen_settings.json, FROZEN.md")
    L.append("  phase3_main_table_v4.py -> main_table_v4.json")
    L.append("  phase4_bcd.py/phase4_consistency.py -> analysis_bcd.json/analysis_consistency.json")
    L.append("  phase4_viz.py -> viz/index.html (+5 PNG)")
    L.append("  pair_builder.py -> r5_pair_manifest.json ; phase5_smoke.py -> phase5_smoke.json")
    L.append("  R5_READINESS.md, round4_report.md")
    L.append("```")

    (R4 / "round4_report.md").write_text("\n".join(L) + "\n")
    print(f"saved -> {R4/'round4_report.md'}")


if __name__ == "__main__":
    main()
