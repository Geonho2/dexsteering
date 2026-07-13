# BLOCKED — Phase 0 스모크: λ=16에서도 n_resample=0

**시각**: 2026-07-12 03:19 (스모크 2회 완료 직후)
**사전 등록 정지 조건 발동**: "λ=16에서도 0이면 BLOCKED_phase0.md 기록 후 정지"

## 수치

| 스모크 | ESS 최저 | n_resample | 발동 문턱(k/2) |
|---|---|---|---|
| wineglass × P1 × λ=8 × seed0 | 10.03 | 0 | 8 |
| wineglass × P1 × λ=16 × seed0 | **9.09** | 0 | 8 |

λ를 2배(8→16) 올렸는데 ESS 최저는 10.03→9.09로 거의 안 움직임.

## 로그가중치 스텝별 분포 요약 (λ=16, seed0, 최종 contact-phase 시점)

- logw: min=−14.99, max=0.00, mean=−4.66
- **logw=0 (penalty-free) particle: 9/16**
- logw<−1 (사실상 가중치 0) particle: 7/16
- 이 분포에서 ESS = 9.09 — **정확히 penalty-free particle 개수**

## 구조적 원인 진단 (스케일 문제가 아님)

P1 hinge potential은 **벌점 전용**이다: `r_j = -λ·max(0, 1-d/eps) ≤ 0`이고
d ≥ eps(10mm)인 contact에는 정확히 0. 따라서:

1. eps 밖에서만 접촉하는 particle들의 logw는 전부 0으로 **서로 균등**하게 유지됨.
2. λ는 벌점받은 particle의 가중치를 0으로 밀어붙이는 속도만 바꿀 뿐,
   penalty-free particle들 사이에 분산을 만들 수 없음.
3. 그 결과 **ESS는 penalty-free particle 개수에서 바닥**을 친다. λ→∞ 극한에서도
   ESS → (penalty-free 개수). wineglass에서는 그 개수가 ~9-10/16이라 k/2=8을
   영원히 못 넘는다. **λ를 더 올려도 수학적으로 발동 불가.**

**보조 근거**: round3 파일럿(λ∈{1,2}, 240셀)에서 n_resample≥1이었던 17셀이
**전부 mug** — mug만 handle/body 경계가 좁아 벌점받는 particle이 절반을 넘을
수 있는 쌍이다. 즉 발동 여부는 λ가 아니라 **쌍의 기하가 결정**한다.

대조: legacy potential(round2, `lam_minus·dn(d_F) − lam_plus·dn(d_P1)`)은
**모든** particle에 연속값 보상/벌점을 부여해 전 particle 간 분산이 항상 존재
→ 시드당 4~8회 리샘플링이 정상 발동했다.

## 가능한 선택지 (전부 정의/상수 변경 = 사용자 승인 사안)

1. **양방향 potential 복원**: hinge 벌점에 P1 근접 보상(legacy의 −lam_plus·dn(d_P1)
   같은) 추가 — penalty-free particle 사이에도 분산이 생겨 ESS가 움직임.
   GT-free 요건은 P1_pred 사용으로 충족 가능.
2. **ESS 문턱 상향**(k/2 → 예: 0.75k): wineglass의 ESS 바닥 ~9는 12.0 문턱이면
   발동. 단, 리샘플링 상수는 round1부터 동결된 값이라 변경 승인 필요. 또한
   바닥 근처 발동은 "penalty-free 9개 중에서 재추첨"이라 스티어링 효과가 약할
   가능성.
3. **SMC 퇴화 수용 + 재프레이밍**: hinge potential 하에서 SMC(k=16)는
   "hinge 가중 최종 선택이 붙은 BoN-16"과 통계적으로 동일함을 인정하고,
   논문 서사를 SMC steering이 아니라 [BoN + R3a+T1 선택]으로 재조준.
   (round3p5 Phase 4 D2가 원래 이 판정을 하려던 것 — 생성 없이 결론이
   구조적으로 미리 나온 셈.)

## 이 세션에서 계속 진행한 것 (생성 불필요 작업)

- Phase 1 교차 격자(규칙×문턱 12칸, 사후) — `crosscheck_grid.json`/`crosscheck_summary.md`
- Phase 4 D5의 BoN@k 예산 곡선(저장 gen_A pool만 사용, SMC 교차점만 부재)
  — `bon_budget_curve.json` / 리포트에 표 포함
- 리포트: `round3p5_report.md` (BLOCKED 요약 + 위 산출물)

Phase 2(생성)/3(평가)/4의 D1~D4는 미실행 — λ 후보 {4,8,16} 밖 추가 금지
원칙에 따라 자동 우회하지 않음.
