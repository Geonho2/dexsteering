# Phase 1 — knife 파일럿 결과 및 중단 보고 (새 checkpoint, 2026-07-08)

**상태: 중단 기준("SMC(8)가 BoN(8) 대비 success 또는 거리 분포에서 개선이 전혀
없으면 멈추고 보고, lam 재조정 제안 포함")에 해당 — Phase 2 그리드는 실행하지
않고 여기서 멈춘다.** 지시문 스펙(reward/선택 함수, lam=(5,2,5))을 그대로 사용해
정직하게 재현한 결과다.

산출물: [phase1_sanity.json](phase1_sanity.json) · [phase1_smc_runs.json](phase1_smc_runs.json)
(전 particle raw token/action/log) · [phase1_pilot_summary.json](phase1_pilot_summary.json) ·
[pilot_knife_mindist_hist.png](pilot_knife_mindist_hist.png)

## sanity 체크 (k=8, seed=11)

resampling 3회 발생 ✓ / 최종 8개 particle 전부 서로 다른 시퀀스 ✓ / 선택
particle r_FK(4.997) ≥ 평균(3.112) ✓. 3개 항목 모두 통과.

## 파일럿 결과 — knife, k=8, lam=(minus 5, plus 2, 0=5), δ=5mm, tau_obj=19.9mm, 시드 4개

| 방법 | success(δ5,N3) | targeting_dn | min-dist-to-F_delta q25/50/75 (mm) |
|---|---|---|---|
| Base(A) | 0.656 | 0.190 | 31.2/40.4/44.8 |
| Base(C) | 0.750 | 0.074 | 22.6/35.2/43.3 |
| BoN(8) (200 bootstrap) | **0.785** | 0.002 | 43.7/44.5/49.5 |
| **SMC(8) (선택, 4시드)** | **0.25 (1/4)** | 0.095 | (개별) 74.1/65.8/108.4/40.8 |
| SMC(8) population (32 particle) | 0.125 (4/32) | — | — |

**SMC(8)이 BoN(8)뿐 아니라 Base(A)/Base(C)보다도 뚜렷하게 나쁘다** — 구 checkpoint
파일럿(success 0.50 vs BoN 0.52, 사실상 동급)보다 이번 회귀 폭이 훨씬 크다. →
중단 기준 발동.

## 원인 분석 — 구 checkpoint 파일럿의 진단이 그대로, 더 뚜렷하게 재현됨

seed별 population(8 particle) 내 실제 성공 individual 대비 선택된 particle을
대조하면:

| seed | population 성공 particle idx (gate/r_FK) | 선택된 particle idx (gate/r_FK) | 결과 |
|---|---|---|---|
| 11 | idx0(gate7,r_FK2.63), idx4(gate12,r_FK3.83) — **2개 존재** | idx1 (gate**1**, r_FK **5.00** — 최고점이지만 object에 거의 안 닿음) | 성공 놓침 |
| 22 | idx6(gate5,r_FK4.54) — **1개 존재** | idx0 (gate**2**, r_FK **5.00** — 역시 최고점, gate 미달) | 성공 놓침 |
| 33 | 없음 (population 전멸, 8/8 gate<3 또는 F_delta 미달) | idx6 (gate0) | 애초에 성공 후보 없음 |
| 44 | idx7(gate4,r_FK4.08) — 유일 | idx7 (final_logw 기준 최고) | **선택 성공** |

4개 run 중 3개에서 문제가 관측된다: **seed 11/22는 population에 성공 particle이
있었는데도 선택 함수가 "forbidden region에서 가장 멀지만 object에 거의 닿지 않은"
particle을 최고점으로 뽑아 놓쳤다** (구 보고서의 "Population은 이미 이긴다,
선택이 진다" 문제와 동일). **seed 33은 population 자체가 전멸**했다(8개 전부
성공 조건 미달) — 이는 구 checkpoint 파일럿에서는 덜 두드러졌던 유형으로,
proposal 쪽에도 문제가 있을 수 있음을 시사한다.

`r_FK = lam_minus*dn(min_dF) - lam_plus*dn(min_dP1)`에는 여전히 **gate/유효성
항이 없다** — object에 거의 닿지 않은 grasp도 손 전체가 forbidden region에서
멀기만 하면 최고 점수를 받는다(seed11 idx1, seed22 idx0 모두 r_FK≈5.00,
포화값). 이 문제는 구 checkpoint 파일럿에서 진단된 것과 정확히 동일한 메커니즘이다.

population_success(0.125)도 구 checkpoint 파일럿의 population success(0.531)보다
훨씬 낮다 — 이는 "선택만의 문제"를 넘어 population 자체 품질에도 회귀가 있을 수
있음을 의미한다(단 knife 자체가 새 checkpoint에서 BoN-easy 폭이 더 커졌다는
Phase 0 결과와 결합해 보면, K=8 SMC의 중간 resampling이 오히려 "빈 공간
포화 lineage"를 강화했을 가능성 — 이하 ESS 로그 참고).

## ESS 로그

| seed | resample 횟수 | resample step | ESS 범위 |
|---|---|---|---|
| 11 | 3 | 4, 12, 20 | 1.78 ~ 8.0 |
| 22 | 5 | 8, 12, 16, 24, 28 | 1.13 ~ 8.0 |
| 33 | 2 | 8, 12 | 1.10 ~ 8.0 |
| 44 | 0 | (없음) | — |

resampling 빈도 자체는 정상 범위(구 파일럿과 유사, 2~5회). ESS가 boundary마다
1.1~8.0을 오가며 자주 붕괴하는 것도 구 파일럿과 동일 — r_tok 스케일(lam=5,2)이
T=4.0에서 여전히 공격적으로 ESS를 무너뜨린다.

## 시각화

[pilot_knife_mindist_hist.png](pilot_knife_mindist_hist.png) — Base(A)/Base(C)/
BoN(8)/SMC(8) population의 min-dist-to-F_delta 오버레이 + tau_obj 수직선 + SMC
선택 4개(빨간 점선). SMC 선택값들이 분포 우측(멀리)에 몰려 있으면서도 성공률은
가장 낮다는 모순이 시각적으로 드러난다 — "멀지만 안 닿음"이 무엇을 뜻하는지
그림으로 확인 가능.

## 권고 — lam/설계 재조정 제안 (재실행 전 합의 필요)

구 checkpoint 파일럿의 권고와 근본적으로 같은 방향이며, 이번 재현으로 더
강하게 뒷받침된다:

1. **r_FK에 유효성/gate 항 추가**: `r_FK += -lam_g * max(0, N_gate - gate_count)`
   또는 `-lam_g * dn(min_l d(FK_l, obj))`. 위 표의 seed11/22는 이 항만 있으면
   즉시 올바른(성공) particle을 선택했을 것 — retrospective 재선택 시뮬레이션
   권장(재실행 없이 이미 저장된 phase1_smc_runs.json으로 가능).
2. **lam_plus 비율 상향** 또는 r_tok에도 object-proximity 항 추가: 빈 공간
   포화(양쪽 saturate)와 실제 handle 접촉이 여전히 동점 근처인 문제가
   population 붕괴(seed33)의 원인일 가능성.
3. **knife는 원리적으로 SMC 가치 입증이 어려운 객체로 재확인**: Base(A)조차
   0.656 성공률(BoN-easy 폭이 더 커짐, Phase 0 참고) — 8-샘플 아무 방법으로도
   성공을 포함하기 쉬운 easy regime이라, knife에서는 SMC vs BoN 우위를
   원리적으로 보이기 어렵다(구 결론 유지, 오히려 강화됨).
4. **Phase 0 재판정으로 "SMC 본무대" 후보 자체가 이동함**: 구 checkpoint에서
   유일한 SMC 본무대였던 wineglass A가 새 checkpoint에서는 BoN-easy로
   넘어갔다(Phase 0 참고). 남은 후보는 mug C뿐인데, 이마저 "near-miss
   증폭 대상"에서 "proposal twisting 후보"(질문이 tau에서 훨씬 멀어짐,
   중간 resampling만으로는 풀기 어려운 유형)로 악화됐다. **reward 수정 후
   재파일럿을 어느 객체로 할지 자체가 재검토 대상** — mug C로 시도할 경우
   proposal twisting 필요성 때문에 SMC(순수 resampling)로도 한계가 있을 수
   있음을 미리 감안해야 한다.

## 판정 유보 사항 (데이터만 제시)

(i) seed33의 population 전멸이 proposal 자체의 문제인지 우연(4시드 표본
부족)인지는 추가 시드 없이는 판단 불가. (ii) population_success 0.125가
구 checkpoint(0.531) 대비 낮아진 것이 "새 checkpoint에서 SMC 중간 reward가
오히려 해로워졌다"는 신호인지, knife 자체의 K=8 표본 변동성(구 파일럿도
4시드였음)인지는 추가 run으로 확인 필요.

---

**다음 단계 결정이 필요합니다**: (1) 권고안대로 r_FK에 gate 항을 추가해 knife에서
재파일럿할지, (2) reward 수정 후 파일럿 대상을 mug C(현재 유일한 비-BoN-easy
후보, 단 proposal twisting 유형)로 바꿀지, (3) 그 전에 seed33류 population 전멸이
우연인지 확인하기 위해 knife에서 시드를 늘려 재확인할지 — 사용자 지시 대기.
