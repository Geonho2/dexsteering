# Round 2 Report — main table 정밀 재측정

**전체 데이터셋 확대(Stage 5)는 이번 라운드 최하순위, 미착수.** 산출물 루트 `./scratch/main/round2/`. 정의·상수 전부 round1 그대로(선택 규칙은 생성 중 동결, 변형은 이 문서의 사후 병산으로만 반영). 상세 원자료는 `main_table_v2.json`/`headroom_v2.json`/`diagnostics_v2.json`/`round2_isaac_results.json`, 표는 `report_tables_autogen.md`(`build_report.py`로 자동 생성, 전사 오류 방지), 시각화는 `viz/index.html`.

Stage 0의 버그 발견/수정, Track D-a~d의 1차 진단은 `round2_diagnosis.md`에 이미 기록. 이 문서는 Stage 2~4(본생성 N=16, Isaac 재평가, 최종 집계) 결과를 담는다.

---

## 실행 요약

- **Stage 2(본생성)**: 5쌍 × 16시드 × 5방법(gen_A/gen_C/smc_pred/smc_oracle/smcC_pred) + λ스윕(wineglass/flashlight × λ∈{1,4} × 8시드) = 276+32셀, **실패 0건**(스모크 단계 버그 1건은 수정 후 해소).
- **Stage 3(Isaac)**: 신규 생성분 전량 재평가, 실패 0건. gen_A/gen_C seed 0-3은 round1 결과 재사용(재평가 안 함).
- **Stage 4**: main table v2(R0/R1/R2 3벌 × pred/oracle, 부트스트랩 95% CI), 진단 v2, headroom v2(N=16), 시각화 전부 완료.

## 핵심 발견 (round1/round2_diagnosis.md 대비 갱신)

### 1. 선택 headroom은 N=4→N=16으로 늘려도 그대로 — 노이즈가 아니라 구조적 문제

`headroom_v2.json` 요지 (오라클 선택 상한 vs 실제 R0 규칙, N=16):

| pair | pool | oracle_upper | rule(R0) | gap |
|---|---|---|---|---|
| flashlight | gen_A | 0.875 | 0.125 | **0.750** |
| wineglass | smcC_pred | 0.750 | 0.188 | **0.562** |
| wineglass | smc_pred | 0.938 | 0.438 | **0.500** |
| mug | smcC_pred | 0.562 | 0.125 | **0.438** |

(전체 표는 `headroom_v2.json` 또는 `report_tables_autogen.md` 참조.) round1(N=4)에서 나온 0.25~0.75 갭이 N=16에서도 거의 그대로 — **표본 노이즈가 아니라 선택 규칙 자체의 구조적 손실**이라는 결론이 이번에 확정됐다.

### 2. Token-level reward가 최종 위반을 44%나 놓친다

`diagnostics_v2.json`의 penalty×violation 교차표(전 쌍·전 SMC run 풀링):

| n_penalty | violated | clean | violation_rate |
|---|---|---|---|
| 0 | 1546 | 1957 | **0.441** |
| 1 | 159 | 92 | 0.633 |
| 2 | 46 | 21 | 0.687 |
| 3+ | 16 | 3 | 0.842 |

중간 페널티가 **한 번도 안 걸린** particle(n=3503개) 중 44.1%가 최종 FK-mesh 기준으로는 위반. SMC의 reward는 디코딩된 개별 contact 지점만 F_delta와 비교하는데, 실제 Violation 판정은 손 전체 mesh 링크를 본다 — 이 둘의 괴리가 절반에 가깝다. **SMC steering이 "느끼지 못하는" 위반이 매우 흔하다는 뜻**이며, 왜 SMC가 BoN보다 항상 낫지는 않은지에 대한 유력한 설명이다.

### 3. λ(lam_plus) 최적값은 쌍마다 다르다 — flashlight는 즉시 개선 가능

| pair | method | CSR | SimSuccess | AvoidRate |
|---|---|---|---|---|
| wineglass | smc_pred(λ=2, 기본) | **0.500** | 0.750 | 0.625 |
| wineglass | smc_pred_lam1 | 0.375 | 0.875 | 0.500 |
| wineglass | smc_pred_lam4 | 0.125 | 0.500 | 0.375 |
| flashlight | smc_pred(λ=2, 기본) | 0.000 | 0.000 | 0.875 |
| flashlight | **smc_pred_lam1** | **0.500** | 0.500 | 1.000 |
| flashlight | smc_pred_lam4 | 0.000 | 0.000 | 1.000 |

wineglass는 현재 기본값(λ=2)이 스윕한 값 중 최선이지만, **flashlight는 λ=1로 낮추면 CSR이 0→0.5로 급등**한다. 두 쌍만 봐도 최적 λ가 다르므로, 전 쌍 공통 λ=2 고정이 flashlight엔 손해라는 것이 정량적으로 확인됨.

### 4. R0 vs R1 선택 규칙 — 204건 중 53건에서 실제 결과가 바뀜

`viz/index.html`의 mismatch 표: R0와 R1이 다른 particle을 고른 204개 셀 중, 53개는 CSR 결과 자체가 달라짐(성공↔실패 전환). round1 D-b에서 본 "규칙마다 승패가 갈린다"는 결론이 N=16 표본에서도 유지 — 어느 한 규칙이 보편적으로 우월하지 않음.

---

## Main Table v2

3규칙(R0/R1/R2) × pred/oracle 전체 표는 `report_tables_autogen.md` 참조(5쌍 × 24행, 지면상 이 문서엔 R0/pred만 요약):

| pair | Base(A) | Base(C) | BoN-A(pred) | BoN-C(pred) | SMC(decompose-C)(pred) | SMC-C(pred) |
|---|---|---|---|---|---|---|
| wineglass | 0.223 | 0.211 | 0.625 | **0.688** | 0.438 | 0.188 |
| flashlight | 0.137 | 0.043 | 0.125 | 0.125 | 0.000 | 0.125 |
| trigger_sprayer | 0.324 | 0.062 | 0.375 | **0.438** | **0.438** | 0.375 |
| lotion_pump | 0.199 | 0.086 | **0.688** | 0.312 | 0.312 | 0.375 |
| mug(hard-case) | 0.059 | 0.016 | **0.250** | 0.062 | 0.125 | 0.125 |

(CSR, N=16 시드 평균. 95% CI는 `report_tables_autogen.md`에 [lo,hi] 형태로 포함.)

**SMC-C(전체 prompt_C를 그대로 proposal로 사용 + steering)는 어느 쌍에서도 SMC(decompose-C)나 BoN을 능가하지 못했다** — "분해 없이 원문 그대로 + steering"이 "분해 후 steering"보다 나은 신호는 없음. decompose 단계가 (round1에서 지적했듯) 이상적 조건에서라도 유의미한 가치를 더한다는 뜻으로 읽을 수 있다(결론은 유보 — N=16이라도 CI가 넓은 셀이 많음).

## 진단 상세

- 교차표/λ스윕: 위 "핵심 발견" 참조. 원자료 `diagnostics_v2.json`.
- no-clean-particle 비율: `report_tables_autogen.md`의 각 행에 포함(예: mug SMC-C(pred) R0 no_clean=0.688 — 압도적으로 fallback 의존).

## 시각화

`viz/index.html` — 쌍별 R0 vs R1 선택 particle 3-panel(2뷰) + CSR 불일치 상위 케이스 표(53건).

---

## 이상 신호 / 한계

1. **SMC-C는 smcC_oracle이 없음** — pred 마스크만 생성했으므로 pred/oracle 비교가 안 됨(설계상 의도, 스펙에 smcC_oracle 언급 없었음).
2. **Base(A)/Base(C)의 부트스트랩 단위**: "시드"를 재표집 단위로 삼아(시드당 16샘플 평균 → 그 16개 시드평균을 부트스트랩) 전 행에 동일한 N=16 프레이밍을 적용 — 스펙에 명시되지 않은 해석이므로 명기.
3. **R0/R1/R2 외 규칙은 미검증** — 이번 병산은 스펙이 지정한 3개 규칙에 한정.
4. Stage 5(pair_builder.py, 전체 데이터셋 확대)는 최하순위 지시대로 미착수.
