# Round 3.5 Report — λ 상향 스윕 BLOCKED + 채택 조합 순서 의존성 검증

> **새 Claude Code 세션에서 이어간다면**: `maintable_part1.md` → `maintable_part2.md` →
> `maintable_scripts_reference.md` → `round3_report.md` → 이 문서 순서.
> 산출물 루트 `./scratch/main/round3p5/`. 이번 라운드는 (1) hinge potential의
> λ∈{4,8,16} 스윕으로 SMC 리샘플링을 실제 발동시켜 BoN 대비 경쟁력을 판정하고,
> (2) round3 채택 조합(R3a+T1)의 순서 의존성을 사후 격자로 검증하려던 것이었다.
> **(1)은 Phase 0 스모크에서 사전 등록된 BLOCKED 조건이 발동해 생성 자체를 하지
> 않았고**(아래), (2)와 D5 예산 곡선(둘 다 저장 데이터만 사용)은 완료했다.

---

## 요약 (TL;DR)

1. **Phase 0 BLOCKED — λ 스윕은 구조적으로 무의미**: 한쪽 방향(벌점 전용) hinge
   potential에서는 ESS가 "penalty-free particle 개수"에서 바닥을 친다. wineglass
   스모크에서 그 바닥이 ~9/16 → 리샘플링 문턱 k/2=8을 **어떤 λ로도** 못 넘는다
   (λ=8: ESS 최저 10.03, λ=16: 9.09). round3에서 리샘플링이 발동한 17셀이 전부
   mug(경계가 좁아 벌점 비율이 높은 유일한 쌍)였다는 사실이 이 진단을 확증한다.
   **발동 여부는 λ가 아니라 쌍의 기하가 결정한다.** → `BLOCKED_phase0.md`
2. **Phase 1 — 공식 판정 "순서 의존성 없음", 단 중요한 뉘앙스**: T1 열에서도
   R3a가 최고(동률 포함)는 맞다. 그러나 R3a의 R0 대비 우위가 tau_obj(leak) 하
   +0.070에서 T1 하 **+0.008로 거의 소멸**한다. T2 하에서는 R0보다 오히려 낮다.
   round3 Stage A가 보고한 개선 폭의 상당 부분이 leak 문턱 조건에서만 성립했다.
3. **D5 예산 곡선 — cost 서사는 hinge-SMC에 불리**: SMC(P1λ2)@16의 CSR(4쌍 평균
   0.375)은 BoN@2(0.296)~BoN@4(0.398) 사이. **같은 16-particle 예산의 BoN@16
   (0.469)보다 명확히 낮다.** 리샘플링이 죽은 hinge-SMC는 비용 관점에서 BoN에
   진다.

**종합 권고**: hinge potential 계열로 SMC 서사를 유지하려면 λ 스윕이 아니라
**potential 구조 변경(양방향화)이 필요** — 이는 정의 변경이라 사용자 승인 사안.
현재 데이터만으로는 "[BoN-16 + R3a+T1 선택]" 재조준이 수치상 가장 정직한 서사다.

---

## Phase 0 — 스모크 결과와 BLOCKED 진단

| 스모크 (wineglass × P1 × seed0) | ESS 최저 | n_resample |
|---|---|---|
| λ=8 | 10.03~10.42 (2회 실행) | 0 |
| λ=16 | 9.09 | 0 |

λ 2배 상향에 ESS 최저가 ~1밖에 안 움직임. λ=16 셀의 최종 로그가중치 분포:
**logw=0(벌점 전무) particle 9/16**, logw<−1(사실상 가중치 0) 7/16 → ESS=9.09
= 정확히 penalty-free 개수. hinge는 벌점 전용(r≤0, d≥eps면 정확히 0)이라
벌점 없는 particle들끼리는 영원히 균등 가중치 — **λ→∞ 극한에서도 ESS는
penalty-free 개수로 수렴**하므로, 그 개수가 k/2를 넘는 쌍에서는 리샘플링이
수학적으로 발동 불가. 사전 등록 조건("λ=16에서도 0이면 BLOCKED")에 따라
Phase 2(생성) 이하를 중단하고 λ를 더 올리지 않았다. 상세와 선택지 3안은
`BLOCKED_phase0.md`.

## Phase 1 — 규칙 × 문턱 교차 격자 (사후, 저장 데이터만)

round2 pool(5쌍 × 5pool × 16시드), 선택은 pred-마스크 거리 + 열별 문턱,
평가는 GT+tau_obj 동결. 전체 표는 `crosscheck_summary.md`/`crosscheck_grid.json`.

| 문턱 \ 규칙(avg CSR, 25셀) | R0 | R3a | R3b | R3c |
|---|---|---|---|---|
| tau_obj (leak) | 0.282 | **0.352** | 0.352 | 0.350 |
| T1 (10mm) | 0.282 | **0.290** | 0.290 | 0.290 |
| T2 (기하) | **0.282** | 0.275 | 0.275 | 0.275 |

- **공식 판정(사전 등록 기준)**: T1 열 최고 = R3a(R3b/R3c와 동률, R3a가 최단순)
  → 플립 아님, round3의 [Stage A → Stage B] 순서가 채택 자체를 왜곡하지 않음.
- **뉘앙스(중요)**: R3a−R0 우위가 tau_obj 하 +0.070 → T1 하 +0.008. 갭 회수율로
  보면 T1 하에서 −0.012(셀별 정규화 평균 기준 소폭 음수). **round3 Stage A가
  측정한 "Q1 선택의 이득"은 대부분 leak 문턱과의 조합에서 나온 것**이고, GT-free
  운용 조건에서 Q1 선택은 R0 대비 사실상 중립이다. R4에서 선택 규칙을 재논의할
  때 이 표가 출발점이 되어야 함.

## Phase 4 D5 — BoN@k 예산 곡선 (저장 gen_A pool, 부트스트랩 ≥200회/셀)

선택 R3a+T1, 평가 GT+tau_obj. BoN@32는 시드 2개 풀링(비복원 무작위 페어링
100회) 의사 추정. SMC 참조선은 round3 파일럿 P1λ2@16(이번 라운드 λ*가 부재라
round3 채택값으로 대체 — 명시적 라벨).

| | BoN@2 | BoN@4 | BoN@8 | BoN@16 | BoN@32(의사) | SMC(P1λ2)@16 |
|---|---|---|---|---|---|---|
| 5쌍 평균 | 0.256 | 0.350 | 0.428 | 0.438 | 0.414 | 0.300 |
| 4쌍 평균(mug 제외) | 0.296 | 0.398 | 0.475 | 0.469 | 0.455 | **0.375** |
| mug(hard-case) | 0.095 | 0.159 | 0.238 | 0.312 | 0.250 | 0.000 |

- **SMC(P1λ2)@16 ≈ BoN@3 수준** (4쌍 평균 기준 BoN@2와 BoN@4 사이).
  같은 예산의 BoN@16 대비 −0.094. **"동일 CSR 도달에 필요한 BoN 예산" ≈ 3 —
  즉 hinge-SMC는 16-particle 비용으로 3-particle BoN의 성능을 내고 있다.**
- 곡선 자체도 유용한 부산물: BoN은 k=8에서 사실상 포화(0.475→0.469→0.455;
  k=16/32 구간은 headroom 대비 선택 규칙 손실이 지배). N=16시드 point estimate
  이므로 (셀당 표준오차 ~0.12) 포화 지점 해석은 방향성으로만.
- mug는 모든 방법이 낮고 SMC는 0 — round3 결론(별도 메커니즘 필요) 재확인.

## 시각화

`viz/index.html` (자기완결):
(a) wineglass seed0의 λ∈{2,8,16} ESS 궤적 + k/2 문턱/penalty-free 바닥 마커
(b) BoN@k 예산 곡선 + SMC(P1λ2)@16 수평 참조선 (5쌍/4쌍 평균)
(c) 3D particle 비교는 **생략** — 대상(λ*)이 부재. round3 viz Panel B가
    P0 vs P1λ2 비교를 이미 제공.

## R4 권고

1. **SMC 서사 재조준 또는 potential 양방향화 중 택일(사용자 결정)**:
   - 재조준: "[BoN-16 + R3a+T1] 단일 파이프라인"으로 논문 축 이동. 현재 수치로
     즉시 지지 가능(D5 곡선이 그 자체로 cost 스토리).
   - 양방향화: hinge 벌점 + P1_pred 근접 보상 항 복원(legacy 구조의 GT-free판).
     ESS에 전 particle 분산이 생겨 리샘플링이 살아남 — 단 reward 정의 변경이라
     승인 필요, 그리고 round2 legacy의 "SMC가 BoN을 항상 이기진 못함" 결과가
     그대로 재현될 리스크 있음.
2. **선택 규칙 재논의**: Phase 1 격자상 GT-free 문턱 하에서 R3a≈R0. Q1 계산
   비용(셀당 ~4초)을 정당화할 이득이 T1 운용 조건에선 없다 — R4에서 R0+T1로
   단순화하는 것도 유효한 선택지.
3. **mug 분리 보고 유지** (round3 권고 재확인).

## 산출물 위치

```
scratch/main/round3p5/
  BLOCKED_phase0.md          ← 정지 사유·수치·선택지 (최우선 확인)
  progress.md                ← 타임스탬프 로그
  generate.py                λ∈{4,8,16} 생성기 (미사용 — BLOCKED, 스모크만 실행)
  smoke.log / smoke16.log / smoke8_regen.log
  wineglass/smc_pred_P1_lam{8,16}/0/   ← 스모크 셀 2개 (진단용 보존)
  phase1_crosscheck.py       → crosscheck_grid.json, crosscheck_summary.md
  phase3_isaac_eval.py, phase3_metrics.py   (미사용 — Phase 2 BLOCKED로 입력 부재)
  phase4_d5_budget.py        → bon_budget_curve.json
  phase5_viz.py              → viz/index.html (+2 PNG)
  round3p5_report.md         ← 이 문서
```
