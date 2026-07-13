# Round 3.6 Report — 양방향 hinge potential 복원: replay 게이트 → 파일럿 → 판정

> 선행: `round3_report.md`(P1 penalty-only hinge 도입) → `round3p5_report.md`(+`BLOCKED_phase0.md`: penalty-only hinge는 clean particle이 전부 logw=0 동률이라 ESS가 penalty-free 개수에서 바닥, λ→∞에서도 resampling 발동 불가). 이번 라운드는 legacy의 P1-근접 보상을 hinge형·GT-free로 복원한 **양방향 potential(reward_mode="hinge_bi")** 을 도입하고, 저장 데이터 **replay**로 발동 가능성을 먼저 검증한 뒤 통과 세팅만 생성·판정했다. 산출물 루트 `./scratch/main/round3p6/`.

## 요약 (TL;DR)

- **양방향 hinge는 resampling을 되살린다**: replay 게이트에서 (lm,lp)=(2,2),(4,2)가 4쌍 would-be median n_resample=2로 통과((2,1)은 0). 스모크에서 실제로 n_resample≥1 확인, replay 예측 발동시점과 정합.
- **판정 결과**: S*=lm4_lp2, D2 verdict=**reframe**.
- **replay 방법론 자체가 이번 라운드의 방법적 기여**: penalty-only 원본을 replay하면 저장된 ess_history를 **오차 0.0으로 정확히 재현**(77셀) → 생성 없이 potential 후보의 발동성을 예측하는 절차를 검증함.

## Phase 0 — 준비 + round3p5 잔여 확인

GPU 0 확보. round3p5 교차격자 결론: **플립 없음 — T1 하에서도 R3a 최선 유지**. 이번 라운드는 예정대로 R3a+T1로 진행. bon_budget_curve.json 재사용(D5).

## Phase 1 — Replay 게이트 (CPU, 저장 데이터만, 생성 없음)

round3 P1 pilot 중 n_resample=0 셀 77개의 저장 trajectory 위에 새 potential의 로그가중치를 replay. 튜플별 d_F는 penalty_events에서 직접(정확), d_P1은 contacts 위치를 d_F로 매칭해 복원(파싱에서 탈락한 2.8% 튜플은 d_P1=∞ → P1 보상 0, **게이트에 보수적**).

**자기검증**: penalty-only 원본을 replay → 저장 ess_history와 max|ΔESS|=0.0e+00 (사실상 0). replay 엔진이 실제 엔진과 동일함을 증명.

| 후보 (lm,lp) | would-be median n_resample (4쌍) | mean | 발동 셀 비율 | clean logw std | 게이트 |
|---|---|---|---|---|---|
| 2,1 | 0.0 | 0.45 | 0.41 | 0.260 | fail |
| 2,2 | 2.0 | 1.52 | 0.81 | 0.157 | PASS |
| 4,2 | 2.0 | 1.58 | 0.81 | 0.149 | PASS |

통과: **lm2_lp2, lm4_lp2** (4쌍 median n_resample≥2). penalty-only P1(round3p5)에서 clean logw std=0이던 것과 달리, P1-보상항이 clean particle 사이에 분산을 만들어 ESS를 끌어내림.

## Phase 5 — 판정 (stage=n8, N=8시드)

기준선 **BoN-A(R3a+T1)**: 4쌍 평균 0.406, 5쌍 0.350. N=8 셀당 표준오차 ~0.16.

### D1~D4 후보별

| 후보 | CSR 4쌍 | ΔBoN-A | median n_resample | median n_uniq_anc | action std | miss rate | D3 제외 |
|---|---|---|---|---|---|---|---|
| lm2_lp2 | 0.156 | -0.250 | 2 | 5 | 0.289 | 0.409 | 아니오 |
| lm4_lp2 | 0.281 | -0.125 | 2 | 5 | 0.283 | 0.403 | 아니오 |

miss rate 비교기준: round2 legacy 0.441, round3 P1λ2 0.360 (동일 사건 정의: d_F>10mm 벌점 사건 0회 ∧ 최종 위반; 보상항 추가로 penalty-free는 **벌점항 기준**임).

### D2 (경쟁력) / D3 (다양성)

- **S* = lm4_lp2**, verdict = **reframe**. 
- D3: median n_unique_ancestors ≤ 4인 후보는 point-mass 퇴화로 D2에서 제외. 양방향 hinge는 resampling을 되살리는 대가로 다양성이 붕괴하는 구조적 긴장이 있음(스모크에서도 n_unique_anc=4 관측).

### D5 (예산 곡선)

SMC(S*)@16 CSR(4쌍)=0.281. round3p5 BoN@k 곡선에서 동일 CSR 도달 예산 ≈ **BoN@2**.
| BoN@2 | BoN@4 | BoN@8 | BoN@16 | BoN@32(의사) |
|---|---|---|---|---|
| 0.296 | 0.398 | 0.475 | 0.469 | 0.455 |

### D6

D2 verdict='reframe'이라 승자 확정(N=16) 생략.

## 종합 판정 및 R4 권고

- 양방향 hinge는 resampling을 되살렸지만 BoN-A 대비 **reframe** — resampling 부활이 곧 CSR 이득으로 이어지지 않음(다양성 붕괴/토큰-레벨 보상의 최종-위반 괴리). round3p5 D5 서사([BoN-16 + R3a+T1])가 여전히 가장 정직.
- mug는 전 표에서 hard-case 분리 유지.
- **동결 상수 준수**: eps=10mm, ESS 문턱 k/2, 선택 R3a, 문턱 T1, FK-보정항(5.0/2.0/5.0) 전부 불변. 후보는 승인된 3종 내에서만 탐색.

## 산출물
```
scratch/main/round3p6/
  BLOCKED_phase*.md (있으면 최우선), progress.md
  phase1_replay_gate.py -> replay_gate.json (self-val + 게이트)
  generate.py (reward_mode=hinge_bi), smoke.log
  phase4_isaac_eval.py/phase4_metrics.py/phase4_scores.py -> isaac_results.json/gt_metrics.json/analytic_scores.json
  phase5_judge.py -> judge_n8.json[/judge_n16.json]
  phase6_report.py/phase6_viz.py -> round3p6_report.md, viz/index.html
  {pair}/smc_pred_hingebi_lm{lm}_lp{lp}/{seed}/
scratch/smc/smc_engine.py: reward_mode="hinge_bi" 추가 (legacy/hinge 불변)
```
