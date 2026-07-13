# AAAI Main Table — Part 3 (Round 3, 선택·문턱·potential 사후 개선)

> **새 세션에서 이어간다면**: `maintable_part1.md`(round1, Gate0~main table v1) →
> `maintable_part2.md`(round2, N=16 정밀 재측정) → 이 문서 순서. Round2가 "선택이
> 생성보다 큰 병목"(headroom 갭 구조적)임을 확정한 뒤, round3는 그 병목을 세 방향으로
> 공략한다: **(A) 안정성 인지 선택**, **(B) 선택 문턱의 GT-leak 수정**, **(C) potential
> 재매개변수화 파일럿**. 정의·평가 지표·생성 상수는 round1 동결분 그대로. 산출물 루트
> `./scratch/main/round3/`, 최상세 보고서 `round3_report.md`.

## 배경 (round2가 남긴 문제)

round2 진단(`maintable_part2.md`)의 핵심: (1) 오라클 선택 상한 대비 실제 R0 규칙의
갭이 N=16에서도 0.25~0.75로 구조적, (2) 토큰 레벨 reward가 최종 mesh 위반의 44.1%를
놓침, (3) 선택 규칙 R0/R1/R2 어느 것도 보편 우월하지 않음. → "선택을 더 잘하고,
선택 문턱의 leak을 없애고, potential을 다시 매개변수화하면?"

## Stage A — 안정성 인지 선택 (사후, 저장 데이터만)

### A-1. Q1(force-closure) + 최대 침투깊이 사후 계산

기존 코드 **재사용**이 원칙:
- **Q1**: `benchmark/dexgys/q1.py::cal_q1`(Grasp-as-You-Say 포팅본)의 wrench-space/
  ConvexHull 로직을 그대로 이식(`scratch/main/round3/lib/analytic_scores.py`). OakInk
  전용 `KaolinModel`만 `dexter.utils.object_model.ObjectModel`(DexGYS decomposed.obj,
  Isaac 평가와 동일 메시)로 드롭인 교체. `DEFAULT_Q1_CFG` 동결.
- **침투깊이**: `ShadowHandModel.__call__(..., object_pc=...)["distances"]` — Isaac
  평가의 `compute_penetration_energy`가 쓰는 바로 그 호출(거기선 합, 여기선 max).
- **실행 venv 주의**: `.venv-isaacgym`에서 실행해야 함. 메인 `.venv`의 pytorch3d는
  cu121 빌드라 `pytorch3d.ops` import가 `undefined symbol`로 실패하고, `ObjectModel`이
  이를 최상단 import하므로 메인 venv에서 아예 못 씀.

round1+round2 전 pool(5쌍 × 최대 7방법 × 16시드 = **6912 particle**)에 Q1/pen 계산.

### A-2/A-3. 신규 선택 규칙 R3a/b/c + 채택 판정

| 규칙 | 정의 |
|---|---|
| R3a | gate(n_gate≥3) → clean(¬violation) → **Q1 최대** |
| R3b | R3a + pen<5mm 필터(생존자 없으면 Q1 최대 폴백) |
| R3c | R3a, 동률 시 min-dist 타이브레이크 |

R0/R1/R2 및 oracle_upper 대비, 5쌍×5pool=25셀에서 갭 회수율 비교:

| 규칙 | 평균 갭 회수율 | 최악 악화(R0 대비) | 가드(-0.15) |
|---|---|---|---|
| **R3a** | **0.141** | −0.125 (lotion_pump/gen_A) | ✅ |
| R3b | 0.141 | −0.125 | ✅ |
| R3c | 0.131 | −0.125 | ✅ |

R3a·R3b 동률 최고(R3b의 pen<5mm 필터는 저장 particle 침투깊이가 대부분 <0.12mm라
사실상 항상 통과 → 무효 조건). 더 단순한 **R3a 채택**. 단 R3a도 보편 우월은 아님
(trigger_sprayer/smc_oracle은 R2가 우위) — round2 D-b 결론과 일관. **주의(부록성
발견)**: Q1-sim 상관은 대부분 쌍에서 0.02~0.33의 약한 양의 상관이지만 **wineglass만
전 pool에서 음/제로**(−0.22~0.03) — wineglass에서 Q1이 SimSuccess를 예측 못 함.

## Stage B — 선택 문턱의 GT-leak 수정

**문제**: 선택 단계의 `violation = min_dF < tau_obj`에서 tau_obj가 **test 객체 자신의
GT part-label 분포**로 보정된 값 → inference에 test GT 개입(leak). 평가용 tau_obj는
유지(채점이므로).

GT-free 문턱 후보: **T1** = 고정 10mm / **T2** = `clip(0.5·g, 5mm, 15mm)`,
`g=quantile_10(d(q,P1_pred) for q∈F_pred)` (s_phi 예측 기하만).

R3a와 조합, 25셀 평균 CSR 하락: **T1 = 0.0625**, T2 = 0.0775 (둘 다 정지 기준 0.10
미만). T1이 근소 우위 + GT 전혀 안 씀 + 더 단순 → **T1(고정 10mm) 채택**. 쌍별 T2 값은
`scratch/main/round3/pred_masks_and_thresholds.json`(예: flashlight 5.0mm(clip 하한),
wineglass 12.1mm).

## Stage C — potential 재매개변수화 파일럿 (생성)

### 후보 (전부 s_phi/pred 기하만, GT-free)

| | eps | reward |
|---|---|---|
| P0(대조군) | 10mm | 현행 이진 dn 2-term (round2 재사용, 재생성 없음) |
| P1 | 10mm 고정 | 연속 hinge: `r=-λ·max(0,1-d/eps)`, `G=exp(r)` |
| P2 | tau_free(T2) | P1 hinge, eps만 쌍별 기하 적응 |
| P3 | tau_free | P2 + contact 튜플 완성 직후 `G_mid=exp(-λ_mid·v)`, λ_mid=2 고정 |

**구현**: `scratch/smc/smc_engine.py`에 `reward_mode="hinge"`(+`use_mid_checkpoint`)
추가. 기존 legacy 경로는 바이트 단위 불변(기본값 legacy). **명시적 설계 가정**(스펙
미지정이라 임의로 안 정하고 기록): 말미 FK 보정항(lam_minus=5.0/lam_plus=2.0/lam_0=5.0)은
동결 유지하되 pred 트리에 대해 평가.

5쌍 × λ∈{1,2} × {P1,P2,P3} × 시드 0-7, k=16 = **240셀, 실패 0**. Isaac 평가도 240/240.

### 핵심 발견 ① — 리샘플링이 거의 발동 안 함

| n_resample | 셀 수 |
|---|---|
| 0 | 223 |
| 1 | 17 (**전부 mug**) |

hinge potential(λ∈{1,2})에서 ESS가 리샘플링 문턱(k/2=8)을 거의 못 넘음. 스모크로
버그 아님 확인(액션 다양성 정상). λ가 스펙 고정({1,2})이라 이 파일럿에서 SMC 스티어링은
사실상 약하게 작동 → **Stage C의 CSR 개선은 상당 부분 선택 규칙(R3a) 효과와 섞임**
(한계로 명시). 이 발견이 round3.5/3.6의 출발점이 된다(`maintable_part4.md`).

### 핵심 발견 ② — 채택 판정

| 후보 | 4쌍 평균 CSR | Δ(P0 물체별 최적 대비) | ±0.05 통과 |
|---|---|---|---|
| **P1, λ=2** | **0.300** | **−0.025** | ✅ 채택 |
| P2, λ=2 | 0.275 | −0.050 | ✅(경계) |
| P1/P2 λ=1, P3 전부 | 0.15~0.23 | −0.10~−0.175 | ❌ |

**P1(가장 단순한 연속 hinge), λ=2 채택.** P2(기하 적응)·P3(체크포인트)가 오히려 낮음.
⚠️ P0 "물체별 최적 λ"는 mug/trigger_sprayer/lotion_pump에 λ 스윕이 없어(있는 값 1개)
비교가 P0에 낙관적 — 한계로 명시.

**miss rate**: P1 0.360 (round2 legacy 0.441 대비 개선). 단 P3가 P1/P2보다 낮지 않음
(mid-checkpoint의 존재 이유였는데 개선 없음).

## Stage D — main table v3 (R4 예고편)

채택 조합 **[R3a + T1 + P1λ2]** 을 기존 데이터에 사후 적용(재생성 없음). CSR:

| pair | Base(A) | Base(C) | BoN-A(R3a+T1) | BoN-C(R3a+T1) | SMC(P0) | SMC(P1λ2) |
|---|---|---|---|---|---|---|
| wineglass | 0.227 | 0.211 | 0.688 | 0.812 | 0.500 | 0.625 |
| flashlight | 0.137 | 0.043 | 0.250 | 0.188 | 0.000 | 0.125 |
| trigger_sprayer | 0.324 | 0.066 | 0.438 | 0.125 | 0.250 | 0.500 |
| lotion_pump | 0.199 | 0.086 | 0.500 | 0.250 | 0.125 | 0.250 |
| mug(hard) | 0.062 | 0.016 | 0.312 | 0.062 | 0.250 | **0.000** |

4/5쌍에서 채택 조합이 유지·개선하지만 **mug는 0.250→0.000 역행**(tau_obj가
sub-FK-resolution 0.72mm인 특수성). mug hard-case 분리 원칙 재확인.

## 남은 한계 → round3.5/3.6로

1. **n_resample≈0**: hinge의 스티어링이 λ∈{1,2}에서 사실상 없음 → "발동하는 λ에서
   SMC가 BoN을 이기는가?"는 미검증. → round3.5(λ 상향 스윕).
2. R3a 채택이 tau_obj(leak) 문턱 하에서 판정됨 → 순서 의존성 검증 필요. → round3.5 Phase 1.
3. P0 물체별 최적 λ 비교의 불공정성(스윕 부재 3쌍).

## 산출물 위치

```
scratch/main/round3/
  round3_report.md                 ← 최상세 (Stage A~D)
  lib/analytic_scores.py           Q1/pen (기존 코드 이식)
  stage_a{0,1,2}_*.py              GT지표통합/Q1pen/선택규칙 → gt_metrics.json, analytic_scores.json, stage_a_selection_results.json
  stage_b{0,1}_*.py                pred마스크·tau_free / T1·T2 비교 → pred_masks_and_thresholds.json, stage_b_results.json
  stage_c_generate.py              P1/P2/P3 생성(reward_mode="hinge")
  stage_c_isaac_eval.py / stage_c{0,1}_*.py / stage_c2_aggregate.py → round3_isaac_results.json, gt_metrics_stage_c.json, analytic_scores_stage_c.json, stage_c_results.json
  stage_d_main_table_v3.py / stage_d_viz.py → main_table_v3.json, viz/index.html
  {pair}/smc_pred_P{1,2,3}_lam{1,2}/{seed}/
scratch/smc/smc_engine.py          reward_mode="hinge"(+mid_checkpoint) 추가 — legacy 불변
```
