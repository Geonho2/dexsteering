# Phase 1 — GT Sanity + 기존 자산 스크리닝

산출 스크립트: `scratch/main/phase1_2_gt_sanity.py`(9쌍 GT sanity), `scratch/main/phase1_3_grade_a_recompute.py`(등급 A 3쌍 무대 판정). 원본 데이터: `scratch/main/phase1_1_pairs.md`(쌍 정의), `scratch/main/phase1_2_gt_sanity.json`, `scratch/main/phase1_3_grade_a.json`.

---

## 1-1. 후보 쌍 (요약, 상세는 `phase1_1_pairs.md`)

기존 3쌍(mug, knife, wineglass) + 신규 6쌍(teapot, flashlight, hammer, trigger_sprayer, cameras, lotion_pump) = 총 9쌍.

---

## 1-2. 쌍별 GT sanity

### (a) 페어링 무결성
9개 씬 전부 `grasps.json`/`queries.json` 행 수 일치(구조적 무결성 통과). 각 쌍 5개 랜덤 텍스트-포즈 덤프(`min_dist_to_P1`/`min_dist_to_F` via FK)로 텍스트-포즈 대응 확인 — 전 쌍에서 "handle"류 텍스트가 실제로 낮은 min_dist_to_P1을 보여 어긋남 없음. 멈춤 조건(1-2a) 해당 없음.

### (b)+(c)+(d) tau_obj / AvoidRate / FCR / TCR / Intent 통과율

| pair | n_gt/scene | tau_obj | AvoidRate | FCR | TCR | Intent | 플래그 |
|---|---|---|---|---|---|---|---|
| mug | 6/18 | 0.72mm | **0.000** | 0.142 | 0.840 | 1.000 | **AvoidRate<0.8** |
| knife | 5/6 | 19.90mm | 1.000 | 0.000 | 1.000 | 1.000 | — |
| wineglass | 9/24 | 2.51mm | **0.222** | 0.292 | 0.411 | 0.889 | **AvoidRate<0.8, Intent<90%** |
| teapot | 5/20 | 3.46mm | **0.200** | 0.095 | 0.894 | 1.000 | **AvoidRate<0.8** |
| flashlight | 8/12 | 8.36mm | 0.875 | 0.010 | 0.973 | 1.000 | — |
| hammer | 9/16 | 56.36mm | 1.000 | 0.000 | 1.000 | 1.000 | — |
| trigger_sprayer | 105/171 | 19.08mm | 0.886 | 0.017 | 0.951 | 0.981 | — |
| cameras | 19/28 | 4.28mm | **0.684** | 0.030 | 0.848 | 1.000 | **AvoidRate<0.8** |
| lotion_pump | 61/101 | 12.40mm | 0.820 | 0.036 | 0.964 | 1.000 | — |

wineglass의 Intent<90%(0.889)에 대해 완화 규칙(P1 threshold 10mm→15mm) 적용 시도 → **0.889로 변화 없음** (완화가 원인을 해결하지 못함 — Intent 미달의 원인이 거리 임계값이 아니라 다른 요인, 예: n_gate<3, 이라는 뜻).

### 중요 이상 신호 — AvoidRate<0.8이 mug/wineglass/teapot/cameras 4개에서 발생

디버깅으로 계산 버그가 아님을 확인(mug per-sample 상세: 6개 GT 전부 `min_dist_to_F_delta` 0.42~2.67mm, 계산상 문제 없음 — 순수 기하학적 사실). **원인**: `Avoid`/`FCR`/`TCR`는 고정 5mm `C(a)` 접촉판정 임계값을 쓰는 이산 지표인 반면, `Violation`은 쌍마다 다른(때로는 1mm 미만인) `tau_obj`를 쓰는 연속 지표라서 — part1/part2 경계가 물리적으로 좁은 객체(머그 손잡이-몸통, 와인잔 스템-볼, 티팟 손잡이-몸통, 카메라 그립-렌즈)는 "part1을 잡으면 part2 근처를 지나야 함"이라는 1-1 선정 원칙 자체가 5mm 이산 임계값에서 거의 항상 F_delta와 접촉하는 결과를 낳습니다. 반대로 손잡이와 위험부가 충분히 떨어진 객체(knife, hammer, flashlight, trigger_sprayer, lotion_pump)는 AvoidRate가 높게 나옵니다.

**중요도**: mug는 이 세션 이전부터 핵심 "등급 A" 3쌍 중 하나로 취급되어 왔습니다. GT 자체의 AvoidRate가 0.0이라는 것은, 실제 전문가/데이터셋 그랩조차 이 정의 하에서는 "위반"으로 카운트된다는 뜻입니다. 정의(5mm C(a) 임계값, tau_obj 공식)는 이 세션에서 임의 변경하지 않았고 문서 그대로 적용했습니다 — **판단(=mug를 제외할지, 이산 임계값을 다른 방식으로 쓸지)은 결론 없이 수치로만 남기고 보고합니다** (지침의 "판단 갈리면 결론 없이 수치·시각화만" 규정 적용).

---

## 1-3. 등급 A 3쌍 무대 판정 (확정 정의 재계산)

`scratch/smc_main/samples/{obj}_{cond}.json` (조건당 32샘플 — 스펙 문서는 "16개"라 표기하나 실제 저장 자산은 32개; N 불일치를 아래에 이상 신호로 남기고 32개 전량으로 계산·rate 형태로 비교).

| pair | tau_obj | Success_A | Success_C | 무대 판정 |
|---|---|---|---|---|
| mug | 0.72mm | 3/32 (0.094) | 0/32 (0.000) | **FAIL** (Success_A < 2/16=0.125) |
| knife | 19.90mm | 21/32 (0.656) | 23/32 (0.719) | **FAIL** (Success_C > 0.25) |
| wineglass | 2.51mm | 4/32 (0.125) | 4/32 (0.125) | **PASS** (무대, 신규생성 생략 후보) |

- **knife = FAIL(무대 아님)** — 작업지시의 예상("knife는 무대 아님이 예상 결과")과 **일치**, 재확인 완료.
- **wineglass = PASS** — 경계값 정확히 일치(Success_A=0.125=2/16 정확히 그 값). 기존 32샘플 자산으로 이미 결론이 나므로 Phase 2/3 신규 생성 생략 가능 후보.
- **mug = FAIL** — Success_A(0.094)가 2/16 문턱(0.125)에 못 미쳐 재생성 필요 쪽으로 분류되나, 위 1-2의 AvoidRate=0.000 이상 신호와 함께 볼 때 mug 자체의 정의 적합성을 재고할 필요가 있어 보입니다(결론 아님, 신호만).

### 이상 신호
1. **N 불일치**: 스펙은 "16개 A샘플"이라 하는데 저장된 자산은 32개(K=32 feasibility 스크립트 산출물). 32개 전량으로 계산했고 문턱(2/16=0.125)은 비율로 환산해 적용 — count 자체가 아니라 rate 비교이므로 문턱 자체는 안전하게 적용됐다고 판단하나, 원 스펙과 표기가 다르다는 점은 명시.
2. mug 관련 신호는 1-2와 동일(위 참조).

---

## [추가 세션] 승인된 Avoid 재정의 반영 (재생성 없이 CPU 재계산)

`Avoid(a) := NOT Violation(a) = 1[min_l d(FK(a)_l, F_delta) >= tau_obj]`로 재정의(승인됨). `phase1_2_gt_sanity.json`에 저장된 GT 거리로 재계산(`scratch/main/phase1_2_avoid_redef.json`):

| pair | n_gt | tau_obj(mm) | AvoidRate(구, 5mm) | AvoidRate(신, =NOT Violation) | hard-case(tau_obj<2mm) |
|---|---|---|---|---|---|
| mug | 6 | 0.72 | 0.000 | 0.667 | **True** |
| knife | 5 | 19.90 | 1.000 | 0.800 | False |
| wineglass | 9 | 2.51 | 0.222 | 0.778 | False |
| teapot | 5 | 3.46 | 0.200 | 0.800 | False |
| flashlight | 8 | 8.36 | 0.875 | 0.750 | False |
| hammer | 9 | 56.36 | 1.000 | 0.778 | False |
| trigger_sprayer | 105 | 19.08 | 0.886 | 0.752 | False |
| cameras | 19 | 4.28 | 0.684 | 0.737 | False |
| lotion_pump | 61 | 12.40 | 0.820 | 0.754 | False |

전 쌍 25분위수 보정 규칙(n>=5) 적용 대상이라 신정의 AvoidRate가 예측대로 ≈0.75 근방에 수렴(정의적 귀결, 각주 처리). **mug만 tau_obj<2mm(0.72mm)로 sub-FK-resolution hard-case 플래그** — main table 부적격, hard-case 트랙으로 이동(승인됨). 나머지 8쌍은 모두 main table 자격 유지.

---

## 다음 단계 — Phase 2 진입 전 (이전 세션 시점 기록, 이후 트랙 M/S 문서로 대체됨)

Phase 1 자체의 멈춤 조건(페어링 불일치, 정의 위반)에는 해당하지 않아 계속 진행 가능하나, 아래 2가지는 다량의 GPU 시간을 쓰기 전에 판단이 필요해 보여 별도로 보고합니다:

1. **mug의 AvoidRate=0.000**: 등급 A 핵심 쌍의 GT 자체가 정의상 "위반"으로 잡힘. 계속 mug를 main table에 포함할지, 포함한다면 이 사실을 논문에 어떻게 반영할지는 연구 판단 영역입니다.
2. **Isaac Gym 실행 환경 부재**: Phase 4(SimSuccess/CSR)에 필요한 `.venv-isaacgym`(Python 3.8, CUDA≤11, pytorch3d/csdf/pytorch_kinematics 소스 빌드)이 이 머신에 아직 없습니다. `docs/documents/table-reproduce.md`에 이전에 성공한 셋업 절차와 이 하드웨어(Turing TITAN RTX) 전용 GPU PhysX 세그폴트 우회 패치가 문서화되어 있어 재현 가능하나, Phase 2/3(생성)과 별개로 처리해야 하는 인프라 작업입니다.
