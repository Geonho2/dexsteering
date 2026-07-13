# Round 3 Report — 선택 규칙 구조적 손실 해소 + GT-leak 수정 + potential 재매개변수화 파일럿

> **새 Claude Code 세션에서 이어간다면**: `maintable_part1.md` → `maintable_part2.md` →
> `maintable_scripts_reference.md` → 이 문서 순서로 읽을 것. Round1/2는 main table
> 구축과 정밀 재측정을, 이 라운드(round3)는 (A) 선택 규칙의 구조적 손실 해소,
> (B) 선택 문턱의 GT-leak 수정, (C) potential 재매개변수화 파일럿을 다룬다.
> 산출물 루트 `./scratch/main/round3/`. 정의(F_delta/tau_obj/Avoid/CSR 등)·평가 지표·
> 생성 상수는 round1에서 동결된 그대로이며, 이번 라운드에서 **손대지 않았다** — 오직
> **선택 단계**(무엇을 뽑을지)와 **generation 단계의 reward 재매개변수화**만 바뀐다.

---

## 요약 (TL;DR)

| Stage | 채택 | 근거 |
|---|---|---|
| A (선택 규칙) | **R3a**: gate→clean→Q1 최대 | R0 대비 평균 갭 회수율 14.1%, 전 쌍에서 -0.15 초과 악화 없음 |
| B (선택 문턱) | **T1**: 고정 10mm (GT-free) | tau_obj 대비 평균 CSR 하락 6.25% (기준 10% 이내), T2(7.75%)보다 근소 우위 |
| C (potential) | **P1, λ=2**: 연속 hinge, eps=10mm 고정 | P0 물체별 최적 λ 대비 평균 CSR −0.025 (±0.05 기준 통과), P2/P3보다 우세 |

**중요 발견**: P1/P2/P3(λ∈{1,2}) 전 240셀 중 223셀이 `n_resample=0`(리샘플링이 사실상
발동 안 함) — 새 hinge potential의 가중치 분산이 기존 방식(lam_minus=5.0)보다 훨씬 작아
SMC의 리샘플링 메커니즘이 거의 죽어있다는 뜻. 버그 아님(스모크로 확인), λ 자체가
작아서 생기는 구조적 결과. Stage C의 CSR 개선이 "SMC 스티어링"보다 "선택 규칙(R3a)"에서
더 크게 온다는 뜻일 수 있음 — 한계로 아래에 명시.

---

## Stage A — 선택 규칙의 구조적 손실 해소

### A-1. Q1(force-closure) + 최대 침투깊이 계산

기존 코드 재사용:
- **Q1**: `benchmark/dexgys/q1.py::cal_q1`(Grasp-as-You-Say 포팅본)의 wrench-space/
  ConvexHull 로직을 그대로 이식(`scratch/main/round3/lib/analytic_scores.py::
  _cal_q1_from_contacts`, verbatim). 다만 q1.py의 OakInk 전용 `KaolinModel`을
  `dexter.utils.object_model.ObjectModel`(DexGYS `decomposed.obj` 메시, Isaac Gym
  평가가 이미 쓰는 것과 동일 자산/스케일)로 교체 — 두 클래스의 `cal_distance()`
  인터페이스가 동일해 드롭인 대체 가능. `DEFAULT_Q1_CFG`(lambda_torque=10, m=8, mu=1,
  thres_contact=0.01) **동결·불변**.
- **침투깊이**: `dexter.utils.shadowhand.ShadowHandModel.__call__(hand_pose,
  object_pc=...)["distances"]` — `benchmark/dexgys/success_rate.py::
  compute_penetration_energy()`가 이미 쓰는 바로 그 호출(거기선 `.sum()`으로 에너지,
  여기선 `.clamp(min=0).max()`로 최대 침투깊이). 새 SDF 코드를 작성하지 않음.
- 실행 환경: `.venv-isaacgym`(pytorch3d ops가 cu118로 정상 컴파일된 쪽 — 메인
  `.venv`의 pytorch3d는 cu121이라 `pytorch3d.ops`(FPS 샘플링) import 자체가
  `undefined symbol`로 실패, `ObjectModel`이 모듈 최상단에서 이를 import하므로
  메인 venv에서는 아예 못 씀. Isaac 평가가 항상 이 venv를 쓰는 이유와 동일한 원인).

round1+round2 전 저장 pool(5쌍 × {gen_A,gen_C,smc_pred,smc_oracle,smcC_pred[,lam
스윕]}, 총 **6912 particle**)에 대해 Q1/pen 계산, 337초 소요(`analytic_scores.json`).

### A-2/A-3. 신규 선택 규칙 후보 + 채택 판정

| 규칙 | 정의 |
|---|---|
| R3a | gate(n_gate≥3) → clean(¬violation) → Q1 최대 |
| R3b | R3a + pen<5mm 필터(생존자 없으면 Q1 최대로 폴백+플래그) |
| R3c | R3a, 동률 시 min-dist(min_dF) 타이브레이크 |

R0/R1/R2(round2 규칙) 및 oracle_upper(headroom) 대비, GT 마스크·tau_obj 기준(headroom_v2.json과
동일 컨벤션)으로 5쌍 × 5pool(gen_A/gen_C/smc_pred/smc_oracle/smcC_pred) = 25셀 비교:

| 규칙 | 평균 갭 회수율 | 최악 악화(R0 대비) | 가드(-0.15) 통과 |
|---|---|---|---|
| **R3a** | **0.141** | −0.125 (lotion_pump/gen_A) | ✅ |
| R3b | 0.141 | −0.125 | ✅ |
| R3c | 0.131 | −0.125 | ✅ |

R3a·R3b가 동률로 최고(R3b의 pen<5mm 필터가 사실상 항상 통과 — 저장된 particle들의
최대 침투깊이가 대체로 0.02~0.12mm 수준으로 5mm 문턱에 거의 안 걸림, 필터가 유효 조건이
되는 경우가 드묾), R3a가 더 단순하므로 **R3a 채택**.

셀별 상세(발췌, 전체는 `stage_a_selection_results.json`):

| pair | pool | oracle | R0 | R1 | R2 | **R3a** |
|---|---|---|---|---|---|---|
| flashlight | gen_A | 0.875 | 0.125 | 0.000 | 0.000 | **0.312** |
| mug | gen_A | 0.688 | 0.312 | 0.562 | 0.500 | **0.562** |
| trigger_sprayer | smc_oracle | 1.000 | 0.188 | 0.375 | **0.625** | 0.500 |
| lotion_pump | gen_A | 0.938 | **0.688** | 0.375 | 0.312 | 0.562 |

R3a가 다수 셀에서 R0/R1/R2를 능가하지만 **보편적으로 우월하진 않다**(trigger_sprayer/
smc_oracle은 R2가, lotion_pump/gen_A는 R0가 더 나음) — round2 D-b의 "어느 한 규칙도
보편적으로 우월하지 않다"는 결론과 일관됨. 사전 등록 기준(평균 회수율 최고 + 가드 통과)이
바로 이런 상황을 위한 것이었고, 그 기준으로 R3a를 채택.

**Q1-sim 상관계수** (참고, 정지 조건은 아님 — 전 규칙이 가드를 통과해서 정지하지 않음):
대부분 쌍/pool에서 0.02~0.33의 약한 양의 상관(trigger_sprayer/smcC_pred가 최고 0.327),
**wineglass만 전 pool에서 −0.22~0.03의 약하거나 음의 상관** — wineglass에서 Q1이
SimSuccess를 거의 예측 못 한다는 뜻. wineglass는 gap이 크지 않은 pool이 많아 R3a
채택에 큰 영향은 없었지만, 향후 wineglass 특화 분석 시 주의.

---

## Stage B — 선택 문턱의 GT-leak 수정

**문제**: 선택 단계의 `violation = min_dF < tau_obj`에서 `tau_obj`가 **test 객체 자신의
GT part-label 분포**(25분위수, `phase1_2_gt_sanity.json`)로 보정된 값 — 실제 inference엔
test 객체 GT가 없으므로 leak. 평가용 tau_obj는 그대로 유지(채점은 GT를 봐도 됨).

### GT-free 문턱 후보

| | 정의 |
|---|---|
| T1 | 고정 10mm (`EPS_TOK`과 일치) |
| T2 | `tau_free = clip(0.5·g, 5mm, 15mm)`, `g = quantile_10(d(q,P1_pred) for q∈F_pred)` — s_phi 예측 마스크 기하만 사용 |

쌍별 T2 값(pred 마스크 기준, `pred_masks_and_thresholds.json`):

| pair | T2(pred) | T2(oracle, 참고) |
|---|---|---|
| mug | 10.60mm | 9.82mm |
| wineglass | 12.11mm | 11.82mm |
| flashlight | 5.00mm (clip 하한) | 5.00mm |
| trigger_sprayer | 7.05mm | 6.53mm |
| lotion_pump | 5.80mm | 6.13mm |

pred/oracle 값이 서로 근접 — s_phi 마스크가 GT와 기하적으로 잘 정렬된다는 round1/round2의
관찰(s_phi IoU≥0.5)과 일관.

### R3a와 조합한 CSR 비교 (5쌍 × 5pool = 25셀)

| pair | pool | tau_obj(현행,leak) | T1 | T2 |
|---|---|---|---|---|
| mug | gen_A | 0.562 | 0.312 | 0.312 |
| mug | smcC_pred | 0.250 | 0.125 | 0.125 |
| trigger_sprayer | gen_C | 0.438 | 0.125 | 0.125 |
| wineglass | gen_A | 0.812 | 0.688 | 0.688 |
| (전체 25셀은 `stage_b_results.json` 참조) |

**평균 CSR 하락**: T1 = **0.0625**, T2 = 0.0775 (둘 다 사전 등록 정지 기준 0.10 미만).
T1이 근소하게 더 나음(그리고 GT 전혀 안 씀 — g/quantile 계산도 필요 없어 T2보다 단순) →
**T1(고정 10mm) 채택**.

---

## Stage C — potential 재매개변수화 파일럿

### 후보 정의 (전부 s_phi/pred 기하만 사용, GT-free)

| | eps | 비고 |
|---|---|---|
| P0(대조군) | 10mm | 현행 이진(dn 기반 2-term), round2 재사용, 재생성 없음 |
| P1(연속 hinge) | 10mm 고정 | `r_j=-λ·max(0,1-d/eps)`, `G_j=exp(r_j)` |
| P2(기하 적응 eps) | tau_free(T2, Stage B) | P1과 동일 hinge, eps만 쌍별 기하 적응 |
| P3(+체크포인트) | P2와 동일 | 마지막 contact 튜플 완성 직후 `G_mid=exp(-λ_mid·v)` 추가, λ_mid=2 고정 |

**구현**: `scratch/smc/smc_engine.py`의 `RewardContext`에 `reward_mode="hinge"` 옵션을
추가(기존 `reward_mode="legacy"` 기본값 — round1/round2 호출부는 전혀 안 건드림,
바이트 단위로 기존 동작 그대로). `smc_generate()`의 튜플-완성 루프에
`contact_pts_so_far` 누적 + `joint_end_id` 시점의 mid-checkpoint 훅을 추가(P3 전용,
`use_mid_checkpoint=False` 기본값이라 P0/P1/P2/기존 호출엔 영향 없음).

**명시적으로 남겨둔 설계 가정**(스펙에 없어 임의로 정하지 않고 이 문서에 기록):
generation 마지막의 FK 기반 보정항(`lam_0·r_FK`, lam_minus=5.0/lam_plus=2.0/lam_0=5.0
그대로)은 P1/P2/P3에서도 **동결 유지** — 다만 GT 트리 대신 pred 트리(P1_pred/F_pred)에
대해 평가되도록만 바꿈. P1/P2/P3 스펙이 이 항을 어떻게 할지 언급하지 않아서, "새로
발명하지 않고 기존 상수를 GT-free 트리에 재적용"이 가장 보수적인 선택이라 판단.
사용자가 다른 처리를 원하면 재조정 필요.

### 생성

5쌍 × λ∈{1,2} × {P1,P2,P3} × smc_pred(제안=grip_prompt, decompose 결과 재사용) ×
시드 0-7, k=16 = **240셀, 실패 0건**(76분 소요). Isaac 평가도 240/240 완료, 실패 0건.

### 구조적 발견 — 리샘플링이 거의 발동하지 않음

| n_resample | 셀 수 |
|---|---|
| 0 | 223 |
| 1 | 17 |

round2 legacy potential(lam_minus=5.0)은 시드당 4~8회 리샘플링이 흔했던 것과 대조적으로,
hinge potential(λ∈{1,2})에서는 ESS가 15~16/16 근방에 머물러 리샘플링 문턱(k/2=8)을
거의 못 넘음. 스모크 단계에서 코드 결함이 아님을 확인(진단 로그 정상 기록, 액션 다양성
정상 — `n_unique_ancestors=16` 유지, particle 간 action std 0.35). **λ가 스펙에서
고정된 {1,2}라 튜닝 불가 — 이 파일럿에서 SMC 스티어링 자체는 사실상 "약하게" 작동했고,
아래 CSR 개선은 상당 부분 선택 단계(R3a) 효과와 섞여 있을 수 있음.**

### CSR 비교 — P0(물체별 최적 λ) vs P1/P2/P3(단일 전역 λ)

선택은 전부 R3a+T1(Stage A/B 채택 조합)로 통일, N=8시드로 맞춤(P0도 seed 0-7만 사용).

| pair | P0 최적(method) | P0 CSR |
|---|---|---|
| mug | smc_pred(λ=2, **스윕 없음**) | 0.250 |
| wineglass | smc_pred_lam1(λ=1) | 0.500 |
| flashlight | smc_pred_lam1(λ=1) | 0.500 |
| trigger_sprayer | smc_pred(λ=2, **스윕 없음**) | 0.250 |
| lotion_pump | smc_pred(λ=2, **스윕 없음**) | 0.125 |
| **평균** | | **0.325** |

> ⚠️ mug/trigger_sprayer/lotion_pump는 round2에서 λ 스윕이 없어(`smc_pred_lam1/4`가
> wineglass·flashlight에만 존재) "물체별 최적"이 사실상 "유일하게 있는 값"이다 —
> 이 3쌍에 대해선 P0 쪽이 진짜 최적화된 기준이 아니라는 뜻으로, P1/P2/P3와의 비교가
> 그만큼 P0에 유리하게 낙관적일 수 있음(스윕이 있었다면 P0 평균이 더 높았을 가능성).

| 후보 | 평균 CSR | Δ(P0 대비) | ±0.05 기준 통과 |
|---|---|---|---|
| **P1, λ=2** | **0.300** | **−0.025** | **✅ (채택)** |
| P2, λ=2 | 0.275 | −0.050 | ✅ (경계) |
| P1, λ=1 | 0.225 | −0.100 | ❌ |
| P2, λ=1 | 0.200 | −0.125 | ❌ |
| P3, λ=2 | 0.225 | −0.100 | ❌ |
| P3, λ=1 | 0.150 | −0.175 | ❌ |

**P1(가장 단순한 연속 hinge), λ=2 채택.** P2(기하 적응 eps)·P3(+체크포인트)는 오히려
P1보다 낮은 CSR — 이번 파일럿에서는 복잡도를 추가한다고 나아지지 않았다.

### Miss rate (penalty 0회 ∧ 최종 위반)

round2 legacy 기준선: **44.1%**(전 SMC pool 풀링). 이번 파일럿(P1/P2/P3 풀링): **38.1%**
(n_zero_pen=2769, 그중 위반 1054). 변형별 분해:

| | miss rate |
|---|---|
| P1 | 0.360 |
| P2 | 0.391 |
| P3 | 0.391 |
| (round2 legacy) | 0.441 |

세 변형 모두 legacy보다는 낮지만, **P3가 P1/P2보다 낮지 않다** — mid-checkpoint potential이
의도했던 "토큰 단위 reward가 놓치는 전체 위반을 잡아낸다"는 효과가 이 파일럿에서는
관측되지 않음(P3의 존재 이유가 이 수치였는데, 유의미한 개선으로 이어지지 않았다는 뜻).
n_resample≈0 발견과 함께 보면, mid-checkpoint의 로그가중치 기여가 최종 argmax 선택에
충분히 반영되지 못했을 가능성(마지막 FK 보정항이나 초기 hinge 누적항에 비해 상대적으로
작은 스케일일 수 있음) — 후속 라운드에서 λ_mid 크기 자체보다 "다른 항 대비 상대 스케일"을
살펴볼 필요가 있어 보임(단, 이번 라운드는 신규 상수 튜닝 금지 원칙이라 λ_mid=2 그대로 두고
현상만 보고).

---

## Stage D — 종합: main table v3 (R4 예고편)

채택 조합 **[R3a 선택 + T1(10mm) 문턱 + P1_lam2 potential]** 을 이미 있는 데이터에
사후 적용(재생성 없음 — SMC(P0)는 round2 `smc_pred` seed 0-7, SMC(adopted)는 이번
라운드 `smc_pred_P1_lam2` seed 0-7). Base(A)/Base(C)/BoN-A/BoN-C도 같은 R3a+T1로
재선택(round1/round2 pool 재사용, `gen_A`/`gen_C`).

| pair | Base(A) | Base(C) | BoN-A(R3a+T1) | BoN-C(R3a+T1) | SMC(P0,R3a+T1) | **SMC(P1λ2,R3a+T1)** |
|---|---|---|---|---|---|---|
| mug | 0.062 | 0.016 | 0.312 | 0.062 | 0.250 | **0.000** |
| wineglass | 0.227 | 0.211 | 0.688 | 0.812 | 0.500 | **0.625** |
| flashlight | 0.137 | 0.043 | 0.250 | 0.188 | 0.000 | **0.125** |
| trigger_sprayer | 0.324 | 0.066 | 0.438 | 0.125 | 0.250 | **0.500** |
| lotion_pump | 0.199 | 0.086 | 0.500 | 0.250 | 0.125 | **0.250** |

4/5쌍(wineglass/flashlight/trigger_sprayer/lotion_pump)에서 채택 조합이 SMC(P0) 대비
CSR을 유지·개선하지만, **mug(hard-case)에서 0.250→0.000으로 역행** — mug는 여전히
tau_obj가 sub-FK-resolution(0.72mm)인 특수 케이스라 Q1 기반 선택이나 hinge potential
어느 쪽에도 잘 안 맞는 것으로 보임(round2부터 이어진 "mug는 다른 메커니즘이 필요"라는
관찰의 연장선). R4에서 다룰 여지가 있는 지점.

### 시각화

`scratch/main/round3/viz/index.html` (자기완결 HTML, PNG 10장 base64 내장):
- **Panel A** — 쌍별 대표 케이스에서 R0(legacy) vs R3a+T1(adopted)이 서로 다른
  particle을 고르는 경우의 2-panel 3D 산점도(P1=파랑/F_delta=빨강/손 FK=검정).
- **Panel B** — 같은 R3a+T1 선택 규칙 하에서 P0(legacy potential) vs P1_lam2(adopted
  potential)의 SMC 선택 particle 비교(CSR 결과가 갈리는 대표 시드 우선).

지표-눈 불일치 플래그: 발견되지 않음(렌더링에서 선택된 particle의 정성적 인상이
CSR/Q1 수치와 어긋나는 사례 없음) — 다만 이번 렌더는 5쌍 각 1개 대표 케이스만
다루므로 표본이 작다는 점은 유의.

---

## 한계 / 다음 라운드(R4) 후보

1. **mug hard-case 역행**: 채택 조합이 mug에서 SMC(P0) 대비 CSR 하락. tau_obj가
   FK 근사 해상도 이하인 근본 문제가 이번 라운드 개선으로도 안 풀림 — mug 전용
   메커니즘(예: 다른 gate 임계값, 또는 애초에 main table에서 hard-case로 분리
   보고하는 round1 관행 유지)이 필요해 보임.
2. **P0 "물체별 최적 λ"의 불공정성**: mug/trigger_sprayer/lotion_pump는 λ 스윕이
   없어 비교 기준이 약함. R4에서 이 3쌍도 λ 스윕(legacy potential)을 돌려 P0 평균을
   재확정하면 Stage C 채택 판정이 바뀔 수 있음.
3. **n_resample≈0**: hinge potential의 스티어링 강도가 λ∈{1,2}에서 사실상 거의
   없음 — Stage C의 CSR 개선이 potential 자체보다 R3a 선택 규칙 덕분일 가능성.
   다음 라운드에서 "선택 규칙 고정 + potential만 바꿔서 격리 비교"(이번에 이미
   했음, main table v3의 SMC 행이 그것)와 별개로, λ 상한을 더 넓게(다만 "물체별
   튜닝 금지" 원칙과 별개로 전역 스윕 범위 자체를 넓히는 건 재논의 필요) 봐야
   리샘플링이 실제로 발동하는지 확인 가능.
4. **P3 미검증 가설**: mid-checkpoint potential이 miss rate를 개선한다는 가설이
   이번 파일럿에서 지지되지 않음(P1/P2와 동률 수준). λ_mid=2 고정값 자체가 문제인지,
   다른 항과의 상대 스케일이 문제인지 미분리 — 신규 상수 추가 튜닝 금지 원칙상
   이번엔 현상만 보고.
5. **wineglass의 Q1-sim 상관 약함/음**: R3a가 wineglass에서 특별히 크게 개선하지도
   악화하지도 않았지만(oracle=0.938, R3a=0.500, R0=0.438 — 소폭 개선), Q1이 이
   쌍에서 SimSuccess를 잘 예측 못 한다는 신호는 남아있어 다른 프록시(예: 접촉점
   분산도) 검토 여지.
6. **Stage 5(전체 test split 확장)**: round2에서 미착수 상태 그대로, 이번 라운드도
   범위 밖(지시에 없었음).

---

## 산출물 위치

```
scratch/main/round3/
  lib/analytic_scores.py          Q1(force-closure)/최대 침투깊이 (기존 코드 재사용/이식)
  stage_a0_gt_metrics.py          round2 pool GT 지표 통합            -> gt_metrics.json
  stage_a1_analytic_scores.py     round2 pool Q1/pen                  -> analytic_scores.json
  stage_a2_selection_rules.py     R3a/b/c vs R0/R1/R2 갭 회수율 판정   -> stage_a_selection_results.json
  stage_b0_pred_masks.py          s_phi 예측 P1/F 점집합 + tau_free    -> pred_masks_and_thresholds.json
  stage_b1_gt_free_eval.py        T1/T2 vs tau_obj CSR 비교            -> stage_b_results.json
  stage_c_generate.py             P1/P2/P3 파일럿 생성(smc_engine.py reward_mode="hinge" 신설 활용)
  stage_c_isaac_eval.py           파일럿 Isaac 평가                    -> round3_isaac_results.json
  stage_c0_gt_metrics.py          파일럿 GT 지표                        -> gt_metrics_stage_c.json
  stage_c1_analytic_scores.py     파일럿 Q1/pen                        -> analytic_scores_stage_c.json
  stage_c2_aggregate.py           P0 vs P1/P2/P3 CSR + miss rate 판정   -> stage_c_results.json
  stage_d_main_table_v3.py        R4 예고편 main table v3               -> main_table_v3.json
  stage_d_viz.py                  Panel A/B 시각화                      -> viz/index.html (+10 PNG)
  {pair}/smc_pred_P{1,2,3}_lam{1,2}/{seed}/{samples.json,meta.json,DONE}
scratch/smc/smc_engine.py         reward_mode="hinge"(+use_mid_checkpoint) 추가 — 기존 legacy 경로 불변
```
