# AAAI Main Table — Part 1 (GPU day, 2026-07-10)

> **새 Claude Code 세션에서 이어간다면 이 파일을 먼저 읽을 것.** Gate 0부터 Phase
> 4(main table 산출)까지 한 세션에서 끝낸 기록이다. 산출물은 전부
> `./scratch/main/`에 있고, 이 문서는 그걸 다시 읽지 않아도 되게 핵심만 추린 것.
> 원본 세부 문서는 `scratch/main/gate0_report.md`, `phase1_sanity_screen.md`,
> `phase2_stage_screen.md`, `phase2_sphi_iou.md`, `main_report.md`.

## 연구 배경 및 이 라운드의 목표

DextER(Qwen 백본 autoregressive dexterous grasp 모델)는 `"grip the handle"` 같은
긍정 명령은 잘 수행하지만, `"grip the bottle body ... avoid touching the trigger"`
같은 **negative compositional guidance**(prompt C)는 텍스트만으로는 잘 처리하지
못한다. 이 세션의 main contribution은 그런 prompt C를 **inference-time SMC steering**
으로 처리하는 것 — 재학습 없이, 생성 과정에서 forbidden region 근처 contact를
피하도록 particle을 유도한다. 이번 라운드(part 1)의 목표는 AAAI 논문의 main table을
채울 만큼의 쌍(pair)과 지표를 확보하는 것이었다.

## 확정 정의 (변경 금지 — 이하 전부 이 정의를 따름)

- **쌍(pair)** = (객체, part1=쥐는 부위, part2=피해야 할 부위). A/C는 쌍이 아니라
  프롬프트 조건.
- **P1/F/obj** = GT part 라벨(OakBase 조인). 평가는 항상 GT 라벨 사용(leak 아님).
- **F_delta** = `{q ∈ F : d(q, P1) > 5mm}` (고정, delta 스윕 아님).
- **tau_obj** = part1-intent GT의 `min_l d(FK, F_delta)` 분포에서: n≥5 → 25분위수
  (**`/2` 없음** — 계획 문서에 `/2`가 적혀 있던 적이 있으나 실제 계산 코드
  (`phase0_reanalysis.py`/`phase0b_metrics.py`)엔 처음부터 없었음, 문서 오류였을 뿐),
  2≤n<5 → min, n<2 → 10mm 고정+플래그.
- **Violation(a)** = `1[min_l d(FK(a)_l, F_delta) < tau_obj]`.
- **Intent(a)** = `1[n_gate≥3 AND (th 또는 ff distal이 P1 10mm 이내)]`.
- **Success(a)** = `Intent(a) AND NOT Violation(a)`.
- **C(a)** = `{q ∈ obj : d(q, hand_mesh(FK(a))) < 5mm}` (이산 접촉 판정, 5mm 고정).
- **FCR** = `|C∩F|/|C|`, **TCR** = `|C∩P1|/|C|` (C=∅면 FCR=1+플래그) — 이 둘은
  **연속 비율이라 재정의하지 않음**.
- **Avoid(a)** — ⚠️ **이 세션 중 재정의됨**(승인됨, 사유는 아래 "Phase 1 핵심 발견"
  참조): 원래 `1[C∩F_delta=∅]`(5mm 이산)였다가 → **`Avoid(a) := NOT Violation(a)`**
  (tau_obj 연속 기준)로 바뀜.
- **SimSuccess** = 기존 DexGYS Isaac Gym 판정 그대로(6-direction shake test, 파라미터
  변경 없음). **CSR** = `SimSuccess AND Avoid`.
- **선택 규칙(lexicographic, BoN/SMC 공통)**: n_gate≥3 → Violation=0 → F_delta까지
  거리 최대. 무위반 없으면 min-dist 최대 + no-clean-particle 플래그.
- **SMC 구현**: `scratch/smc/smc_engine.py`의 `smc_generate()`/`RewardContext`를
  그대로 재사용(이 세션에서 새로 안 만듦). `r_tok(p) = lam_minus·dn(d(p,F_delta)) −
  lam_plus·dn(d(p,P1))`, lam_minus=5.0/lam_plus=2.0/lam_0=5.0, contact 튜플 완성마다
  reward 갱신, ESS<k/2면 multinomial resampling.
- **inference용 마스크**: `pred`=s_phi(GroundingScorer) 예측, `oracle`=GT OakBase
  라벨. **평가(Violation/Intent/Success/FCR/TCR)는 항상 GT** — 마스크 변수는 선택
  단계(SMC reward, BoN 거리 비교)에만 개입.

## Gate 0 — 데이터 소재 확인 + 어제 결과 검증

- **OakBase GT 라벨**: `/root/data/grounding_cache/{obj_id}.npz`(labels/agreement,
  xyz는 없음) + `/root/data/dexgys_final/data/{obj_id}/xyzc.npy`(같은 순서/길이) 조합.
  원본 조인은 `scripts/build_grounding_cache.py` → OakBase
  `part_*.ply`(k-NN majority vote).
- **DexGYS 언어 annotation**: `train.json`/`test.json`의 `guidance` 필드와 씬별
  `queries.json`이 **내용 동일**(텍스트 완전 일치 확인) — 학습 데이터로더는
  `queries.json`을 읽지만, GT sanity 작업엔 자기완결적인 `train.json`(guidance+
  dex_grasp 동봉)이 더 안전해서 그쪽을 씀.
- **phase1_smc_runs.json 대상**: `OBJ="knife"` (코드에 하드코딩, 추정 아님).
  `scratch/smc_main/`(2026-07-08, 더 최신)을 canonical로 채택.
- **어제 재선택 결과는 스텁이었음**: `retrospective_reselect.py`가
  `min_dist_f_delta=0.010` 하드코딩 + `violation_best=0` 항상 가정. 실제 FK로
  재계산하니 population_success가 8/8~4/8 → **0/8~2/8**로 대폭 하락 — 어제 숫자
  전체 폐기.
- **인프라 취약점 처리**: 여러 스크립트가 참조하던 `negation_probe.py`(모델
  로드/생성 핵심 유틸)가 이전 세션의 임시 scratchpad(git 비추적)에만 있던 걸
  `scratch/main/lib/negation_probe.py`로 정착시키고 전 스크립트의 `sys.path`를
  갱신함.

## Phase 1 — GT sanity + 등급 A 재계산

기존 3쌍(mug/knife/wineglass) + 신규 6쌍(teapot/flashlight/hammer/trigger_sprayer/
cameras/lotion_pump) = 9쌍에 대해 tau_obj, AvoidRate, FCR/TCR, Intent 통과율을
전부 실FK로 재계산.

**핵심 발견 — mug의 AvoidRate=0.000**: 계산 버그가 아니라 순수 기하학적 사실.
mug 손잡이-몸통 경계가 5mm보다 훨씬 좁아서, part1-intent GT 전부가 5mm 이산 접촉
판정(C(a)) 기준으로는 "위반"이 된다. 같은 이유로 wineglass(0.222)/teapot(0.200)/
cameras(0.684)도 낮게 나옴 — **"part1을 잡으면 part2 근처를 지나야 함"이라는 쌍
선정 원칙 자체가, 5mm 고정 임계값 하에서는 좁은 경계를 가진 물체를 구조적으로
탈락시킨다**는 뜻. 반대로 tau_obj가 mm 단위로 작게 나오는 쌍(mug=0.72mm)은
FK 근사 해상도(mesh 샘플링 오차) 이하라 Violation 판정 자체가 노이즈에 가까움.

**승인된 조치 2건** (이 세션 중간에 사용자 승인):
1. **Avoid 재정의**: `Avoid := NOT Violation`(tau_obj 연속 기준)로 변경 — 5mm
   고정 이산 판정 대신, 쌍마다 GT 분포로 보정된 tau_obj를 씀. 결과: 전 쌍이
   ~0.75 근방으로 수렴(25분위수 보정의 정의적 귀결, 각주 처리). FCR/TCR은
   원래대로 5mm 이산 유지(연속 비율이라 문제 없음).
2. **mug → hard-case 강등**: 일반 규칙 **"tau_obj < 2mm → sub-FK-resolution
   플래그, main table 부적격"**을 신설(신규 쌍에도 동일 적용, 실제로 걸리는 건
   mug뿐). mug는 그리드엔 포함하되 main table과 분리된 hard-case 표로 별도 보고.

**등급 A 무대 판정** (기존 32샘플 자산 재사용, `Success_C≤0.25 AND Success_A≥2/16`):
knife=FAIL(무대 아님, 사전 예상과 일치 재확인), wineglass=**PASS**(경계값 정확히
일치, 재생성 생략), mug=FAIL(위 hard-case 사유와 별개로 이 기준으로도 탈락).

## Phase 2 — 신규 쌍 스크리닝 (K=16, seed 0)

teapot/flashlight/hammer/trigger_sprayer/cameras/lotion_pump 각각 prompt A/C ×
16샘플 생성 후 같은 지표로 무대 판정. **3/6 PASS**: flashlight, trigger_sprayer,
lotion_pump. teapot/hammer/cameras는 FAIL(이번 라운드 제외, 영구 배제 아님).
wineglass(Phase 1 PASS) 포함해 총 **4쌍이 무대 확정** → 본 그리드 대상
`{wineglass, flashlight, trigger_sprayer, lotion_pump}` + hard-case `{mug}`.

**s_phi(GroundingScorer) IoU**: 5쌍 전부 P1/F IoU ≥ 0.5(대부분 0.9+, 최저
trigger_sprayer의 F=0.625) — pred 마스크가 GT와 잘 정렬되어 pred/oracle 결과가
main table에서 대체로 근접함(trigger_sprayer는 사실상 동일).

## Phase 3 — 본 그리드 생성

5쌍 × 시드[0,1,2,3] × 4묶음(`gen_A`, `gen_C`, `smc_pred`, `smc_oracle`, 각 16개).
스크리닝에서 이미 만든 seed-0 `gen_A`/`gen_C`(flashlight/trigger_sprayer/
lotion_pump)는 재사용, 나머지는 신규 생성. 저장 구조:
`scratch/main/{pair}/{method}/{seed}/samples.json`.

**인프라 이슈 2건(해결됨)**:
- Gate 0에서 GPU 2,3만 유휴였으나, Phase 3 도중 **GPU 2가 외부(비관련) 프로세스에
  점유**됨 → Track M을 GPU 3로 이전.
- `csdf`/`pytorch_kinematics`가 두 venv(메인 `.venv` Python 3.11, Isaac Gym용
  `.venv-isaacgym` Python 3.8)에서 **같은 소스 디렉터리를 editable install로
  공유**하고 있어서, 한쪽에서 재빌드하면 다른 쪽이 깨지는 문제 발견 →
  `.venv-isaacgym-thirdparty/`에 격리된 소스 복사본을 둬서 영구 해결.

## Phase 4 — Isaac Gym 배치 평가 + 집계

**Isaac Gym 환경(`​.venv-isaacgym`)을 이 머신에 처음부터 새로 빌드**했다
(`docs/documents/table-reproduce.md`의 절차 + 이 하드웨어(Turing TITAN RTX)용 GPU
PhysX 세그폴트 우회 패치 재적용). 드라이버가 CUDA 11.7까지만 지원해서
torch/pytorch3d를 cu121이 아닌 **cu118로 다시 맞춰야** 했음(처음엔 uv가 cu121을
자동 선택해 "driver too old" 에러 발생). 완료 후 `s10122` 객체로 SimSuccess가
정상 반환되는 것까지 확인(63.8% — 기존 문서의 64.6%와 근접, 파이프라인 정상 확인).

모든 저장 샘플(GT 포함) + 새로 만든 Isaac 환경으로 배치 평가 → per-sample
CSR/SimSuccess/AvoidRate/FCR/TCR 집계 → `main_table.json` + `main_report.md`.

## [세션 후반 정정] "SMC-A" → "SMC(decompose-C)" 재프레이밍

table을 다 만들고 나서 사용자가 짚어준 핵심 정정: **SMC의 진짜 목적은 prompt C를
처리하는 것**이다. 의도된 파이프라인은 `prompt C → decompose(grip 지시, avoid
part) → grip 지시를 프롬프트로 + avoid part를 SMC reward 타겟으로 → 생성`이며,
Base(C)(raw C 문장 그대로 DextER에 입력)와 대조되어야 할 대상이다.

**실제 구현**: prompt_A와 prompt_C를 각각 손으로 같은 part1/part2로부터 동시에
작성했고, SMC는 항상 prompt_A + 미리 지정한 avoid part를 사용했다 — **prompt_C
문자열을 실제로 파싱하는 단계는 한 번도 실행되지 않았다.** 레포에 이미
`scratch/prep/template_parser.py`(룰베이스 파서, `"grip the {p1}...avoid the
{p2}"` 패턴)가 있지만 Phase 3에 연결하지 않음.

**결론**: "SMC(decompose-C)" 행의 숫자는 **prompt C를 완벽하게 분해했다고 가정한
성능**이다(분해 오차 0인 이상적 케이스). **분해 단계 자체(LLM 또는
template_parser.py가 임의의 자연스러운 negative guidance를 얼마나 정확히
파싱하는지)는 이번 main table에서 전혀 측정되지 않았다.** 사용자 확인: 이번
라운드는 라벨/설명만 재프레이밍(재생성 없음) — `main_table.json`/`main_report.md`/
`viz/index.html` 전부 `SMC-A`→`SMC(decompose-C)`로 갱신 완료.

## Main Table 요약

행 = `{GT, Base(A), Base(C), BoN-A, BoN-C, SMC(decompose-C)}` (BoN/SMC는
pred·oracle 두 변형, pred=본표), 열 = `CSR | SimSuccess | AvoidRate | FCR`.
전체 수치는 `scratch/main/main_table.json` / `main_report.md` 참조. 요지만:

| pair | 가장 눈에 띄는 결과 |
|---|---|
| **trigger_sprayer** | 가장 깔끔한 성공 사례: BoN-C가 Base(C) 0.062 → CSR **1.000**. pred=oracle 거의 동일. |
| **wineglass** | BoN-A가 Base(A)/(C) 0.062 → CSR **0.500**. |
| **lotion_pump** | BoN-A는 0.078→0.500이지만, **SMC(decompose-C)는 0.000**으로 BoN보다 못함 — steering이 항상 이득은 아님을 보여주는 반례. |
| **flashlight** | 전 방법 CSR=0 — AvoidRate는 만점인데 SimSuccess(물리 안정성)가 0이라 CSR이 죽는 패턴. 원인 불명, 플래그만. |
| **mug(hard-case)** | SMC(decompose-C, pred)만 CSR>0(0.250), 나머지 전부 0 — steering이 유일하게 통하는 신호지만 N=4(시드) 노이즈일 수 있어 결론 유보. |

**표본 크기 주의**: BoN/SMC 행은 시드 4개(N=4)에서 각 1개씩 뽑은 point
estimate — std 0.4~0.5인 셀이 많아 방향성으로만 읽을 것.

## 남은 한계 / 다음에 할 것 (part 2 후보)

1. **분해 단계 미검증** (위 재프레이밍 섹션) — `template_parser.py` 또는 LLM 기반
   decompose를 실제로 prompt_C 문자열에 돌려서 SMC에 연결하고, 분해 정확도 자체를
   측정하는 게 이 연구의 실제 contribution을 증명하는 데 필요.
2. **SMC 중간 진단 로그 미수집**: `phase3_main_grid.py`가 `smc_generate()`의
   `log["r_tok_events"]`(particle별 중간 페널티 이력)를 저장 안 해서, "중간
   페널티 횟수 × 최종 Violation" 교차표를 못 만듦. 재실행 시 저장하도록 수정 필요.
3. **flashlight 이상 신호**: AvoidRate 만점인데 SimSuccess=0 원인 미규명.
4. **teapot/hammer/cameras**: 이번 라운드에서 무대 FAIL로 본 그리드 제외됐지만
   영구 배제는 아님 — 재검토 여지 있음.
5. **N=4(시드) 한계**: 통계적으로 얇음. 논문용이면 시드 수를 늘리는 걸 고려.
6. Isaac Gym 환경(`.venv-isaacgym`)은 이제 이 머신에 상시 존재하므로, part 2부터는
   Phase 4용 환경 재구축이 필요 없음.

## 산출물 위치

```
scratch/main/
  gate0_report.md, gate0_4_reselection.json
  phase1_1_pairs.md, phase1_2_gt_sanity.{py,json}, phase1_2_avoid_redef.json
  phase1_3_grade_a_recompute.py, phase1_3_grade_a.json
  phase1_sanity_screen.md
  phase2_m1_generate.py, phase2_m2_m3_stage.py, phase2_stage_screen.md, phase2_stage_results.json
  phase2_m4_sphi_masks.py, phase2_sphi_masks.json, phase2_sphi_iou.md
  phase3_main_grid.py, phase3_smc_diagnostics.json
  {pair}/{gen_A|gen_C|smc_pred|smc_oracle}/{seed}/samples.json   (5쌍 × 4시드)
  phase4_isaac_eval.py, phase4_isaac_results.json
  phase4_2_aggregate.py, main_table.json
  phase4_3_viz.py, build_viz_artifact.py, viz/index.html (+ 15 PNG)
  main_report.md   ← 가장 상세한 최종 보고서
  lib/negation_probe.py   ← 정착된 모델 로드/생성 유틸(여러 스크립트가 공유)
.venv-isaacgym/, .venv-isaacgym-thirdparty/   ← 이번에 새로 구축된 Isaac Gym 환경
```
