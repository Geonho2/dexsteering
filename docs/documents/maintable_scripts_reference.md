# Main Table 실험 스크립트 참조 (재사용 가이드)

> **새 Claude Code 세션에서 이어간다면**: `maintable_part1.md`/`maintable_part2.md`가 "무엇을 왜 했는지" 서사라면, 이 문서는 "어떤 스크립트가 뭘 하고 어떻게 다시 쓰는지"에 대한 카탈로그다. 전부 `/workspace/dexter/scratch/main/`(round1) 또는 `/workspace/dexter/scratch/main/round2/`(round2) 아래에 있다. **모든 스크립트는 저장된 GT/샘플/Isaac 결과에 의존하므로, 실행 전 `main_table.json`/`phase1_2_gt_sanity.json`/`phase4_isaac_results.json` 등 관련 JSON이 존재하는지 확인할 것.**

## 공용 라이브러리 (다른 스크립트들이 import함)

### `scratch/main/lib/negation_probe.py`
모델 로드 + 생성 핵심 유틸. `DATA_ROOT`, `DEVICE`, `load_model()`(DextER checkpoint+전처리/후처리 변환 로드), `build_batch()`(point cloud+prompt→배치 텐서), `load_oakbase_part_points(category, name)`(OakBase part mesh 포인트+라벨 로드), `generate_chunked()`. **원래 이전 세션의 임시 scratchpad에만 있던 걸 여기로 정착시킨 것** — 이후 스크립트는 전부 여기서 import. `CHECKPOINT_DIR` 환경변수로 체크포인트 교체 가능(기본 `checkpoints/dexter_repo_fixed`).

### `scratch/feasibility/compute_metrics.py`
FK 유틸의 원조. `build_link_local_points(hand_model)`(링크별 로컬 mesh 포인트 서브샘플), `fk_link_points(hand_model, actions, link_local)`(28차원 action → 링크별 world 좌표 FK), `CONTACT2FRAME`(contact 토큰 링크명 → pytorch_kinematics 프레임명 매핑), `DISTAL_LINKS`, `PRIMARY_A_LINKS`. **거의 모든 지표 계산 스크립트가 여기서 FK 함수를 가져다 씀.**

### `scratch/smc/smc_engine.py`
SMC(Sequential Monte Carlo) 스티어링 엔진. `RewardContext`(P1/F/tau_obj 기반 reward 계산, `r_tok(p)`→`(reward, d_F)`, `fk_stats(actions)`), `smc_generate(model, preprocess, action_tok, pc6, prompt, k, reward_ctx, seed, ...)`가 핵심 진입점 — contact 튜플 완성마다 reward 갱신, ESS<k/2면 resampling, 최종 argmax-weight particle 선택. **round2에서 3가지 추가**: (1) `log["penalty_events"][particle]`(튜플별 `{step, link_token, d_F, is_penalty}`, 재생성 없이 진단 가능), (2) `log["final_ancestor"]`/`log["n_unique_ancestors"]`(lineage collapse 추적), (3) `position_bin_centers` 인덱싱에 `np.clip` 추가(off-by-one 버그 수정, 긴 prompt 사용 시 필수). **이 파일 하나를 고치면 이걸 import하는 모든 생성 스크립트에 반영됨.**

### `scratch/main/round2/lib/template_parser.py`
룰베이스 prompt 파서(`scratch/prep/template_parser.py`의 복사본). `RuleBasedParser().parse(prompt)` → `ParseResult(obj, grasping_part, forbidden_part, pattern_id, parse_ok)`. **한계**: 정규식이 객체명/부위명을 단어 하나(`\w+`)로만 캡처 — 2단어 객체명(예: "trigger sprayer")이나 다단어 부위명에서 실패한다. 프로덕션에 쓰려면 LLM 기반 분해로 교체 필요.

### `scratch/main/round2/lib/prompt_decompose.py`
위 파서를 감싸서 `decompose(pair_name, obj_display_name, prompt_C, known_target, known_avoid, category_part_vocab)` → `DecomposeResult(grip_prompt, resolved_target, resolved_avoid, used_fallback, fallback_reason, ...)`. 파싱 실패나 부위명 미매핑 시 `known_target`/`known_avoid`로 폴백 + 이유 기록. **부위명은 캡처된 단어가 `category_part_vocab`의 canonical 이름에 substring으로 포함되는지로 매칭**(예: "bulb"→"bulb_and_reflector").

### `scratch/main/round2/diag/metrics_lib.py`
지표 계산 공유 헬퍼(round1 `phase4_2_aggregate.py`의 로직을 재사용 가능하게 뽑아냄). `PAIRS`(5쌍의 scene/category/name/target/avoid 하드코딩 딕셔너리), `load_pair_geometry(pair)`(P1/F/F_delta/KDTree 로드), `compute_metrics(actions, geom, tau_obj)` → 샘플별 `{n_gate, violation, intent, success, avoid, min_dF, FCR, TCR}`. **`DEVICE` 상수가 파일 상단에 하드코딩되어 있음(`"cuda:0"`) — `CUDA_VISIBLE_DEVICES`로 물리 GPU를 고르고 이 값은 항상 논리 인덱스 0으로 둘 것.**

---

## Round 1 — 파이프라인 스크립트 (Gate 0 → Phase 4)

| 스크립트 | 역할 | 핵심 함수/산출물 |
|---|---|---|
| `gate0_4_recompute.py` | 어제(스텁) 결과를 실제 FK로 재검증 | knife 4시드×8particle 재계산 → `gate0_4_reselection.json` |
| `phase1_2_gt_sanity.py` | 9쌍 GT sanity(페어링/tau_obj/AvoidRate/FCR/TCR/Intent) | `phase1_2_gt_sanity.json`(전 후속 스크립트가 tau_obj 조회하는 원천) |
| `phase1_3_grade_a_recompute.py` | 등급 A(mug/knife/wineglass) 무대 판정 재계산 | `phase1_3_grade_a.json` |
| `phase2_m1_generate.py` | 신규 6쌍 스크리닝 생성(K=16, seed 0) | `{pair}/gen_A|gen_C/0/samples.json` |
| `phase2_m2_m3_stage.py` | 스크리닝 지표+무대 판정 | `phase2_stage_results.json`, `phase2_stage_screen.md` |
| `phase2_m4_sphi_masks.py` | s_phi(GroundingScorer) 예측 마스크 IoU | `phase2_sphi_masks.json` |
| `phase3_main_grid.py` | **본 그리드 생성**(5쌍×4시드×4방법: gen_A/gen_C/smc_pred/smc_oracle) | `{pair}/{method}/{seed}/samples.json`, `phase3_smc_diagnostics.json` |
| `phase4_isaac_eval.py` | Isaac Gym 배치 평가(`.venv-isaacgym`에서 실행) | `phase4_isaac_results.json` — `success_rate.py`의 `run_simulation`/`compute_penetration_energy`를 직접 import해서 재사용(원본 파일은 안 건드림) |
| `phase4_2_aggregate.py` | **main table 집계**(CSR/SimSuccess/AvoidRate/FCR, BoN/SMC 선택 규칙 적용) | `main_table.json`, `main_report.md` |
| `phase4_3_viz.py` | 쌍별 3-panel(GT/Base(C) 실패/SMC 성공) matplotlib 시각화 | `viz/*.png` |
| `build_viz_artifact.py` | 위 PNG들을 base64로 심어 자기완결 HTML 생성 | `viz/index.html`(다운로드 없이 단독 실행 가능) |

**재사용 팁**: `phase3_main_grid.py`가 사실상 이 실험 전체의 템플릿 — 새 쌍을 추가하려면 `PAIRS` 딕셔너리에 `scene/category/name/target/avoid/prompt_A/prompt_C`만 추가하면 동일 구조로 생성된다.

## Round 2 — Stage별 스크립트

| 스크립트 | Stage | 역할 |
|---|---|---|
| `phase_r2_generate.py` | 0+2 | **본생성 v2**: gen_A/gen_C(시드 0-3은 round1 심볼릭 링크로 재사용)+smc_pred/smc_oracle(decompose-C)+smcC_pred(원문+steering), 시드 0-15, λ스윕 포함. 셀 단위 try/except+`DONE`마커+`progress.json`으로 재개 가능. `--smoke`(1쌍 1시드) / `--full`(전체) 플래그. |
| `phase_r2_isaac_eval.py` | 3 | `DONE` 마커 폴링 → 신규 셀만 Isaac 평가(round1과 동일 판정) → `round2_isaac_results.json` 증분 저장. 무한 루프(폴링), 수동 종료 필요. |
| `diag/d_a_headroom.py` | 1(D-a) | 선택 headroom(오라클 상한 vs 실제 R0 CSR) — round1 데이터로 |
| `diag/d_b_rule_variants.py` | 1(D-b) | R0/R1/R2 선택 규칙 사후 병산 — round1 데이터로 |
| `diag/d_c_population.py` | 1(D-c) | population 결합분포 P(clean)/P(sim-success) — round1 데이터로 |
| `diag/d_d_wineglass_audit.py` | 1(D-d) | wineglass SMC 선택 particle 상세 감사 — round1 데이터로 |
| `stage4_main_table_v2.py` | 4 | **main table v2**: R0/R1/R2 × pred/oracle, 시드=단위 부트스트랩 95% CI. `select()`/`bootstrap_ci()` 함수가 핵심 — 다른 규칙 추가하려면 `select()`에 분기만 추가하면 됨. |
| `stage4_diagnostics_v2.py` | 4 | [penalty횟수×violation] 교차표(라운드2 신규 로그 사용), λ스윕 비교표 |
| `stage4_headroom_v2.py` | 4 | headroom v2 — d_a를 N=16 전체 pool(smcC_pred 포함)로 재실행 |
| `stage4_viz.py` | 4 | R0 vs R1 선택 particle 3-panel + CSR mismatch 케이스 표 |
| `build_report.py` | 4 | `main_table_v2.json`/`headroom_v2.json`/`diagnostics_v2.json` → 마크다운 표 자동 생성(`report_tables_autogen.md`) — 손으로 표 옮기다 생기는 오류 방지용, **표 형식 바꾸려면 이 파일만 고치면 됨** |
| `stage5_pair_builder.py` | 5 | DexGYS test split 전체 스캔 → OakBase 조인 가능 카테고리 자동 쌍 구성(키워드 휴리스틱) + tau_obj 사전계산 → `eval_set.json`/`order.json`(seed=777 셔플) |

---

## 재사용 시 유의사항

1. **GPU 지정**: 모든 스크립트가 `CUDA_VISIBLE_DEVICES=N python ...` 형태로 실행되도록 만들어졌고, 내부에서는 `"cuda"` 또는 `"cuda:0"`(재매핑된 논리 인덱스)만 참조한다. 물리 GPU를 고르는 건 항상 환경변수로 할 것.
2. **Isaac Gym 스크립트는 `.venv-isaacgym`(Python 3.8)에서, 나머지는 메인 `.venv`(Python 3.11)에서 실행**. 두 venv의 `thirdparty/csdf`, `thirdparty/pytorch_kinematics`는 각각 독립된 소스 복사본(`.venv-isaacgym-thirdparty/`)을 쓰도록 격리되어 있음 — 절대 한쪽 venv에서 이 두 패키지를 다시 빌드해 다른 쪽을 덮어쓰지 말 것(과거 이 문제로 Track M이 깨진 적 있음, `maintable_part1.md` 참조).
3. **정의/상수는 손대지 않는 게 원칙**: `tau_obj` 계산식(25분위수, `/2` 없음), `F_delta`(5mm), `Avoid:=NOT Violation`(승인된 재정의), `N_GATE_THRESH=3`, `INTENT_P1_THRESH=10mm`, `C_A_THRESH=5mm` 등은 여러 스크립트에 중복 하드코딩되어 있다(`metrics_lib.py`, `phase4_2_aggregate.py` 등) — 하나를 바꾸면 전부 찾아서 바꿔야 함. 향후 리팩터링 여지가 있는 부분.
4. **`smc_engine.py`는 공유 파일**이므로 여기 수정하면 round1/round2 양쪽 생성 스크립트(`phase3_main_grid.py`, `phase_r2_generate.py`) 모두에 영향을 준다.
5. 대부분의 스크립트는 **재실행 시 기존 산출물을 덮어쓴다**(멱등성 없음) — `phase_r2_generate.py`만 `DONE` 마커로 재개 가능하게 설계됨.

---

## Round 3~4 — 스크립트 카탈로그 (part3/4/5 대응)

> round1/2와 달리 round3+는 각 라운드가 자체 `*_report.md`에 스크립트별 설명을 담고 있어,
> 여기서는 **재사용 빈도 높은 것만** 추린다. 전체는 각 라운드 report + 스크립트 docstring 참조.

### 공유 파일 확장
- `scratch/smc/smc_engine.py`: round3에서 `reward_mode="hinge"`(+`use_mid_checkpoint`),
  round3.6에서 `reward_mode="hinge_bi"`(`hinge_lm`/`hinge_lp` 별도 필드) 추가. **기본값
  `legacy`는 바이트 단위 불변** — round1/2 호출부 영향 없음. hinge_bi의 FK-보정항은
  여전히 lam_minus/lam_plus(5.0/2.0)를 쓰고, 토큰 reward만 hinge_lm/hinge_lp를 쓴다.
- `scratch/main/round3/lib/analytic_scores.py`: Q1(force-closure, `benchmark/dexgys/q1.py`
  이식)/최대 침투깊이. **`.venv-isaacgym`에서만 동작**(메인 venv pytorch3d.ops import 실패).
  round3p6/round4가 그대로 import해 재사용.
- `scratch/main/round2/diag/metrics_lib.py`: round3+ 전 라운드가 `compute_metrics`/
  `load_pair_geometry`/`fk_all`을 계속 재사용.

### 재사용 팁 (자주 쓰는 패턴)
| 스크립트 | 라운드 | 왜 다시 쓰나 |
|---|---|---|
| `round3/stage_a2_selection_rules.py` | 3 | `select_r3a/b/c`·갭 회수율 판정 — 새 선택 규칙 추가 시 분기만 추가 |
| `round3/stage_b0_pred_masks.py` | 3 | s_phi pred P1/F 점집합 + tau_free(T1/T2) → `pred_masks_and_thresholds.json`. round3.6/round4가 이 JSON을 그대로 조회(GroundingScorer 재실행 불필요) |
| `round3/stage_c_isaac_eval.py` | 3 | Isaac 배치 평가 템플릿(method prefix만 바꿔 round3p6/round4가 복제) |
| `round3p6/phase1_replay_gate.py` | 3.6 | **저장 데이터로 potential 발동성 예측**(생성 0원). self-val이 stored ess_history를 0.0 오차로 재현 → 새 potential 후보 스크리닝에 재사용 가능 |
| `round3p5/phase4_d5_budget.py` | 3.5 | BoN@k 예산 곡선 → `bon_budget_curve.json`. round4 D5가 그대로 재사용 |
| `round4/decomposer.py` | 4 | 캐시 우선 LLM 분해기(API 경로 구현됨). `ANTHROPIC_API_KEY` 주면 `--refresh`로 `source="api"` 재생성 |
| `round4/phase3_main_table_v4.py` | 4 | main table 사후 재계산 — 행/선택 규칙 추가 시 여기만 수정 |

### 유의 (round3+ 추가분)
6. **GPU venv 규칙 심화**: Q1/pen(`analytic_scores.py`)·Isaac 평가는 반드시
   `.venv-isaacgym`, GroundingScorer(s_phi)·생성·FK 지표는 메인 `.venv`. 한 오케스트레이터가
   두 venv를 번갈아 호출(예: `round3p6/run_r3p6.sh`).
7. **멱등 재개**: round3.6/round4의 생성·오케스트레이터는 셀 단위 `DONE` 마커 + `progress.md`
   타임스탬프 + `BLOCKED_{phase}.md`/`FAILED_*.md` 컨벤션으로 nohup 무인 재개 가능.
8. **동결 상수의 단일 출처화 시도**: round4 `frozen_settings.json`/`FROZEN.md`가 전 상수를
   한 곳에 모으고 "물체별 상수 0개"를 자동 검사 — 향후 리팩터링의 기준점.
