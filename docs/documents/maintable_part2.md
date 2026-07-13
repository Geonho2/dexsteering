# AAAI Main Table — Part 2 (Round 2, 정밀 재측정)

> **새 Claude Code 세션에서 이어간다면**: `maintable_part1.md`를 먼저 읽고 이 문서를 이어서 읽을 것. Part 1은 Gate 0부터 main table v1(및 사후 "SMC-A → SMC(decompose-C)" 재프레이밍)까지를 다룬다. 이 문서는 그 다음에 진행된 **round 2**(main table이 드러낸 문제의 진단 + 정밀 재측정, `./scratch/main/round2/`) 내용만 다루며 겹치지 않는다.

## Round 2의 목적

Part 1의 main table(N=4 시드)에서 나온 이상한 패턴들 — 특히 낮은 CSR, pred/oracle 불일치, SMC가 BoN보다 항상 낫지는 않은 현상 — 이 **표본 노이즈인지 구조적 문제인지**를 진단하고, 필요하면 코드를 고쳐서 더 큰 표본(N=16)으로 재측정하는 것이 목표. 정의·상수는 그대로 유지, 선택 규칙은 생성 중 동결하고 변형은 집계 단계에서만 사후 병산.

## Stage 0 — 코드 수정 (전부 `scratch/smc/smc_engine.py`에 적용, 재사용됨)

세 가지 추가/발견:

1. **penalty_events 로깅**: `RewardContext.r_tok()`이 이제 `(r, d_F)`를 반환(보상 계산식 자체는 불변), `smc_generate()`가 매 contact 튜플마다 `{step, link_token, d_F, is_penalty}`를 `log["penalty_events"][particle]`에 기록. `EPS_TOK=0.010`(10mm) 진단 전용 임계값 — reward 가중치에는 영향 없음.
2. **lineage 추적**: `ancestor = np.arange(k)`를 두고 매 resampling마다 `ancestor = ancestor[idx_np]`로 갱신, 최종 `log["final_ancestor"]`/`log["n_unique_ancestors"]` 반환. **mug(hard-case)에서 거의 전 시드가 `n_unique_ancestors=1`(16개 particle 완전 붕괴)** 이라는 극단적 패턴을 발견 — tau_obj가 sub-FK-resolution(0.72mm)이라 초기 몇 스텝만에 weight가 한쪽으로 완전히 쏠리는 것으로 추정.
3. **position_bin_centers off-by-one 버그 발견+수정**: `action_tokenizer.py`의 `position_bin_centers`가 256개 위치 토큰에 대해 255개만 있는 구조적 결함(edge N개→중점 N-1개). 기존 stock 디코드 경로는 이미 `np.clip`으로 방어하지만 `smc_engine.py`의 수동 디코드 루프엔 없었음 — round1까지 짧은 프롬프트만 SMC에 흘려서 우연히 안 걸렸다가, round2에서 처음으로 긴 prompt_C를 SMC proposal에 쓰면서(`smcC_pred`, 아래) 노출됨. 같은 clip을 추가해 해결.

**`prompt_decompose.py`(신규, `scratch/main/round2/lib/`)**: `template_parser.py`(round1부터 존재, 안 쓰이고 있었음)를 실제로 연결. prompt_C → {grip_prompt, avoid part}로 분해, 실패 시 기존 GT target/avoid로 폴백+플래그. **5쌍 중 mug/flashlight만 정상 파싱, 나머지 3쌍은 객체명이 2단어라 파서의 단일-단어 정규식이 실패** — 룰베이스 분해기의 실질적 한계를 정량적으로 확인.

**SMC-C 경로 추가**: 기존 SMC(decompose-C, prompt=grip_prompt만) 외에, prompt_C **전체**를 SMC proposal로 그대로 쓰는 `smcC_pred`를 추가(steering은 동일하게 적용). "분해 없이 원문+steering" vs "분해 후 steering"을 비교하기 위함.

## Track D — round1 데이터만으로의 진단 (재생성 없음)

`scratch/main/round2/diag/metrics_lib.py`(공유 FK/지표 헬퍼, GPU 사용 — round1의 `phase4_2_aggregate.py`와 동일 정의)를 만들어 4개 분석 실행:

- **D-a(선택 headroom)**: 거의 모든 (쌍, pool)에서 "이미 생성된 pool 안 오라클 선택 상한"과 "실제 R0 규칙 CSR" 사이 갭이 0.25~0.75. → round1 main table 저조 원인의 상당 부분이 **생성이 아니라 선택 단계**라는 가설.
- **D-b(R0/R1/R2 규칙 비교)**: 어느 한 규칙도 보편적으로 우월하지 않음(쌍마다 승패가 갈림).
- **D-c(population 결합분포)**: flashlight만 유일하게 P(clean)=0.83 ≫ P(sim-success)=0.19 — avoid 목적함수가 아니라 그립 안정성 자체의 구조적 문제로 추정.
- **D-d(wineglass SMC 감사)**: (1) 코드 대조로 pred/oracle 마스크 swap 버그 없음 확인. (2) round1엔 lineage 데이터가 없어 정확한 재구성 불가(round2 Stage 0-1에서 처음 로깅). (3) **8개 run 전부에서 선택된 particle의 n_gate가 0~1** — gate 조건(n_gate≥3)을 만족하는 particle 자체가 SMC 과정에서 거의 안 만들어졌다는, 선택보다 근본적인 문제.

→ `scratch/main/round2/round2_diagnosis.md`에 기록.

## Stage 2/3 — 본생성(N=16) + Isaac 재평가

5쌍(wineglass/flashlight/trigger_sprayer/lotion_pump/mug) × 시드 0-15 × 5방법(`gen_A`, `gen_C`, `smc_pred`, `smc_oracle`, `smcC_pred`) + λ(lam_plus) 미니 스윕(wineglass+flashlight × λ∈{1,4} × smc_pred × 시드 0-7). `gen_A`/`gen_C`의 시드 0-3은 round1 결과를 심볼릭 링크로 재사용(재생성 안 함). 총 276+32셀, **실패 0건**(스모크 단계의 position-bin 버그 1건은 수정 후 해소). 안전장치: 셀 단위 try/except, `DONE` 마커, `progress.json` heartbeat — 전부 `phase_r2_generate.py`에 구현.

Isaac 평가는 별도 프로세스(`phase_r2_isaac_eval.py`, `.venv-isaacgym`)가 `DONE` 마커를 폴링하며 실시간 채점(round1 `success_rate.py`와 동일 판정, 임계값 불변).

## Stage 4 — 집계 (핵심 발견)

1. **선택 headroom은 N=16에서도 그대로**(`headroom_v2.json`) — D-a의 결론이 노이즈가 아니라 구조적임을 확정.
2. **penalty×violation 교차표**(`diagnostics_v2.json`): 중간 페널티가 **한 번도 안 걸린** particle(n=3503) 중 **44.1%**가 최종 FK-mesh 기준으로는 위반. 토큰 단위 reward(개별 contact 좌표만 체크)가 전체 손 mesh 위반을 절반 가까이 놓친다는 뜻 — SMC가 BoN을 항상 이기지는 못하는 이유에 대한 유력한 설명.
3. **λ 최적값이 쌍마다 다름**: flashlight는 λ=1에서 CSR 0→0.5로 급등(기본값 λ=2보다 훨씬 나음), wineglass는 반대로 기본값이 스윕한 값 중 최선. 전 쌍 공통 λ 고정이 최소 flashlight엔 손해.
4. **R0 vs R1 선택 차이가 실제 결과를 바꿈**: 204개 index-mismatch 중 53개는 CSR 성공/실패가 전환.
5. **SMC-C(원문 그대로+steering)는 어디서도 SMC(decompose-C)나 BoN을 못 이김** — 분해 단계가 이상적 조건에서도 가치를 더한다는 신호.

→ `scratch/main/round2/round2_report.md` + `report_tables_autogen.md`(표 전량, `build_report.py`로 자동생성) + `viz/index.html`(R0 vs R1 3-panel + mismatch 표).

## Stage 5 — 전체 test split 자동 쌍 구성 (최하순위, GPU 유휴 시 실행)

`stage5_pair_builder.py`: DexGYS test split 32개 카테고리 전부를 스캔, OakBase 조인 가능하고 part≥2인 카테고리마다 키워드 휴리스틱(target: handle/grip/stem/hilt, avoid: blade/tip/head/bowl/lens/nozzle/trigger/spout/bit/bulb/jaw/bristle)으로 target/avoid part를 자동 배정하고 tau_obj까지 사전계산 → **25개 쌍**(`eval_set.json`) + seed=777 셔플 순서(`order.json`).

**발견+수정한 버그**: `headphones`/`lightbulb`에서 키워드가 겹쳐 target==avoid(같은 부위를 잡고 동시에 피하라는 모순)가 나왔음 — 이미 키워드가 매칭된 part를 fallback 후보에서 제외하도록 수정.

**주의**: 이 25개 쌍은 사람이 검수한 게 아니라 순수 휴리스틱 산출물이다(예: trigger_sprayer는 자동으로 "trigger" 대신 "nozzle"을 avoid로 골랐음 — 키워드 리스트 순서상 nozzle이 먼저 매치됐을 뿐). 실험에 쓰기 전 사람 검토 필요. 15/25만 tau_obj 계산 성공(나머지는 GT 부족 또는 F_delta 공집합으로 N/A 플래그).

## 산출물 위치

```
scratch/main/round2/
  round2_diagnosis.md       ← Stage 0 버그 + Track D 진단
  round2_report.md          ← Stage 2-4 최종 결과 (이 문서의 핵심 발견 출처)
  report_tables_autogen.md  ← 전체 표 (build_report.py 산출)
  main_table_v2.json, headroom_v2.json, diagnostics_v2.json, round2_isaac_results.json
  eval_set.json, order.json ← Stage 5
  viz/index.html
  lib/{template_parser.py, prompt_decompose.py}
  diag/{metrics_lib.py, d_a_headroom.py, d_b_rule_variants.py, d_c_population.py, d_d_wineglass_audit.py}
  {pair}/{gen_A|gen_C|smc_pred|smc_oracle|smcC_pred|smc_pred_lam1|smc_pred_lam4}/{seed}/samples.json
scratch/smc/smc_engine.py   ← round2에서 수정(penalty_events, lineage, position-bin clip) — round1부터 있던 공유 파일
```

재사용 가능한 스크립트 전체 목록/설명은 `maintable_scripts_reference.md` 참조.
