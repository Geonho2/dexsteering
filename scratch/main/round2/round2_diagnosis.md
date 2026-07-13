# Round 2 — Diagnosis Report (Stage 0 + Track D)

**작성 시점**: Track G(본생성, Stage 2)가 GPU 0에서 아직 진행 중인 상태에서 먼저 저장. 산출물 루트 `./scratch/main/round2/`. round1 데이터는 재생성하지 않음(D-a/b/c/d 전부 round1 저장 샘플 + Isaac 결과만 사용).

---

## Stage 0 — 코드 수정 + 스모크: 통과 (버그 1건 발견·수정)

### 0-1. r_tok_events / penalty_events 저장
`smc_engine.py`에 `log["penalty_events"][b]` (튜플별 `{step, link_token, d_F, is_penalty}`, `is_penalty = d_F < EPS_TOK(10mm)`)와 lineage 추적(`log["final_ancestor"]`, `log["n_unique_ancestors"]`)을 추가. **reward 계산식(r_tok) 자체는 안 건드림** — `r_tok()`이 이제 `(r, d_F)`를 반환하도록만 확장, 반환되는 `r` 값은 이전과 동일. 스모크로 교차표 계산 가능 확인(아래 "긴급 발견" 참조).

### 0-2. template_parser 연결
`scratch/main/round2/lib/prompt_decompose.py`가 `scratch/prep/template_parser.py`(룰베이스, 단어 하나만 캡처하는 `\w+` 정규식)를 감싸서, 파싱 실패/미매핑 시 기존 GT target/avoid로 폴백 + 플래그. **5쌍 중 2쌍만 정상 파싱**:

| pair | parse_ok | fallback | 사유 |
|---|---|---|---|
| mug | True | No | — |
| flashlight | True | No | — |
| wineglass | False | Yes | `no_pattern_match`(객체명이 "wineglass"지만 prompt_A 구조가 "To grasp a wineglass, use N fingers..." 패턴이라 4개 정규식 중 어느 것도 매칭 안 됨) |
| trigger_sprayer | False | Yes | `no_pattern_match`(객체명 "trigger sprayer"가 2단어라 정규식의 단일-단어 캡처가 실패) |
| lotion_pump | False | Yes | 위와 동일 이유("lotion pump" 2단어) |

**이건 그 자체로 의미있는 결과입니다**: 룰베이스 분해기는 객체명이 한 단어인 경우에만 동작 — 실전에서 이 파서를 그대로 프로덕션에 쓰면 대부분의 자연스러운 compositional guidance를 못 받아냅니다. LLM 기반 분해로 교체할 근거가 되는 정량적 증거.

### 0-3. SMC-C 경로 추가 — **버그 발견 + 수정**

스모크 중 `smcC_pred`(proposal 프롬프트를 전체 prompt_C로 두는 첫 시도) 첫 샘플에서 크래시:
```
IndexError: index 255 is out of bounds for axis 0 with size 255
  at smc_engine.py: p = bin_centers[pos_buf[b]]
```

**원인**: `action_tokenizer.py`의 `position_bin_centers`는 `(edges[:-1]+edges[1:])/2` (경계 N개 → 중점 N-1개)로 만들어져 256개 위치 토큰에 대해 **255개**만 있음. 기존 stock 디코드 경로(`decode_token_ids_to_position`, `action_tokenizer.py:598`)는 이미 `np.clip(idx, 0, len(bin_centers)-1)`으로 이걸 방어하는데, `smc_engine.py`의 수동 SMC 디코드 루프만 그 클립이 없었음. round1까지 `smc_pred`/`smc_oracle`는 항상 짧은 "grip the X" 프롬프트만 썼는데, 이번에 처음으로 긴 prompt_C 전체를 SMC proposal에 흘려보내면서(모델 출력 분포가 달라짐) 처음으로 이 경계 토큰이 샘플링되어 잠복해 있던 버그가 드러남.

**수정**: stock 경로와 동일한 `np.clip`을 smc_engine.py에도 추가(상수·정의 변경 없음, 기존 코드베이스 관행을 그대로 복제). 재스모크 통과, 이후 Stage 2 전체 실행에서 동일 오류 재발 없음(95개 셀 완료 시점 기준 실패 0건, 아래 참조).

### 통합 스모크 (mug, seed 0)
전 셀(gen_A/gen_C 재사용, smc_pred, smc_oracle, smcC_pred) 통과. `penalty_events`/`n_unique_ancestors` 정상 저장 확인.

---

## Track D — CPU/round1-only 진단

### D-a. 선택 headroom — **가장 중요한 발견**

각 (쌍, pool, 시드)에서 "오라클 선택"(이미 생성된 pool 안에서 SimSuccess∧Avoid를 만족하는 particle이 하나라도 있으면 그걸 뽑았다고 가정한 CSR 상한) vs 실제 R0 규칙이 뽑은 CSR:

| pair | pool | oracle_upper | rule(R0) | **gap** |
|---|---|---|---|---|
| mug | gen_A | 0.500 | 0.000 | **0.500** |
| mug | gen_C | 0.500 | 0.000 | **0.500** |
| mug | smc_pred | 0.750 | 0.250 | **0.500** |
| mug | smc_oracle | 0.500 | 0.000 | **0.500** |
| wineglass | gen_A | 0.750 | 0.500 | 0.250 |
| wineglass | gen_C | 1.000 | 0.250 | **0.750** |
| wineglass | smc_pred | 1.000 | 0.250 | **0.750** |
| wineglass | smc_oracle | 0.750 | 0.000 | **0.750** |
| flashlight | gen_A | 0.750 | 0.000 | **0.750** |
| flashlight | gen_C | 0.500 | 0.000 | 0.500 |
| flashlight | smc_pred | 0.250 | 0.000 | 0.250 |
| flashlight | smc_oracle | 0.250 | 0.250 | 0.000 |
| trigger_sprayer | gen_A | 1.000 | 0.500 | 0.500 |
| trigger_sprayer | gen_C | 1.000 | 1.000 | 0.000 |
| trigger_sprayer | smc_pred/oracle | 1.000 | 0.500 | 0.500 |
| lotion_pump | gen_A/smc_pred/oracle | 0.75~1.00 | 0.0~0.5 | 0.25~0.75 |

**요지**: 거의 모든 셀에서 갭이 0.25~0.75. **이미 생성된 particle pool 안에 성공 사례가 상당수 존재하는데, 현재 선택 규칙(R0: gate→clean→min-dist 최대)이 그걸 못 뽑고 있습니다.** 이건 "생성 품질이 나쁘다"가 아니라 "선택이 나쁘다"는 뜻 — round1 main table의 낮은 숫자들 상당수가 생성이 아니라 선택 단계의 손실일 가능성이 높습니다. trigger_sprayer의 gen_C/flashlight의 smc_oracle처럼 gap=0인 셀(선택이 이미 최선)도 있어, 쌍/pool마다 편차가 큽니다.

### D-b. 선택 규칙 변형(R0/R1/R2) 병산

R1(gate→clean→max n_gate, 동률 시 min-dist)과 R2(동률 시 min FCR)를 같은 pool에 적용:

- **개선되는 경우**: mug/gen_A(R0 0.000→R1,R2 0.250), flashlight/gen_A(R0 0.000→R2 0.250), trigger_sprayer/gen_A(R0 0.500→R1,R2 0.750), lotion_pump/smc_pred(R0 0.000→R1,R2 0.250)
- **악화되는 경우**: trigger_sprayer/smc_pred(R0 0.500→R1,R2 0.000!), lotion_pump/gen_A(R0 0.500→R1 0.250→R2 0.000)
- **무변화**: 나머지 다수 셀

**결론**: 어느 한 규칙이 보편적으로 우월하지 않습니다. n_gate를 우선하는 R1/R2는 "접촉을 많이 만드는" 쪽을 선호하게 되는데, 이게 오히려 위반 위험을 늘리는 쌍(trigger_sprayer)도 있습니다. round2_report.md에서 3벌 표를 병기하는 이유가 바로 이것 — 단일 "더 나은 규칙"은 없고 쌍마다 다릅니다.

### D-c. Population 결합분포 — flashlight의 구조적 문제 재확인

| pair | pool | P(clean) | P(sim-success) | P(둘 다) |
|---|---|---|---|---|
| mug | gen_A | 0.156 | 0.547 | 0.031 |
| mug | gen_C | 0.078 | 0.609 | 0.031 |
| wineglass | gen_A | 0.375 | 0.516 | 0.172 |
| wineglass | gen_C | 0.312 | 0.609 | 0.203 |
| **flashlight** | **gen_A** | **0.828** | **0.188** | **0.141** |
| **flashlight** | **gen_C** | **0.484** | **0.109** | **0.078** |
| trigger_sprayer | gen_A | 0.469 | 0.641 | 0.344 |
| trigger_sprayer | gen_C | 0.188 | 0.594 | 0.094 |
| lotion_pump | gen_A | 0.328 | 0.516 | 0.156 |
| lotion_pump | gen_C | 0.172 | 0.406 | 0.016 |

flashlight만 유일하게 **P(clean) >> P(sim-success)** (0.83 vs 0.19) — 나머지 쌍은 대체로 비슷하거나 sim-success가 더 높습니다. 즉 flashlight particle 대부분은 F_delta를 잘 피하지만(clean), 물리 시뮬레이션에서 잡지를 못합니다(안정성 문제) — main_report.md에서 플래그했던 "AvoidRate 만점, SimSuccess=0" 패턴이 gen_A/gen_C 레벨에서도 독립적으로 확인됩니다. **이건 selection이나 avoid 목적함수의 문제가 아니라, flashlight 객체의 그립 자체(형상/파지 안정성)가 근본적으로 어렵다는 신호**로 보입니다(결론 아님, 신호).

### D-d. wineglass smc_oracle 감사

**(1) 코드 대조 — 버그 없음.** `phase3_main_grid.py`를 직접 읽어 확인: `P1`=target GT(pred/oracle 공통, 애초에 마스크 변수가 아님), `F_gt`=avoid GT→`ctx_oracle`, `F_pred`=s_phi 예측→`ctx_pred`, `("smc_pred", ctx_pred), ("smc_oracle", ctx_oracle)` 페어링 모두 정상. Swap이나 라벨 뒤바뀜 없음.

**(2) G_j 발동/lineage — round1 데이터로는 정확한 재구성 불가.** round1 `phase3_smc_diagnostics.json`엔 `resample_steps`/`boundary_steps_count`/`ess_history`만 있고 스텝별 resample 인덱스나 penalty 이벤트가 없어(round2 Stage 0-1에서 처음 추가됨) 정확한 `n_unique_ancestors`를 round1 run에 대해 계산할 수 없습니다. 대신 있는 값만 보면: 8개 run 전부 `n_resample=4~8`, `boundary_steps=6~15` — 매 run마다 최소 4번은 resampling이 발동. **round2가 wineglass smc_oracle을 16시드 신규 생성 중이라(Stage 2), 정확한 lineage 수치는 그 데이터로 이 문서에 추가하겠습니다.**

**(3) 선택된 particle 지표 — 예상 밖의 핵심 발견.** 8개 run(smc_pred 4 + smc_oracle 4) **전부**에서 선택된 particle의 `n_gate`가 **0 또는 1**입니다(7/8이 0):

```
smc_pred  seed0: selected n_gate=0   smc_oracle seed0: selected n_gate=0
smc_pred  seed1: selected n_gate=0   smc_oracle seed1: selected n_gate=0
smc_pred  seed2: selected n_gate=1   smc_oracle seed2: selected n_gate=0
smc_pred  seed3: selected n_gate=0   smc_oracle seed3: selected n_gate=0
```

즉 선택 규칙의 1단계 게이트(`n_gate>=3`)를 만족하는 particle이 wineglass SMC pool에는 **거의 없었고**, 매번 "무위반 fallback"(gate 통과자가 없을 때 min-dist 최대)으로 떨어진 겁니다. 이건 D-a에서 확인한 "선택이 나쁘다"는 진단을 한 단계 더 파고든 결과: wineglass는 선택 규칙의 문제라기보다, **애초에 gate 조건(n_gate>=3)을 만족하는 particle 자체가 SMC 과정에서 거의 안 만들어진다**는 훨씬 근본적인 문제로 보입니다. (오라클 선택 시 headroom이 0.75까지 나온 건, gate를 안 넘겨도 우연히 sim-success가 나올 수 있다는 뜻이지 — gate 자체는 여전히 잘 안 걸리는 상태.)

---

## 긴급/보너스 발견 — mug의 극단적 lineage 붕괴 (Stage 2 실시간 로그)

D-d는 원래 wineglass를 감사 대상으로 지정했지만, Stage 2 진행 중 실시간으로 훨씬 뚜렷한 패턴이 mug(hard-case)에서 나타났습니다. mug의 16시드 전체에서 `smc_pred`/`smc_oracle` 대부분이 **`n_unique_ancestors=1`** — 16개 particle이 시작부터 끝까지 하나의 조상으로 완전히 붕괴합니다(예외적으로 `n_unique_anc=2~3`인 시드가 소수 있음). mug는 tau_obj=0.72mm(sub-FK-resolution hard-case)라 거의 모든 위치가 "위반에 가깝게" 평가되고, 그 결과 초기 몇 스텝 만에 weight 분포가 한쪽으로 완전히 쏠려 resampling이 다양성을 거의 즉시 소거하는 것으로 보입니다(결론 아님, round2 데이터로 정량화 예정).

---

## Stage 2/3 진행 상황 (본 문서 작성 시점)

- Track G(GPU 0): mug(완주, 실패 0) → wineglass(진행 중, seed ~14/16) → flashlight/trigger_sprayer/lotion_pump 대기. 셀 실패 0건(스모크 단계의 position-bin 버그 1건은 수정 후 재시도로 해소, progress.json에 이력만 남음).
- 1번째 쌍(mug) 완주 후 ETA 로그: **21분/쌍 페이스, 전체 예상 완료 ~105분(생성 시작 기준 18:12경)**, λ 스윕(wineglass+flashlight × λ∈{1,4} × 8시드) 별도 추가 소요.
- Isaac 소비자(GPU 3): 완료 마커 폴링하며 정상적으로 실시간 채점 중, 실패 0건.

## 다음 단계

1. Stage 2/3 계속 진행(자동), 완료되는 대로 Stage 4(집계 스크립트, main table v2/진단 v2/headroom v2/시각화)를 데이터가 준비되는 쌍부터 순차 실행.
2. round2 wineglass smc_oracle 데이터 도착 시 D-d (2)+(3)를 round2 수치로 갱신(이 문서에 추가 절 형태로).
3. D-a/D-b가 드러낸 "선택이 생성보다 더 큰 병목" 가설은 round2의 새 SMC pool(k=16, seed 0-15, 훨씬 큰 표본)에서도 유지되는지 Stage 4 headroom v2에서 재검증.
