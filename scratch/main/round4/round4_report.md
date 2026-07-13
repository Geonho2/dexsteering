# Round 4 — 서사 재조준 확정 + main table v4 (교수 검토용)

## ⬛ 1페이지 요약

**Headline 파이프라인**: `LLM decompose(prompt C → grip A + avoid part) → BoN-A proposal(k=16, T=4.0) → R3a+T1 검증자 선택(gate → clean@10mm → max Q1)`. 채점은 GT·tau_obj 동결, mug는 hard-case 분리.

**핵심 수치 (main table v4, N=16 시드, CSR, mug 제외 4쌍 평균)**:

| 행 | CSR(4쌍 avg) |
|---|---|
| GT | **0.642** |
| Base(A) | **0.222** |
| Base(C) | **0.102** |
| BoN-C(R3a+T1) | **0.344** |
| BoN-A(R3a+T1) [ours] | **0.469** ← ours |
| BoN-A(oracle mask) [*] | **0.469** |
| oracle-selection upper [headroom] | **0.938** |

- **BoN-A(ours) 0.469** 로 Base(A) 0.222·Base(C) 0.102·BoN-C 0.344 를 크게 상회. 즉 [prompt A + 검증자 선택]이 [원문 C를 그대로 넣기]보다 명확히 낫다.
- **s_phi pred = oracle mask (둘 다 0.469)** — 예측 마스크 선택이 GT 마스크 선택 대비 손실 0.
- 남은 상한(headroom 0.938)은 **생성이 아니라 선택**의 여지 — R5 이후 과제.
- SMC 3라운드(퇴화→발동 복원→발동 후 패배)는 분석 섹션으로 재조준: 발동시켜도 다양성 붕괴(16→5)로 CSR ↓(0.200→0.150), 예산상 SMC@16 ≈ BoN@2.

### ✅ 승인 필요 항목 체크리스트 (내일 컨펌)

- [ ] **(a) SMC → 분석 섹션 재조준** — 근거: round3p6 D2(SMC −0.125 vs BoN-A) / D5(≈BoN@2).
- [ ] **(b) LLM 분해기 5쌍 출력** (아래 V2 표) — 특히 rule-based가 실패했던 신규 3쌍(wineglass/trigger_sprayer/lotion_pump)의 분해가 의도와 맞는지 확정.
- [ ] **(b′) 분해 캐시 출처 = `manual_claude_session`** (API 키·SDK 부재, `BLOCKED_phase1.md`). 표준 키 제공 시 `decomposer.py`로 temperature=0 재현 → `source="api"` 재생성. **키 제공 승인 필요.**
- [ ] **(c) mug hard-case 분리 보고** 유지.
- [ ] **(d) R5 착수** — 규모 ~5–6 GPU-h(15 tau-ready 쌍), 단 API 키 + 쌍 사람검수가 전제(`R5_READINESS.md`).
- [ ] **(e) V3 강건성** = 15/15 수렴 (패러프레이즈).

---

## main table v4 (전체, CSR±SE, N=16)

| pair | GT | Base(A) | Base(C) | BoN-C(R3a+T1) | BoN-A(R3a+T1) [ours] | BoN-A(oracle mask) [*] | oracle-selection upper [headroom] |
|---|---|---|---|---|---|---|---|
| wineglass | 0.667 | 0.227±0.02 | 0.211±0.02 | 0.812±0.10 | 0.688±0.12 | 0.688±0.12 | 0.938±0.06 |
| flashlight | 0.625 | 0.137±0.02 | 0.043±0.02 | 0.188±0.10 | 0.250±0.11 | 0.250±0.11 | 0.875±0.08 |
| trigger_sprayer | 0.571 | 0.324±0.03 | 0.066±0.01 | 0.125±0.08 | 0.438±0.12 | 0.438±0.12 | 1.000 |
| lotion_pump | 0.705 | 0.199±0.02 | 0.086±0.02 | 0.250±0.11 | 0.500±0.12 | 0.500±0.12 | 0.938±0.06 |
| **AVG(4쌍)** | 0.642 | 0.222 | 0.102 | 0.344 | 0.469 | 0.469 | 0.938 |
| mug [hard-case] | 0.500 | 0.062±0.01 | 0.016±0.01 | 0.062±0.06 | 0.312±0.12 | 0.312±0.12 | 0.688±0.12 |

- 셀당 SE ~0.11(N=16). Base(A/C)=per-particle 평균(선택 없음). [*]=oracle avoid 마스크 선택(상한). headroom=pool 내 성공 particle 존재 시 상한.
- **wineglass 주시 셀**: BoN-C 0.812 > BoN-A 0.688 — N=8의 역전(0.812 vs 0.688)이 **N=16에서도 유지**. wineglass는 원문 C 프롬프트가 오히려 유리한 유일 쌍(개별 코멘트, 결론은 4쌍 평균 기준).

## Phase 1 — LLM 분해기 (critical path)

API/SDK 부재로 사전 등록 정지 조건 발동 → 우회안(rule-based + 수동 캐시) 실행. 동결 시스템 프롬프트 `decomposer_system_prompt.txt`, 캐시 우선 `decompose_cache.json`(엔트리별 `source` 태그). 검증 요지: **V1 동치 2/2, V2 스키마 5/5·폴백 0, V3 수렴 15/15**. 상세 표는 `decomposer_validation.md`.

## Phase 4 — 분석 섹션 자료 (SMC 재조준의 근거)

**A. contact-action 불일치**: 선언된 contact 위치와 실제 링크 FK 사이 gap max_i d(p_i,FK_{l_i}) 이 평균 **37mm**, 83%가 >1cm. contact 튜플이 **하드 제약이 아니라 소프트 추론 흔적**(DextER 구조 한계)임의 직접 증거. 위반과의 상관은 약함(corr=-0.11; 위반 particle이 오히려 gap 더 작음 32<43mm) — avoid는 contact 충실도로 설명되지 않음.

**B. miss rate 교차표** (동일 사건 정의 d_F>10mm 0회 ∧ 최종 위반):

| potential | miss rate | penalty-free n |
|---|---|---|
| legacy | 0.450 | 1164 |
| P1_hinge | 0.360 | 916 |
| hinge_bi | 0.406 | 1003 |

토큰 레벨 proxy가 최종 mesh 위반의 36~45%를 놓침 — potential 종류와 무관하게 "토큰 proxy의 예측력 상한"이 존재.

**C. 다양성-스티어링 트레이드오프**:

| potential | median n_resample | median n_uniq_anc | action std | CSR(R3a+T1) |
|---|---|---|---|---|
| P1_hinge (lam1,2) | 0 | 16 | 0.302 | 0.200 |
| hinge_bi | 2 | 5 | 0.286 | 0.150 |

resampling을 되살리면(0→2) 다양성이 붕괴(16→5)하고 CSR이 **하락**(0.200→0.150). replay 게이트 방법론(max|ΔESS|=0 자기검증, `round3p6/replay_gate.json`)이 이 판정을 생성 없이 예측했다(부록).

**D. 예산 곡선**: SMC(S*)@16 ~ BoN@2 (round3p6 D5); BoN saturates by k=8 (0.475->0.469->0.455). → SMC(16 particle)로 사는 성능이 BoN 2 particle 수준. 시각화 `viz/index.html`.

## Phase 5 — R5 준비물 (정지)

manifest 25쌍(tau-ready 15), seed=777. 분해기 스모크 20문장: 스키마 20/20, 폴백 3/20. **R5는 API 키가 하드 전제**(키 부재 시 rule-based가 screwdriver→'screwdriver' 등 오답). 상세·규모추정 `R5_READINESS.md`. **R5 본 실행 미착수.**

## 동결 상수 / 산출물

동결 전수 목록: `FROZEN.md` / `frozen_settings.json` (물체별 상수 0개 PASS). 산출물:
```
scratch/main/round4/
  BLOCKED_phase1.md  (API 부재 + 우회안)
  decomposer.py, decomposer_system_prompt.txt, decompose_cache.json, decomposer_validation.md
  gen_paraphrases.py/paraphrases.json, populate_cache.py, phase1_validate.py
  frozen_settings.json, FROZEN.md
  phase3_main_table_v4.py -> main_table_v4.json
  phase4_bcd.py/phase4_consistency.py -> analysis_bcd.json/analysis_consistency.json
  phase4_viz.py -> viz/index.html (+5 PNG)
  pair_builder.py -> r5_pair_manifest.json ; phase5_smoke.py -> phase5_smoke.json
  R5_READINESS.md, round4_report.md
```
