# AAAI Main Table — Part 5 (Round 4, 서사 재조준 확정 + main table v4)

> **새 세션에서 이어간다면**: `maintable_part1~4.md`를 순서대로 읽고 이 문서. round3.6이
> "SMC steering은 BoN을 못 이긴다"로 판정한 뒤(`maintable_part4.md`), round4는 headline을
> **[LLM decompose → BoN-A(k=16) → R3a+T1 검증자 선택]** 으로 확정하고, (1) LLM 분해기
> 구축·검증, (2) 세팅 동결, (3) main table v4(N=16), (4) 분석 섹션 자료화, (5) R5 준비까지
> 정리한다. **생성(GPU) 없는 사후 라운드.** 산출물 루트 `./scratch/main/round4/`, 최상세
> `round4_report.md`(최상단이 교수 검토용 1페이지 요약).

## Headline 파이프라인 (확정)

```
LLM decompose(prompt C → grip A + avoid part)
  → BoN-A proposal p_theta(·|A), k=16, T=4.0, top_k=50
  → R3a+T1 검증자 선택: gate(n_gate≥3) → clean(min_dF_pred ≥ 10mm, s_phi pred F_delta) → argmax Q1
채점: GT·tau_obj 동결, CSR|SimSuccess|AvoidRate|FCR, GT row 병기, mug hard-case 분리.
```

## main table v4 (N=16, 전부 사후 재계산) — 핵심 수치

CSR, mug 제외 4쌍 평균:

| 행 | CSR(4쌍 avg) |
|---|---|
| GT | 0.642 |
| Base(A) | 0.222 |
| Base(C) | 0.102 |
| BoN-C(R3a+T1) | 0.344 |
| **BoN-A(R3a+T1) [ours]** | **0.469** |
| BoN-A(oracle mask) [*] | 0.469 |
| oracle-selection upper [headroom] | 0.938 |

- **BoN-A(ours) 0.469** 로 baseline 크게 상회 → [prompt A + 검증자 선택]이 [원문 C 그대로]
  보다 명확히 낫다.
- **s_phi pred = oracle mask (둘 다 0.469)** → 예측 마스크 선택이 GT 마스크 대비 손실 0.
- headroom 0.938 → 남은 여지는 **생성이 아니라 선택**(R5 이후 과제).
- **wineglass 주시 셀**: BoN-C 0.812 > BoN-A 0.688 — N=8 역전이 **N=16에서도 유지**
  (원문 C가 유리한 유일 쌍, 개별 코멘트; 결론은 4쌍 평균 기준). mug hard-case: BoN-A 0.312.

셀별 전체는 `scratch/main/round4/main_table_v4.json`. 셀당 SE ~0.11(N=16).

## Phase 1 — LLM 분해기 (critical path, ⚠️ API BLOCKED → 우회)

round1의 미검증 항목(분해 단계를 실제로 안 돌림)을 해소하려 LLM 분해기 도입.
**이 샌드박스엔 `ANTHROPIC_API_KEY`도 `anthropic` SDK도 없음** → 사전 등록 정지 조건
발동(`BLOCKED_phase1.md`). spec이 지정한 우회안 실행:
- `decomposer.py`(캐시 우선, API 경로 구현해 둠 — 키 생기면 그대로 동작),
  `decomposer_system_prompt.txt`(동결, 1회 작성), `decompose_cache.json`(엔트리별
  **`source` 태그**: `manual_claude_session` vs `api`).
- **정직성 고지**: 5쌍 캐시는 이 세션의 Claude가 동결 프롬프트를 따라 산출한 것(API
  temperature=0 호출 아님). 단 5쌍 grip/avoid는 round1~3의 손작성 prompt_A/avoid와
  동일하고 gen_A pool도 그것으로 생성됐으므로, **main table v4 수치는 분해기 구현 방식과
  무관**(기존 pool 재사용). 분해기 역할은 "prompt_C→(grip,avoid)가 그 손작성분과
  동치인가" 인증. 표준 키 제공 시 `source="api"` 재생성 → 완전 재현(승인 항목).

**검증(`decomposer_validation.md`)**: V1 동치(rule-based 성공 2쌍 mug/flashlight) 2/2,
V2 스키마 5/5·폴백 0, V3 강건성(쌍당 패러프레이즈 3문장, 총 15) **수렴 15/15**.

## Phase 2 — 세팅 동결

`FROZEN.md` / `frozen_settings.json`: 파이프라인 + 동결 상수 전수(값·출처 라운드·GT-free
컬럼) + **물체별 상수 0개 자동 검사 PASS**. GT-free 아님으로 표시된 상수(intent_P1_thresh,
C_A_contact, tau_obj 등)는 전부 채점 전용이며 inference 선택엔 개입 안 함(선택은 T1+s_phi
pred, GT-free).

## Phase 4 — 분석 섹션 자료 (SMC 재조준의 근거)

- **A. contact-action 불일치(신규 지표)**: `max_i d(p_i, FK_{l_i})`(선언 contact 위치 vs
  실제 링크 FK) 평균 **37mm**, 83%가 >1cm. contact 튜플이 **하드 제약이 아니라 소프트
  추론 흔적**(DextER 구조 한계)임의 직접 증거. 위반과의 상관은 약함(corr −0.11; 위반
  particle이 오히려 gap 더 작음) → avoid는 contact 충실도로 설명 안 됨. (round1 feasibility
  consistency 66mm(mean-over-contacts)와 규모 일관 — 재현된 현상, 프레임 버그 아님.)
- **B. miss rate 교차표**(동일 사건 d_F>10mm 0회 ∧ 최종 위반): legacy 0.450 / P1 0.360 /
  hinge_bi 0.406. 토큰 proxy가 최종 mesh 위반의 36~45%를 놓침(potential 무관, "proxy
  예측력 상한").
- **C. 다양성-스티어링 트레이드오프**: P1(median n_resample 0/다양성 16/CSR 0.200) →
  hinge_bi(발동 2/다양성 5/**CSR 0.150**). 발동 복원이 다양성 붕괴로 CSR 하락. replay
  게이트 방법론(max|ΔESS|=0)이 이를 생성 없이 예측(부록).
- **D. 예산 곡선**: SMC(S*)@16 ≈ BoN@2, BoN은 k=8 포화.
- 시각화 `scratch/main/round4/viz/index.html`(A 히스토그램/B 히트맵/D 곡선/E 대표 3D).

## Phase 5 — R5 준비물 (정지)

`pair_builder.py` → `r5_pair_manifest.json`: DexGYSNet test split 자동 쌍(round2 스캔
재사용) **25쌍**(tau-ready 15), seed=777, 물체별 상수 0개 PASS. 분해기 스모크 20문장:
스키마 20/20이나 **키 부재 시 rule-based가 신규 쌍에서 오답**(screwdriver→'screwdriver')
→ **R5는 API 키가 하드 전제**. 규모 추정 ~5–6 GPU-h(`R5_READINESS.md`). **R5 본 실행 미착수.**

## 승인 필요 항목 (교수 컨펌 대상, `round4_report.md` 최상단)

(a) SMC→분석 섹션 재조준(근거 round3.6 D2/D5) / (b) LLM 분해기 5쌍 출력·신규 3쌍 확정 /
(b′) 분해 캐시 출처=manual + **표준 API 키 제공** / (c) mug hard-case 분리 / (d) R5 착수
(API 키 + 쌍 사람검수 전제) / (e) V3 강건성 15/15.

## 실행 중 특이사항

- **GPU 0 오류**: round4 진행 중 spec의 GPU 0(D8:00.0)이 `Unknown Error` 상태(외부)로
  진입. Phase 4의 짧은 FK 계산 2건만 GPU 1에서 처리 후, 사용자 지시로 GPU 1 사용 중단.
  나머지는 전부 CPU라 영향 없음.

## 산출물 위치

```
scratch/main/round4/
  round4_report.md                 ← 최상세 (교수용 1페이지 요약 최상단)
  BLOCKED_phase1.md                API 부재 + 우회안
  decomposer.py, decomposer_system_prompt.txt, decompose_cache.json, decomposer_validation.md
  gen_paraphrases.py/paraphrases.json, populate_cache.py, phase1_validate.py
  frozen_settings.json, FROZEN.md
  phase3_main_table_v4.py → main_table_v4.json
  phase4_bcd.py/phase4_consistency.py → analysis_bcd.json/analysis_consistency.json
  phase4_viz.py → viz/index.html
  pair_builder.py → r5_pair_manifest.json ; phase5_smoke.py → phase5_smoke.json
  R5_READINESS.md
```
