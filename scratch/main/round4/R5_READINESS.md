# R5_READINESS — 전체 test split 확장 준비 상태 (여기서 정지)

> **R5 본 실행(생성·평가)은 착수 금지** — 교수 컨펌 대기. 이 문서는 규모 추정 +
> 남은 리스크만.

## Manifest 요약 (`r5_pair_manifest.json`)

- DexGYSNet test split 자동 쌍 구성(round2 Stage 5 스캔 재사용): **25쌍**,
  seed=777 셔플 순서 고정.
- **tau-ready 15/25** (나머지 10쌍은 GT 부족 또는 F_delta 공집합 → CSR 채점
  불가). R5 main CSR은 이 **15쌍** 기준.
- 물체별 상수 0개 검사: **PASS** (쌍 구성은 키워드 휴리스틱 + seed + s_phi
  기하만 사용).

## 분해기 스모크 (앞 20문장, `phase5_smoke.json`)

| | 결과 |
|---|---|
| 스키마 유효 | 20/20 |
| 폴백 사용 | 3/20 (hard-fallback) |
| manual-cache 적중 | 0/20 (무대 5쌍만 캐시됨) |

**핵심 신호 — R5는 API 키가 하드 전제조건**: 키 부재 시 나머지 17쌍은
rule-based로 떨어지는데, 이 파서가 신규 쌍에서 **오답**을 낸다(예:
screwdriver→avoid='screwdriver', pen→avoid='pen' — 객체명을 avoid로 오추출).
따라서 R5의 정확한 분해에는 `ANTHROPIC_API_KEY`가 반드시 필요하다. 무대 5쌍은
manual-cache로 정확하지만, **확장 pool은 LLM 분해기 실호출 없이는 신뢰 불가**.

## R5 규모 추정 (승인 시)

| 항목 | 추정 |
|---|---|
| 대상 쌍 | 15 (tau-ready) |
| 생성 셀 | 15쌍 × {gen_A, gen_C} × 16시드 = 480셀 (7,680 particle) |
| 생성 시간 | ~18s/셀 × 480 ≈ **2.4 GPU-h** |
| Isaac 평가 | 480셀, ~비슷 → **~2 GPU-h** |
| Q1/pen + 지표 | CPU/경량 GPU, **~1 GPU-h** |
| 분해 API 호출 | 15 prompt C + 검증 패러프레이즈, temperature=0, 캐시 저장 |
| **총계** | **~5–6 GPU-h** (단일 healthy GPU) |

## 남은 리스크 / 승인 필요

1. **API 키 제공** (최우선) — 없으면 R5 분해가 rule-based 오답에 오염.
2. **쌍 target/avoid 사람 검수** — 25쌍은 순수 휴리스틱(round2 경고: 예
   trigger_sprayer가 'trigger' 대신 'nozzle'을 avoid로 자동 선택). R5 착수
   전 사람 확정 필요.
3. **GPU 가용성** — 현재 GPU 0 오류 상태(외부), GPU 1 사용 금지(사용자 지시).
   R5는 healthy GPU 1개 확보가 전제.
4. **tau-ready 15쌍만 CSR** — 나머지 10쌍은 정성 분석만 가능(GT 부재).

## 정지

여기서 멈춘다. R5 생성·평가·집계 일체 미착수(스모크 20문장 외 추가 호출 없음).
