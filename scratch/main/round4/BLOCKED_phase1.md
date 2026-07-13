# BLOCKED — Phase 1: Claude API 키/SDK 부재 (사전 등록 정지 조건)

**시각**: 2026-07-12 (R4 Phase 1 착수 직후)
**사전 등록 정지 조건 발동**: "API/키 부재" (round4 spec 멈춤 조건 목록)

## 확인한 환경 사실

| 항목 | 상태 |
|---|---|
| `ANTHROPIC_API_KEY` 환경변수 | **없음** |
| `anthropic` Python SDK | **미설치** (`.venv`/`.venv-isaacgym` 양쪽), 이 venv는 `uv` 관리라 `pip` 실행파일도 없음 |
| `api.anthropic.com` 네트워크 도달 | 가능 (root 경로 HTTP 404 = 연결은 됨) |
| 존재하는 자격증명 | `/root/.claude/.credentials.json` (Claude Code **OAuth** 토큰) |

`.credentials.json`은 Claude Code CLI용 OAuth 토큰이며, 표준 Messages API 키가
아니다. 이를 프로그램적 Messages API 호출에 전용하는 것은 (a) 인증 방식 불일치로
동작 보장 없음, (b) 사용자 세션 자격증명의 목적 외 사용이라 **하지 않았다**.

## 사전 등록된 우회안 실행 ("rule-based + 수동 캐시")

spec의 지시 그대로: "없으면 BLOCKED_phase1.md에 기록하고 rule-based+수동 캐시
우회안 제시". 아래를 구축했다(전부 이번 라운드 산출물):

1. **`decomposer.py`** — 캐시 우선 도구. API 호출 경로를 **구현해 두되**
   (키가 주어지면 그대로 동작), 키 부재 시 캐시를 조회한다. 캐시 미스 +
   키 부재 시 rule-based 파서 폴백 → 그것도 실패면 원문 C를 grip_prompt로
   쓰고 `fallback_used=true`.
2. **`decomposer_system_prompt.txt`** — 동결된 시스템 프롬프트(1회 작성 고정,
   자동 반복 수정 금지 원칙 준수). API가 생기면 이 프롬프트로 temperature=0
   재현 가능.
3. **`decompose_cache.json`** — 각 입력의 분해 결과. **각 엔트리에 `source`
   태그**: `"manual_claude_session"`(이번 세션의 운영 Claude가 위 시스템
   프롬프트를 따라 직접 분해) 또는 `"api"`(향후 temperature=0 재현분).
   main 수치는 항상 이 캐시에서 나온다(재현성).

## 정직성 고지 (교수 컨펌 대상)

- 5쌍 무대 문장의 분해 캐시는 **이번 세션의 Claude가 동결 시스템 프롬프트를
  따라 산출**한 것이지, temperature=0 API 호출 산출물이 아니다.
- 다만 5쌍의 grip_prompt/avoid_part는 round1~3에서 **손으로 작성한 prompt_A와
  avoid part로 이미 검증·사용**돼 왔고, gen_A pool도 그 prompt_A로 생성됐다.
  따라서 main table v4의 BoN-A 수치 자체는 분해기 구현 방식과 **무관**하며
  (기존 pool 재사용), 분해기의 역할은 "prompt_C→(grip,avoid)가 그 손작성
  prompt_A/avoid와 동치인가"를 **인증**하는 것이다(V1/V2/V3).
- 향후 표준 API 키가 주어지면 `decomposer.py`를 그대로 돌려 캐시를 `"api"`
  소스로 재생성 → 완전 재현. 이는 **승인 체크리스트 항목**으로 리포트 최상단에
  올린다.

## 이 라운드에서 계속 진행한 것 (Phase 1에 의존하지 않거나, 위 우회안으로 해소)

- Phase 1 V1/V2/V3 검증(수동 캐시 산출물 대상) → `decomposer_validation.md`
- Phase 2 세팅 동결, Phase 3 main table v4(기존 pool), Phase 4 분석 자료화,
  Phase 5 R5 준비물(분해기 스모크는 동일 캐시 경로) — 전부 진행.
