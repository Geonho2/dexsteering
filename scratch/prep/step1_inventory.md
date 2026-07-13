# Step 1 — 기존 결과 인벤토리

**Date**: 2026-07-10  
**Scope**: CPU-only preparation. Scanning repo + scratch for recoverable samples (contacts/action/seed complete).

## 1. 저장된 샘플 목록화

### 등급 A: 新checkpoint + 완전 (Step B 스크리닝 대체 가능)

**위치**: `scratch/smc_main/samples/`  
**Checkpoint**: `/workspace/dexter/checkpoints/dexter_repo_fixed` (신)  
**상태**: Contacts + action + seed_chunk (복원 가능)

| 파일명 | 객체/쌍 | Prompt | 샘플수 | Checkpoint | 재사용 | 비고 |
|--------|---------|--------|--------|-----------|--------|------|
| mug_A.json | mug | A | 32 | dexter_repo_fixed | ✓ 등급A | FK/contacts 완전 |
| mug_C.json | mug | C | 32 | dexter_repo_fixed | ✓ 등급A | FK/contacts 완전 |
| knife_A.json | knife | A | 32 | dexter_repo_fixed | ✓ 등급A | FK/contacts 완전 |
| knife_C.json | knife | C | 32 | dexter_repo_fixed | ✓ 등급A | FK/contacts 완전 |
| wineglass_A.json | wineglass | A | 32 | dexter_repo_fixed | ✓ 등급A | FK/contacts 완전 |
| wineglass_C.json | wineglass | C | 32 | dexter_repo_fixed | ✓ 등급A | FK/contacts 완전 |

**합계 등급A**: 6쌍 × 32 = 192 샘플  
**결론**: 모든 쌍이 Grade A. 기존 쌍 충분하면 내일 Step B 스크리닝 해당 쌍 생성 생략 후보.

---

### 등급 C: 舊checkpoint or 메타데이터만 (코드경로 검증용)

**위치**: `scratch/feasibility/samples/`  
**Checkpoint**: None (또는 미지정)  
**상태**: Contacts + action 있으나 checkpoint 정보 누락  
**평가**: 수치 무효, 코드 경로 검증 및 하네스 입력 용으로만 재사용

| 파일명 | 객체 | Prompt | 샘플수 | Checkpoint | 평가 |
|--------|------|--------|--------|-----------|------|
| mug_A.json | mug | A | 32 | None | Grade C |
| mug_C.json | mug | C | 32 | None | Grade C |
| knife_A.json | knife | A | 32 | None | Grade C |
| knife_C.json | knife | C | 32 | None | Grade C |
| wineglass_A.json | wineglass | A | 32 | None | Grade C |
| wineglass_A_extra32.json | wineglass | A | 32 | None | Grade C |
| wineglass_C.json | wineglass | C | 32 | None | Grade C |

**합계 등급C**: 7개 파일 × 32 = 224 샘플  
**용도**: 하네스 유닛 테스트, end-to-end 파이프라인 검증

---

## 2. Phase1 SMC Runs 상태

**파일**: `scratch/smc_main/phase1_smc_runs.json`  
**구조**: 4개 시드, 시드당 8개 파티클

| 시드 | seed값 | 파티클 | Contacts | Actions | parse_ok | 최종logw | n_resample |
|-----|--------|--------|----------|---------|----------|----------|-----------|
| 0 | 11 | 8 | ✓ | ✓ | [True×8] | logw array | 3 |
| 1 | 22 | 8 | ✓ | ✓ | [True×8] | logw array | 5 |
| 2 | 33 | 8 | ✓ | ✓ | [True×8] | logw array | ? |
| 3 | 44 | 8 | ✓ | ✓ | [True×8] | logw array | ? |

**상태**: Step 3 회고적 선택(재실행 없음)에 사용 가능. 선택 규칙 재적용 준비 완료.

---

## 3. 관련 메타데이터 파일들

### Phase1 관련 보조 파일

| 파일 | 내용 | 상태 |
|-----|------|------|
| `phase1_sanity.json` | ESS, resample steps, FK통계 | ✓ |
| `phase1_pilot_summary.json` | base_A/C, BoN8, SMC8 aggregate | ✓ |
| `phase0_distances.json` | FK distances | ✓ |

---

## 4. 재사용 가능성 평가

### 사전 무대 스크리닝 계획 (Grade A만)

**목표**: Grade A 샘플에 대해 per-sample `Success_A`/`Success_C` 계산 (Step 2 하네스 미완성이면 연기)

Grade A 쌍 6개 × Prompt 2종 = **12개 쌍 후보**

- **무대 판정 기준**: `Success_C <= 0.25 AND Success_A >= 2/16` (샘플 16개 기준)
- **행동**: 
  - 판정 통과 쌍 → Step B 스크리닝 생략 (내일 생성 최적화)
  - 판정 보류/실패 쌍 → 내일 신규 생성 필요

### Step 2 하네스 필요 작업

1. **메트릭 계산 모듈** 구현:
   - 입력: contacts + action (from grade A/C 샘플) + obj GT
   - 출력: per-sample JSON with FCR, Avoid, TCR, n_gate, Violation, Intent, min_dist_F_delta, flags

2. **유닛 테스트**: Grade C 샘플 + GT grasp로 end-to-end 파이프라인 통과

3. **GT sanity**: 후보 쌍 전부 (mug/knife/wineglass + A/C variants, 12쌍)
   - 페어링 무결성 (문본 대응 시각화)
   - part1-intent GT 선별
   - GT AvoidRate/FCR 계산
   - AvoidRate < 0.8 쌍은 거리 히스토그램 + 본 실험 제외 후보 표기

---

## 5. 이상 신호 / 주의사항

- **Checkpoint 문제**: feasibility는 checkpoint=None. 이유 확인 필요 (기존 코드 경로 검증용?)
- **Phase1 object**: phase1_smc_runs.json에 어떤 object/pair 사용했는지 log에 기록 없음. 후속 확인 필요.
- **등급 A 충분성**: 6쌍 × 32 = 192 샘플로 충분한가? Step B/C 메서드 몇 개인가?

---

## 다음 단계 (Step 2)

1. 평가 하네스 구현 시작 (GPU 필요 없음, contacts/FK계산만)
2. GT sanity 검증을 위해 OakBase GT 라벨 로드 방법 확인
3. Part1-intent annotation 소스 파악 (DexGYS language annotation where?)

