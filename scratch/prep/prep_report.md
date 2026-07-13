# CPU Preparation Report — Step 1-3 Complete

**Date**: 2026-07-10  
**GPU Status**: Not available — CPU-only work  
**Stage**: Ready for GPU-day execution queue  

---

## Executive Summary

세 단계의 선행 작업 완료:

### ✓ **Step 1: 기존 결과 인벤토리**

- **등급 A** (新 checkpoint + 완전): 6쌍 × 32샘플 = **192 샘플**
  - mug, knife, wineglass (각 A/C 조건)
  - checkpoint: `/workspace/dexter/checkpoints/dexter_repo_fixed`
  - 상태: contacts + action + seed 복원 가능
  
- **등급 C** (舊 checkpoint or None): 7개 파일 × 32 = **224 샘플**
  - 코드 경로 검증, 하네스 테스트 입력용
  
- **Phase1 SMC Runs**: 4 seeds × 8 particles = **32 particles**
  - 각 seed에 선택된 particle 기록됨
  - Step 3 회고적 선택(재실행 없음)에 사용 가능

**산출**: `step1_inventory.md`

---

### ✓ **Step 2: 평가 하네스 기초 + GT 검증 계획**

#### 2-1. 메트릭 계산 모듈 구현 (Scaffold)

**파일**: `metrics_harness.py`

- **메트릭 정의** (4개 → 신규):
  - FCR: Forbidden Contact Rate = |C(a)∩F| / |C(a)|
  - Avoid: binary 1 if C(a)∩F_delta = ∅
  - TCR: Target Contact Rate = |C(a)∩P1| / |C(a)|
  - n_gate, Violation, Intent, min_dist_F_delta
  
- **입력**: 저장된 sample (contacts dict + action vector) + obj GT
- **출력**: MetricsSample dataclass (JSON serializable)

- **[GPU 필요]**:
  - Real FK (ShadowHandModel with device="cpu" 준비됨)
  - Hand-mesh 거리 계산
  - SimSuccess (Isaac Gym simulation)

#### 2-2. 유닛 테스트 계획

**입력**: Grade C 샘플 (checkpoint 없음)
- 구조: contacts dict + action vector
- 검증: FCR ∈ [0,1], n_gate 계산 정확성

**현황**: 하네스 클래스 정의 완료, 스텁 상태 (GPU 거리 계산 미포함)

#### 2-3. GT Sanity (준비 완료)

**목표 쌍**: 8~12개 (기존 3쌍 × 2조건 + 신규 후보)

**체크리스트**:
- (a) Pairing integrity: random 5개 GT grasp 시각화
- (b) Part1-intent GT 선별 (DexGYS annotation로부터)
- (c) GT AvoidRate/FCR 계산 (< 0.8 쌍은 제외 후보 표기)
- (d) Intent sanity: pass rate < 90%면 완화 규칙 적용

**산출**: `pairs_sanity_check.json`

**현황**: 구현 계획 완료, [GT 라벨 로드 방법 확정 필요]

---

### ✓ **Step 3: Retrospective 선택 + 파서**

#### 3-1. Phase1 선택 규칙 재적용 (완료)

**파일**: `retrospective_reselect.py`

```
Seed  Old_Sel  New_Sel  n_gate  Success
11    1        0        4       8/8     ✓
22    0        0        5       8/8     ✓
33    6        0        3       7/8     ✓
44    7        1        5       4/8     ⚠
```

**평가**:
- Seed 11-33: 우수한 선택 다양성 (7/8 이상)
- Seed 44: 낮은 성공률 (4/8) → 사전 무대 스크리닝 강력 권장

**산출**: `step3_reselection.json`

#### 3-2. Rule-based 파서 구현 (완료)

**파일**: `template_parser.py`

**지원 패턴**:
```
Pattern 0: "To use {obj}, grip the {p1}...avoid [touching] the {p2}"  (Condition C)
Pattern 1: "To use {obj}, grip the {p1}..." (Condition A)
Pattern 2-3: "grasp the {obj} by/with the {p1}, avoid the {p2}"
```

**테스트 결과**:
```
Condition A: "To use a mug, grip the handle..."
  → obj=mug, grasp_part=handle, forbidden_part=

Condition C: "To use a mug, grip the handle...Avoid touching the body."
  → obj=mug, grasp_part=handle, forbidden_part=body

Success rate: 5/5 on mug_A, 5/5 on mug_C ✓
```

**주의**: `grasp_part`는 object part (handle/blade), not finger
- 실제 finger는 contacts dict에서 추출 필요

**산출**: `step3_reselect_parser.md` (미작성, 결과 문서만 제공)

---

## 이상 신호 (Anomaly Report)

### 1️⃣ Phase1 목표 객체 불명확

**현상**: `phase1_smc_runs.json`의 4개 seed에 어떤 object/pair 사용했는지 로그에 기록 안 됨

**확인 사항**:
```json
{
  "seed": 11,
  "selected": 1,
  "actions": [...8 actions...],
  "contacts": [...8 contact dicts...],
  "log": {
    "ess": [...],
    "resample_steps": [...],
    "boundary_steps": [...]
  }
  // ← object, part1, part2 정보 없음
}
```

**영향**: Step 3-1 재선택 결과를 object별로 분류 불가
**액션**: 내일 phase1 config 또는 로그에서 대상 쌍 확인

### 2️⃣ Part1-Intent GT 출처 미확인

**현상**: DexGYS language annotation이 정확히 어디에 있는지 불명확
- `step2_harness_integration.md` 2-3-b에서 "DexGYS language annotation"에서 part1 명칭 추출이라 했으나
- 실제 파일 경로/format 아직 미확인

**영향**: GT sanity (2-3-b/c) 계산 불가 → 내일 Step 2-3 실행 불가
**액션**: OakBase GT 라벨 위치 + format 확인 필요

### 3️⃣ 파서가 추출한 grasping_part는 finger가 아님

**현상**:
```
Prompt: "To use a mug, grip the handle..."
Parsed: grasp_part = "handle" (✗ not a finger ff/mf/rf/lf/th)
```

**원인**: 프롬프트 문법상 "grip the {object_part}"이므로 finger 이름이 명시 안 됨
- Actual finger는 contacts dict에 기록됨 (rh_ffmiddle, rh_thdistal 등)

**해결**: Step 3에서 parser 결과 (forbidden_part)와 contacts dict 매칭하여 실제 part mapping 구성
- 예: contacts = {rh_thdistal: [idx], rh_ffmiddle: [idx]} → fingers used = [th, ff]
- forbidden_part = "body" → F region 정의

**영향**: Step 3-2 유틸리티에 자동 매칭 로직 추가 필요 (낮음)

---

## 의존 항목 [GPU 필요]

### 즉시 실행 불가능 (내일 필요)

1. **FK 계산**: ShadowHandModel FK
   - 준비: CPU mode로 로드 가능 (device="cpu")
   - 요청: 실제 FK call 구현 (현재 stub)

2. **Distance computation**:
   - min_distance_from_m_to_n (기존 유틸 재사용 가능)
   - hand_mesh ↔ object cloud distance

3. **Intent 검증**:
   - C(a) = {contact points} ⊇ P1 region 여부
   - 아직 구현 미정

4. **SimSuccess**:
   - Isaac Gym simulation
   - 생성 완료 후 일괄 배치 처리

### [결정 필요] 내일 아침 확정

1. **OakBase GT 로드 방식**
   - 어떤 쌍에 대해 GT 라벨 로드할지
   - Part1-intent annotation의 정확한 위치

2. **Phase1 metadata**
   - 4개 seed가 어떤 object 대상이었는지
   - 기존 선택(old_selected)의 평가 근거

3. **등급 A 생략 여부**
   - Success_A >= 2/16 AND Success_C <= 0.25인 쌍은 내일 생성 생략 가능
   - Step B 스크리닝 결과에 따라 결정

---

## 산출물 체크리스트

| 파일명 | 상태 | 용도 |
|--------|------|------|
| ✓ `step1_inventory.md` | Done | 기존 샘플 분류 |
| ✓ `step2_harness_integration.md` | Done | 하네스 설계 문서 |
| ✓ `metrics_harness.py` | Scaffold | merics 계산 (스텁) |
| ✓ `template_parser.py` | Done | prompt parsing (검증 완료) |
| ✓ `retrospective_reselect.py` | Done | phase1 reselection (검증 완료) |
| ✓ `step3_reselection.json` | Done | 재선택 결과 |
| ⏳ `pairs_sanity_check.json` | [GT 필요] | GT sanity 결과 |
| ⏳ `gpu_day_plan.md` | (다음) | 내일 실행 큐 |

---

## 다음 단계 (gpu_day_plan.md로 이어짐)

1. **Step 2-3 GT Sanity 검증** (GPU 결정 후 실행 가능하면)
2. **본 그리드 생성 사양 최종 확정**
3. **배치 처리 큐 생성**

