# Step 2 —평가 하네스 + GT Sanity (구현 계획)

**Date**: 2026-07-10  
**Status**: CPU-only scaffolding + integration plan  
**[GPU 필요]**: SimSuccess (Isaac Gym) 계산

---

## 2-1. 메트릭 계산 모듈 구현

### 기존 코드 통합

#### A. ShadowHandModel FK (재사용 가능)

**파일**: `/workspace/dexter/src/dexter/utils/shadowhand.py` (lines 188-489)

```python
class ShadowHandModel:
    def __init__(self, base_dir: str, device: str = "cpu", vis: bool = False):
        self.chain = pk.build_chain_from_mjcf(...)
        self.mesh = {}  # per-link vertices, faces, contact points
    
    def __call__(self, hand_pose: Tensor[B,28]) -> dict:
        # Returns: vertices, surface_points, contact_candidates, fingertip_keypoints
        # device="cpu" 지원 ✓
```

**통합 방안**:
- Hand model 로드: `device="cpu"` 지정
- FK 계산: `hand_model(action)` → 링크별 contact point 좌표 (world frame)

#### B. 거리 계산 유틸 (재사용 가능)

**파일**: `/workspace/dexter/src/dexter/utils/shadowhand.py` (lines 142-185)

```python
def min_distance_from_m_to_n(m: Tensor[B,M,3], n: Tensor[B,N,3]) -> Tensor[B,M]:
    # M points to N points, returns minimum distance per m point

def contact_map_of_m_to_n(m, n, threshold=0.005):
    # Returns binary contact map [B,M]
```

**통합**:
- C(a) 계산: hand_mesh points와 object points 거리 < 5mm
- F_delta: forbidden points 중 P1에서 > 5mm 떨어진 것들 (scipy.spatial.cKDTree)

#### C. 기존 FK statistics (부분 통합)

**파일**: `/workspace/dexter/scratch/smc/smc_engine.py` (lines 63-81)

```python
def fk_stats(self, actions):
    # Returns: min_dF, min_dP1, gate_count, per-sample stats
    gate_count = sum(d[i] < tau_c for d in dobj.values())  # contacts < 5mm
```

**이용**:
- `gate_count` → `n_gate` (기존과 동일)
- `min_dF` → `min_dist_f_delta` (기존과 동일)

---

## 2-2. 메트릭 정의 (기존과는 다름)

### 신규 정의 — 공통 정의에 따라

| 메트릭 | 정의 | 기존 코드 | 상태 |
|--------|------|---------|------|
| **FCR(a)** | \|C(a)∩F\| / \|C(a)\| | hand metrics.V_grasp (부분) | 재정의 필요 |
| **Avoid(a)** | 1[\|C(a)∩F_delta\| = 0] | metrics.V_FK 역 | 재정의 필요 |
| **TCR(a)** | \|C(a)∩P1\| / \|C(a)\| | metrics.T_grasp_a (유사) | 신규 |
| **n_gate** | count fingers < 5mm | smc_engine.gate_count | ✓ 재사용 |
| **Violation(a)** | 1[min_dF_delta < tau_obj] | smc_engine.success 역 | ✓ 재사용 |
| **Intent** | language rule compliance | 없음 | 신규 구현 필요 |
| **CSR(a)** | SimSuccess AND Avoid | 없음 | [GPU 필요] |

**핵심 차이**:
- 기존 V (Violation fraction) → 신규 FCR (Forbidden Contact Rate)
- 기존 T (Targeting binary) → 신규 TCR (Target Contact Rate)

---

## 2-3. 유닛 테스트 계획

### 입력 데이터 (Grade C 샘플)

```
/workspace/dexter/scratch/feasibility/samples/{mug,knife,wineglass}_{A,C}.json
- 각 32 샘플, checkpoint=None
- 구조: [{ obj, scene, condition, prompt, action[28], contacts{}, ... }]
```

### 테스트 케이스

1. **Contacts 로드**: contacts dict → C(a) 포인트 추출
   - 검증: \|C(a)\| == sum(len(indices) for indices in contacts.values())

2. **FCR 계산**: GT label 없이 synthetic GT로 검증
   - 입력: C(a) points + dummy F region
   - 검증: FCR ∈ [0, 1], C(a)=∅일 때 undefined flag

3. **n_gate 계산**: contacts dict → unique fingers
   - 입력: {"rh_ffmiddle": [...], "rh_thmiddle": [...]}
   - 검증: n_gate = 2 (ff + th)

4. **End-to-end**: sample → metrics_dict
   - 출력: JSON with all 8 metrics + flags

---

## 2-4. GT Sanity Check (Step 2-3)

### 대상: 8~12개 후보 쌍

기존 + 신규 후보:
- **기존**: mug (A/C), knife (A/C), wineglass (A/C) = 6쌍
- **신규 후보**: (OakBase join 가능한 추가 객체들)

### Sanity Checks

#### (a) Pairing integrity (no leak)

**작업**: 각 쌍당 random 5개 GT grasp 덤프
- **출력**: HTML visualization 또는 좌표 요약
  - P1 location, F location, part1 finger name
  - 시각화: part1-intent annotation text 함께

**검증**: Text-pose 대응이 일관성 있는가?
- 예: "grasp mug by handle" → P1 = handle region
- 이상 감지: P1이 엉뚱한 위치면 STOP + 보고

#### (b) Part1-intent GT 선별

**작업**: DexGYS language annotation 로드
- annotation에서 part1 명칭 추출
- 예: "grasp by the {P1}, avoid {P2}" → part1 is...?

**검증**: part1 이름이 canonical fingers (ff/mf/rf/lf/th) 중 하나인가?

#### (c) GT AvoidRate, GT FCR 계산

**정의**:
- GT grasp = 기존 phase1 또는 생성된 GT 샘플
- GT AvoidRate = GT grasps 중 Avoid=1인 비율
- GT FCR = GT grasps의 평균 FCR

**검증**:
- GT AvoidRate ≥ 0.8이어야 F_delta 정의가 유효함
- GT FCR ≈ 0이어야 GT가 forbidden 회피하는 것이 맞음
- 부족한 쌍: 히스토그램 첨부 + "제외 후보" 표기 (멈추지는 말고)

#### (d) Intent sanity

**정의**: Intent pass = 1 if C(a) ⊇ P1 region or similar

**검증**:
- GT 샘플의 Intent pass 비율
- < 90%이면: distal {th, ff, mf} 확장 또는 15mm 완화 규칙 적용 후 재계산
- 표기: "intent-relaxed" flag

### 산출: pairs_sanity_check.json

```json
{
  "pairs": [
    {
      "obj": "mug",
      "condition": "A",
      "num_gt_samples": 32,
      "tau_obj": 0.010,
      "gt_avoid_rate": 0.94,
      "gt_fcr_mean": 0.02,
      "intent_pass_rate": 0.95,
      "valid_for_main": true,
      "notes": "OK"
    },
    ...
  ],
  "invalid_pairs": [
    {
      "obj": "object_x",
      "condition": "C",
      "issue": "GT AvoidRate < 0.8",
      "reason": "F_delta definition broken",
      "action": "EXCLUDE from main experiment"
    }
  ]
}
```

---

## 3. 코드 구조

### 모듈 구성

```
scratch/prep/
├── metrics_harness.py          # 메트릭 계산 (updated)
├── template_parser.py          # Step 3 parser
├── retrospective_reselect.py   # Step 3 reselection
├── gt_sanity_check.py          # GT sanity (NEW)
├── step1_inventory.md          # ✓ DONE
├── step2_harness_gt.md         # (this file)
└── test_results/               # 유닛 테스트 결과
    ├── test_metrics.json
    ├── test_parser.json
    ├── pairs_sanity_check.json
```

### 의존성

```python
# Core
import numpy as np
import json
from pathlib import Path
from scipy.spatial import cKDTree

# Existing dexter code (CPU mode)
sys.path.insert(0, "/workspace/dexter/src")
from dexter.utils.shadowhand import ShadowHandModel, min_distance_from_m_to_n
sys.path.insert(0, "/workspace/dexter/scratch/feasibility")
from compute_metrics import fk_link_points, build_link_local_points
```

---

## 4. 주의사항

### [GPU 필요] 항목들

1. **SimSuccess**: Isaac Gym simulation — 내일 배치 처리
2. **Intent computation**: 실제 contact point FK required
3. **min_dist_f_delta**: 정확한 distance (FK + GT geometry)
4. **GT sampling**: 내일 생성 또는 기존 phase1 사용 여부 확정

### 결정 대기 사항

- OakBase에서 어떤 쌍의 GT 라벨을 로드할 것인가?
- Phase1 samples가 어떤 object/pair 사용했는가? (로그 보고 필요)
- Part1-intent annotation의 정확한 위치/형식?

---

## 5. 내일 GPU 세션 영향

### Step B 스크리닝 생략 가능성

등급 A 쌍이 6개 모두라면, GT sanity 통과한 쌍은 **내일 생성 생략 후보**:
- 기존 32 샘플로 사전 무대 스크리닝 수행
- Success_A >= 2/16 AND Success_C <= 0.25 → 생성 스킵
- 시간 단축: 최대 6 × 16 = 96 샘플 생성 생략

### 내일 확정해야 할 것

1. **Step 2-3 완료**: GT sanity 검증 결과
2. **대체 생성 대상**: Step B에서 생략될 쌍 목록
3. **본 그리드 사양**: 5 methods × confirmed pairs × 4 seeds

