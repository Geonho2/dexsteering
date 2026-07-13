# CPU Prep Session Results — 2026-07-10

**Status**: ✓ Complete — Ready for GPU day (2026-07-11)

**Purpose**: CPU-only preparation work for DextER inference-time steering main experiment grid.

**GPU Session**: Will use Phase 1-4 in `gpu_day_plan.md` to generate and evaluate 400+ particles across 5 methods.

---

## 📋 Executive

- ✓ **Step 1**: Inventoried 192 Grade A + 224 Grade C samples + 32 Phase1 particles
- ✓ **Step 2**: Designed evaluation harness (metrics, GT sanity framework)
- ✓ **Step 3**: Built retrospective selection + parser (tested on samples)
- ✓ **Plan**: Created detailed GPU-day execution queue with 6-7h timeline estimate

---

## 📁 Files in `/workspace/dexter/scratch/prep/`

### 📖 Documentation (읽어야 할 문서)

| File | Purpose | Size | Status |
|------|---------|------|--------|
| **README.md** | This file | — | 📌 Start here |
| **prep_report.md** | Executive summary + anomaly report | 7.1K | ✓ 꼭 읽기 |
| **gpu_day_plan.md** | Detailed execution plan for GPU day | 9.9K | ✓ 내일 참고 |

### 🔧 Implementation Files

| File | Purpose | Type | Status |
|------|---------|------|--------|
| **step1_inventory.md** | 기존 샘플 분류표 + 등급 A/C | Markdown | ✓ Done |
| **step2_harness_integration.md** | 메트릭 하네스 설계 + 기존 코드 통합 계획 | Markdown | ✓ Done |
| **metrics_harness.py** | Metrics 계산 모듈 (scaffold) | Python | ⚠️ GPU 필요 |
| **template_parser.py** | Prompt parser (condition A/C) | Python | ✓ Tested |
| **retrospective_reselect.py** | Phase1 재선택 규칙 적용 | Python | ✓ Tested |

### 📊 Output Data

| File | Content | Status |
|------|---------|--------|
| **inventory_cache.json** | 등급 A/C 샘플 메타데이터 cache | ✓ |
| **step3_reselection.json** | Phase1 seed별 선택 결과 | ✓ |

---

## 🚀 How to Use Tomorrow

### 1️⃣ Morning Prep (5 min)

```bash
# Read these in order:
cat /workspace/dexter/scratch/prep/prep_report.md
cat /workspace/dexter/scratch/prep/gpu_day_plan.md

# Check decision points:
# - OakBase GT 경로 확인
# - DexGYS part1-intent annotation 위치
# - Phase1 metadata (4 seeds 대상)
```

### 2️⃣ Phase 1: GT Sanity (30~60 min)

Follow **Item P1-1** through **P1-4** in `gpu_day_plan.md`:

```bash
# 의존 파일들:
# - src/dexter/utils/shadowhand.py (FK)
# - scratch/smc/smc_engine.py (selection rules)
# - assets/shadowhand/contact_points.json (contact defs)

# 산출:
# - pairing_integrity_check.html
# - pairs_sanity_check.json (with tau_obj, GT stats)
```

### 3️⃣ Phase 2: Prescreening (20~40 min)

Follow **Item P2-1** and **P2-2**:

```bash
# 입력: Grade A 샘플들 (smc_main/samples/)
# 작업: Success_A / Success_C 계산
# 산출: prescreening_results.json + generation_targets.json
```

### 4️⃣ Phase 3: s_phi Inference (병렬 가능, 1h)

Follow **Item P3-1** and **P3-2**:

```bash
# 의존 파일:
# - src/dexter/model/grounding_scorer.py

# 산출: s_phi_predictions.json, mask_iou_stats.json
```

### 5️⃣ Phase 4: Main Grid (critical path, 4-5h)

Follow **Item P4-1** through **P4-4**:

```bash
# P4-2: Batch generation (가장 시간 오래 걸림, ~3-5h)
# P4-3: Isaac Gym simulation (~1-2h)
# P4-4: Analysis (~30 min)

# 최종 산출: main_results_table.json, analysis_plots.html
```

---

## ⚠️ Known Issues & Decision Points

### [결정 필요] 내일 아침 확정

1. **OakBase GT location**
   - 파일 경로: `???`
   - 포맷: `???`
   - 영향: P1-1부터 필요

2. **DexGYS part1-intent annotation**
   - 소스: `???`
   - 영향: P1-2 tau_obj 계산

3. **Phase1 metadata**
   - phase1_smc_runs.json의 4개 seed가 어떤 object 대상이었는지
   - 영향: 결과 분류/분석

### [이미 처리된 이슈]

✓ **Parser grasping_part 정규화**
- 저장된 prompts: "To use a mug, grip the handle..."
- Parser 결과: grasp_part="handle" (object part, not finger)
- 해결: 실제 finger는 contacts dict에서 추출하여 매칭

✓ **Seed 44 낮은 성공률**
- Phase1 reselection: seed 44의 Success=4/8 (낮음)
- 권고: 본 그리드에서 이 seed 중점 모니터링

---

## 📚 Reference Implementation Locations

이 코드들을 재사용/참고하세요:

```python
# FK (CPU-compatible)
from dexter.utils.shadowhand import ShadowHandModel
model = ShadowHandModel(base_dir="/workspace/dexter", device="cpu")

# Distance
from dexter.utils.shadowhand import min_distance_from_m_to_n

# Selection rules
from dexter.scratch.smc.smc_engine import RewardContext, success_fn

# Metrics computation
from dexter.scratch.feasibility.compute_metrics import (
    fk_link_points,
    build_link_local_points,
    # (but define new FCR/AvoidRate/TCR metrics)
)

# Contact points
with open("/workspace/dexter/assets/shadowhand/contact_points.json") as f:
    canonical_contacts = json.load(f)
```

---

## 📈 Expected Timeline

| Phase | Duration | Parallel | Comments |
|-------|----------|----------|----------|
| P1: GT Sanity | ~1h | Sequential | Critical path |
| P2: Prescreening | ~0.5h | After P1 | Fast |
| P3: s_phi | ~1h | Parallel to P2 | GPU-intensive |
| P4: Main grid | ~4-5h | Sequential | Largest bottleneck |
| **Total** | **~6-7h wall-clock** | **~4-5h optimized** | Parallel P3 saves time |

**Recommendation**: Start P4-2 (generation) immediately after P2-2 completes. Run P3 in parallel.

---

## ✅ Deliverables Checklist

### ✓ Complete (CPU-only)

- [x] Step 1: Sample inventory + classification
- [x] Step 2: Metrics harness scaffold + integration plan
- [x] Step 3: Retrospective selection (tested)
- [x] Step 3: Template parser (tested on 5/5 samples)
- [x] Complete GPU-day execution plan

### ⏳ Pending (GPU day)

- [ ] P1: OakBase GT validation
- [ ] P1: tau_obj calculation
- [ ] P2: Prescreening on Grade A samples
- [ ] P4: Main grid generation (400+ particles)
- [ ] P4: Isaac Gym simulation + evaluation

---

## 🔗 Quick Links

**Main experiment root**: `/workspace/dexter`

**Existing samples**:
- Grade A (new checkpoint): `/workspace/dexter/scratch/smc_main/samples/`
- Grade C (old checkpoint): `/workspace/dexter/scratch/feasibility/samples/`

**Phase1 baseline**:
- `/workspace/dexter/scratch/smc_main/phase1_smc_runs.json`
- `/workspace/dexter/scratch/smc_main/phase1_sanity.json`

**Key code to integrate**:
- FK: `/workspace/dexter/src/dexter/utils/shadowhand.py:188-489`
- Selection: `/workspace/dexter/scratch/smc/smc_engine.py:43-84`
- Metrics: `/workspace/dexter/scratch/feasibility/compute_metrics.py:157-222`

---

## 💬 Notes for Tomorrow

**8:00 AM**: Read `prep_report.md` + `gpu_day_plan.md`  
**8:15 AM**: Confirm decision points (GT path, DexGYS source, Phase1 target)  
**8:30 AM**: Start Phase 1 (GT Sanity) — blocks everything else  
**9:30 AM**: Start Phase 2 (Prescreening) + Phase 3 (s_phi) in parallel  
**10:00 AM**: Start Phase 4-2 (Generation) — the long pole in tent  
**4:00 PM**: Phase 4-3 (Simulation) should be underway or complete  
**5:00 PM**: Analyze results  

---

**Status**: 🟢 Ready to go. See you tomorrow!

