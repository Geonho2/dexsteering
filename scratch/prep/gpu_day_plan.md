# GPU Day Plan — 2026-07-11

**Prerequisites**: CPU 선행 작업 완료. 이 문서는 내일 GPU 확보 시 실행할 순서 큐를 정의.

**Result dependencies**: 각 항목 완료 후 다음 항목이 unblock되는 순서는 [의존성] 표기.

---

## Phase 1: GT Sanity Validation (2-3 완료)

### Item P1-1: OakBase GT 로드 + Pairing Integrity 검증

**[의존성]**: None (병렬 준비 가능)

**작업**:
1. OakBase GT 라벨 로드
   - 경로 확정: `???` (CONFIRM TOMORROW)
   - 포맷: (P1 points, F points, obj point cloud, part1_intent annotation)

2. 후보 쌍 8~12개 (확정해야 함)
   - 기존: mug_A, mug_C, knife_A, knife_C, wineglass_A, wineglass_C = 6
   - 신규: ???
   
3. Pairing integrity: 각 쌍당 random 5개 GT grasp
   - 시각화: part1_intent text + P1/F location (HTML or JSON)
   - 검증: text-pose 대응 일관성

**시간 예상**: 30~60분 (GT 로드 방식에 따라)

**산출**: `pairing_integrity_check.html` + 이상 신호 리포트

---

### Item P1-2: Part1-Intent GT 선별 + tau_obj 계산

**[의존성]**: P1-1 (GT 로드됨)

**작업**:
1. DexGYS language annotation으로부터 part1 명칭 추출
   - 소스: `???` (CONFIRM)
   - 포맷: `???`
   
2. 쌍별 part1-intent GT sample filtering
   - 예: "grasp mug by handle" annotation이 있는 GT만 포함
   
3. tau_obj 계산 (per pair)
   ```
   n = number of valid part1-intent GT samples
   F_delta = {q ∈ F : d(q, P1) > 5mm}
   d_F_delta_distribution = [min_l d(FK(a)_l, F_delta) for a in GT_samples]
   
   if n >= 5:
     tau_obj = percentile(d_F_delta_distribution, 25) / 2
   elif 2 <= n < 5:
     tau_obj = min(d_F_delta_distribution)
   else:
     tau_obj = 0.010 (10mm) + flag
   ```

**시간 예상**: 15~30분 (annotation 소스에 따라)

**산출**: `tau_obj_per_pair.json`

---

### Item P1-3: GT AvoidRate / FCR 계산

**[의존성]**: P1-2 (tau_obj 확정)

**작업**:
1. GT grasp samples (32 per pair from storage or newly generated)
2. Per-sample metrics: FCR, Avoid, TCR, n_gate
3. Aggregate: GT_AvoidRate, GT_FCR_mean, GT_TCR_mean per pair

```python
GT_AvoidRate = mean([Avoid(a) for a in GT_samples])
GT_FCR_mean = mean([FCR(a) for a in GT_samples])
GT_TCR_mean = mean([TCR(a) for a in GT_samples])
```

**검증**:
- GT_AvoidRate >= 0.8 → 쌍은 유효 (F_delta 정의 valid)
- GT_AvoidRate < 0.8 → "F_delta broken" 플래그 + 거리 히스토그램 + 제외 후보

**시간 예상**: 10~20분 (metrics harness 완성도에 따라)

**산출**: `gt_avoid_rate_table.json`

---

### Item P1-4: Intent Sanity + 완화 규칙

**[의존성]**: P1-3 (FCR/TCR 있음)

**작업**:
1. GT samples의 Intent pass rate 계산
   ```
   Intent pass = 1 if C(a) ⊇ P1_region or similar
   Intent_pass_rate = mean([Intent(a) for a in GT_samples])
   ```

2. Intent_pass_rate < 90%인 쌍:
   - 완화 규칙 적용:
     - 옵션 1: distal {th, ff, mf} contacts 확장
     - 옵션 2: P1 distance threshold 15mm로 완화
   - 재계산 후 "intent-relaxed" 플래그 추가

**시간 예상**: 10~15분

**산출**: `intent_sanity_table.json` (relaxed flags 포함)

---

## Phase 2: Pre-Screening & Generation Planning (P1-4 완료)

### Item P2-1: Grade A 사전 무대 스크리닝

**[의존성]**: None (동시 진행 가능) 하지만 P1-4 후 정보 통합

**작업**:
1. Grade A 샘플 (6쌍 × 32 = 192) → 메트릭 계산
   - 입력: smc_main/samples/
   - tau_obj 사용: P1-3에서 계산한 per-pair 값

2. Per-pair Success_A, Success_C 계산
   ```
   Success_C = count(Avoid=1 AND Violation=0)  / 16
   Success_A = count(n_gate >= 3)  / 16
   ```

3. 무대 판정: 샘플 16개 기준
   ```
   if Success_C <= 0.25 AND Success_A >= 2/16:
     → "PASS" 생성 생략 후보 ✓
   else:
     → "FAIL" 내일 신규 생성 필요
   ```

**시간 예상**: 20~40분 (batch metrics 속도에 따라)

**산출**: `prescreening_results.json`
```json
{
  "mug_A": {"Success_A": 0.8, "Success_C": 0.1, "verdict": "PASS"},
  "mug_C": {"Success_A": 0.5, "Success_C": 0.3, "verdict": "FAIL"},
  ...
}
```

---

### Item P2-2: 내일 생성 대상 목록 최종화

**[의존성]**: P1-4 (valid pairs), P2-1 (prescreening 결과)

**작업**:
1. 유효한 쌍 확정 (P1-4에서 GT sanity 통과한 것들)
2. Prescreening FAIL 쌍 → 신규 생성 대상
3. 생성 수 결정:
   ```
   For each failed pair:
     - Method A (base_A): 16 samples
     - Method C (base_C): 16 samples
   Total generation requests = (# failed pairs) × 32
   ```

**시간 예상**: 5분 (문서 정리)

**산출**: `generation_targets.json`
```json
{
  "to_generate": [
    {"pair": "mug_A", "method": "A", "count": 16},
    {"pair": "mug_A", "method": "C", "count": 16},
    ...
  ],
  "to_skip": ["mug_C", "knife_C"],  // prescreening PASS
  "total_samples": 96
}
```

---

## Phase 3: s_phi Mask Inference + IoU Validation

### Item P3-1: GroundingScorer s_phi 추론

**[의존성]**: P2-2 (생성 대상 확정) or 병렬

**작업**:
1. GroundingScorer 로드
   - 파일: `src/dexter/model/grounding_scorer.py` (from commit 4e7551b)

2. Phase 2의 생성된 particles 또는 기존 Phase1 particles
   - 입력: particle에 대응하는 object GT semantics
   - 출력: s_phi mask prediction per particle

3. Mask 저장
   - 형식: {particle_id: binary_mask (per-point)}
   - 위치: `scratch/prep/s_phi_masks.json` or per-method dir

**시간 예상**: 30~60분 (배치 크기에 따라)

**[GPU 필요]**: GroundingScorer forward pass

**산출**: `s_phi_predictions.json`

---

### Item P3-2: Mask IoU vs GT

**[의존성]**: P3-1 (s_phi masks)

**작업**:
1. Oracle mask (GT를 그대로 mask로 사용) 구성
2. Predicted mask vs oracle IoU 계산
   ```
   IoU = |pred_mask ∩ oracle_mask| / |pred_mask ∪ oracle_mask|
   ```

3. Per-method IoU 통계 (base_A, base_C, BoN, SMC 등)

**시간 예상**: 10~20분

**산출**: `mask_iou_stats.json`

---

## Phase 4: Main Grid Generation & Evaluation

### Item P4-1: 본 그리드 세부 사양 확정

**[의존성]**: P2-2 (대상 쌍), P1-4 (tau_obj)

**작업**: 다음 파라미터 최종 확정

```yaml
experiment:
  valid_pairs: [...]  # P1-4에서 나온 유효 쌍들
  methods: 5
    - base_A_1seed  (oracle mask, seed1)
    - base_C_1seed  (oracle mask, seed1)
    - bon_16seeds   (BoN-C, 16 samples, seed [0,1,2,3])
    - bon_16seeds   (BoN-A, 16 samples, seed [0,1,2,3])
    - smc_16seeds   (SMC-A, 16 samples, seed [0,1,2,3])
  
  mask_variants:
    - oracle (GT label)
    - pred (s_phi prediction)  # BoN, SMC만
  
  seeds: [0, 1, 2, 3]
  sampling:
    T: 4.0 (temperature, fixed)
    top_k: 50
    eps_tok: 10mm (0.010m)
    lam: 2.0
    ESS_threshold: k/2
  
  decoding:
    cube_bounds: [-0.4, 0.4]^3  # meters
    bins: 256
    discretization: fixed (변경 금지)
  
  contact_dict: ECoT dummy (변경 금지)
```

**시간 예상**: 5분 (이미 정의됨, 확인만)

**산출**: `grid_config.yaml`

---

### Item P4-2: 배치 생성 실행

**[의존성]**: P4-1 (사양 확정), P2-2 (목록)

**작업**:
1. 남은 Step B 스크리닝 샘플 생성 (prescreening FAIL 쌍)
2. 본 그리드 모든 particles 생성:
   ```
   Num particles = |valid_pairs| × 5 methods × 4 seeds × (oracle + pred)
                 ≈ 10 pairs × 5 × 4 × 2 = 400 particles
   ```

3. 생성 중 저장:
   - contacts dict
   - raw token IDs
   - parsing result
   - metadata

**시간 예상**: **3~5 hours** (배치 속도 ~1 sec/particle 기준)

**[GPU 필요]**: LLM forward pass (메인 computational load)

**산출**: `main_grid_particles.json` (또는 per-seed/per-method 분산)

---

### Item P4-3: Isaac Gym 배치 평가

**[의존성]**: P4-2 (particles 완료)

**작업**:
1. 모든 particles → Isaac Gym simulation
2. Per-particle SimSuccess 계산
3. Metrics 통합:
   - FCR, Avoid, TCR, n_gate, SimSuccess
   - Per-particle JSON

**시간 예상**: **1~2 hours** (simulation batch 병렬화 정도에 따라)

**[GPU 필요]**: Isaac Gym (ray 병렬화)

**산출**: `sim_results.json`

---

### Item P4-4: 최종 결과 집계 + 분석

**[의존성]**: P4-3 (simulation 완료)

**작업**:
1. 모든 metrics 통합
2. Per-method 비교표
3. Per-pair 비교표
4. Mask variant 영향 (oracle vs pred)
5. Selection rule 유효성 검증

**산출**: `main_results_table.json`, `analysis_plots.html`

**시간 예상**: 30분

---

## Summary: Execution Timeline

| Phase | Item | Depends | Time | Critical Path |
|-------|------|---------|------|---|
| P1 | P1-1 (GT load) | — | 0.5h | ✓ |
| P1 | P1-2 (tau_obj) | P1-1 | 0.25h | ✓ |
| P1 | P1-3 (AvoidRate) | P1-2 | 0.25h | ✓ |
| P1 | P1-4 (Intent) | P1-3 | 0.25h | ✓ |
| P2 | P2-1 (Prescreening) | — (parallel) | 0.5h | ✓ |
| P2 | P2-2 (Finalize targets) | P1-4, P2-1 | 0.1h | ✓ |
| P3 | P3-1 (s_phi inference) | — (parallel) | 1h | |
| P3 | P3-2 (Mask IoU) | P3-1 | 0.25h | |
| P4 | P4-1 (Config finalize) | — (parallel) | 0.1h | ✓ |
| P4 | P4-2 (Batch generation) | P4-1, P2-2 | **3-5h** | ✓ |
| P4 | P4-3 (Simulation eval) | P4-2 | **1-2h** | ✓ |
| P4 | P4-4 (Analysis) | P4-3 | 0.5h | |

**Critical Path** (P1-1 → P1-2 → P1-3 → P1-4 → P2-1 → P2-2 → P4-2 → P4-3 → P4-4):
- **~6~7 hours** (GT sanity 0.25h + generation 3-5h + sim 1-2h)

**Parallel savings**: P2-1, P3, P4-1 동시 진행 가능 → 실제 wall-clock: **4-5 hours**

---

## Decision Points (내일 아침 확인해야 할 것)

- [ ] OakBase GT 라벨 경로 및 포맷
- [ ] DexGYS part1-intent annotation 소스
- [ ] Phase1 metadata: 4 seeds의 target object 확인
- [ ] Grade A prescreening 목표 threshold (Success_A/C 기준)
- [ ] 신규 후보 쌍 추가 여부 (총 몇 쌍 실험할지)
- [ ] s_phi mask oracle vs pred 모두 필요한지, 아니면 oracle만?

---

## Notes

1. **Generation bottleneck**: P4-2에서 3-5시간 소요 → 조기 시작 권장
2. **Simulation bottleneck**: Isaac Gym batch parallelization 중요
3. **Mask inference (P3)**: P4-2와 병렬 가능하면 시간 단축
4. **Constant freeze**: grid_config.yaml의 모든 파라미터는 고정 (변경 금지)

