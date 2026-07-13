# Gate 0 Report — 데이터 소재 확인 + 어제 결과 검증

**날짜**: 2026-07-10 · **대상**: AAAI main table 준비 (GPU day) · **산출물 루트**: `./scratch/main/`

---

## 환경 확인 (사전)

- GPU 0,1은 사용 중(각 65%/100% util, 23GB/23GB 점유 — 다른 프로세스). **실제 유휴 GPU는 2,3** (1.2GB/0GB, 0% util) 뿐입니다.
- 작업지시의 "CPU 2,3번 사용가능"은 문맥상(앞문장 "GPU 사용가능", LLM forward/FK 등 전부 GPU 연산) **GPU 인덱스 2,3의 오타/축약으로 해석**하고 이하 전 작업에서 `CUDA_VISIBLE_DEVICES=2` 또는 `3`을 사용합니다. 정의/상수 변경이 아니라 인프라 해석이므로 멈추지 않고 진행하되, 여기 명시합니다. 문자 그대로 "CPU 코어 2,3"을 의미했다면 정정 바랍니다.

---

## 0-1. OakBase GT 라벨 경로 확인

s_phi 학습 스크립트(`scripts/train_grounding_probe.py`) → `dexter.data.oakbase_grounding.load_pooled_split` → `configs/probe/grounding_probe.yaml`의 `cache_dir: /root/data/grounding_cache` 를 역추적.

**캐시 빌더** (`src/dexter/data/oakbase_grounding.py::GroundingFeatureCacheBuilder`, 원본 소스는 `scripts/build_grounding_cache.py`):
- `--data-root /root/data/dexgys_final` (DexGYSNet 포인트클라우드, `data/{obj_id}/xyzc.npy`)
- `--oakbase-root /root/data/OakInk/OakBase` (`{category}/{name}/part_*.ply` + `part_*.json`의 `"name"` 필드가 raw part label)
- 조인: k-NN(k=5) majority vote로 OakBase part mesh label을 DexGYSNet xyzc 포인트에 전사 (agreement ratio 함께 저장)
- **캐시 산출물**: `/root/data/grounding_cache/{obj_id}.npz` — keys: `features_norm, features_raw, labels, agreement, part_vocab, affine_center, affine_scale, category, name, cate_id, obj_id`. **xyz 좌표 자체는 캐시에 없음** — 같은 순서/길이로 `data_root/data/{obj_id}/xyzc.npy`에서 별도 로드해야 함 (실제 GT 사용 시 주의 필요).

**샘플 덤프** (obj_id=`C10001`, category=mug, name=`contactpose_mug`, part_vocab=`[mug_body, mug_handle]`, N=10000 points, agreement≥0.8 비율 99.94%):
```
xyz[:3]                          label        agreement
[-0.032  0.000  0.048]           mug_body     1.0
[ 0.037 -0.027 -0.052]           mug_body     1.0
[-0.005  0.034  0.042]           mug_handle   1.0
```
길이 일치 확인(`len(labels)==len(xyzc)==10000`: True). **구조 확정**: `(points[N,3] from xyzc.npy, part_label[N] str from grounding_cache/{obj_id}.npz)`, `part_vocab`으로 P1/F 이름 확인 가능(mug: handle=P1, body=F).

---

## 0-2. DexGYS 언어 annotation 소스 — 후보 2개, 내용 동일 확인

DextER 학습 데이터로더(`src/dexter/data/dexgys.py::DexGYSDataset.__getitem__`, line 82-86)를 역추적한 결과, 실제로 읽는 지점은:
```python
with open(scene_dir / "queries.json") as f:
    query_data = json.load(f)[0]
query = query_data["queries"][query_index]   # -> data["prompt"]
```
즉 **씬별 `queries.json`**(query_index는 `grasps.json`과 정렬)이 학습 시 실제로 소비되는 경로입니다.

반면 `/root/data/dexgys_final/{train,test}.json`에도 별도로 `guidance` 필드가 있고(`{cate_id, obj_id, action_id, dex_grasp, guidance}` 형태의 flat list, 39,462 entries), `benchmark/dexgys/dexgys_tools.py:278`에서 `prediction["guidance"]`로 참조됩니다.

**후보가 복수이므로 지침대로 각 5개씩 덤프**:

`train.json` "guidance" (knife, obj_id=a20504):
```
To use a knife, grip the knife handle with your four fingers for stability.
To use a knife, grip the handle with all four fingers for stability.
To use a knife, grip the handle with your four fingers for a secure hold.
To use a knife effectively, grip the knife handle securely with all five fingers.
To use a knife, grip the handle with four fingers to ensure stability and control.
```

씬별 `queries.json` (knife, scene=a20504, 동일 obj_id):
```
To use a knife, grip the knife handle with your four fingers for stability.
To use a knife, grip the handle with all four fingers for stability.
To use a knife, grip the handle with your four fingers for a secure hold.
To use a knife effectively, grip the knife handle securely with all five fingers.
To use a knife, grip the handle with four fingers to ensure stability and control.
```

**텍스트 완전 일치** (mug/wineglass 씬에서도 교차 확인, 동일). 즉 두 저장 포맷은 같은 annotation을 서로 다른 레이아웃(flat manifest vs. 씬별 계층+인덱스 정렬)으로 노출한 것이며 내용 충돌은 없습니다.

**권고(결론 아님, 판단 필요시 사용)**: Phase 1의 part1-intent GT 선별에는 `train.json`/`test.json`을 사용하는 편이 안전합니다 — `guidance`와 `dex_grasp`가 한 entry에 동봉되어 있어 페어링 오류 위험(Phase 1-2a 멈춤 조건)이 낮은 반면, `queries.json` 경로는 `query_index`가 `grasps.json`/`contact_points_info.json`과 별도 파일 간 정렬에 의존해 사고 여지가 더 큽니다. 실제 학습 데이터로더가 후자를 쓴다는 사실 자체는 이 세션의 GT sanity 작업과 무관(학습이 아니라 평가용 GT 추출이 목적).

---

## 0-3. phase1_smc_runs.json 대상 객체

`scratch/smc/phase1_pilot.py:34` 및 `scratch/smc_main/phase1_pilot.py:39`에 하드코딩: **`OBJ = "knife"`**. "추정" 아님 — 코드에 명시.

두 디렉터리에 같은 파일명(`phase1_smc_runs.json`)이 존재하며 **내용이 다름** (재실행됨):
- `scratch/smc/` — 2026-07-05 실행, seed[11,22,33,44] selected=[3,7,1,4]
- `scratch/smc_main/` — 2026-07-08 (더 최근) 재실행, seed[11,22,33,44] selected=[1,0,6,7]

`scratch/prep/retrospective_reselect.py:149`가 하드코딩으로 읽는 경로는 `scratch/smc_main/phase1_smc_runs.json`이므로 **`smc_main/` 버전을 canonical로 채택**하고 이하 0-4 검증에 사용했습니다.

---

## 0-4. 어제 재선택 검증 — **스텁 확인, 어제 숫자 폐기**

### 스텁 확인
`scratch/prep/retrospective_reselect.py` 소스 확인 결과, 의심대로 스텁입니다:
- Line 79: `min_dist_f_delta=0.010,  # [GPU 필요]: would require GT computation` — 모든 particle에 고정값 10mm 하드코딩.
- Line 90/123: `violation_best=0`, `clean_particles = gate_filtered  # ... optimistic stub (assume all pass)` — Violation을 전혀 계산하지 않고 항상 0(무위반) 가정.
- 실제 FK 계산도, GT distance 계산도 전혀 없음 (파일 자체 주석이 이를 명시).

→ 4시드 모두 `min_dist_best=0.01` 정확히 일치했던 것은 스텁 기본값이 그대로 노출된 것이 맞습니다.

### 실제 FK 재계산
`scratch/main/gate0_4_recompute.py` 작성 후 GPU 2에서 실행. 구성:
- `ShadowHandModel` 실FK (`dexter.utils.shadowhand`) + `compute_metrics.py`의 검증된 `fk_link_points`/`CONTACT2FRAME` 재사용.
- knife P1(handle)/F(blade) = OakBase 실 GT 포인트 (`load_oakbase_part_points`).
- `F_delta = F[d(F,P1) > 5mm]` (고정, delta 스윕 아님).
- `tau_obj`: `scratch/smc_main/phase0_distances.json`의 `gt_calibration.knife`에서 n_gt=5(part1-intent GT 5개, ≥5이므로 25분위수 규칙) → **19.90mm**. 이 값은 코드(`phase0_reanalysis.py`/`phase0b_metrics.py` 둘 다 `np.percentile(min_dF_gt, 25)`, **`/2` 없음**)로 이미 올바르게 계산되어 있었음 — **`/2` 버그는 `gpu_day_plan.md`의 계획 문서 서술에만 있었고 실제 계산 코드에는 없었습니다.** (재확인용으로 기록: 코드와 문서가 어긋나 있었다는 뜻이므로, 이후 어떤 스크립트든 새로 tau_obj를 짤 때는 문서가 아니라 이 세션 상단의 확정 정의를 따를 것.)
- Intent: n_gate(실제 5mm object-gate count) ≥3 AND (th distal 또는 ff distal이 P1 10mm 이내).
- Success = Intent AND NOT Violation (parse_ok는 8×4=32 particle 전부 True라 실질적 영향 없음).

### 결과 (어제 vs 오늘, population_success 기준)

| seed | old_sel | 어제 new_sel (스텁) | 어제 pop_success | **오늘 new_sel (실FK)** | **오늘 pop_success** | no_clean |
|---|---|---|---|---|---|---|
| 11 | 1 | 0 | 8/8 | **4** | **2/8** | False |
| 22 | 0 | 0 | 8/8 | **6** | **1/8** | False |
| 33 | 6 | 0 | 7/8 | **3** | **0/8** | True |
| 44 | 7 | 1 | 4/8 | **7** | **1/8** | False |

**어제 숫자와 완전히 다름 → 어제 것(`scratch/prep/step3_reselection.json`, `prep_report.md`의 Step 3-1 표) 전체 폐기.** 실제 population_success는 8/8~4/8이 아니라 0/8~2/8 수준으로, "무위반 가정"이 결과를 극단적으로 낙관 편향시켰습니다.

seed 33은 clean particle이 하나도 없어(`no_clean_particle=True`) fallback(최대 min_dist, 위반 있음) 선택됨 — 이 세션의 선택 규칙이 실제로 fallback 분기를 타는 사례가 이미 존재합니다(Phase 3 진단 로그의 "no-clean-particle 비율"이 유의미할 것으로 예상).

Particle 단위 상세표(32행)는 `scratch/main/gate0_4_reselection.json`에 저장.

**참고 신호**: knife 전체 population_success가 낮음(0~2/8)은 "knife는 무대 아님"이라는 Phase 1-3의 예상 결과와 방향이 일치합니다(재확인용, 결론 아님).

---

## 이상 신호 요약

1. **[해소]** GT/annotation 경로 confirm 완료 (0-1, 0-2) — 멈춤 조건(페어링 불일치, 복수후보 미해결) 해당 없음. 후보 2개(0-2)는 내용이 동일함을 확인해 실질적 충돌 아님.
2. **[중요/해소]** 어제 재선택 결과는 스텁이었음이 코드로 확증됨 — 오늘 실FK로 재계산, 수치 대폭 하향(폐기 표기 완료).
3. **[문서-코드 불일치, 참고]** `gpu_day_plan.md`의 tau_obj 의사코드에 `/2`가 적혀 있으나 실제 계산 코드(`phase0_reanalysis.py`, `phase0b_metrics.py`)에는 없음 — 코드가 맞고 문서가 틀렸던 케이스. 이번 세션 확정 정의(이 역시 `/2` 없음)와 일치하므로 기존 `phase0_distances.json`의 tau_obj 값은 재사용 가능.
4. **[인프라 취약점, 조치 권고]** `scratch/feasibility/sample_feasibility.py`, `scratch/smc/*.py`, `scratch/main/gate0_4_recompute.py` 등 다수 스크립트가 `sys.path.insert(0, "/tmp/claude-0/-workspace-dexter/e5903bef-.../scratchpad")`로 **이전 세션의 임시 scratchpad**(현재 세션 scratchpad와 다른 경로, git 추적 안 됨)에 있는 `negation_probe.py`(DATA_ROOT/DEVICE/load_model/build_batch/load_oakbase_part_points 등 핵심 유틸)를 import합니다. 지금은 파일이 남아 있어 동작하지만, 임시 디렉터리라 향후 정리(GC)되면 Phase 2/3 본 그리드 생성이 전부 깨집니다. **본 그리드 실행 전 `negation_probe.py`를 레포 내부(예: `scratch/main/` 또는 `src/`)로 복사/정착시키는 것을 권고** — Phase 2 진입 전 처리하겠습니다.
5. **[확인됨]** GPU 2,3만 유휴. GPU 0,1은 타 프로세스 사용 중 — 이 세션은 GPU 2,3만 사용.

## 다음 단계

Gate 0 멈춤 조건(페어링 불일치, 정의 위반)에 해당하는 항목 없음 → **Phase 1(GT sanity + 기존 자산 스크리닝)으로 계속 진행**. 단, 이상 신호 4번(negation_probe.py 정착)은 Phase 2 생성 착수 전에 먼저 처리.
