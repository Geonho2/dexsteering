# Grounding feature 캐시 구축 + probe 본학습 전 go/no-go 검증 (2026-07-08)

> 선행 문서: [partfield-probe-recon.md](partfield-probe-recon.md) (이번 구현의 직접 근거),
> [oakbase-negation-steering.md](../oakbase-negation-steering.md) (좌표 정합, identity),
> [dataset analysis.md](../dataset%20analysis.md) (join coverage 98.2%, cate_id 매핑).
> 이 문서는 (1) OakBase 라벨링 + PartField feature 캐싱 파이프라인의 `src/` 정식 구현과
> (2) 그 캐시로 돌린 probe 본학습 전 go/no-go 검증 결과를 기록한다.

## 구현물

- `src/dexter/data/oakbase_grounding.py` — join 로직(`resolve_oakbase_instance`),
  k-NN(k=5) 다수결 라벨러(`label_points_knn_with_agreement`, agreement ratio 포함),
  per-object 좌표 정규화(`compute_object_affine`), `GroundingFeatureCacheBuilder`,
  캐시를 읽는 `GroundingDataset`. join/라벨링 로직은
  `scratch/screening/phase1_2_ab_screen/ab_screen.py`(`load_oakbase_part_points`,
  `build_xyzc_label_index_knn`, `label_points_knn`)의 k=5 다수결 방식을 그대로
  포팅하되, 그 스크래치 버전이 버리던 agreement ratio를 추가로 보존했다(경계 분석에 필요).
- `scripts/build_grounding_cache.py` — 캐시 빌드 진입점. `EncoderConfig(type="partfield",
  variant="base", normalize_point_cloud=True, downsample_patch_embeddings=True,
  freeze=True)` + `PartField.from_pretrained(...)`로 `configs/model/dexter.yaml`과
  동일한 설정의 frozen encoder를 로드한다.
- `assets/grounding/part_name_canonical.json` — OakBase 67개 unique part 이름 전체에
  대한 `{원문: {canonical, display}}` 테이블. 오타 정규화(`camera_grip_and_control_pannel`→
  `..._panel`, `camera_len`→`camera_lens`, `controller_pannel`→`controller_panel`) 및
  자연어 display("the blade of a knife" 형태) 포함. `eyeglasses`의 `left/right_template_bar`는
  "temple bar"가 아니라 안경 업계 표준 용어인 "temple arm"으로 판단해 canonical을
  `left/right_temple_arm`으로 정정했다(원문 자체의 표기 관례 오류로 보임, 오타 정규화와
  같은 취급).
- `scratch/grounding_gate/gate_check.py` — Task 2 go/no-go 검증 스크립트(분석 전용,
  기존 `scratch/feasibility`, `scratch/smc` 관례를 따라 scratch에 위치).

## 캐시 통계

`CUDA_VISIBLE_DEVICES=0 python scripts/build_grounding_cache.py --cache-dir /root/data/grounding_cache`
실행 결과 (소요 3534초 ≈ 59분, GPU 0 단독 사용):

| | 개수 | 비고 |
|---|---|---|
| 전체 candidate obj_id | 1649 | train.json+test.json unique obj_id 합집합 |
| 캐시 성공 (`ok`) | **1624 (98.5%)** | |
| `xyzc.npy` 없음 | 0 | |
| join 실패 | 25 (1.5%) | 아래 분해 |
| train/test 양쪽에 나타난 obj_id | 4 | `C37001, C90001, C91001, O93001` — 전부 test로 배정(로그에 기록) |
| 디스크 사용량 | 25 GB | 객체당 fp16 448채널 feature 2벌(raw+norm) + 라벨/agreement |

이 **98.5%**는 [dataset analysis.md](../dataset%20analysis.md) §4에서 이전에 측정한 join
coverage(98.2%, 1624/1653 스킴 differ)와 사실상 동일한 수치이며, 실패 사유 분해도 정확히
일치한다 — 즉 이번 `src/` 정식 구현이 이전 census의 join 로직을 정확히 재현했다는
교차 검증이기도 하다:

- **카테고리 자체가 OakBase 29개에 없음** (`apple`, `banana`, `donut`, `stapler` 각 1건,
  `phone` 10건 = 총 14건): 구조적으로 불가능.
- **카테고리는 매칭되나 인스턴스 폴더/ply 없음** (11건): `cylinder_bottle` 5건
  (`s15503/15520/15547/15634/15637`), `knife` 2건(`s20265/20298`), `squeezable` 2건
  (`021_bleach_cleanser`, `mewon_shampoo`), `lotion_pump` 1건(`dispenser18`),
  `cylinder_bottle` virtual 1건(`contactpose_waterbottle`).

## Task 2 — go/no-go 검증 결과

검증 스크립트: `scratch/grounding_gate/gate_check.py` (agreement ≥ 0.8 필터,
`LogisticRegression` + `StandardScaler`, seed=0). 원시 수치는
`scratch/grounding_gate/gate_results.json`에 전부 있음.

### (a) 객체별 linear probe (test split 전체, 274개 객체 평가, 45개 스킵)

- **macro mean accuracy (카테고리 평균의 평균) — 정규화 frame: 0.9985, raw frame: 0.9987**
- micro mean accuracy (객체 단순 평균) — 정규화 frame: 0.9990, raw frame: 0.9981
- 스킵된 45개 전부 "필터링 후 part가 1개뿐"(agreement≥0.8 필터 후에도 unique part
  vocab이 1개인 인스턴스 — bowl 대부분(1-part 카테고리)과 mug 일부(`s10149` 등,
  cap-누락형 인스턴스), 사유는 스킵 목록 참고). **분류할 대상이 없어 스킵된 것이지
  실패가 아니다.**
- 카테고리별 요약 (26개 카테고리 중 test에 인스턴스가 있던 26개 전부 표시, `n`=평가된
  객체 수):

  | category | n | norm | raw | category | n | norm | raw |
  |---|---|---|---|---|---|---|---|
  | binoculars | 6 | 0.9986 | 0.9991 | lightbulb | 2 | 0.9995 | 1.0000 |
  | bottle | 9 | 0.9977 | 0.9924 | lotion_bottle | 4 | 0.9982 | 0.9987 |
  | camera | 11 | 0.9966 | 0.9979 | marker | 13 | 0.9992 | 0.9993 |
  | cylinder_bottle | 83 | 0.9993 | 0.9981 | mouse | 1 | 0.9960 | 0.9990 |
  | eyeglasses | 21 | 0.9990 | 0.9994 | mug | 32 | 0.9988 | 0.9960 |
  | flashlight | 3 | 0.9995 | 0.9993 | pincer | 1 | 1.0000 | 0.9995 |
  | frying_pan | 1 | 1.0000 | 1.0000 | power_drill | 1 | 0.9930 | 0.9990 |
  | game_controller | 2 | 0.9942 | 0.9982 | scissor | 1 | 1.0000 | 0.9990 |
  | hammer | 3 | 0.9998 | 0.9997 | screwdriver | 1 | 0.9995 | 0.9990 |
  | headphones | 9 | 0.9993 | 0.9992 | squeeze_tube | 1 | 1.0000 | 1.0000 |
  | knife | 57 | 0.9996 | 0.9985 | teapot | 4 | 0.9976 | 0.9989 |
  | wineglass | 4 | 0.9989 | 0.9991 | toothbrush | 1 | 0.9990 | 0.9990 |
  | trigger_sprayer | 2 | 0.9980 | 0.9985 | wrench | 1 | 0.9995 | 0.9995 |

  **전 카테고리가 99% 이상**(최저는 game_controller 0.9942/camera 0.9966 — 둘 다
  `n`이 작아 통계적 변동이 큰 카테고리). `n=1`인 카테고리(frying_pan, mouse, pincer,
  power_drill, scissor, screwdriver, squeeze_tube, toothbrush, wrench)는 test split에
  인스턴스가 하나뿐이라 category-level 평균이 곧 단일 객체 정확도임에 유의 — 이런
  long-tail 카테고리는 확인됨이라기보다 참고 수치.

### (b) cross-object 일반화 (knife, probe 본학습 저비용 프록시)

- train knife 객체 20개(정렬 후 앞 20개: `C20001, S20001, S20005, S20021, S20022,
  a20501~a20517`)의 agreement≥0.8 점을 풀링해 단일 `LogisticRegression` 학습 →
  test knife 57개 객체 각각에서 평가.
- **정규화 frame 평균 정확도: 0.9579**, raw frame 평균 정확도: **0.8115**.
- 정규화 frame이 raw보다 뚜렷이 우수 — [partfield-probe-recon.md](partfield-probe-recon.md)
  Task A5에서 실측한 "raw 좌표는 PartField가 가정하는 `[-1,1]` 큐브의 약 11%만 채운다"는
  문제가 실제로 cross-object 일반화 성능에 악영향을 준다는 것을 정량적으로 확인한 것
  — **사전 결정된 per-object bbox 정규화(center+0.9/max_abs_extent scale) 설계가
  단순히 이론적 우려가 아니라 실측으로 유의미한 이득이 있음을 보여준다.**
- 정규화 frame 기준 57개 test 객체 중 최저치: `s20201` (0.4588, 거의 chance 수준),
  `s20301`(0.8363), `s20120`(0.8526) — 나머지는 대부분 0.90 이상. `s20201`은 원인
  미조사 상태로 **불확실 항목**에 남긴다(기하가 특이하거나 라벨 노이즈가 심한
  개체일 가능성, probe 본학습 전 개별 확인 권장).

### (c) 경계 분석 (knife, 2개 객체)

- `C20001`: boundary point(agreement<1.0) 17개, `S20001`: 14개.
- PCA 2D 시각화(정규화 frame feature) — `scratch/grounding_gate/boundary_S20001.png`,
  `boundary_C20001.png`. **`knife_blade`/`knife_handle` 두 클러스터가 PCA 2D에서도
  뚜렷이 분리되고, boundary point들은 정확히 그 두 클러스터 사이 seam에 위치한다**
  (S20001 그림에서 육안으로 명확히 확인됨) — part-aware separability가
  [partfield-probe-recon.md](partfield-probe-recon.md) Task A5의 cosine-sim 실측
  결과와 일관되게 재확인됨.
- 다만 boundary point의 **KNN 다수결 라벨과 "같은 객체 내 unanimous point들의
  centroid에 더 가까운 쪽"이 일치하는 비율**은 `C20001` 58.8%, `S20001` 28.6%로 낮다.
  이는 probe 성능의 결함이 아니라 **agreement<1.0인 점 자체가 기하학적으로 경계에
  있어 "정답"이라는 개념 자체가 흐릿하다는 뜻**으로 해석한다(seam 위 점은 k=5 투표도
  거의 반반으로 갈리고, feature도 두 centroid 중간에 위치하므로 어느 쪽으로도
  "가깝다"고 판정되기 쉽다) — 즉 (a)/(b)에서 이미 agreement≥0.8로 이런 점을
  걸러내는 설계가 타당했음을 사후적으로 뒷받침하는 결과.

### GO/NO-GO 판정

**판정: GO** (probe 본학습 진행)

- (a) 정규화 frame macro mean accuracy = 0.9985 ≥ 0.95 → 통과
- (b) 정규화 frame cross-object 평균 정확도 = 0.9579 ≥ 0.85 → 통과
- 두 기준 모두 통과했으므로 "GO (일반화 취약 신호)" 케이스가 아니라 **정통 GO**.
- raw frame은 (a)는 통과하지만 (b)에서 0.8115로 기준 미달 — per-object 정규화
  프레임을 probe의 기본 입력으로 채택해야 한다는 근거가 됨(사전 결정 사항이
  실측으로 재확인됨).

## 불확실 목록

1. **`s20201`(knife) cross-object 정확도가 0.459로 이상치**: 원인(기하학적 특이성 vs
   라벨링 오류 vs OakBase part 분할 자체의 문제)을 조사하지 않았다. probe 본학습
   데이터셋 구성 전에 개별 확인 권장.
2. **경계 분석의 centroid-매칭 비율 해석**: 58.8%/28.6%가 "boundary 라벨 자체의
   근본적 모호함" 때문인지 아니면 PartField feature가 경계에서 systematically 한쪽
   part로 치우치는 편향이 있는지는 이번 2개 객체 사례만으로는 확정할 수 없다
   (표본이 작음, knife 1종류만 확인).
3. **`n=1`인 롱테일 카테고리 9개**의 accuracy가 카테고리 대표값으로서 통계적
   신뢰도가 낮음 — probe 본학습 시 이 카테고리들의 성능은 별도 주의 필요.
4. **캐시의 `features_raw`는 이번 게이트 검증(비교용)에만 쓰이고, probe 본학습
   입력으로는 정규화 frame만 쓰는 것이 맞는지**는 (b) 결과로 사실상 답이 나왔지만,
   raw frame을 아예 캐시에서 제거할지 (디스크 절반 절약) 향후 ablation을 위해 계속
   보관할지는 결정하지 않았다.
5. **agreement 임계값 0.8의 최적성**: 사전 결정 사항으로 고정했고 결과가 이미
   충분히 좋아 재조정 필요성은 낮아 보이지만, 0.6/0.9 등 다른 임계값과 비교한
   ablation은 하지 않았다.

## 재현

```
CUDA_VISIBLE_DEVICES=0 python scripts/build_grounding_cache.py \
    --data-root /root/data/dexgys_final \
    --oakbase-root /root/data/OakInk/OakBase \
    --cache-dir /root/data/grounding_cache

CACHE_DIR=/root/data/grounding_cache python scratch/grounding_gate/gate_check.py
```
