# OakBase 기반 negation steering: forbidden-region join & 좌표 정합 (2026-06-25)

> **새 Claude Code 세션에서 이 작업을 이어간다면 이 파일을 먼저 읽을 것.** 아래 내용은
> 두 세션에 걸쳐 코드/데이터를 직접 읽고 실행해서 확인한 사실이며, 추측이나 미확인
> 내용은 "불확실"로 명시해뒀다.

## 연구 배경

DextER(language-driven dexterous grasp generation, Qwen2.5-0.5B 백본 autoregressive
모델)를 베이스라인으로, negation(회피 표현, 예: "칼을 잡되 칼날은 피해라")을 처리하는
**inference-time SMC(Sequential Monte Carlo) steering** 방법을 연구 중이다.

- DextER는 학습 데이터에 긍정 명령형만 있어서 negation에 취약하다.
- 접근: 모델은 재학습하지 않고, 생성 과정에서 contact token이 "피해야 할 3D
  영역(forbidden region)"에 닿으면 해당 particle의 weight를 낮춰 회피를 유도한다.
- forbidden region의 소스는 **OakBase**(OakInk의 object part segmentation —
  객체/part별 `.ply` point cloud + `.json` 속성, `/root/data/OakInk/OakBase/`).
- 이 방법이 성립하려면 OakBase part region과 DextER가 contact token을 디코딩하는
  3D 좌표 프레임이 정확히 일치해야 한다. 이 문서는 그 정합을 확인한 과정과 결론을
  기록한다.

## 1. DextER 내부 좌표 변환 체인 (1차 세션 조사)

코드 위치: `/workspace/dexter` (이 repo). 데이터: `/root/data/dexgys_final/`.

- **데이터 포맷**: 객체당 `data/{scene_name}/`에 `xyzc.npy`(point cloud 10000개 +
  query별 mask 채널), `grasps.json`, `queries.json`, (조건부) `contact_points_info.json`.
  `scene_name` = `obj_id` = OakInk 계열 id.
- **raw → 모델 입력 변환**: `DexGYSDataset.__getitem__`
  (`src/dexter/data/dexgys.py:69-113`)에서 `pointcloud = xyzc[:, :3]` — **centering,
  scale normalization, 축 변경 코드 전혀 없음.** `transforms.normalize_pc`/`rotate`는
  config상 `enabled: false`(`configs/data/dexgys.yaml:16,21`). `transforms.normalize`는
  `enabled: true`지만 정규화 대상 키(`assets/dexgys/norm_stats.json`)가 `state`/`actions`뿐이라
  **pointcloud/contact에는 영향 없음.**
- **contact position bin 디코딩**(가장 중요): `GraspTokenizerQwen3.__init__`
  (`src/dexter/models/action_tokenizer.py:170-217`) —
  ```python
  position_bins: int = 256
  min_position: float = -0.4
  max_position: float = 0.4
  position_bins_array = np.linspace(min_position, max_position, n_position_bins)
  position_bin_centers = (bins_array[:-1] + bins_array[1:]) / 2.0
  ```
  동일 값이 `configs/model/dexter.yaml:30-32`에도 있음 → **전역 고정 하드코딩**,
  객체별 통계 아님. 디코딩: `decode_token_ids_to_position`
  (`action_tokenizer.py:584-599`)이 `position_bin_centers[bin_idx]`를 단순 lookup.
  bin width ≈ 0.8/255 ≈ 3.14mm. 토큰 그래머는
  `<|joint_start|> (<joint> <pos><pos><pos>)* <|joint_end|>`
  (`src/dexter/models/dexter/generation_dexter.py:24-26`).
- **결론**: `xyzc.npy`/`contact_points_info.json`에 저장된 좌표가 곧
  **model_frame**이다. DextER 쪽에는 추가 변환이 없다.

(참고: `scripts/test.py` 안의 `__main__` 스모크테스트는 `min_position=-0.2,
max_position=0.2`를 쓰는데, 이건 그 스크립트 자체의 예시값이고 실제 학습/추론에 쓰이는
값은 `configs/model/dexter.yaml`의 `[-0.4, 0.4]`다. 헷갈리지 않도록 명시.)

## 2. OakBase ↔ DextER join key 체인 (2차 세션 조사)

### join 경로

```
scene_name (=obj_id, /root/data/dexgys_final/{train,test}.json에 직접 있음:
            {"cate_id": "apple", "obj_id": "C90001", ...})
  → /root/data/dexgys_final/meshes/metaV2/object_id.json[obj_id]        (real, 101개)
    또는      .../metaV2/virtual_object_id.json[obj_id]                 (virtual/shapenet, 1700개)
    (먼저 object_id.json 조회, 없으면 virtual_object_id.json)
  → ["name"] 필드
  → /root/data/OakInk/OakBase/{category}/{name}/part_*.ply
```

`category`는 `queries.json`의 `class_name`(=`train.json`의 `cate_id`)과 거의 일치
(표기 차이: `cameras`↔`camera`, `fryingpan`↔`frying_pan`, `gamecontroller`↔
`game_controller` 등 단수/복수·언더스코어 차이 정도).

**커버리지 주의**: `apple`/`banana`/`donut`/`phone`/`stapler` 같은 cate_id는 OakBase의
29개 카테고리 자체에 없음 → 이 객체들은 forbidden-region을 만들 수 없음. (OakBase
카테고리 전체 목록: binoculars, bottle, bowl, camera, can, cup, cylinder_bottle,
eyeglasses, flashlight, frying_pan, game_controller, hammer, headphones, knife,
lightbulb, lotion_bottle, marker, mouse, mug, pincer, power_drill, scissor,
screwdriver, squeeze_tube, teapot, toothbrush, trigger_sprayer, wineglass, wrench.)
전체 dexgys 데이터셋에서 이 join이 몇 %나 성공하는지는 **아직 측정 안 함** (Next
Steps 참고).

virtual(shapenet 파생) 객체도 OakBase에서 직접 인스턴스를 찾을 수 있었다 — "virtual은
OakBase에 part가 없을 수 있다"는 우려는 검증한 4개 샘플 모두에서 발생하지 않았다.

### 좌표 변환: identity로 확인됨

OakInk 원본 mesh를 정렬하는 변환 메타데이터가 데이터 안에 실제로 존재한다:
- real 객체: `OakInkObjectsV2/{name}/align/model_align.json` (scale + rot) 또는
  변환 메타데이터 없이 `scan.obj`/`{name}.obj` 그대로.
- virtual 객체: `OakInkVirtualObjectsV2/{name}/align/model_scale.json` (scale + rot)
  + `manually_transf.pkl` (보정용 4x4 translation).
- `knife` 카테고리에만 추가로 `OakBase/knife/{name}/align-pc/model_align.pcd` 존재
  (287개 중 286개).

**그런데 OakBase의 `part_*.ply`는 이 변환을 다시 적용할 필요가 없다** — 이미
`model_align`/`xyzc` 프레임으로 정렬된 상태로 저장돼 있다. 검증:

| 객체 | xyzc→OakBase part NN 평균거리 | bbox 대각선 대비 |
|---|---|---|
| A01001 / dispenser1 (real, trigger_sprayer) | 0.45mm | 0.18% |
| O01000 / omo_cleaner (real, trigger_sprayer) | 0.42mm | 0.18% |
| s15176 / cylinder_bottle_s176 (virtual, 회전대칭) | 0.56mm | 0.19% |
| S20001 / knife_s001 (virtual, 비대칭) | 0.31mm | 0.14% |

(`scipy.cKDTree`로 측정, 거리는 메쉬/포인트클라우드 샘플링 noise 수준.) 변환을 다시
적용하면 정합이 깨지는 것도 확인함(예: s15176에 `model_scale.json`의 S·R을 다시 적용
시 extent가 `[0.0275,0.0795,0.0276]`로 망가짐, 원래는 `[0.0926,0.0926,0.2671]`).

비대칭 객체(knife, trigger_sprayer)는 trigger/nozzle/blade 같은 비대칭 part 위치까지
시각적으로 정확히 일치해서 **rotation 누락 가능성도 배제**됨. `cylinder_bottle`은
회전대칭체라 z축 회전을 point-level로도 100% 배제할 수 없지만, part 분할
(`bottle_body`/`bottle_cap`)이 회전축(z)을 따라 이뤄져 있어 실질적으로 무해함.

시각화: `docs/visualizations/oakbase-alignment/overlay_{A01001,O01000,s15176,S20001}.png`
(2x2: 두 시점 × [xyzc를 OakBase part로 라벨링한 결과 vs OakBase part 원본]).
knife_s001 원본 메쉬/point cloud 파일은
`docs/visualizations/oakbase-alignment/raw-meshes/knife_s001/`에 복사해둠
(`dexter_side/align/model_align.obj` = DextER가 쓰는 frame의 mesh,
`oakbase_side/part_0{1,2}.ply` = OakBase part).

### sanity check: grasp contact가 실제로 기대 part에 떨어지는가

`contact_points_info.json`의 finger-link contact point를 OakBase part에 대한
nearest-neighbor로 라벨링해서 query 텍스트와 비교:

- **knife_s001 (S20001)**: query 0~4("grip the handle...") → 100% `knife_handle`.
  query 5("ensure the blade is not pointed towards the recipient") → **100%
  `knife_blade`**. → 학습 데이터에 "blade를 피하라"는 의도가 전혀 반영 안 돼 있고,
  blade가 언급되면 오히려 blade에 contact가 생기는 패턴이 실제로 존재함. **이건 본
  연구 motivation을 데이터로 직접 보여주는 사례.**
- **cylinder_bottle_s176 (s15176)**: 15개 query 중 13개는 텍스트("grasp the body")와
  일치(`bottle_body`). 2개(Q6,Q7)는 forefinger 일부가 `bottle_cap` 경계 쪽으로
  분류됨 — body/cap 경계(목 부분) 근처 noise로 보이고, systematic 오류는 아님(전부
  틀렸다면 좌표 정합 문제겠지만 일부만 그렇다).
- **omo_cleaner (O01000)**: `trigger`/`closure`가 물리적으로 인접해서, "press the
  trigger"라고 명시된 query에서도 contact가 `closure`로 분류되는 경우가 잦음. →
  **단일 nearest-point 라벨링은 작고 인접한 part 사이에서 noise가 크다.** 실제
  forbidden-region reward를 만들 때 margin이나 k-NN 다수결 같은 보정이 필요할 수 있음.

## 3. 결론

OakBase part region을 DextER의 contact 디코딩 좌표와 같은 프레임으로 가져오는 데
**추가 변환이 필요 없다 (identity)**. 즉:

```
forbidden_region(OakBase part_*.ply 좌표) ≡ xyzc.npy 좌표 ≡ decode_token_ids_to_position() 좌표
```

다만 part 경계 부근(특히 작고 인접한 part)에서는 단일 nearest-point 판정이 noisy하므로,
실제 reward 설계 시 보정이 필요하다.

## Next Steps (미완료 — 다음 세션에서 이어갈 것)

1. **커버리지 측정**: train/test split 전체 scene 중 OakBase로 join 가능한 비율
   (category가 OakBase 29개 안에 있는지 기준)을 실제로 집계해본 적 없음.
2. **part-boundary 보정**: nearest-point 대신 margin/k-NN 다수결 등으로 경계 noise를
   줄이는 라벨링 방식 설계.
3. **forbidden-region reward 구현**: 디코딩된 contact → 가장 가까운 xyzc 점 → part
   label → forbidden 여부 판정 → SMC particle weight 반영, 의 실제 코드 작성.
4. `contact_points_info.json`이 없는 scene(`A01001` 등)이 train/test split에 실제로
   포함되는지, 포함된다면 그 경우 reward를 어떻게 계산할지 — 아직 안 봄.
5. `xyzc.npy`의 mask 채널(`xyzc[:, 3+query_index]`)은 이진 part mask가 아니라
   연속값(0~1) per-query soft relevance 신호였음(`dexgys.py:97`). 깨끗한 part
   segmentation 용도로는 못 쓰고, OakBase 기반 라벨이 ground truth로 더 적합 — 참고만
   하고 본 결론에는 영향 없음.

## 재현 스크립트

이번 조사에 쓴 스크립트는 세션 스크래치패드(`/tmp/...`)에만 있었고 이 repo에는
커밋되지 않았다. 필요하면 아래 로직으로 재작성 가능:
- join: 위 "join 경로" 섹션의 메타데이터 조회.
- 정합 검증: `trimesh`로 `.ply`/`.obj` 로드 → `scipy.spatial.cKDTree`로 NN 거리 →
  `matplotlib` 3D scatter로 2x2(시점×비교대상) 시각화.
- sanity check: `contact_points_info.json`의 각 link contact point를 OakBase part
  KDTree에 query → part별 카운트와 query 텍스트를 나란히 출력.
