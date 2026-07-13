# OakBase ↔ DextER 좌표 정합 검증 (2026-06-25)

negation steering(SMC) 연구에서 OakBase의 object part region을 DextER가 디코딩하는
contact 좌표와 같은 프레임에 올리기 위한 사전 조사. 결론: **OakBase의
`part_*.ply`는 추가 변환 없이 DextER의 `xyzc.npy` / contact 좌표 프레임과 identity로
일치**한다. 아래 4개 샘플로 검증함.

## 검증 방법

각 이미지는 2x2 (위/아래: 두 시점, 좌/우: 비교 대상) 구성:
- **좌측** = `xyzc.npy` 포인트클라우드를, OakBase part 포인트에 대한
  nearest-neighbor로 라벨링한 결과
- **우측** = OakBase `part_*.ply` 원본 (변환 없음)

두 그림의 모양과 part 색상 분포가 일치하면 identity 변환이 맞다는 시각적 증거.
정량적으로는 `scipy.cKDTree`로 point-level nearest-neighbor 거리를 측정했고,
모든 샘플에서 평균 거리가 bbox 대각선의 0.14~0.19%(약 0.3~0.6mm, 메쉬 샘플링
noise 수준)였음.

## 샘플 4개

| 이미지 | scene_name | OakBase name | category | from | parts |
|---|---|---|---|---|---|
| `overlay_A01001.png` | A01001 | dispenser1 | trigger_sprayer | real (AOB) | bottle_body, closure, nozzle, trigger |
| `overlay_O01000.png` | O01000 | omo_cleaner | trigger_sprayer | real (original scan) | bottle_body, closure, nozzle, trigger |
| `overlay_s15176.png` | s15176 | cylinder_bottle_s176 | cylinder_bottle | virtual (shapenet) | bottle_body, bottle_cap |
| `overlay_S20001.png` | S20001 | knife_s001 | knife | virtual (shapenet) | knife_blade, knife_handle |

선정 기준: real/virtual 소스를 각 2개씩, part가 의미적으로 명확히 2개 이상으로
나뉘는 객체, 그리고 비대칭(knife, trigger_sprayer)과 회전대칭(cylinder_bottle)
케이스를 모두 포함해 "bbox만으론 rotation을 못 잡는다"는 함정까지 점검.

## join 경로 (재현용)

```
scene_name (=obj_id, train.json/test.json)
  → /root/data/dexgys_final/meshes/metaV2/object_id.json[obj_id]
    또는 virtual_object_id.json[obj_id]   (먼저 object_id.json, 없으면 virtual_object_id.json)
  → ["name"] 필드
  → /root/data/OakInk/OakBase/{category}/{name}/part_*.ply
```
`category`는 `queries.json`의 `class_name`(`train.json`의 `cate_id`)과 거의 일치
(표기 차이 있음: `cameras`↔`camera`, `fryingpan`↔`frying_pan` 등).

## 원본 mesh/point cloud 파일 (직접 확인용)

`raw-meshes/knife_s001/`에 knife_s001(S20001)의 원본 지오메트리 파일을 복사해뒀음
(2026-06-25, `overlay_S20001.png`의 형태가 이상해 보인다는 피드백으로 추가).

```
raw-meshes/knife_s001/
  dexter_side/                          ← DextER가 실제로 쓰는 frame (xyzc.npy와 동일)
    align/model_align.obj                 원본: OakInkObjectsV2/knife_s001/align/model_align.obj
    align/model_align.{json,mtl}          (json은 raw shapenet→이 mesh로의 scale+rot, 참고용)
    images/texture{0,1}.jpg               obj의 .mtl이 ../images/texture*.jpg를 참조하므로 같이 복사
  oakbase_side/                         ← OakBase part (위 frame과 identity로 일치한다고 결론낸 것)
    part_01.ply, part_01.json             knife_blade
    part_02.ply, part_02.json             knife_handle
    align-pc/model_align.pcd              OakBase가 knife 카테고리에만 별도로 둔 전체-object 포인트클라우드
```

**주의**: OakBase 전체에 `.obj`/mesh 파일은 존재하지 않음(`find ... -iname "*.obj"` 결과 0개) —
part는 항상 `.ply` point cloud로만 제공됨. 그래서 "OakBase의 obj 파일"은 복사할 수 없었고,
대신 OakBase 쪽엔 있는 그대로의 `part_*.ply`(+knife 카테고리 한정 `align-pc/model_align.pcd`)를 넣었음.
`dexter_side/align/model_align.obj`가 메쉬 형태(삼각형 surface)를 보고 싶을 때 참고할 수 있는
유일한 mesh이고, 이게 OakBase part들과 같은 프레임이라는 게 이번 조사의 결론.

## 알아둘 점

- `cylinder_bottle`처럼 회전대칭인 객체는 point-level 검사로도 z축 회전을 100%
  배제할 수 없음. 다만 이 객체의 part 분할(`bottle_body`/`bottle_cap`)이 회전축(z)을
  따라 이루어져 있어서, 설령 잔여 회전이 있어도 forbidden-region 판정에는 영향 없음.
- `trigger`/`closure`처럼 서로 인접한 작은 part 사이에서는, grasp contact point를
  단일 nearest-point로 라벨링하면 경계 근처에서 noise가 생김 (omo_cleaner 사례에서
  확인). 실제 forbidden-region reward를 만들 때는 margin이나 k-NN 다수결 같은
  보정이 필요할 수 있음.
- 재현 스크립트는 세션 스크래치패드에만 있었고 커밋되지 않음 — 필요하면 다시
  작성 가능 (`scipy.spatial.cKDTree`로 OakBase part 포인트와 `xyzc.npy`/contact 포인트
  간 NN 거리 계산 + `trimesh`로 `.ply`/`.obj` 로드, `matplotlib` 3D scatter로 시각화).
